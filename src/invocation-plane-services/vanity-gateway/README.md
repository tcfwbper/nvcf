# Vanity Gateway Service

## Build with Bazel

Bazel is an additive build path alongside the existing Dockerfile flow.

```shell
# Build the service binary.
bazel build //:ai-api-gateway-service

# Build the multi-arch OCI image index (linux/amd64 + linux/arm64).
bazel build //:image_index

# Run all tests with auto-retry on timing-sensitive failures.
bazel test //... --flaky_test_attempts=3

```

Regenerate per-package `BUILD.bazel` files with `bazel run //:gazelle`.
Use the [release workflow](../../../docs/dev/github-release-process.md) for source versions and image publication.

## About

The Vanity Gateway fronts invocation APIs with route mappings from a YAML config
file. It supports four request shapes:

- OpenAI-compatible `/v1/*` endpoints that map public model names to functions.
- The native Anthropic Messages endpoint, `POST /v1/messages`, configured under
  `v2config.anthropicMessages`.
- Beta decision model endpoints, `POST /v1/decisions` and
  `POST /v1/systemone`, configured under `v2config.openai.decisions` and
  `v2config.typesafeSystemOne`.
- Vanity URL routes that forward caller-defined paths to function executions and polling.

The gateway is meant to run against an upstream invocation service with pexec
support. For local testing, populate `.env` with an API token and point
`NVCF_API_ENDPOINT` at the target API.

## Configuration

Configuration is passed through environment variables.

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `MAPPING_PATH` | Yes | None | Path to the rendered mapping config file. |
| `MAPPING_LOAD_TIMEOUT` | No | `15s` | Maximum time to wait at startup for `MAPPING_PATH` to appear. Increase this when a ConfigMap projection or remote-config sidecar materializes the file after the main container starts. Duration strings require a unit, such as `2m` or `90s`. A value without a unit is rejected when configuration is loaded, and a negative value is rejected at startup. |
| `NVCF_API_ENDPOINT` | No | Service default | Upstream invocation service endpoint. In cluster deployments, this usually points to the in-cluster invocation service. |
| `NVCF_CONTROL_PLANE_ENDPOINT` | No | Empty | NVCF API base URL used to list the private models a caller's API key may access. Empty disables private model listing. See [Private Models](#private-models). |
| `LLM_GATEWAY_ENDPOINT` | No | Empty | Upstream LLM Gateway endpoint. Required only when a model sets `functionType: LLM`. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | Empty | OTLP endpoint for tracing. Empty disables OTLP export. |
| `TRACING_ACCESS_TOKEN` | No | Empty | Access token for OTLP tracing. Also configurable in the secrets file under `$.tracingAccessToken`. |
| `SECRETS_PATH` | No | `vault/secrets.json` | File used to read `tracingAccessToken` when `TRACING_ACCESS_TOKEN` is not set. |
| `PRIVATE_MODEL_NAME_REGEX_PATTERN` | No | See below | Regex used to hide private model names from `/v1/models`. |
| `POD_IP` | No | Empty | Added to trace attributes as `host.ip`. |
| `AWS_REGION` | No | Empty | Added to trace attributes as `host.dc`. |
| `MAX_REQUEST_SIZE_BYTES` | No | `26214400` (25 MiB) | Maximum model API request body size in bytes. Explicit values must be positive integers. Invalid values stop startup. |
| `MAX_STREAMED_REQUEST_SIZE_BYTES` | No | `MAX_REQUEST_SIZE_BYTES` | Maximum body size in bytes for model API requests on the streamed path. Explicit values must be positive integers, at least `MAX_REQUEST_SIZE_BYTES`, and above it only when `MAX_REQUEST_SIZE_BYTES` is at least 65536. Invalid values stop startup. |
| `SHADOW_MAX_CONCURRENT` | No | `256` | Maximum concurrent shadow requests. Non-positive values use the default. |

`PRIVATE_MODEL_NAME_REGEX_PATTERN` defaults to the value compiled into the
service. Override it when your deployment uses different private model naming
conventions.

Set `MAX_REQUEST_SIZE_BYTES=67108864` for a 64 MiB limit. The native chart
exposes the same setting as `vanityGateway.config.maxRequestSizeBytes`:

```yaml
vanityGateway:
  config:
    maxRequestSizeBytes: 67108864
```

The gateway holds a model API request body in memory while it routes the
request, unless the body is larger than 64 KiB, its first 64 KiB contain
`model` and `stream` (decision routes: `model`), and the model's route
forwards the body unchanged. Then it holds only that prefix and forwards the
rest as it arrives; see [Request Body Handling](#request-body-handling).
LLM Gateway routes and shadow models always hold the full body and add more
copies. In one in-process test, a single 64 MiB request held in full raised
gateway heap use by about
224 MiB on a direct route, 600 to 700 MiB on an LLM Gateway route, and about
900 MiB with one shadow model. Treat these numbers as examples, not limits.
When raising this limit, also raise `vanityGateway.resources.limits.memory`.
Size it from a load test at your expected concurrency, with headroom. The
chart's default memory limit is `512Mi`.

Requests for models with `functionType: LLM` are also limited by the LLM
Gateway, which rejects request bodies over 50 MiB (52428800 bytes) by default.

The limit applies to all model API POST routes, including JSON and multipart
image requests. Bodies exactly at the limit are accepted. Generic vanity
pass-through routes and private-model lookup response limits are unchanged.
Existing logs, spans, and request metrics still record rejected requests.
Changing the environment setting requires a process restart; mapping reloads
retain the configured limit.

`MAX_STREAMED_REQUEST_SIZE_BYTES` raises the limit only for requests on the
streamed path, which holds a 64 KiB prefix whatever the body size. Unset, it
equals `MAX_REQUEST_SIZE_BYTES` and nothing changes. Every request the gateway
reads in full, including multipart, LLM Gateway, shadowed and late-field
requests, keeps `MAX_REQUEST_SIZE_BYTES`. For example, keep the buffered limit
at 25 MiB and allow 64 MiB streamed:

```yaml
vanityGateway:
  config:
    maxStreamedRequestSizeBytes: 67108864
```

The chart leaves this key unset. Set it only with a chart version that has
it, and remove it before rolling the chart back to an older version. A larger
streamed limit does not raise gateway memory per request, but it lets clients
hold an upstream connection and backend for longer uploads.

## Configuration Sources

The gateway runtime reads one YAML file from `MAPPING_PATH`. That file contains
the `v2config` mapping for both OpenAI compatible routes and vanity routes.
Valid file updates are reloaded and the router is swapped without restarting the
process. Invalid updates are logged and skipped.

The gateway does not depend on how this file is produced. Self-managed and
managed deployments can provide it directly with a Kubernetes ConfigMap, or use
a sidecar that writes remote configuration to a shared volume. Set
`MAPPING_LOAD_TIMEOUT` when that file may not exist immediately at process
startup.

Self-managed deployments can provide the mapping directly with a Kubernetes
ConfigMap:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: nvcf-ai-api-gateway-config
data:
  config.yaml: |
    v2config:
      vanity:
        ai_api:
          host: ai.api.example.com
          paths:
            sample_endpoint:
              path: /v1/example/infer
              functionID: 00000000-0000-0000-0000-000000000001
              functionVersionID: 00000000-0000-0000-0000-000000000002
              outgoingPathOverride: /inference
              usePexec: false
              eol: "2099-12-31T23:59:59Z"
              offlineMessage: ""
```

Mount the ConfigMap as a directory and point `MAPPING_PATH` at the file:

```yaml
containers:
  - name: nvcf-ai-api-gateway-service
    env:
      - name: MAPPING_PATH
        value: /etc/nvcf-ai-api-gateway/config/config.yaml
    volumeMounts:
      - name: gateway-config
        mountPath: /etc/nvcf-ai-api-gateway/config
        readOnly: true
volumes:
  - name: gateway-config
    configMap:
      name: nvcf-ai-api-gateway-config
```

Do not mount the ConfigMap file with `subPath`. Kubernetes does not propagate
ConfigMap updates into `subPath` mounts, so the gateway would not observe
mapping changes.

## Mapping Config

Map keys must not contain periods. Runtime routing uses `modelName`
for OpenAI-compatible endpoints and `path` for Vanity URL routes.
`sessionTimeout` is only supported on OpenAI-compatible model entries.

When `usePexec` is false or omitted, the gateway forwards to `NVCF_API_ENDPOINT`
with `function-id` and `function-version-id` headers. When `usePexec` is true,
the gateway rewrites the upstream path to the pexec endpoint instead.

When a model route or Vanity URL route invokes a function through the
invocation service, with or without `usePexec`, the gateway removes the
caller's `X-Api-Key` and `Cookie` headers before forwarding, so these
credentials never reach the function. `Authorization` is
forwarded: the invocation service authenticates the request with it and removes
it before the function sees the request. The invocation service does not read
`X-Api-Key`, so a Messages request that authenticates only with `x-api-key` is
rejected there with `401`. Configured `customHeaders` are set after this step.
Models with `functionType: LLM` keep both headers, see
[LLM Function Models](#llm-function-models).

```yaml
v2config:
  openai:
    host: api.example.com
    chatCompletions:
      meta_llama-3_1-8b-instruct:
        modelName: meta/llama-3.1-8b-instruct
        functionID: 00000000-0000-0000-0000-000000000001
        functionVersionID: 11111111-1111-1111-1111-111111111111
        usePexec: true
        sessionTimeout: 900
        customHeaders:
          X-Provider-Feature: enabled
          X-Request-Source: vanity-gateway
        tooManyRequestsMessage: "Try again later or use a partner endpoint."
        promptCacheKeyHeaders:
          - x-multi-turn-session-id
        shadows:
          - modelName: private/meta/llama-3.1-8b-shadow
            percentage: 10
            samplingMethod:
              - promptCacheKey
              - firstMessageHash
            cancelOnClientDisconnect: false
      private_meta_llama-3_1-8b-shadow:
        modelName: private/meta/llama-3.1-8b-shadow
        functionID: 00000000-0000-0000-0000-000000000002
        functionVersionID: 11111111-1111-1111-1111-111111111112
    completions: {}
    embeddings: {}
    responses: {}
    decisions: {}
    imageGenerations: {}
    imageEdits: {}
    imageVariations: {}
  vanity:
    example_ai:
      host: ai.example.com
      paths:
        sample_infer:
          path: /v1/example/infer
          functionID: 00000000-0000-0000-0000-000000000003
          functionVersionID: 11111111-1111-1111-1111-111111111113
          customHeaders:
            X-Provider-Feature: enabled
        sample_pexec:
          path: /v1/example/pexec
          functionID: 00000000-0000-0000-0000-000000000004
          functionVersionID: 11111111-1111-1111-1111-111111111114
          usePexec: true
```

### OpenAI Mapping Fields

| Field | Required | Description |
| --- | --- | --- |
| map key | Yes | YAML map key for this entry. It cannot contain periods and does not have to match `modelName`. |
| `modelName` | Yes | Model name expected in the OpenAI-compatible request body. Public names appear in `/v1/models` unless hidden by the private model regex or expired by `eol`. |
| `functionID` | Yes | NVCF function ID to invoke. |
| `functionVersionID` | No | NVCF function version ID. When empty, the gateway targets the function without pinning a version. |
| `outgoingPathOverride` | No | Upstream path to use instead of the incoming OpenAI-compatible path. Ignored when `usePexec` is true. |
| `usePexec` | No | When `true`, route to `/v2/nvcf/pexec/functions/{functionID}` and append `/versions/{functionVersionID}` when set. |
| `sessionTimeout` | No | Integer seconds used as the default `NVCF-POLL-SECONDS` value for this model. Missing or `0` uses `300`; caller-provided headers take precedence. |
| `modelInfoFields` | No | Map of static JSON-compatible fields flattened into OpenAI-shaped model discovery responses. See Models below. |
| `customHeaders` | No | Map of static request headers to set on the upstream request. Configured values overwrite caller-provided values for the same header. Reserved routing, protocol, auth, proxy, and `NVCF-*` headers are rejected. |
| `eol` | No | RFC3339 timestamp. Future dates add a `Deprecation` header; past dates return `410 Gone` and hide the model from `/v1/models`. |
| `offlineMessage` | No | Non-empty value returns `503 Service Unavailable` with this message. |
| `tooManyRequestsMessage` | No | Message appended to upstream `429 Too Many Requests` responses for this model. Recognizes an OpenAI error object, an RFC 7807 problem document, and a bare `{"message": "..."}`. Any other body is returned unchanged. Rejected on the decision routes. |
| `overrideName` | No | LLM models only. Responses show this name in place of `functionID/modelName` and any other function ID. See [LLM Function Models](#llm-function-models). |
| `overloadAs429` | No | `functionType: LLM` chat completions only. When the LLM Gateway returns `529`, return `429` with `Retry-After` (the upstream value, else `1`) and the same body, so callers retry elsewhere. Every `529` is rewritten, because the upstream does not say why it sent it, so set it only for callers that treat `429` as "try another provider". Other statuses are unchanged. `tooManyRequestsMessage` is not added to it. `true` is rejected on any other route. A gateway image without this setting ignores the key and keeps the `529`, while the chart still accepts it, so check the image version (the chart default is its `appVersion`). |
| `shadows` | No | List of per-target shadow configs. It must be a list; `null` is rejected, and so is `null` for any field inside an entry. It cannot be combined with any legacy top-level shadow field. Not supported for multipart image edit or variation endpoints. |
| `shadows[].modelName` | Yes | Target model name in the same mapping section. It cannot match the primary model or another shadow target. Every caller of the primary model must be able to invoke the target function with the credential header it sent, because a copy carries the caller's credentials. See Shadow Traffic Support. |
| `shadows[].percentage` | No | Percentage of primary requests sent to this target, from `1` to `100`. Defaults to `100`. |
| `shadows[].samplingMethod` | No | Admission method or ordered method list for this target. All endpoints support `random` and `perBearerKey`. Chat Completions, Responses, and Messages also support `promptCacheKey` and `firstMessageHash`. Defaults to `random`. |
| `shadows[].cancelOnClientDisconnect` | No | When `true`, cancels this target if the primary request context is canceled. Defaults to `false`. |
| `promptCacheKeyHeaders` | No | Route-level ordered request headers checked by `promptCacheKey` after the body for legacy and per-target shadows. Only supported for Chat Completions, Responses, and Messages. Omitted defaults to `x-multi-turn-session-id`, and for Messages to `x-multi-turn-session-id` then `x-claude-code-session-id`; `[]` disables header lookup. `Authorization` and `Proxy-Authorization` are rejected. |
| `shadowModelName` | No | Legacy single shadow target. Prefer `shadows` for new config. |
| `shadowModelNames` | No | Legacy list of additional shadow targets. Targets must be in the same mapping section. |
| `shadowPercentage` | No | Legacy percentage applied to every legacy target, from `1` to `100`. Defaults to `100`. |
| `shadowSamplingMethod` | No | Legacy admission method or ordered method list applied to every legacy target. It supports the same methods and fallback behavior as `shadows[].samplingMethod`. Missing, empty, or `null` defaults to `random`. |
| `shadowCancelOnClientDisconnect` | No | Legacy cancellation policy applied to every legacy target. When `true`, cancels shadow work if the primary request context is canceled. Defaults to `false`. |

### Shadow Traffic Support

Shadow traffic is supported for mapping sections with JSON request bodies:
`chatCompletions`, `completions`, `embeddings`, `responses`, `imageGenerations`,
`anthropicMessages`, `decisions`, and `typesafeSystemOne`. The decision sections
support `random` and `perBearerKey` sampling only. Shadow targets must be model names in the same mapping
section as the primary model. The gateway rewrites the request `model` field to
the shadow target and marks the replay with `NVCF-Shadow: true` so shadow
requests do not recursively shadow.

A shadow copy carries the caller's credential headers. Every caller of the
primary model must be able to invoke the target function with the credential
header it sent.

Target types accept different credential headers. A target invoked through the
invocation service reads only `Authorization`, and the gateway removes
`X-Api-Key` before forwarding, see [Mapping Config](#mapping-config). An LLM
Gateway target (`functionType: LLM`) also accepts `X-Api-Key` on Messages. A
Messages request that authenticates only with `x-api-key` can therefore succeed
on an LLM Gateway primary while its copy to an invocation service target
returns `401`, even when the account can invoke both functions.

A public function can be invoked directly by any caller, not only through
shadow copies. Before making a shadow target public, check that direct access
is acceptable for that function.

If a caller cannot invoke the target, the upstream refuses that copy. The
refusal happens after dispatch, so it does not increment
`nvcf_ai_api_gateway_shadow_requests_dropped_total`, and a `4xx` status does
not appear in 5xx views. The shadow replay server metric records every copy:
series with `nvcf_shadow="true"` carry the target in `openai_model_name`, the
target function in `function_id`, and the replay handler's final status in
`http_response_status_code`. That status is the upstream status or a local
one: `504` when the shadow timeout expires, `503` or `410` when the target is
offline or past end of life, `502` when the proxy fails, and `499` when
`cancelOnClientDisconnect` cancels the copy before the upstream response
headers arrive. A target model missing from the
mapping section gives a local `404` without the target labels.

Investigate `401`, `403`, and `404`: they usually mean that callers cannot
invoke the target with the credential they sent. This query lists them by
target:

```promql
sum by (openai_model_name, function_id, http_response_status_code) (
  rate(http_server_request_duration_seconds_count{nvcf_shadow="true", http_response_status_code=~"401|403|404"}[15m])
)
```

Each `shadows` entry has its own `percentage`, `samplingMethod`, and
`cancelOnClientDisconnect` policy. The gateway evaluates each target against
its policy. This allows one primary model to shadow different request
percentages to different targets.

Legacy top-level shadow fields remain supported. The gateway combines
`shadowModelName` and `shadowModelNames` into one target list and applies the
top-level `shadowPercentage`, `shadowSamplingMethod`, and
`shadowCancelOnClientDisconnect` policy to every target. A model entry cannot
combine `shadows` with any legacy top-level shadow field. Config validation
rejects the mixed form.

Sampling configuration accepts one method or an ordered list. The gateway tries
methods in order and proceeds only when a method has no usable source material.
The first available method makes the final decision, including when its bucket
rejects the request. The gateway appends an implicit terminal `random` method.
An explicit `random` must be last. Empty lists, empty entries, duplicate methods,
unknown methods, and methods after `random` are rejected.

All sampling buckets are request-scoped and shared across targets. A target is
admitted when `bucket < percentage`. A `100` percent target is admitted without
parsing sampling material or drawing a random bucket. Deterministic methods hash
their resolved material with SHA-256, read the first 8 digest bytes as a
big-endian `uint64`, and use `value % 100` as the bucket.

The default `random` method draws one bucket from `0` to `99` for each primary
request. Every `random` shadow on that request uses the same bucket.

The `perBearerKey` method makes admission sticky by bearer credential. It
requires exactly one `Authorization` header whose value starts with the
case-insensitive `Bearer` auth scheme followed by whitespace. The gateway strips
only the `Bearer` scheme and following separator whitespace, then hashes the
complete remaining credential as opaque UTF-8 bytes. Every `perBearerKey`
shadow on the request uses the same credential bucket. Bearer credential
prefixes such as `nvapi`,
`nvapi-stg`, and `nvapi-nvcf` remain part of the credential and are not
stripped. Missing, malformed, duplicate, or non-Bearer authorization makes this
method unavailable, so evaluation continues to the next configured method. For
existing scalar `perBearerKey` configuration, this changes missing bearer
credentials from skipping the target to using the implicit random fallback.

`perBearerKey` reads only `Authorization: Bearer`. It never reads `x-api-key`,
including on `anthropicMessages` routes. A Messages request that authenticates
only with `x-api-key` has no `perBearerKey` bucket, so evaluation continues to
the next configured method. It reaches the implicit `random` fallback only if no
later method can provide a bucket. Use `promptCacheKey` or `firstMessageHash` to
keep such clients sticky.

`perBearerKey` is key-level sampling. It is not true user or session sampling
and can skew shadow volume when a few bearer keys dominate traffic.

The `promptCacheKey` method first checks the JSON body for a string
`prompt_cache_key` that is nonempty after trimming surrounding whitespace. If it
is unavailable, the gateway checks `promptCacheKeyHeaders` in configured order.
A header is usable only when it has exactly one value and that value is nonempty
after trimming. Body and header values are trimmed the same way, so one key
cannot land in different buckets depending on where it was sent. The first usable
body or header value makes the final admission decision. A valid rejection does
not try another source or method. Only the resolved value is hashed, so the same
value has the same bucket across the body, different header names, Chat
Completions, Responses, and Messages. Header names must be valid HTTP field names and
cannot repeat case-insensitively. `Authorization` and `Proxy-Authorization` are
rejected case-insensitively so credentials cannot be used as prompt cache keys.
Set `promptCacheKeyHeaders: []` to disable header lookup.

Anthropic Messages has no `prompt_cache_key` body field, so `promptCacheKey`
on a Messages route reads only `promptCacheKeyHeaders`. When the list is
omitted, Messages checks `x-multi-turn-session-id`, then
`x-claude-code-session-id`, the same order the LLM Gateway uses for Messages
session affinity. Claude Code sends `x-claude-code-session-id` on every request,
so its sessions are sticky without client changes.

The `firstMessageHash` method hashes a versioned, endpoint-specific canonical
JSON envelope. It preserves roles, full content values, array order, and content
part order while normalizing JSON object-key order. For Chat Completions, it
includes leading `system` and `developer` messages in request order and the
first `user` message. Other preceding roles and all later messages are ignored.
For Responses, it includes nonempty `instructions` and the first user input. A
string `input` is user content; an array is scanned to its first `role: user`
item. For Messages, it includes a nonempty top-level `system` and the first
`user` message, with every `cache_control` key removed, because clients move
cache breakpoints between turns. A null, empty string, empty array, or empty
object first-user content makes the method unavailable.

`promptCacheKey` and `firstMessageHash` are only valid in the `chatCompletions`,
`responses`, and `anthropicMessages` mapping sections. Sampling is stateless. The gateway does not
resolve conversations, `previous_response_id`, or streamed deltas to recover
earlier input. If a request does not carry the required material, evaluation
continues to the next method.

A Responses request that continues earlier turns, through a nonempty
`previous_response_id` or a `conversation` (a nonempty string or an object),
usually carries only its newest input. The gateway cannot reliably identify the
original first message from it, so `firstMessageHash` is skipped for that request
and evaluation continues to the next configured method, ending at `random`.
Without this rule, the follow-up text would decide the sample, and the same text
from different sessions would always get the same decision. A missing, null,
empty-string, or `{}` value does not skip the method. This is not conversation
stickiness. To keep a conversation in one sample, send the same
`prompt_cache_key` or session header on every turn and list `promptCacheKey`
first.

Shadow traffic is not supported for multipart image endpoints: `imageEdits` and
`imageVariations`. Config validation rejects effective shadow settings in those
sections. Legacy zero-value settings and an empty `shadows` list remain accepted
as no-ops.

Admitted shadow requests are bounded by `SHADOW_MAX_CONCURRENT` and the gateway
shadow timeout. Normal primary response completion does not cancel shadow work.
When a target's `cancelOnClientDisconnect` is `true`, the gateway cancels only
that target if the client disconnects or cancels the primary request before the
primary response completes. Other targets continue under their own policies.
Sampling does not change primary validation, forwarded request bytes, or
headers. A model with shadow targets reads each request body in full before
dispatch, because sampling and replay read the body. See
[Request Body Handling](#request-body-handling). Raw bearer credentials, prompt cache keys, and message content are not
added to logs, traces, or metric labels.

### Vanity Mapping Fields

| Field | Required | Description |
| --- | --- | --- |
| vanity map key | Yes | YAML map key for a host entry. It cannot contain periods. |
| `host` | Yes | Host header routed by this vanity entry. Each host gets its own route table. |
| path map key | Yes | YAML map key for a path entry. It cannot contain periods. |
| `path` | Yes | Incoming vanity URL path registered on `host`. |
| `functionID` | Yes | NVCF function ID to invoke. |
| `functionVersionID` | No | NVCF function version ID. When empty, the gateway targets the function without pinning a version. |
| `outgoingPathOverride` | No | Upstream path to use instead of the incoming vanity path. Ignored when `usePexec` is true. |
| `usePexec` | No | When `true`, route to `/v2/nvcf/pexec/functions/{functionID}` and append `/versions/{functionVersionID}` when set. |
| `customHeaders` | No | Map of static request headers to set on the upstream request. Configured values overwrite caller-provided values for the same header. Reserved routing, protocol, auth, proxy, and `NVCF-*` headers are rejected. |
| `eol` | No | RFC3339 timestamp. Future dates add a `Deprecation` header; past dates return `410 Gone`. |
| `offlineMessage` | No | Non-empty value returns `503 Service Unavailable` with this message. |
| shadow fields | No | Unsupported for Vanity URL routes. `shadowFunctionID`, `shadowFunctionVersionID`, `shadowPercentage`, and `shadowSamplingMethod` are rejected during config validation. |

`customHeaders` only affects outbound proxied requests; it does not add response headers. Header names must be valid HTTP field names and cannot include reserved routing, auth, protocol, proxy, or NVCF-managed names such as `Authorization`, `Host`, `function-id`, `function-version-id`, `Content-Length`, `Connection`, or any `NVCF-*` header.

### LLM Function Models

Set `functionType: LLM` on a model entry to serve it from the LLM Gateway
instead of the invocation service. Supported in `openai.chatCompletions`,
`openai.responses`, `openai.embeddings`, `anthropicMessages`, `openai.decisions`,
and `typesafeSystemOne`, the routes the LLM Gateway serves.

```yaml
v2config:
  openai:
    host: api.example.com
    chatCompletions:
      meta_llama-3_3-70b:
        modelName: meta/llama-3.3-70b
        functionID: 00000000-0000-0000-0000-000000000001
        functionType: LLM
```

Callers send the public `modelName`, exactly as they do for any other model on
this host. The gateway looks the model up, rewrites the request `model` to
`functionID/modelName`, and forwards it to `LLM_GATEWAY_ENDPOINT`, which routes
on that prefix, so a caller never has to supply a function ID.

Only the request is rewritten. On `/v1/chat/completions` the LLM Gateway echoes
the model it was given, so the `model` field of the response, and of every
streamed chunk, carries `functionID/modelName` back to the caller.
`/v1/responses` and `/v1/embeddings` return the public model name instead.

To keep the function ID out of a model's responses, set `overrideName` on it:

```yaml
v2config:
  openai:
    host: api.example.com
    chatCompletions:
      meta_llama-3_3-70b:
        modelName: meta/llama-3.3-70b
        functionID: 00000000-0000-0000-0000-000000000001
        functionType: LLM
        overrideName: meta/llama-3.3-70b
```

The request does not change: it still reaches the LLM Gateway as
`functionID/modelName`. Every response body for the model, streamed or not, is
filtered on its way to the caller:

- `functionID/modelName`, also with every `/` sent as `\/`, becomes `overrideName`.
- Any other `functionID`, for example in a relayed upstream error message, also
  becomes `overrideName`. A path like `functions/<id>/versions/<vid>` reads
  `functions/<overrideName>/versions/<vid>`; version IDs are not hidden.
- `overrideName` goes in escaped for a JSON string. Matching ignores ASCII case.
- Only LLM models in `openai` sections accept the field, and their `functionID`
  must be a UUID, since it is replaced anywhere in the body, model output included.
- `tooManyRequestsMessage`, appended to a 429, is filtered too.
- Matching is on the raw bytes: `\uXXXX` escapes are not decoded. Common JSON
  encoders do not escape UUID characters. In a model name, `&`, `<` and `>`
  match only as `\u0026`, `\u003c` and `\u003e`, the form Go's encoder
  writes, so `modelName: a&b` sent back as `<id>/a&b` reads `overrideName/a&b`.
- Streamed events are not delayed. The response has no `Content-Length`,
  `Content-Digest` or `Repr-Digest`, since the body changes.
- The gateway asks the LLM Gateway for `Accept-Encoding: identity`, so the
  response reaches the caller uncompressed. An encoded upstream response that
  cannot be filtered gets 502 instead of passing through.
- Response headers are not filtered. Models without `functionType: LLM` go to
  NVCF directly and cannot be filtered.
- A gateway image without the field ignores it, so the ID shows until the image
  is updated.

`function-id`, `function-version-id`, and `nvcf-function-id` are stripped from
these requests. The LLM Gateway resolves the function from the model, so the
gateway sets none of them, and a caller-supplied value is removed rather than
forwarded: the mapping is what decides which function a caller reaches.
Vanity Gateway passes `Authorization`, `NVCF-POLL-SECONDS`, and the caller's
other headers, including `X-Api-Key` and `Cookie`, to the LLM Gateway. The LLM
Gateway accepts the API key in `x-api-key` on Messages requests.

Config validation rejects `functionType: LLM` outside the supported
sections, and rejects `usePexec`, `outgoingPathOverride`, and `sessionTimeout`
on those entries because the LLM Gateway ignores them. An `X-Priority` entry in
`customHeaders` is rejected too: the LLM Gateway answers `400 Bad Request` for
any request carrying that header. `eol`, `offlineMessage`, and the remaining
`customHeaders` behave as they do for other models, and the model still appears
in `/v1/models`.

Shadow traffic works on these entries. Each shadow target is resolved from the
same model table as the primary, so it is rewritten and routed by its own
`functionType`. A shadow of an LLM model reaches the LLM Gateway, and an LLM
model may shadow a model served by the invocation service, or the reverse.

`LLM_GATEWAY_ENDPOINT` is required whenever a model sets `functionType: LLM`. It
is the outbound address of the LLM Gateway, so it is a full URL with a scheme
and must not carry a path.

The `model` rewrite needs the complete body, so requests for these models are
read in full before they are forwarded. See
[Request Body Handling](#request-body-handling).

## Request Body Handling

Model API routes need `model`, and outside `/v1/decisions` and
`/v1/systemone` also `stream`, before they can choose a backend. The gateway
reads at most 64 KiB of a JSON body before it decides how to read the rest.

```mermaid
flowchart TD
  request[Model API request] --> multipart{Multipart?}
  multipart -- yes --> mplimit{Content-Length over the buffered limit?}
  mplimit -- yes --> rejected[Reject before reading the body]
  mplimit -- no --> buffered[Buffered path: read the whole body within the buffered limit, validate, route, forward]
  multipart -- no --> limit{Content-Length over the streamed limit?}
  limit -- yes --> rejected
  limit -- no --> prefix[Read up to 64 KiB]
  prefix --> ended{Body ended?}
  ended -- yes --> buffered
  ended -- no --> fields{Routing fields in the prefix, and the route forwards the body unchanged?}
  fields -- no --> between{Content-Length over the buffered limit?}
  between -- yes --> rejectedprefix[Reject after the prefix]
  between -- no --> buffered
  fields -- yes --> streamed[Streamed path: route, forward the prefix, then the rest of the upload as it arrives, within the streamed limit]
```

- Buffered path: the gateway reads the complete body, decodes and validates it,
  and then forwards it. Every body shorter than 64 KiB uses this path, so
  small requests are validated exactly as before.
- Streamed path: the gateway retains only the 64 KiB prefix, releases it once
  forwarded, and applies backpressure from the upstream to the client upload.
  The upstream request starts before the upload ends, so a slow upload holds
  the upstream connection for as long as the client takes to send the body.
  An upload that sends no bytes for 60 seconds ends the request. The backend
  reads the body as the client sends it, so a backend whose body read timeout
  is shorter than a slow upload fails the request; the buffered path delivers
  the whole body at once.

A body longer than the prefix streams when its top-level JSON object has
`model`, and outside the decision routes `stream`, within the prefix. Other
members may come first if they are complete, valid JSON within the prefix. The routing fields follow the buffered decoder:

- Keys match without regard to ASCII case. The first `model` and the first
  `stream` member win. Later duplicates are forwarded unchanged and not read.
- `model` must be a non-empty string of printable ASCII without escapes.
  `stream` must be `true` or `false`.
- An escaped or non-ASCII key that may name a routing field, a `null` or
  non-string `model`, an escaped `model` value, or a non-boolean `stream`
  uses the buffered path, so the request is accepted or rejected as before.

Field order is not a protocol guarantee. Some clients serialize `model` and
`stream` first, such as Codex CLI 0.167.0 and OpenAI Python SDK 3.49.0. Others
send the input first, such as OpenAI Python SDK 2.26.0, or keep the caller's
property order, such as OpenAI Node SDK 7.55.0. Those requests use the buffered
path.

The buffered path is also used when:

| Case | `reason` |
| --- | --- |
| The body ends within the prefix | `complete` |
| `model` or `stream` is missing from the prefix. An omitted `stream` is not known to be absent until the body ends. | `late_fields` |
| The object ends, or more data follows it, before the routing fields | `fields_absent` |
| A routing field uses a form listed above | `nonstandard_fields` |
| The prefix is not a JSON object, has a syntax error, or nests deeper than the JSON decoders accept | `invalid_prefix` |
| `multipart/form-data` image requests | `multipart` |
| The model is not routed by the endpoint | `model_not_found` |
| The model is offline or past `eol` | `function_status` |
| `functionType: LLM`, which rewrites `model` in the body | `llm_gateway` |
| The model has shadow targets | `shadow` |

The buffered cases keep their existing error responses and error precedence.

Two limits apply. The buffered limit, `MAX_REQUEST_SIZE_BYTES`, bounds every
read until the gateway chooses the streamed path. Only then is the rest of the
upload allowed up to the streamed limit, `MAX_STREAMED_REQUEST_SIZE_BYTES`,
with the prefix counted once. Any other read keeps the buffered limit. The
too-large error names the limit that applied: `400` with `Please make sure
your payload is below <limit> bytes in size.` on OpenAI routes, and `413` with
`request body is too large (limit <limit> bytes)` on native routes. When the
streamed limit is above the buffered limit and the request used the buffered
path because of `late_fields` or `fields_absent`, the message ends with a hint,
for example `Bodies up to 134217728 bytes can be accepted when the model and
stream fields are in the first 65536 bytes of the JSON body.` On
`/v1/decisions` and `/v1/systemone` it names only the model field. Other
reasons, and equal limits, get no hint. The gateway rejects as early as the
outcome is known:

- A `Content-Length` over the streamed limit, or a multipart `Content-Length`
  over the buffered limit, is rejected without reading the body.
- A `Content-Length` between the two limits on a request that falls back to
  the buffered path is rejected right after the prefix, with the buffered
  limit, and nothing is forwarded.
- These two rejections answer without reading the rest of the upload. On
  HTTP/1.1 the response carries `Connection: close` and the gateway closes the
  connection after it, so the client gets the error even if it waits for a
  response before sending more.
- A body of unknown length on the buffered path stops at the buffered limit.

With the streamed limit unset, both limits are equal and requests are handled
as before.

The gateway accepts cleartext HTTP/2 with prior knowledge and through an
HTTP/1.1 `Upgrade: h2c` request. An HTTP/1.1 request on any route that asks
for `Upgrade: h2c` and has a body, a `Content-Length` above 0 or a chunked
body, is served over HTTP/1.1 instead. The gateway removes `h2c` from
`Upgrade`, the `HTTP2-Settings` header and the `Connection` tokens that name
them before routing, so the body is read under the limits above, can take the
streamed path, and the upgrade headers are not forwarded. A request without a
body still upgrades to HTTP/2.

For `functionType: LLM`, the LLM Gateway also buffers the rewritten body, so
those requests are not expected to use less memory.

On the streamed path the gateway validates only the prefix up to the routing
fields. Later bytes, including malformed JSON, trailing data, and duplicate
routing keys, are forwarded unchanged and the backend accepts or rejects them.
The buffered path rejects malformed JSON with `400` before dispatch.

Failures after a streamed request is dispatched:

- If an upload of unknown length passes the streamed limit before the
  upstream responds, the gateway stops the upstream body and returns the same
  error as a limit reached before dispatch: `400` on OpenAI routes and `413` on
  native routes. The upstream receives an incomplete body, never a complete
  truncated one.
- If the client disconnects, the upload fails, or the client sends no body
  bytes for 60 seconds, the upstream request is aborted with an incomplete body
  and the gateway records `client_canceled` (`499`), not an upstream error. An
  upload that fails before dispatch still returns `500`.
- If the upstream has already started its response, the failure ends that
  response.
- If the upstream answers before reading the whole body, the client receives
  that response. The rest of the upload is not forwarded. A client that has
  stopped sending receives it when the 60-second limit ends its upload.

Each primary request rejected for its body size is counted in
`nvcf_ai_api_gateway_request_body_large_total` (see [Health and
Metrics](#health-and-metrics)) and logged once at info level with the message
`request body over the size limit rejected`. The log line has the request ID,
the trace and span IDs when traced, the outcome, the size range, the limit, the
declared `Content-Length` when the client sent one, the buffered reason when
known, the model and function ID when the prefix named a routed model, and the
client's User-Agent cut to its product and version, at most 64 characters. It
has no body bytes and no other headers. The gateway reads no body bytes for
this telemetry: it uses the declared length and what routing already knows at
the rejection point, and the client's response is unchanged.

## Invoking OpenAI-compatible Endpoints

### Chat Completions

```shell
source .env
curl -v http://localhost:10081/v1/chat/completions \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
  "model": "meta/llama-3.1-8b-instruct",
  "messages": [
    {
      "role": "user",
      "content": "What is the history of the internet?"
    }
  ],
  "temperature": 0.2,
  "top_p": 0.7,
  "max_tokens": 1024,
  "stream": true
}'
```

```shell
source .env
curl -v http://localhost:10081/v1/chat/completions \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
"model": "facebook/opt-125m",
"messages": [
{"role": "system", "content": "You are a helpful assistant."},
{"role": "user", "content": "Who won the world series in 2020?"}
],
"stream": true
}'
```

### Completions

```shell
curl http://localhost:10081/v1/completions \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
"model": "microsoft/phi-2",
"prompt": "Hello there"
}'
```

### Embeddings

```shell
curl http://localhost:10081/v1/embeddings \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
"model": "thenlper/gte-base",
"input": "Your text string goes here"
}'
```

### Models

```shell
curl -si -H "Host: api.example.com" http://localhost:10081/v1/models
```

```shell
curl -si -H "Host: api.example.com" http://localhost:10081/v1/models/facebook/opt-125m
```

Model entries can advertise static metadata with `modelInfoFields`:

```yaml
modelInfoFields:
  context_window: 1048576
  max_output_tokens: 32768
  custom_flag: true
  description: Example model
  capabilities: [text, tools]
  details: {revision: 2, preview: false}
  optional_value: null
```

These fields appear at the top level of each OpenAI-shaped `/v1/models` entry
and `/v1/models/{model}` response. Keys are arbitrary strings. Values can be
strings, booleans, finite numbers, null, arrays, or nested objects with string
keys. Numeric tokens retain their precision where supported by YAML decoding.
Implicit metadata scalars follow YAML 1.1 forms. Quote values intended as
strings; use decimal numbers such as `1048576` or `1.25e+3` for numeric values.
The gateway rejects non-JSON values and reserves `id`, `object`, `created`,
`owned_by`, `supported_endpoints`, `visibility`, and `routes` case-insensitively;
metadata cannot replace those fields.
Omitted, null, and empty mappings keep existing responses. Duplicate metadata
fields, explicit duplicate YAML keys, nonstring object keys, and cycles fail
validation. Explicit duplicate YAML keys are rejected throughout the mapping
file, including files without metadata. Remove duplicate keys before upgrading.
YAML merge defaults and explicit overrides are supported.

For a repeated `modelName`, disjoint metadata keys merge. A conflicting key
keeps its first value, including null, in this section order:
`chatCompletions`, `completions`, `embeddings`, `responses`, `imageGenerations`,
`imageEdits`, `imageVariations`, `anthropicMessages`, `decisions`, then
`typesafeSystemOne`. Within each section,
YAML entry order decides precedence. Programmatically constructed configs
without source order use alphabetical entry keys. Nested objects are whole
values; their contents do not merge. Both OpenAI discovery endpoints use the
same merged metadata. Routing and visibility rules remain unchanged.

Config reloads refresh metadata. Invalid configuration keeps the last accepted
snapshot. Metadata advertises configured values only; it adds no upstream
lookup or limit enforcement. Anthropic-shaped discovery keeps its existing
schema, including for aliases shared with OpenAI sections.

Some catalogs that poll `/v1/models` validate each entry against a strict
schema and reject the OpenAI-specific keys. For such a host, set
`modelDiscoveryFormat: minimal` under `openai`:

```yaml
v2config:
  openai:
    host: api.example.com
    modelDiscoveryFormat: minimal
```

| `modelDiscoveryFormat` | `/v1/models` and `/v1/models/{model}` |
| --- | --- |
| `openai` (default) | OpenAI shape: `object`, `owned_by` and, for native-protocol aliases, `supported_endpoints`, plus `modelInfoFields`. The list has `"object": "list"`. |
| `minimal` | Each entry has only `id`, `created` and its `modelInfoFields`. The list has only `data`. |

Anthropic-shaped discovery is the same in both formats.

The `minimal` format applies to every client of `openai.host`, and OpenAI
client libraries that require `object` and `owned_by` can fail to read the
model list. A mapping config has one `openai.host`, so serve catalog feeds from
a separate gateway deployment. Without `supported_endpoints`, a model served
only on a native protocol (Messages, decisions or System One) looks like a chat
model, so that deployment should list only models that accept chat
completions. `created` keeps its fixed value and stays reserved.

A gateway image without this setting ignores the key and keeps the OpenAI
shape, while the chart still accepts it. The chart's default image is its
`appVersion`. If that version predates the setting, set
`vanityGateway.image.tag` to a gateway version that has it.

### Private Models

`GET /v1/models` lists public model names. When the request carries an NVCF
API key in `Authorization: Bearer`, the list also includes the private models
that key may access:

```shell
curl -s -H "Host: api.example.com" \
  -H "Authorization: Bearer ${API_TOKEN}" \
  http://localhost:10081/v1/models
```

The gateway does not validate the key. It sends the key to List Invocable
Functions, `GET /v2/nvcf/invocable/functions/versions/ids?visibility=authorized,private`,
on `NVCF_CONTROL_PLANE_ENDPOINT`. That listing has one entry per invocable
function version, in `ACTIVE` or `DEGRADING` status, and needs the
`list_functions` scope. The NVCF API applies the same account and API key
resource checks as invocation, version by version. After a `404` for that
listing, the lookup uses `GET /v2/nvcf/functions?visibility=authorized,private`
instead and keeps only its `ACTIVE` and `DEGRADING` versions. When the function
listing answers for the same key, the NVCF API predates List Invocable
Functions, so every lookup in the pod uses the function listing for 10 minutes
and then tries List Invocable Functions again. A `404` from both listings, as
for a JWT whose client has no account, leaves the pod on List Invocable
Functions.

The function listing accepts the `list_functions_details` scope as well as
`list_functions`. Against an NVCF API without List Invocable Functions, a key
with only `list_functions_details` can therefore discover private models. After
the NVCF API is upgraded, List Invocable Functions answers such a key with
`403`, and the key needs `list_functions` for discovery.

A model whose name matches `PRIVATE_MODEL_NAME_REGEX_PATTERN` is listed when
the NVCF API returns the function version it routes to. An entry without
`functionVersionID` is listed when any version of its function is returned.
Expiry, `supported_endpoints`, and metadata follow the public-model rules, and
Anthropic clients get the same models in the Anthropic shape. An alias can
route to different functions per section. A key sees it only for the sections
whose route it may use: `supported_endpoints` lists only those, and Anthropic
clients see the alias only when its Messages route is usable.

`GET /v1/models/{model}` follows the same rule, including three-part names
such as `private/acme/model`. A private name returns its model only when the
key may access the function version it routes to. Otherwise the response is
the same 404 as for an unknown name.

The lookup never fails a request:

| Case | Response |
| --- | --- |
| No bearer key | Public list, no NVCF API call |
| Key accepted | Public list plus the private models the key may access |
| NVCF API rejects the key (`401`) | Public list. The key is looked up again after 10 seconds. |
| Key lacks the `list_functions` scope (`403`) | Public list. The key is looked up again after 10 seconds. |
| NVCF API error, timeout, or redirect | The key's last authorized result if it is under 15 minutes old, otherwise the public list. A `401` or `403` is never served stale. The key is not looked up again for 10 seconds. |
| `NVCF_CONTROL_PLANE_ENDPOINT` not set | Public list, no NVCF API call |

Keyed responses carry `Cache-Control: private, no-store` and
`NVCF-Private-Models`, which reports the lookup result: `authorized`,
`unauthenticated`, `forbidden`, or `unavailable`. The NVCF API can answer
`403` for an unrecognized `nvapi-` key, so that key reports `forbidden`. Model
list responses carry `Vary: Authorization`.

Authorized results are cached per key for five minutes, for up to 4096 keys,
and survive mapping reloads. Invocation checks access on every call, so a list
that lags access changes by a few minutes is acceptable. A `401` or `403` is
kept for 10 seconds only, so a key that gains the `list_functions` scope shows
its private models within seconds. The gateway does not store or replay NVCF
API responses. A reload that changes the set of private functions refreshes
each key on its next request. Concurrent requests with the same key share one
lookup. Each pod runs at most 16 lookups at once, each with a 5 second
timeout, and a request never waits for a free slot. Keys without an
authorized result share a per-pod budget of 50 lookups per second, so random
tokens cannot drive NVCF API calls. Without a private alias in the mapping,
there is no lookup. The lookup never follows a redirect, so the key goes only
to `NVCF_CONTROL_PLANE_ENDPOINT`. A request that the gateway skips under these
limits gets the key's last authorized result or the public list.

## Invoking the Anthropic Messages Endpoint

`v2config.anthropicMessages` maps public model names to functions for native
Anthropic Messages requests. Entries use the same fields and validation as
`openai.chatCompletions`, and the endpoint is served on the shared API host set
by `openai.host`.

```yaml
v2config:
  openai:
    host: api.example.com
  anthropicMessages:
    example_native-model:
      modelName: example/native-model
      functionID: 00000000-0000-0000-0000-000000000002
      functionType: LLM
```

Request and response bodies, including content blocks, tool use, and SSE
events, pass through in native Messages format. They are not translated through
Chat Completions.

```shell
source .env
curl http://localhost:10081/v1/messages \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "anthropic-version: 2023-06-01" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
"model": "example/native-model",
"max_tokens": 256,
"messages": [{"role": "user", "content": "Hello"}]
}'
```

Set `"stream": true` to receive Messages SSE events.

Errors generated by the Vanity Gateway use the Anthropic error envelope,
`{"type":"error","error":{"type":"...","message":"..."}}`. Malformed JSON and a
missing `model` return `400`, an unknown model returns `404`, an offline model
returns `503` with `Retry-After`, an end-of-life model returns `410`, and a
failed upstream request returns `502`. Upstream status codes and bodies are
passed through unchanged. Every Messages response, including these errors,
carries `request-id` with the same value as `X-Request-Id`.

`/v1/models` on the shared host lists Messages models and adds
`supported_endpoints` to them, so OpenAI clients can tell which models accept
only Messages.

A request that carries `anthropic-version`, as Anthropic SDKs and Claude Code
send, gets the Anthropic Models API instead. `GET /v1/models` lists only
`anthropicMessages` models, with `type`, `id`, `display_name` and `created_at`,
plus `has_more`, `first_id` and `last_id`. Models are ordered by ID. `limit`
defaults to 20 and accepts 1 to 1000. `after_id` returns the page after that ID
and `before_id` the page before it; the two cannot be combined. `display_name`
is the model name. `GET /v1/models/{model}` returns one entry, or a `404`
`not_found_error` for a model not served on Messages. Hidden and expired models
are left out as in the OpenAI list. These responses also carry `request-id`.

The Messages path requires compatible LLM Gateway, Stargate router, and Pylon
worker builds. See `docs/overview/llm-gateway.md` for upgrade order, token
accounting, session affinity, and Claude Code configuration.

## Invoking Decision Models (Beta)

Decision models answer typed questions about an input and return
probabilities instead of generated text. Two beta routes pass these requests
through on the shared API host set by `openai.host`:

- `POST /v1/decisions` serves the OpenAI Decisions format. Map models under
  `v2config.openai.decisions`.
- `POST /v1/systemone` serves the TypeSafe System One format. Map models under
  `v2config.typesafeSystemOne`, a top-level sibling of `anthropicMessages`.

Entries use the same fields as `openai.chatCompletions`, except that
`tooManyRequestsMessage` is rejected because backend `429` bodies pass
through unchanged, and shadow sampling is limited to `random` and
`perBearerKey`. Each `modelName` may appear once per section. A model
is enabled for a route only when it is listed in that route's section. A
function that serves both formats is listed in both sections. A request for a
model that is not listed in the section of the route it called returns `404`.

```yaml
v2config:
  openai:
    host: api.example.com
    decisions:
      example_decision-model:
        modelName: example/decision-model
        functionID: 00000000-0000-0000-0000-000000000001
        functionVersionID: 11111111-1111-1111-1111-111111111111
      example_decision-model-llm:
        modelName: example/decision-model-llm
        functionID: 00000000-0000-0000-0000-000000000002
        functionType: LLM
  typesafeSystemOne:
    example_decision-model:
      modelName: example/decision-model
      functionID: 00000000-0000-0000-0000-000000000001
      functionVersionID: 11111111-1111-1111-1111-111111111111
```

In this example `example/decision-model` is one function that serves both
formats, so it appears in both sections. `example/decision-model-llm` is served
through the LLM Gateway on `/v1/decisions` only.

The gateway reads only `model` from the body and never translates between the
two formats, so the backend must implement each route it is configured for.
Request bodies are forwarded unchanged except for the model value: on the LLM
Gateway path the gateway replaces the value of `model` with the
function-qualified name in place and keeps every other byte. Response bodies
pass through unchanged, including backend 4xx and 5xx responses. The routes
are meant for non-streaming responses: the gateway does not read `stream` and
does not ask for an event stream itself. Whether a backend streams depends on
the request it receives, which the gateway forwards as described above.
Requests must use `Content-Type: application/json`. A request without
a `Content-Type` header is read as JSON, as on `/v1/chat/completions`; any
other media type returns `415`. Vendor headers such as
`TypeSafe-Danger-Zone-Images: true` reach the backend unchanged. Request bodies
may be up to `MAX_REQUEST_SIZE_BYTES` (25 MiB by default), or up to
`MAX_STREAMED_REQUEST_SIZE_BYTES` when they take the streamed path.

```shell
source .env
curl http://localhost:10081/v1/decisions \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-d '{
"model": "example/decision-model",
"input": "The sky is clear.",
"questions": [{"type": "predicate", "text": "Is it raining?"}]
}'
```

Direct models: with `usePexec: false` and no `outgoingPathOverride`, the
gateway keeps the path, `/v1/decisions` or `/v1/systemone`, and selects the
function with function ID headers. With `usePexec: true` the gateway calls the
pexec path of the function, and the invocation service then normally sends the request to
the default invocation path registered for that function, whichever route the
client called. A `usePexec: true` function therefore serves only its default path. A
function that serves both routes should use `usePexec: false`.

Errors generated by the Vanity Gateway use the native shape of the route:

- `/v1/decisions` uses the OpenAI error shape. The `type` is
  `authentication_error` for `401`, `permission_error` for `403`,
  `rate_limit_error` for `429`, `overloaded_error` for `529`, `server_error`
  for other `5xx`, and `invalid_request_error` otherwise.
- `/v1/systemone` uses
  `{"error":{"code":"...","message":"...","request_id":"..."},"request_id":"..."}`,
  where `request_id` has the same value as the `X-Request-Id` response header.
  The gateway does not set `X-System-One-*` headers.

The error code depends on the status. The LLM Gateway uses the same codes.

| Status | `/v1/decisions` code | `/v1/systemone` code |
|---|---|---|
| `400`, body is not valid JSON | `invalid_json` | `invalid_json` |
| `400`, any other bad request | `invalid_request` | `invalid_request` |
| `401` | `invalid_api_key` | `invalid_api_key` |
| `403` | `forbidden` | `forbidden` |
| `404` | `model_not_found` | `not_found` |
| `410` | `model_expired` | `not_found` |
| `413` | `request_too_large` | `request_too_large` |
| `415` | `unsupported_media_type` | `unsupported_media_type` |
| `422` | `invalid_request` | `invalid_request` |
| `429` | `rate_limit_exceeded` | `rate_limit_exceeded` |
| `499` | `request_cancelled` | `request_cancelled` |
| `502`, `503`, `529` | `provider_unavailable` | `provider_unavailable` |
| `504` | `provider_timeout` | `provider_timeout` |
| Other `5xx` | `internal_error` | `internal_error` |
| Other `4xx` | `invalid_request` | `invalid_request` |

A JSON syntax error returns `400` `invalid_json`. Valid JSON that is not an
object with a string `model`, such as `{"model":1}`, or a missing `model`
returns `400` `invalid_request`. An unknown model returns `404`, a body over
the size limit returns `413`, a non-JSON `Content-Type` returns `415`, an
offline model returns `503` with `Retry-After`, an end-of-life model returns
`410`, and a failed upstream request returns `502`. Upstream status codes and
bodies pass through unchanged.

A vanity path entry whose path is `/v1/decisions` or `/v1/systemone` is a
generic vanity route, not a decision route, and keeps the
`application/problem+json` error shape.

Spans set `endpoint.type` to `decisions` or `systemone`, and `upstream.kind` to
`llm_gateway` or `direct`.

`/v1/models` and `/v1/models/{model}` list decision models and add
`supported_endpoints`, for example `["/v1/decisions"]`.

`promptCacheKeyHeaders` is not valid in the decision sections.

A model with `functionType: LLM` needs LLM Gateway and Stargate builds that
serve these routes. Enable it only after those builds run in the environment.

## Invoking Vanity URL Routes

```shell
source .env
curl -v http://localhost:10081/v1/example/infer \
-H "Host: ai.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}" \
-H 'NVCF-POLL-SECONDS: 1' \
-d '{

  <Your data>

}'
```

To test polling for a vanity URL, first invoke a long-running function that returns a
`202` response and `requestId`. Then poll the status endpoint.

```shell
source .env
curl -v http://localhost:10081/v1/status/{requestId} \
-H "Host: ai.example.com" \
-H "Content-Type: application/json" \
-H "Authorization: Bearer ${API_TOKEN}"
```

## Running the Vanity Gateway with Docker

```shell
docker build . -t apigw
docker run --rm -it \
-v "$PWD/config.yaml:/config/config.yaml:ro" \
-e OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:8360 \
-e MAPPING_PATH=/config/config.yaml \
-e NVCF_API_ENDPOINT=https://api.example.com \
-p 10081:10081 \
-p 10083:10083 \
apigw
```

## Health and Metrics

`nvcf_vanity_gateway_caller_request_ids_replaced_total` counts caller request
IDs replaced by this gateway, with `reason="too_long"` or
`reason="invalid_character"`. Both series start at zero. Missing and empty IDs
generate UUIDs without incrementing the counter. Valid IDs are retained and do
not increment it. When Vanity replaces an ID, LLM accepts the generated UUID;
only Vanity counts that replacement. Direct requests to LLM are counted there.
Only the first `X-Request-Id` header value is checked.

```shell
curl -v localhost:10081/health
curl -v -H 'Host: api.example.com' localhost:10081/health
curl -v localhost:10083/metrics
```

`/health` reports one check per configured upstream. The `nvcf api` check probes
`/health` on `NVCF_API_ENDPOINT`. When a model sets `functionType: LLM`, an
`llm api gateway` check probes `/healthz` on `LLM_GATEWAY_ENDPOINT`, since the
LLM Gateway does not serve `/health`.

The chart wires this `/health` to the readiness probe only. The liveness probe
uses `/health` on the admin port (`10083`), which checks only the process, so an
`nvcf api` outage takes pods out of the Service but does not restart them.

The two checks differ in what a failure does. A failing `nvcf api` check returns
`503`, because that upstream serves every route. A failing `llm api gateway`
check is reported in the response body but still returns `200`, so an LLM
Gateway outage does not drop invocation-service routing.
Requests for an LLM-routed model return `502` for as long as that upstream is
unreachable, and everything else keeps serving.

`nvcf_ai_api_gateway_shadow_requests_dropped_total` counts shadow dispatches
dropped before replay. The `openai_model_name` label identifies the shadow
target. The `reason` label is one of `body_read_error`, `body_rewrite_error`,
or `concurrency_limit`.

`nvcf_ai_api_gateway_shadow_sampling_decisions_total` counts shadow admission
decisions, one per shadow target below 100 percent on each request. It shows
which sampling method made the final decision, so a rollout can measure how
much traffic is sticky and how often sampling falls back to `random`. The
`sampling_endpoint` label is `chatCompletions`, `responses`, `messages`, or
`other`. Messages decisions were labeled `other` before Messages supported
sticky methods. The `method` label is `promptCacheKey`, `firstMessageHash`, `perBearerKey`, or
`random`. The `outcome` label is `admitted` or `rejected`. All label
combinations are emitted at zero on startup. The primary request span records
the deciding methods in the `shadow.sampling_methods` attribute. Neither
records cache keys, credentials, or message content.

`nvcf_ai_api_gateway_request_body_reads_total` counts primary model API
request bodies read without error. The `mode` label is `streamed` or
`buffered`, and the `reason` label is `early_fields` for streamed requests or
one of the buffered reasons in [Request Body Handling](#request-body-handling).
All label combinations are emitted at zero on startup. The request span records
`request.body.mode` and `request.body.reason`. Shadow replays are not counted.

`nvcf_ai_api_gateway_request_body_large_total` counts primary model API
requests rejected because the body is over its limit, and streamed requests
whose body ended above the buffered limit. The `outcome` label is
`rejected_unread` when the declared `Content-Length` is over the limit and no
body byte is read, `rejected_buffered` when the body passes the buffered limit
while the gateway reads it in full or a declared length between the limits
falls back to the buffered path, `rejected_streamed` when it passes the
streamed limit after a streamed request was dispatched, and
`streamed_complete` when a streamed request body reached its end above the
buffered limit, counted once per request. The `size` label is the declared
`Content-Length` range: `le_32MiB`, `le_64MiB`, `le_128MiB`, `gt_128MiB`, or
`unknown` when the client sent no `Content-Length`. Ranges do not overlap, so a
40 MiB body counts only as `le_64MiB`. All label combinations are emitted at
zero on startup. Shadow replays are not counted.

`nvcf_vanity_gateway_upstream_held_writes_total` counts writes to an upstream
connection whose reset error the gateway held, so that it could still read an
answer the upstream sent before the reset
([golang/go#11745](https://github.com/golang/go/issues/11745)). The `reason`
label says what came first: `read_end` when the gateway read to the end of what
the upstream sent, or `close` when it closed the connection before that, as it
does once the answer's body has been read or closed, or when the request ends.
`nvcf_vanity_gateway_upstream_held_writes_active` is the number of writes held
now. Every hold is released when its request ends, if not before, so the gauge
returns to zero once traffic has drained. A value that stays above zero then
points to a write that was never released. All series start at zero.

`nvcf_ai_api_gateway_private_model_lookups_total` counts private model access
lookups. The `result` label is `authorized`, `unauthenticated`, `forbidden`,
`unavailable`, or `limited`. The `cached` label is `true` for cache hits. A
failed lookup counts as `unavailable` even when the key's last successful
result is served, and a request inside the retry window after a failure counts
as a cached `unavailable`. `limited` counts lookups the gateway skipped under
its own limits.
Requests that share an in-flight lookup are not counted again. All label
combinations are emitted at zero on startup. The request span records
`private_models.cached` and `private_models.result`.

Every response on the model API host (`openai.host`) carries one
`X-Request-Id`. The gateway keeps a caller value only when it is at most 128
characters and uses `A-Z`, `a-z`, `0-9`, `.`, `_`, `:`, or `-`. Otherwise it
creates a UUID. The same ID is sent upstream and used in the LLM Gateway logs.
An ID the upstream returns is replaced. Each shadow copy gets its own ID. The
request log line includes the ID. Pass-through vanity hosts do not add or
replace request IDs; the caller's and the function's headers pass through
unchanged.

`gateway_proxy_outcome` labels the origin of covered non-2xx responses on the
Gateway server metric (`http_server_request_duration_seconds`) and as the
`gateway.proxy.outcome` span attribute. Successful requests omit it. Values:

- `gateway_rejected`: the gateway answered itself with no dependency involved
  (offline `503`, end-of-life `410`, reserved-header `400`, request validation
  `400`/`404`/`500`).
- `client_canceled`: the inbound request was canceled before upstream response
  headers were written (`499`).
- `gateway_proxy_error`: another ReverseProxy ErrorHandler failure (`502`).
- `upstream_status`: a non-2xx status passed through from the upstream,
  including `429` responses whose body the gateway rewrites.
- `upstream_overloaded`: an upstream `529` returned as `429` on an
  `overloadAs429` route. Every `529` is rewritten, because the upstream does
  not say why it sent it, so error monitors on these routes must count this
  outcome, not only 5xx or `upstream_status`.

Responses with a labeled outcome also carry an `NVCF-Error-Source` header with
the same value. Some non-2xx responses are not labeled and have no header (router
404/405, panic recovery, request timeout), so a missing label or header does not
mean the response was successful or came from the upstream. Any
`NVCF-Error-Source` header sent by the upstream is removed first. Shadow replays
never set this error-origin label. Their telemetry context and metric labeler
are isolated from the primary request. The label itself does not change status
codes or bodies.
Because the metric label set depends on the response status, the label values
cannot be pre-initialized on the first scrape.

### Outbound call classification

The client histogram, `http_client_request_duration_seconds`, adds bounded
labels to distinguish calls and failures:

- `gateway_call_kind` is `inference` for proxied requests (including shadows),
  `poll` for status polls on `/v1/status/{requestId}`, which can long-poll for
  minutes, `health` for upstream readiness checks, and `model_access` for
  private model access lookups to the NVCF API.
- `error_source` is present on non-2xx responses. It accepts
  `invocation_service` or `worker` from the upstream `NVCF-Error-Source`
  response header. Missing or unrecognized values become `unknown`.
- `error_type` (`error.type` in OpenTelemetry) classifies calls that return
  a transport error without a usable HTTP response: `canceled`, `timeout`,
  or `transport_error`.

Until an upstream emits `NVCF-Error-Source`, its non-2xx responses use
`unknown`. The header is not authenticated today: the invocation service
relays worker response headers unchanged, so a function can set it. Treat
`error_source` as authoritative only once the service sets the header and
drops any value supplied by a worker.

These labels apply only to client metrics. The server
`gateway_proxy_outcome` and response-header behavior described above remain
unchanged. Existing queries that aggregate client metrics by all labels will
see separate call-kind and error-source series. The same labels are also
recorded on `http_client_request_body_size_bytes`, so queries that aggregate
that metric by all labels will see extra series too.

### Request duration boundaries

`http_server_request_duration_seconds` measures the full handler lifetime,
including upstream waits and response-body forwarding. Existing route, model,
function, status, and error-origin attributes retain their meaning.

`nvcf_vanity_gateway_pre_upstream_processing_seconds` measures each primary
request from server telemetry entry to entry into the outbound transport,
before client instrumentation, connection setup, upstream headers, or body
streaming. It covers routing, validation, request-body parsing and rewriting,
and shadow scheduling before primary dispatch. For a streamed request body it
covers only the 64 KiB prefix read. It is elapsed pre-upstream
processing time, including scheduling and request-body reads, not gateway CPU
time or total gateway work. Post-dispatch processing is excluded.

The histogram uses buckets from 1 ms through 60 seconds. Labels:

- `http_route`: the registered route pattern, or `unknown` before routing.
- `openai_model_name`: the configured public model name when resolved. Unknown
  user-supplied names, private models, and path-only routes omit this label.
- `outcome`: `dispatched` at primary transport entry, or `client_canceled` if
  its context is already canceled. A later proxy error, upstream error status,
  cancellation, or streaming failure does not change that observation.
  Requests that finish locally record at handler exit with `gateway_rejected`,
  `gateway_proxy_error`, or `client_canceled` when known. Other local responses,
  including model listings, health checks, and unmatched routes, use `local`.
  Cancellation or deadline expiry before dispatch takes precedence over other
  local outcomes. Each request observed by server telemetry records once.

Primary pre-upstream p99 in seconds, grouped by route and public model:

```promql
histogram_quantile(
  0.99,
  sum by (le, http_route, openai_model_name) (
    rate(nvcf_vanity_gateway_pre_upstream_processing_seconds_bucket{outcome="dispatched"}[5m])
  )
)
```

Remove the outcome filter to include local failures and pre-dispatch
cancellation. Multiply by 1000 to display milliseconds. Histograms create
series on the first observation; this adds no counters requiring zero samples.

Outbound HTTP metrics add `nvcf_shadow="false"` for primary and other non-shadow
calls, including health probes, and `nvcf_shadow="true"` for shadow replays.
Filter client metrics by this label when comparing populations. Shadow replay
server metrics also carry `nvcf_shadow="true"`; primary server series keep
existing labels. Shadows never record the pre-upstream histogram or mutate
primary timing, model, or error-origin labels. Select server series with
`nvcf_shadow!="true"` to exclude replay handlers.

With the pinned HTTP instrumentation, client duration ends at response headers,
while its trace span continues until body EOF or Close. Server duration minus
client duration therefore includes streaming time. Neither aggregate duration
nor histogram quantiles can be subtracted to recover gateway processing time.
`model.stream` remains a trace-only attribute; no stream metric label is added.

## Running a Local OpenAI-compatible Model

Use this only when validating OpenAI-compatible request bodies against a local model server.
Gateway invocations still require mappings and an NVCF upstream.

### `/v1/chat/completions`

```shell
docker run --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 --ipc=host \
  vllm/vllm-openai:latest --model facebook/opt-125m
```

```shell
ssh -L 8000:localhost:8000 192.168.0.80
```

```shell
curl http://localhost:8000/v1/chat/completions \
-H "Host: api.example.com" \
-H "Content-Type: application/json" \
-d '{
"model": "facebook/opt-125m",
"messages": [
{"role": "system", "content": "You are a helpful assistant."},
{"role": "user", "content": "Who won the world series in 2020?"}
],
"stream": true
}'
```

### `/v1/embeddings`

```shell
docker run --gpus all -p 8080:80 -v $PWD:/data --pull always ghcr.io/huggingface/text-embeddings-inference:1.2 --model-id thenlper/gte-base
```

## Known Limitations

- For `functionType: LLM` models, the LLM Gateway does not forward inbound
  headers on `/v1/chat/completions` to the function container. This includes
  mapping `customHeaders` and the `NVCF-Shadow` marker. Do not rely on these
  headers in the function container for this endpoint.
- HTTP polling invocations that last longer than 20 minutes return a `504 Timeout` error when using OpenAI-compatible endpoints. This does not apply to Vanity URL routes.
- Streaming invocations that last longer than 5 minutes return a `502 Timeout` error when using OpenAI-compatible endpoints. This does not apply to Vanity URL routes.
