# FastAPI Multi-Endpoint Sample

## Build the sample container

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t fastapi-multi-endpoint-sample .
```

Push the image to an OCI registry your self-hosted NVCF cluster can access and register pull credentials with `nvcf-cli registry add`. See [examples/README.md](../../README.md#publishing-container-images) for the full flow.

## Invoke the sample locally

```bash
curl --request POST \
  --url localhost:8000/echo \
  --header 'Content-Type: application/json' \
  --data '{
  "message": "hello"
}'
```

## Request limits

The `/echo` endpoint rejects a request with HTTP 422 when it would exceed a
limit. Set an environment variable on the container to change a limit.

| Variable | Default | Limits |
|---|---|---|
| `ECHO_MAX_REQUEST_BYTES` | `8388608` | Whole request body, checked before it is parsed; larger bodies get HTTP 413 |
| `ECHO_MAX_MESSAGE_BYTES` | `1048576` | UTF-8 size of `message` |
| `ECHO_MAX_REPEATS` | `10000` | `repeats` |
| `ECHO_MAX_RESPONSE_BYTES` | `16777216` | `message` size times `repeats`, including event framing when `stream` is true |
| `ECHO_MAX_DELAY_SECONDS` | `60` | `delay`, which must also be zero or more |
| `ECHO_MAX_STREAM_SECONDS` | `600` | `delay` times `repeats` when `stream` is true |

Run the unit tests from this directory:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -p 'test_*.py'
```

## Invoke the sample on self-hosted NVCF

Resolve the cluster gateway and generate an invocation API key via `nvcf-cli`:

```bash
export GATEWAY_ADDR=$(kubectl get gateway nvcf-gateway -n envoy-gateway -o jsonpath='{.status.addresses[0].value}')
export NVCF_API_KEY=$(nvcf-cli api-key generate --description "fastapi-multi-endpoint-sample" --json | jq -r '.keys[] | select(.service=="function") | .apiKey')
```

Call an endpoint directly through the gateway, routing with the `Host` header:

```bash
curl --request POST \
  --url "http://${GATEWAY_ADDR}/echo" \
  --header "Host: <function-id>.invocation.${GATEWAY_ADDR}" \
  --header "Authorization: Bearer ${NVCF_API_KEY}" \
  --header "Content-Type: application/json" \
  --data '{
  "message": "hello"
}'
```

You can also dispatch without the function ID in the Host header by providing it as a header (NOTE: experimental):

```bash
curl --request POST \
  --url "http://${GATEWAY_ADDR}/echo" \
  --header "Host: invocation.${GATEWAY_ADDR}" \
  --header "function-id: <function-id>" \
  --header "function-version-id: <version-id>" \
  --header "Authorization: Bearer ${NVCF_API_KEY}" \
  --header "Content-Type: application/json" \
  --data '{
  "message": "hello"
}'
```

Query parameters work the same as for any other gateway call:

```bash
curl --request POST \
  --url "http://${GATEWAY_ADDR}/echo?name=John" \
  --header "Host: <function-id>.invocation.${GATEWAY_ADDR}" \
  --header "Authorization: Bearer ${NVCF_API_KEY}" \
  --header "Content-Type: application/json" \
  --data '{
  "name": "John"
}'
```
