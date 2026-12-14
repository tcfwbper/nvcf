# FastAPI Sample

## Build the sample container

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t fastapi-streaming-sample .
```

Push the image to an OCI registry your self-hosted NVCF cluster can access and register pull credentials with `nvcf-cli registry add`. See [examples/README.md](../../README.md#publishing-container-images) for the full flow.

## Invoke the sample locally

```bash
curl --request POST \
  --url localhost:8000/streaming_echo \
  --header 'Content-Type: application/json' \
  --data '{
  "message": "hello there"
}'
```

## Request limits

The `/streaming_echo` endpoint splits `message` on spaces and streams one event
per word for each repeat. It rejects a request with HTTP 422 when it would
exceed a limit. Set an environment variable on the container to change a
limit.

| Variable | Default | Limits |
|---|---|---|
| `ECHO_MAX_REQUEST_BYTES` | `8388608` | Whole request body, checked before it is parsed; larger bodies get HTTP 413 |
| `ECHO_MAX_MESSAGE_BYTES` | `1048576` | UTF-8 size of `message` |
| `ECHO_MAX_REPEATS` | `10000` | `repeats` |
| `ECHO_MAX_RESPONSE_BYTES` | `16777216` | Streamed bytes, including event framing |
| `ECHO_MAX_DELAY_SECONDS` | `60` | `delay`, which must also be zero or more |
| `ECHO_MAX_STREAM_SECONDS` | `600` | `delay` times the number of words times `repeats` |

Run the unit tests from this directory:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -p 'test_*.py'
```

## Invoke the sample on self-hosted NVCF

Resolve the cluster gateway and generate an invocation API key via `nvcf-cli`:

```bash
export GATEWAY_ADDR=$(kubectl get gateway nvcf-gateway -n envoy-gateway -o jsonpath='{.status.addresses[0].value}')
export NVCF_API_KEY=$(nvcf-cli api-key generate --description "fastapi-streaming-sample" --json | jq -r '.keys[] | select(.service=="function") | .apiKey')
```

Request an SSE stream through the gateway, routing with the `Host` header:

```bash
curl --request POST \
  --url "http://${GATEWAY_ADDR}/streaming_echo" \
  --header "Host: <function-id>.invocation.${GATEWAY_ADDR}" \
  --header "Authorization: Bearer ${NVCF_API_KEY}" \
  --header "Content-Type: application/json" \
  --header "Accept: text/event-stream" \
  --data '{
  "message": "hello there"
}'
```
