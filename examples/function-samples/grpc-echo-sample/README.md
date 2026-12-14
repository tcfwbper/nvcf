# Echo Sample

This sample is a simple echo function served within a Triton Inference Server instance.

## Build the sample container

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t grpc-echo-sample .
```

Push the image to an OCI registry your self-hosted NVCF cluster can access and register pull credentials with `nvcf-cli registry add`. See [examples/README.md](../../README.md#publishing-container-images) for the full flow.

## Request limits

The server enforces these limits. Set an environment variable on the container
to change one.

| Variable | Default | Effect |
|---|---|---|
| `GRPC_ECHO_MAX_MESSAGE_BYTES` | `4194304` | Largest request or reply message. Larger messages fail with `RESOURCE_EXHAUSTED`. |
| `GRPC_ECHO_MAX_STREAM_MESSAGES` | `100000` | Messages accepted on one `EchoMessageStreaming` call before it fails with `RESOURCE_EXHAUSTED`. |
| `GRPC_ECHO_MAX_STREAM_SECONDS` | `3600` | Time one `EchoMessageStreaming` call may stay open, even when idle, counted from when the server accepts it, including time queued for a worker thread. The server then cancels it, and the client sees `CANCELLED`. |
| `GRPC_ECHO_MAX_CONCURRENT_RPCS` | `100` | Calls in progress at once. Further calls fail with `RESOURCE_EXHAUSTED`. |
| `GRPC_ECHO_WORKERS` | `10` | Threads that serve calls. Each open stream holds one thread. |

Run the unit tests from this directory:

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -p 'test_*.py'
```

## Run sample client application

Included with this sample is a client application that uses the function via an HTTP call. Run it using:

```bash
bash run_client_app.sh
```

A `gradio` base user interface will then be available at `localhost:7860`
