# Multi-Node Function Test Container

Notes:

- Multi instances of the same container will be spun up.
- One must realize it is the "head" node and run the main server entrypoint.
- The rest of the nodes only require running a health/readiness endpoint as defined in the helm chart
- The main head node will run `mpirun` and connect to the other nodes to coordinate.
- $HOSTFILE contains the names of the other replicas (including the head node) for use with `mpirun`

## Building the Container

The base image is configurable via the `BASE_IMAGE` build argument to support different environments.

**AWS** (default):

```bash
docker build -t multi-node-test .
```

**NCP**:

```bash
docker build \
  --build-arg BASE_IMAGE=ghcr.io/coreweave/nccl-tests:13.0.2-devel-ubuntu22.04-nccl2.29.2-1-d73ec07 \
  -t multi-node-test .
```

| Environment | Base Image |
|-------------|-----------|
| AWS | `public.ecr.aws/hpc-cloud/nccl-tests:latest` |
| NCP | `ghcr.io/coreweave/nccl-tests:13.0.2-devel-ubuntu22.04-nccl2.29.2-1-d73ec07` |

## SSH between pods

The head node starts `mpirun` on the other pods over SSH as root. SSH accepts
public keys only:

- The chart renders a Secret with one SSH client key and one SSH host key for
  each render. NVCF renders the chart once per instance and again when its
  values change. A checksum annotation on the pod template restarts every pod
  after a re-render, so all pods hold the same keys.
- `sshd_config` turns off password, empty-password and keyboard-interactive
  login. `nvcf_ssh_setup check` fails the image build if the effective sshd
  configuration allows anything but public keys.
- At startup, `run.sh` calls `nvcf_ssh_setup install`. It installs the client
  key, authorizes its public key for root, installs the host key and pins it
  in `known_hosts`. Connections to other pods of the instance use
  `StrictHostKeyChecking yes`.
- The image carries no host keys. Every host key comes from the Secret.
- Images built from this version need the chart's Secret: deploy them with
  a chart that has the `ssh-keys` volume.

Check these rules without a GPU or a cluster. The test needs Docker and Helm:

```bash
examples/tests/multi_node_ssh_test.sh <container-dir> <chart-dir>
```
