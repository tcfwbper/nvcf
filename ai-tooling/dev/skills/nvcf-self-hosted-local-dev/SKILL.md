---
name: nvcf-self-hosted-local-dev
description: >-
  Validate changes to NVCF cross-cluster worker connectivity with real
  invocations in local self-hosted k3d environments. Use when changes affect
  cross-cluster registration, callbacks, request routing, reverse tunnels,
  transport PKI, DNS, or worker-facing endpoints.
license: Apache-2.0
compatibility: Requires a local NVCF checkout, Docker, k3d, kubectl, Helm, and access to required NVCF artifacts
author: "nvcf-core-eng <nvcf-core-eng@exchange.nvidia.com>"
version: "1.0.0"
tags: [nvcf, self-hosted, k3d, local-development, testing]
tools: [Read, Shell]
metadata:
  internal: false
  author: "nvcf-core-eng <nvcf-core-eng@exchange.nvidia.com>"
  version: "1.0.0"
  tags: [nvcf, self-hosted, k3d, local-development, testing]
  languages: [bash, yaml]
  frameworks: [k3d, kubernetes, helmfile]
  domain: cloud-infrastructure
---

# NVCF Self-Hosted Local Development

## Instructions

Use separate control-plane and compute-plane clusters when a change affects
cross-cluster worker connectivity. Basic installation and rendering checks
can use one cluster. A split-cluster pass requires a real compute worker and
a validated response through the affected control-plane invocation path.

## Before You Start

Follow the root `AGENTS.md` local QA safety rules for worktree preparation,
environment selection, isolation, and cleanup approval. Do not duplicate or
overwrite another session's clusters, ports, configs, secrets, or artifacts.
The documented BDD fixtures use fixed names and ports; a fresh source worktree
does not isolate those resources. Resolve conflicts with the user before a
live run. Do not assume the fixtures accept arbitrary topology overrides.

Read the [local development guide](../../../../docs/dev/local-development.md)
for tools and artifact prerequisites, and the [BDD guide](../../../../tests/bdd/README.md)
for credentials, sample images, charts, and live-run setup. Record the target
commit, deployed image tags, chart versions, contexts, and topology so results
can be tied to the changed code.

## Core Commands

From the repository root, inventory the environment without changing it:

```bash
git rev-parse HEAD
k3d cluster list
kubectl config get-contexts
```

After selecting the two contexts, inspect each explicitly. Repeat with the
compute context; do not rely on the current kubectl context:

```bash
kubectl --context "$CONTROL_PLANE_CONTEXT" get pods,svc -A
kubectl --context "$COMPUTE_CONTEXT" get pods,svc -A
```

1. Install the target control plane and register the separate compute cluster
   using a documented CLI or Helmfile flow below.
2. Probe the configured worker-facing DNS names and ports from the compute
   cluster. A control-plane `*.svc.cluster.local` name needs an explicit
   compute-side alias or route. Test aliases and routes supplied by the
   documented topology as part of the baseline.
3. Launch a real worker on compute and invoke it through the affected
   control-plane path. Validate the response and record the function and
   worker placement. Installation, registration, ready pods, rendered values,
   and single-cluster invocations alone do not prove cross-cluster traffic.
4. One successful invocation is enough for a light check of one path. Cover
   each affected protocol or route when the change spans multiple paths.

Test the baseline before adding ad hoc aliases, routes, or transport bypasses.
Report workaround results separately; they do not prove the original path.

## Examples

For an HTTP callback change, deploy a sample worker on compute and validate an
HTTP invocation through the control plane. A gRPC or LLM routing change needs
an invocation through that respective path.

Reuse the existing HTTP, gRPC, Helm-function, and LLM workload scenarios in
[multi-cluster-helmfile.feature](../../../../tests/bdd/features/multi-cluster-helmfile.feature).
Preserve their preceding installation and registration setup. After preparing
the environment and prerequisites from the BDD guide, the full live feature
can be run from the repository root:

```bash
go -C tests/bdd test -run '^TestMultiClusterHelmfile$' -timeout 90m -v
```

This command installs infrastructure and workloads. Review the environment
and cleanup settings before running it. The CLI multi-cluster feature's
installation and profile checks alone do not validate worker invocation.

If invocation fails or required artifacts are unavailable, report validation
as failed or incomplete. Identify the first broken hop with bounded logs,
events, DNS and endpoint probes, and transport trust summaries from both
clusters. Redact or omit credentials, tokens, private keys, and user data,
including full request bodies and user identifiers, before saving or sharing
evidence.

When debugging is requested, retain failed clusters. Report their names,
contexts, evidence locations, and reattachment commands. Obtain approval
before deleting clusters or other environment state.

## Additional Resources

- [Multi-cluster CLI flow](../../../../docs/overview/local-development/multi-cluster-cli.md)
- [Multi-cluster Helmfile flow](../../../../docs/overview/local-development/multi-cluster-helmfile.md)
- [BDD setup and live-run evidence](../../../../tests/bdd/README.md)
