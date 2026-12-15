# AGENTS.md - Guide for AI Coding Agents

Quick reference for working with NVCA (NVIDIA Cloud Functions Agent), a Kubernetes agent and operator (Go) that manages NVCF Bring-Your-Own-Compute (BYOC) clusters. This monorepo contains both the NVCA agent and the NVCA Operator (formerly a separate repository).

## Quick Start

Use standard Go tooling by default. Run `go`, `gofmt`, and `make` commands from
this directory. Run `bazel` commands from the repository root. Test entry
points are under Build & Test Commands.

Repository structure:

- `cmd/nvca/` - Main NVCA agent binary
- `cmd/webhook-server/` - Admission webhook server
- `cmd/discover-gpus/` - GPU discovery tool
- `cmd/nvca-operator/` - NVCA Operator binary (manages agent lifecycle)
- `cmd/nvca-mirror/` - Image mirroring binary
- `pkg/nvca/` - Core agent logic (queue processing, workload management)
- `pkg/webhook/` - Webhook handlers
- `pkg/storage/` - Storage request controller
- `pkg/queue/` - SQS/NATS queue clients
- `pkg/featureflag/` - Feature flag management
- `pkg/operator/` - Operator reconciliation logic (NVCFBackend lifecycle)
- `pkg/operator/types/` - Operator-specific types
- `pkg/apis/` - CRD definitions (triggers codegen)
- `pkg/apis/nvcf/v1/` - NVCFBackend CRD types (operator)
- `internal/miniservice/` - MiniService controller
- `internal/gc/` - Garbage collection cleaners
- `internal/metrics/` - Prometheus metrics
- `internal/util/` - Shared utilities
- Operator Helm chart, from the repository root: `deploy/helm/nvca-operator/nvca-operator/`
- `test/` - Kind environment configs, Helm lint values, and chart test data

## Build & Test Commands

CI tests NVCA with Bazel from the repository root. In
`.github/workflows/bazel.yml`, the `nvca` matrix row gets the scope
`//src/compute-plane-services/nvca/...`, and the `bazel test` step runs it with
`--test_tag_filters=-requires-docker`. Run the same from the repository root:

```bash
bazel test //src/compute-plane-services/nvca/pkg/dra/...    # one package
bazel test //src/compute-plane-services/nvca/... --test_tag_filters=-requires-docker
```

The Bazel test targets set the DRA driver version through `x_defs`, so they
need no extra flag. See `BAZEL.md` at the repository root for Bazel setup.
CI runs this in a Linux container. On macOS arm64, tests in
`pkg/operator/reconcile` fail under both Bazel and `go test` (runtime patching
of `os.Exit` is denied), and `pkg/nvca:nvca_test` fails under Bazel only.

After adding a Go file, an import, or generated code, refresh the
`BUILD.bazel` files with Gazelle (see `BAZEL.md`), then re-run the Bazel
command. A change can pass `go test` and still fail the Bazel row.

Direct `go test` works from this directory. Pass `-ldflags` to set the DRA
driver version. Without it, packages that link the DRA driver panic with
`could not parse "unknown" as version`:

```bash
go test ./pkg/dra \
    -ldflags '-X github.com/NVIDIA/k8s-dra-driver-gpu/internal/info.version=v25.8.0'
go test ./pkg/nvca -run TestBackend \
    -ldflags '-X github.com/NVIDIA/k8s-dra-driver-gpu/internal/info.version=v25.8.0'
go test -v ./pkg/storage \
    -ldflags '-X github.com/NVIDIA/k8s-dra-driver-gpu/internal/info.version=v25.8.0'
```

Envtest-backed packages such as `./pkg/storage` also need `KUBEBUILDER_ASSETS`,
under both Bazel and `go test`. See Envtest setup under Testing Instructions.

Do not use `make test` or `make test-e2e` here. `make test` needs the
`nv_gotest` wrapper, which this tree does not provide, and `make test-e2e`
calls `test/e2e.sh`, which is absent. This subtree has no local end-to-end
suite. Live cluster scenarios live in `tests/bdd/` at the repository root; read
`tests/bdd/AGENTS.md` before running them.

Lint, from this directory:

```bash
make lint-go     # needs golangci-lint v2 on PATH; uses .golangci.yml
make lint-helm   # needs helm, yq, and python3 on PATH; installs kubeconform and pip packages
make lint        # both
```

No tracked workflow runs `make lint-go`, and the tree has existing findings.
Add no new ones in the files you change.

Build artifacts:

```bash
mkdir -p _output/bin
go build -o _output/bin/nvca ./cmd/nvca
go build -o _output/bin/nvca-operator ./cmd/nvca-operator
go build -o _output/bin/webhook-server ./cmd/webhook-server
```

Code generation MUST run after CRD changes. See Code Generation Triggers.

## Testing Instructions

Before committing, run the pre-commit checks under Commit & PR Instructions.

Test structure:

- Tests live next to code: `foo.go` -> `foo_test.go`
- Use table-driven tests for multiple scenarios
- Test naming: `TestFunctionName` or `TestStructName_MethodName`
- Test data in `pkg/nvca/testdata/`, `pkg/operator/reconcile/testdata/`, `internal/util/k8sutil/testdata/`

Envtest setup (for K8s controller tests), from this directory:

```bash
# Installs setup-envtest into _output/ and exports KUBEBUILDER_ASSETS
source <(./scripts/setup_envtest)
echo $KUBEBUILDER_ASSETS
```

Export it in the shell that runs `go test` or `bazel test`, or in the IDE.

Example test pattern:

```go
func TestQueueMessageProcessing(t *testing.T) {
    tests := []struct {
        name    string
        message *QueueMessage
        wantErr bool
    }{
        {name: "valid creation", message: &QueueMessage{...}, wantErr: false},
        {name: "nil message", message: nil, wantErr: true},
    }
    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            // test implementation
        })
    }
}
```

## Code Style

General implementation guidance (applies to AI agents too):

- Match the existing package structure, naming, logging, and error-handling conventions in the repo instead of imposing a new framework or style
- Prefer small, explicit changes over broad refactors
- Keep code idempotent and defensive when working on controllers, reconcilers, queue handlers, or release tooling
- Handle errors explicitly and return context-rich errors when that helps the caller or operator
- Add or update tests when behavior changes
- Avoid placeholders, speculative abstractions, and unnecessary indirection
- Comment only when the logic is non-obvious
- If a task is not HTTP/API work, do not force API patterns into the implementation

Go standards:

- All exported symbols need godoc comments
- Use `logrus` for app logging, `klog` for K8s logging
- Follow standard Go formatting (gofmt, goimports)
- 150 char line limit (`lll` in `.golangci.yml`)

NVCA-specific patterns:

- Queue message handlers must be idempotent
- Use context for cancellation and timeouts
- Separate storage controller reconciliation from main agent loop
- MiniService controller handles Helm chart lifecycle

Operator-specific patterns:

- Reconciliation must be idempotent
- Always update status separately from spec
- Use finalizers for cleanup
- Set owner references on managed resources
- Keep webhook logic fast and deterministic

Reconcile error handling:

- Use `k8sutil.IsTransientK8sError(err)` (`internal/util/k8sutil/errors.go`) to classify K8s API errors before deciding how to handle them. Packages that must stay small, such as the cluster-validator, call `k8serr.IsTransient(err)` (`internal/util/k8serr`), which holds the classification
- Transient errors (timeouts, 429, 503, 500, conflicts, network errors) -> return `reconcile.Result{Requeue: true}, nil` (silent requeue, no error metric)
- Non-transient errors (Forbidden, Unauthorized, Invalid, Gone) -> return `reconcile.Result{}, err` (surfaces as reconcile failure)
- Never return both `Requeue: true` and an error ; returning an error already triggers automatic requeue with exponential backoff
- Use `reconcile.TerminalError()` for truly unrecoverable errors to prevent retries
- For batch error collections (cleanup paths), use `k8sutil.AnyNonTransientK8sError(errs)` to check if any error is non-transient
- Log transient errors at `log.V(1).Info()`, non-transient at `log.Error()`
- Keep NotFound handling scoped to resource discovery and Kubernetes API errors that can recover on retry.

## Commit & PR Instructions

General PR authoring guidance (applies to AI agents too):

- Start from the root Pull Request template and follow the Pull Requests section of the root `AGENTS.md`
- In `For QA`, list the exact checks or commands you ran and state whether QA is needed
- Link a public issue in `## Issues` as the root `AGENTS.md` requires

Commit format (Conventional Commits v1.0.0 required):

```text
<type>(<scope>): <short description>

[optional body]

Closes #123  # public issue reference, when the change needs one
```

Types:

- Customer (in release notes): `feat`, `fix`, `perf` - scope required
- Foundational (not in release notes): `docs`, `build`, `test`, `refactor`, `ci`, `chore`, `style`, `revert`

Sign off every commit with `git commit -s`. The DCO check rejects unsigned commits (see the root `AGENTS.md`).

Examples:

```text
feat(queue): add support for batch message processing
fix(storage): handle PVC deletion race condition
test(miniservice): add unit tests for chart reconciliation
```

Breaking changes - add to footer:

```text
feat(api): change MiniService status structure

BREAKING CHANGE: The status.conditions field has been restructured.

Closes #123
```

Before committing (CRITICAL - prevents CI failures). Run these from this
directory unless a step says otherwise:

```bash
# 1. Format the Go files you changed (NOT vendor/)
gofmt -w <files you changed>

# 2. Run tests; all must pass. From the repository root, the CI scope:
#      bazel test //src/compute-plane-services/nvca/... --test_tag_filters=-requires-docker
#    Or from this directory, the packages you changed, for example:
#    Envtest-backed packages also need KUBEBUILDER_ASSETS (see Envtest setup).
go test ./pkg/dra \
    -ldflags '-X github.com/NVIDIA/k8s-dra-driver-gpu/internal/info.version=v25.8.0'

# 3. Lint (tool prerequisites are under Build & Test Commands).
#    make lint-helm must pass. make lint-go must show no new findings in the
#    files you changed.
make lint-helm
make lint-go

# 4. Run codegen if you changed CRDs in pkg/apis/ (see Code Generation Triggers)
make codegen-update
make openapigen-update

# 5. After staging, verify nothing is left unstaged or untracked. Generated
#    and vendored files are committed.
git diff --exit-code
git status --short   # no "??" lines for files that belong in the commit
```

IMPORTANT: Never modify vendor files

- All fixes and changes must be made in non-vendor files only
- Vendored Go sources are managed by `go mod vendor` and should not be edited directly
- If you encounter issues in vendor code, update dependencies in `go.mod` and run `go mod vendor`

PR checklist:

1. Fork repo, create feature branch
2. Add tests for your changes (aim for >73% coverage)
3. Run the pre-commit steps above: format, tests, lint, codegen, clean diff
4. Commit with conventional format
5. Create PR to `main` branch
6. Fill in the root PR template and link a public issue in `## Issues`
7. Wait for CI to pass
8. Address review feedback

Branch strategy:

- `main` - development branch, target for new features
- `release-src/compute-plane-services/nvca/vX.Y` - component maintenance branches;
  follow the [release workflow](../../../docs/dev/github-release-process.md).

## Security Considerations

Critical rules:

- NEVER commit credentials, API keys, or secrets (use K8s secrets, inject at runtime)
- Validate all webhook inputs, use TLS, implement timeouts
- Check `go.mod` replace directives for security patches
- Run containers as non-root when possible

Reporting vulnerabilities - DO NOT use public issue trackers:

- Web: https://www.nvidia.com/object/submit-security-vulnerability.html
- Email: psirt@nvidia.com
- Include: product/version, vulnerability type, repro steps, PoC code, impact

## Common Gotchas

1. Use standard Go tooling for GitHub-facing work - only use internal dev shells when explicitly available
2. Local vs CI - local tests may pass but CI may have additional checks
3. Queue message idempotency - handlers may receive duplicate messages
4. Storage controller timing - PVC operations are async, handle races carefully
5. MiniService chartcache key must include namespace - The `chartcache.ChartCacheInput` struct (in `internal/miniservice/chartcache/`) is used to generate cache keys for rendered Helm charts. Any field that affects the Helm template output (e.g., `.Release.Namespace`) MUST be included in this struct. If namespace is missing from the cache key, cached output from namespace A can be incorrectly returned for namespace B. When adding new fields to `HelmReValRenderInput` that affect rendering, also add them to `ChartCacheInput` and update `getCacheKey()` in `reconcile.go`.

## Code Generation Triggers

Run these from this directory.

Modified CRD types in `pkg/apis/`? Run (each script installs its generator
with `go install`, so it needs Go and network access):

```bash
make codegen-update     # Generates clientsets, informers, listers, DeepCopy
make openapigen-update  # Updates OpenAPI schema
```

Modified test data templates? Run (needs `helm` on PATH):

```bash
make testdata-update
```

The script overwrites `pkg/nvca/testdata/rendered-inference-test/manifests.yaml`
without its SPDX header. Restore the two header lines before committing.

Changed dependencies (go.mod)? Run:

```bash
go mod tidy
go mod vendor
```

`go mod vendor` rebuilds `vendor/` and removes the tracked
`vendor/**/BUILD.bazel` files that the Bazel build needs. Regenerate them with
Gazelle before committing (`scripts/go_update` lists the sequence; `BAZEL.md`
covers Gazelle). Keep the hand-maintained `x_defs` version stamp in
`vendor/github.com/NVIDIA/k8s-dra-driver-gpu/internal/info/BUILD.bazel`, and
confirm with the Bazel command under Build & Test Commands.

Then follow Third-Party Dependencies in the root `AGENTS.md`. From the
repository root, run `./tools/ci/check-dependency-licenses` and regenerate the
root `NOTICE` with `./tools/scripts/update-license` (see
`license-compliance.md`). CI runs both checks. Legal compliance requires
accurate attribution of third-party code. This subtree has no `LICENSE` file
of its own.

Do not use `make docs-update` or `make gen`. `scripts/docs_update` copies a
template that is absent from this tree, and `make gen` depends on it.

## Metrics Initialization

Counter metrics are pre-initialized to zero in `internal/metrics/metrics.go` so they appear on the first Prometheus scrape. When adding new label values, update the initialization code.

Files to update:

- `internal/metrics/metrics.go` - Add new values to the initialization loops in `NewDefaultMetrics()`
- `internal/metrics/metrics_test.go` - Add new values to `TestMetricsInitializedToZero`

Currently initialized metrics:

| Metric | Label | Values to maintain |
|--------|-------|-------------------|
| `K8sAPISuccessTotal` / `K8sAPIFailureTotal` | `resource` | K8s resource types used in `TrackK8sAPICall()` calls |
| `InstancePodReadsTotal` | `source`, `result` | `AllInstancePodReadSources` and `AllInstancePodReadResults` in `internal/metrics/metrics.go` |
| `MiniServiceEventErrorTotal` | `event_kind` | Event constants in `internal/miniservice/` |
| `OrphanedResourceCleanupTotal` | `resource_type` | Constants in `internal/metrics/gctypes/types.go` |
| `OrphanedResourceCleanupTotal` | `status` | `success`, `failure` |
| `GCCleanerRunTotal` | `cleaner_name` | `Name()` methods in `internal/gc/*/cleaner.go` |
| `GCCleanerRunTotal` | `status` | `success`, `failure` |
| `KataRuntimeIsolationEnabled` | _(default labels only)_ | Initialized to 0; set via `SetKataRuntimeIsolationEnabled()` in `pkg/nvca/agent.go` |
| `MaintenanceModeState` | `mode` | `MaintenanceMode` enum in `pkg/types/types.go` (`AllMaintenanceModes`); one-hot, set via `SetMaintenanceModeState()` / `WithMaintenanceMode()` |
| `BYOOPlatformMetricsFederationState` | `state` | `AllBYOOPlatformMetricsFederationStates` in `internal/metrics/metrics.go`; one-hot, starts at `not_checked`, set by `pkg/nvca/byoofederation` |
| `WorkloadResultTotal` | `workload_type` | `container`, `helm` (defined in `AllWorkloadTypes`) |
| `WorkloadResultTotal` | `workload_kind` | Constants in `internal/metrics/workloadtypes/types.go` (`AllWorkloadKinds`) |
| `WorkloadResultTotal` | `workload_status` | `success`, `failure` |
| `WorkloadResultTotal` | `failure_category` | `FailureCategory` enum in `internal/metrics/workloadtypes/types.go` (`AllFailureCategories`) |
| `UpstreamRequestTotal` | `operation` | `UpstreamOperationHeartbeat`, `UpstreamOperationRegister`, `UpstreamOperationCredentials` in `internal/metrics/metrics.go` (`AllUpstreamOperations`) |
| `SchedulerWorkloadCount` | `scheduler_name` | `default-scheduler`, `kai-scheduler` (constants in `internal/metrics/metrics.go`) |
| `SchedulerWorkloadCount` | `workload_kind` | Constants in `internal/metrics/workloadtypes/types.go` (`AllWorkloadKinds`) |

When to update:

- Adding a new K8s resource type to `TrackK8sAPICall()` calls
- Adding a new GC cleaner in `internal/gc/`
- Adding a new resource type constant in `internal/metrics/gctypes/`
- Adding a new MiniService event error type
- Adding a new failure category or workload type/kind in `internal/metrics/workloadtypes/`
- Adding a new upstream operation constant to `AllUpstreamOperations` in `internal/metrics/metrics.go`
- Adding a new maintenance mode to `AllMaintenanceModes` in `pkg/types/types.go`

Why this matters:

- Prometheus `absent()` alerts fail on non-existent metrics
- `rate()` calculations give unexpected results if metrics appear mid-scrape
- Dashboards show gaps instead of zeros

### OTel client metrics (outbound dependencies)

Outbound dependency clients are instrumented with OpenTelemetry metrics following
the OpenTelemetry Semantic Conventions, separate from the client_golang metrics
above. This path does not use the manual zero-init loops: instruments come from an
OTel MeterProvider and are exported through the OTel to Prometheus bridge onto the
same `/metrics` endpoint. It is gated by the `ClientMetrics` feature flag.

- Pipeline: `internal/otel/meter.go`. Recording: `internal/metrics/clientmetrics/`.
  Labels: the semconv helpers in `internal/metrics/semconv/`.
- Instrumented today: ICMS, ReVal, FNDS, the OAuth token fetchers, and the queue
  client.
- Declare histogram buckets explicitly and keep label values bounded.

See `internal/metrics/METRICS.md` for the metric list, the label vocabulary, and
the recipe for adding a new dependency or a new transport type.

## Versioning & Tag Formats

NVCA uses [Semantic Versioning](https://semver.org/). Tags are path-scoped,
because every subproject in this monorepo shares one tag namespace:

```text
src/compute-plane-services/nvca/vMAJOR.MINOR.PATCH
```

Do not create a bare `vMAJOR.MINOR.PATCH` tag. That was the convention in the
standalone NVCA repository and it collides with every other subproject here.

Supported tag formats:

| Format | Description | Example |
|--------|-------------|---------|
| `<path>/vMAJOR.MINOR.PATCH` | Release version | `src/compute-plane-services/nvca/v3.4.0` |
| `<path>/vMAJOR.MINOR.PATCH-rc.N` | Release candidate | `src/compute-plane-services/nvca/v3.4.0-rc.1` |

Version precedence, lowest to highest: `3.4.0-rc.1` < `3.4.0`.

Creating tags on `main`: do not. Release automation cuts the tag when a
`feat`, `fix`, or `perf` commit touching this subtree merges to `main`.

On a `release-*` maintenance branch there is no automation, so a maintainer
does create and push the patch tag by hand. See
[RELEASE.md](../../../RELEASE.md) at the repository root for that procedure
and the full model.

NVCA previously cut `-dev.N` prereleases from a `VERSION` file on every push
to `main`. That model is retired: the `VERSION` file is gone and the existing
`-dev.N` tags remain only as history.

CI behavior:

- Tags trigger release validation in the hosting environment.
- Keep GitHub-facing documentation free of internal CI pipeline commands and generated pipeline artifacts.

## Observability

- Metrics: Prometheus metrics in `internal/metrics/` - see [METRICS.md](internal/metrics/METRICS.md) for full documentation
- Tracing: OpenTelemetry via `internal/otel/`
- Logging: Structured logging with logrus
- Profiling: pprof endpoints available

## Quick Links

- [CONTRIBUTING.md](../../../CONTRIBUTING.md)
- [Feature flags](../../../docs/compute-plane/cluster-management/configuration.md#managing-feature-flags)
- [NVIDIA Cloud Functions Docs](https://docs.nvidia.com/cloud-functions/user-guide/latest/cloud-function/cluster-management.html)
- [Conventional Commits](https://www.conventionalcommits.org/)
- Owners: see `.github/CODEOWNERS` at the repository root

## Subtree Routing Guidance

- This subtree owns the NVCA agent and operator source. Operator chart packaging lives in this repository under `deploy/helm/nvca-operator/` (path from the repository root).
- The release catalog `tools/ci/github-release-subprojects.json` registers that chart as `nvca-operator` with `app_version_source` set to `nvca`, so the chart takes its app version from NVCA releases.

## Agent Expectations for Routing

- Before substantial edits, state why this subtree owns the change and which other subtrees are affected.
- Keep changes scoped to this subtree unless the task explicitly requires coordinated edits elsewhere.
- If the work really belongs in another subtree, say so clearly and make the change there instead of forcing it here.
- Check for existing local changes before editing, and do not overwrite user work or generated artifacts without confirming the need.
