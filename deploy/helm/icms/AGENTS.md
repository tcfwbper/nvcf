# AGENTS.md

## Scope

Helm chart for the ICMS API (published as `helm-nvcf-sis`). The chart source is `icms-api/`.

## Routing Rules

- Stay in this subtree for Helm templates, values, hooks, chart metadata, and Kubernetes deployment behavior.
- If the request is about application logic, APIs, or binaries running inside the API container, route to the paired image source at `src/control-plane-services/instance-cluster-management`.
- The LLS migration hook Job and the TURN HMAC rotation CronJob run the `nvcf-openbao-migrations` image from `migrations/openbao` (see `migrations/openbao/addons/lls/`). OpenBao paths and JWT roles for this service are provisioned in `migrations/openbao/migrations/05_setup_sis.sh`.
- If the request is about cross-chart ordering, stage selection, or environment-wide configuration, route to `deploy/stacks/self-managed`. This chart is the `sis` release in `deploy/stacks/self-managed/helmfile.d/02-core.yaml.gotmpl`.

## Completion Expectations

- Run `make lint` and `make test` from this directory after chart changes. `make test` runs `tests/migration-client.sh`.
- CI lints and renders this chart with `tools/ci/helm-validate-values/icms.yaml` through `./tools/ci/check-helm-charts`. Update that values file when a required value changes.
- If a change needs follow-up in one of the subtrees above, name that subtree in the Pull Request description.

## Commit Types for Version Bumps

This chart releases from `main` through path-scoped semantic-release. Its entry
in `tools/ci/github-release-subprojects.json` is `icms-helm`, and its tags are
`deploy/helm/icms/v<X.Y.Z>`.

The Conventional Commit type sets the release level. The rules are
`RELEASE_RULES` in `tools/ci/github-release`, described under "Service
auto-tags" in `docs/dev/github-release-process.md`. Do not copy the type list
here.

A breaking change releases a major version for any commit type. Mark it with
`!` before the colon, as in `feat(<scope>)!:`, or with a `BREAKING CHANGE:`
footer. Release automation reads the commit that lands on
`main`, so after a squash merge the marker must be in the squash commit subject
or body.
