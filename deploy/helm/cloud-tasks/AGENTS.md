# AGENTS.md

## Scope

Helm chart for NVCT API / nvct-service. The chart source is `nvct-api/` and the chart name is `helm-nvcf-nvct-api`.

## Routing Rules

- Stay in this subtree for Helm templates, values, hooks, chart metadata, and Kubernetes deployment behavior.
- If the request is about application logic, APIs, jobs, or binaries running inside the container, route to the paired image source at `src/control-plane-services/cloud-tasks`.
- If the request is about cross-chart ordering, stage selection, or environment-wide configuration, route to `deploy/stacks/self-managed`. This chart is the `nvct-api` release in `deploy/stacks/self-managed/helmfile.d/02-core.yaml.gotmpl`.
- OpenBao paths and JWT roles for this service are provisioned in `migrations/openbao` (see `migrations/openbao/migrations/20_setup_nvct.sh`).

## Completion Expectations

- Run `make lint` from this directory after chart changes.
- After changing any entry in `nvctApi.remoteConfig.configData.nvct.sidecars` or `nvctApi.remoteConfig.workerImageTags`, run `make test`. It checks the composed worker references and the `release-artifact-*-image` annotations that surface these images to stack release tooling. Worker releases move `workerImageTags` through the `deploys` entries in `tools/ci/github-release-subprojects.json`.
- If a change needs follow-up in one of the subtrees above, name that subtree in the Pull Request description.

## Commit Types for Version Bumps

This chart releases from `main` through path-scoped semantic-release. Its entry
in `tools/ci/github-release-subprojects.json` is `cloud-tasks-helm`, and its
tags are `deploy/helm/cloud-tasks/v<X.Y.Z>`.

The Conventional Commit type sets the release level. The rules are
`RELEASE_RULES` in `tools/ci/github-release`, described under "Service
auto-tags" in `docs/dev/github-release-process.md`. Do not copy the type list
here.

A breaking change releases a major version for any commit type. Mark it with
`!` before the colon, as in `feat(<scope>)!:`, or with a `BREAKING CHANGE:`
footer. Release automation reads the commit that lands on
`main`, so after a squash merge the marker must be in the squash commit subject
or body.
