# Public developer entry point for the self-managed stack.
include Makefile.dist

# --- Pinned test toolchain ---
# Keep in sync with the helm charts job in .github/workflows/build-test.yml.
HELM_VERSION := 3.21.4
HELMFILE_VERSION := 1.1.9
TOOLCHAIN_OS := $(shell uname -s | tr '[:upper:]' '[:lower:]')
TOOLCHAIN_ARCH := $(shell uname -m | sed -e 's/x86_64/amd64/' -e 's/aarch64/arm64/')
# Keep binaries outside the stack directory: most tests copy the whole stack.
# Tests change directory, so the PATH entries must be absolute.
TOOLCHAIN_DIR ?= $(HOME)/.cache/nvcf/self-managed-toolchain
HELM_DIR := $(abspath $(TOOLCHAIN_DIR))/helm-v$(HELM_VERSION)
HELMFILE_DIR := $(abspath $(TOOLCHAIN_DIR))/helmfile-v$(HELMFILE_VERSION)

# Each run downloads into its own staging directory and moves only the
# finished binary into place. An interrupted download never leaves a binary
# that make would treat as up to date, and concurrent runs share no files.
$(HELM_DIR)/helm:
	@echo ">>> Downloading helm v$(HELM_VERSION) to $(HELM_DIR)"
	@mkdir -p "$(HELM_DIR)"
	@stage="$$(mktemp -d "$(HELM_DIR)/.download.XXXXXX")" && \
		trap 'rm -rf "$$stage"' EXIT && \
		curl -fsSL --retry 3 -o "$$stage/helm.tar.gz" "https://get.helm.sh/helm-v$(HELM_VERSION)-$(TOOLCHAIN_OS)-$(TOOLCHAIN_ARCH).tar.gz" && \
		tar -xzOf "$$stage/helm.tar.gz" "$(TOOLCHAIN_OS)-$(TOOLCHAIN_ARCH)/helm" >"$$stage/helm" && \
		chmod +x "$$stage/helm" && mv -f "$$stage/helm" "$@"

$(HELMFILE_DIR)/helmfile:
	@echo ">>> Downloading helmfile v$(HELMFILE_VERSION) to $(HELMFILE_DIR)"
	@mkdir -p "$(HELMFILE_DIR)"
	@stage="$$(mktemp -d "$(HELMFILE_DIR)/.download.XXXXXX")" && \
		trap 'rm -rf "$$stage"' EXIT && \
		curl -fsSL --retry 3 -o "$$stage/helmfile.tar.gz" "https://github.com/helmfile/helmfile/releases/download/v$(HELMFILE_VERSION)/helmfile_$(HELMFILE_VERSION)_$(TOOLCHAIN_OS)_$(TOOLCHAIN_ARCH).tar.gz" && \
		tar -xzOf "$$stage/helmfile.tar.gz" helmfile >"$$stage/helmfile" && \
		chmod +x "$$stage/helmfile" && mv -f "$$stage/helmfile" "$@"

.PHONY: test test-published-charts test-state-metrics-published-network-policy

# Target-specific PATH is inherited by prerequisites and every test script.
test: export PATH := $(HELM_DIR):$(HELMFILE_DIR):$(PATH)
test: $(HELM_DIR)/helm $(HELMFILE_DIR)/helmfile
	@tests/require-toolchain.sh
	@tests/toolchain-gate.sh
	@tests/state-metrics-network-policy.sh
	@tests/state-metrics-published-network-policy-wiring.sh
	@tests/vanity-request-size.sh
	@tests/custom-observability-environment.sh
	@tests/llm-gateway-auth-transport.sh
	@tests/llm-router-worker-address.sh
	@tests/llm-router-split-cluster.sh
	@tests/llm-router-local-chart.sh
	@tests/llm-servicemonitor-defaults.sh
	@tests/gateway-routes-local-chart.sh
	@tests/gateway-routes-enable-wiring.sh
	@tests/gateway-routes-hostname-policy-wiring.sh
	@tests/gateway-routes-default-ownership.sh
	@tests/grpc-proxy-nats-endpoint.sh
	@tests/grpc-proxy-event-ledger-addr.sh
	@tests/event-ledger-dependencies.sh
	@tests/nats-image-overrides.sh
	@tests/cert-manager-image-overrides.sh
	@tests/llm-pki-openbao-migration.sh
	@tests/openbao-injector-image-overrides.sh
	@tests/openbao-jwt-lifecycle-wiring.sh
	@tests/service-pki-wiring.sh
	@tests/nonroot-llm-migrations.sh
	@tests/api-keys-startup-probe.sh
	@tests/nonroot-api-keys.sh
	@tests/upgrade-receipt-wiring.sh
	@tests/cassandra-openbao-credential-wiring.sh
	@tests/llm-pki-release.sh
	@tests/check-llm-pki-issuer.sh
	@tests/pdb-value-wiring.sh
	@tests/pod-annotations-wiring.sh
	@tests/openbao-auto-unseal-wiring.sh
	@tests/invocation-env-wiring.sh
	@tests/invocation-tracing-baggage.sh
	@tests/java-tracing-env-wiring.sh
	@tests/image-override-wiring.sh
	@tests/sidecar-registry-wiring.sh
	@tests/api-env-wiring.sh
	@tests/account-bootstrap-wiring.sh
	@tests/apikeys-env-wiring.sh
	@tests/notary-env-wiring.sh
	@tests/ess-base-url-wiring.sh
	@tests/nvct-remote-config-wiring.sh
	@tests/icms-condition-wiring.sh
	@tests/admin-issuer-proxy-wiring.sh
	@tests/nonroot-icms-migrations.sh
	@tests/nats-placement-tags.sh
	@tests/nats-container-resources.sh
	@tests/nats-tls-wiring.sh
	@tests/nats-auth-callout-wiring.sh
	@tests/nats-worker-auth-wiring.sh
	@tests/notary-image-repository.sh
	@tests/nvcf-ui-migrations-image-tag.sh
	@tests/nonroot-ui-migrations.sh
	@tests/ha-value-wiring.sh
	@tests/ha-chart-render.sh
	@tests/worker-callback-proxy-wiring.sh

test-published-charts:
	@: "$${NVCF_PUBLISHED_CHART_REGISTRY:?NVCF_PUBLISHED_CHART_REGISTRY is required}"
	@: "$${NVCF_PUBLISHED_CHART_REPOSITORY:?NVCF_PUBLISHED_CHART_REPOSITORY is required}"
	@tests/llm-router-published-chart.sh
	@tests/gateway-routes-published-chart.sh
	@tests/openbao-published-chart.sh
	@tests/state-metrics-chart-contract.sh
	@tests/state-metrics-published-network-policy.sh
	@tests/cassandra-autoscaler-published-compatibility.sh

test-state-metrics-published-network-policy:
	@tests/state-metrics-published-network-policy.sh
