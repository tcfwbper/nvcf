#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Smoke tests for deploy/helm/nvsnap chart. Regression-net for issues like
# nvsnap#54 where the chart's rendered ClusterRole was missing rules for
# nvsnap.io/gpucheckpoints, causing /api/v1/checkpoints to 500 on the
# deployed server.
#
# Self-contained — needs only `helm` on PATH; no cluster connection.
# Exit 0 = all checks pass. Any failure exits non-zero.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CHART="$REPO_ROOT/deploy/helm/nvsnap"
RELEASE=nvsnap-test
NS=nvsnap-system

if ! command -v helm >/dev/null; then
  echo "FAIL: helm not on PATH" >&2
  exit 1
fi

fail() { echo "FAIL: $*" >&2; exit 1; }
# agent.dataRoot has no default (check 8); the other checks render with one.
BASE=(--set agent.dataRoot=/var/lib/kubelet/nvsnap)
pass() { echo "PASS: $*"; }

# NOTE: helm lint currently fails on this chart due to missing
# dependency declarations in Chart.yaml (jaeger, cert-manager,
# gpu-operator are referenced as subcharts but not declared as deps).
# Pre-existing on main; tracked separately. Skip lint until that's
# fixed so this regression test isn't held hostage by an unrelated bug.

# 1. helm template renders without error
RENDER=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}") \
  || fail "helm template failed"
pass "helm template renders"

# A deployment can use a separate L2 namespace. Both processes must use
# it, and only a replication agent needs to discover destination namespaces.
helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" \
  --set agent.l2.storageClass=test --set agent.l2.namespace=storage-ns \
  --set agent.replication.objectStore.provider=gcs --set agent.replication.objectStore.homeBucket=test | python3 -c '
import sys, yaml
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
for kind, name in [("Deployment", "server"), ("DaemonSet", "agent")]:
    c = next(c for d in docs if d["kind"] == kind for c in d["spec"]["template"]["spec"]["containers"] if c["name"] == name)
    if [e.get("value") for e in c["env"] if e["name"] == "NVSNAP_L2_NAMESPACE"] != ["storage-ns"]:
        sys.exit(name + " does not use the configured L2 namespace")
role = next(d for d in docs if d["kind"] == "ClusterRole" and d["metadata"]["name"] == "nvsnap-agent")
if not any("namespaces" in r["resources"] and "list" in r["verbs"] for r in role["rules"]):
    sys.exit("replication needs namespace discovery")
retirement = next(d for d in docs if d["kind"] == "Role" and d["metadata"]["name"] == "nvsnap-capture-retirement")
if not any("configmaps" in r["resources"] and {"create", "update"} <= set(r["verbs"]) for r in retirement["rules"]):
    sys.exit("retirement needs to fence manifests and create deferred cleanup records")
' || fail "L2 namespace, retirement or replica discovery configuration"
pass "agent and server share the L2 namespace and replication can discover destinations"

# Every rendered object has an apiVersion and a kind: a template comment
# whose whitespace trim swallowed a newline once glued agent-daemonset.yaml's
# apiVersion onto the license comment, and helm then refused every install.
python3 -c '
import sys, yaml
bad = [str((d.get("kind"), (d.get("metadata") or {}).get("name"))) for d in yaml.safe_load_all(sys.stdin) if d and not (d.get("apiVersion") and d.get("kind"))]
sys.exit("rendered objects without apiVersion or kind: " + ", ".join(bad) if bad else 0)
' <<<"$RENDER" || fail "a rendered object has no apiVersion or kind"
pass "every rendered object has an apiVersion and a kind"

# The agents' ServiceMonitor selects exactly one Service, the headless
# nvsnap-agent: a selector matching none scrapes nothing, one matching the
# node-local Service too scrapes every agent twice.
SM_API=monitoring.coreos.com/v1/ServiceMonitor
SM_RENDER=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" \
  --api-versions "$SM_API" --set agent.hostNetwork=false) \
  || fail "helm template with the ServiceMonitor failed"
OBS_STACK="$REPO_ROOT/../../../deploy/stacks/observability/environments/base.yaml"
[[ -f "$OBS_STACK" ]] || fail "observability stack values not found at $OBS_STACK"
echo "$SM_RENDER" | python3 -c '
import sys, yaml
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
sm = [d for d in docs if d["kind"] == "ServiceMonitor" and d["metadata"]["name"] == "nvsnap-agent"]
if len(sm) != 1:
    sys.exit("want one nvsnap-agent ServiceMonitor, got %d" % len(sm))
# By default both collectors this repository knows pick it up: the cluster
# Prometheus agent (examples/cluster-monitoring-sample: namespace monitoring
# and its discover label) and the deploy/stacks/observability collector
# (its serviceMonitorSelector, read from the stack, any namespace).
if sm[0]["metadata"]["namespace"] != "monitoring":
    sys.exit("ServiceMonitor in namespace %s, want monitoring" % sm[0]["metadata"]["namespace"])
labels = sm[0]["metadata"]["labels"]
if labels.get("prometheus.agent/servicemonitor-discover") != "true":
    sys.exit("ServiceMonitor lacks the prometheus.agent/servicemonitor-discover label")
stack = yaml.safe_load(open(sys.argv[1]))
want = stack["collector"]["targetAllocator"]["prometheusCR"]["serviceMonitorSelector"]["matchLabels"]
if any(labels.get(k) != v for k, v in want.items()):
    sys.exit("ServiceMonitor labels %s do not match the observability collector selector %s" % (labels, want))
sel = sm[0]["spec"]["selector"]["matchLabels"]
port = sm[0]["spec"]["endpoints"][0]["port"]
hit = [d["metadata"]["name"] for d in docs if d["kind"] == "Service"
       and all((d["metadata"].get("labels") or {}).get(k) == v for k, v in sel.items())]
if hit != ["nvsnap-agent"]:
    sys.exit("ServiceMonitor selects Services %s, want [nvsnap-agent]" % hit)
svc = [d for d in docs if d["kind"] == "Service" and d["metadata"]["name"] == "nvsnap-agent"][0]
if port not in [p.get("name") for p in svc["spec"]["ports"]]:
    sys.exit("ServiceMonitor port %s is not a port of nvsnap-agent" % port)
cr = [d for d in docs if d["kind"] == "ClusterRole" and d["metadata"]["name"] == "nvsnap-agent"]
if not any("events" in r.get("resources", []) and "create" in r.get("verbs", []) for r in cr[0]["rules"]):
    sys.exit("the nvsnap-agent ClusterRole cannot create events")
# list: why the kubelet killed a GPU container that failed under the GPU
# library (internal/agent/criu_fallback.go kubeletKill).
if not any("events" in r.get("resources", []) and "list" in r.get("verbs", []) for r in cr[0]["rules"]):
    sys.exit("the nvsnap-agent ClusterRole cannot list events")
' "$OBS_STACK" || fail "agent ServiceMonitor or its events rule is wrong"
# enabled: auto (the default) follows the cluster's API; true and false
# override it.
sm_count() { helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" "$@" | grep -c '^kind: ServiceMonitor' || true; }
[[ "$(grep -c '^kind: ServiceMonitor' <<<"$RENDER" || true)" == 0 ]] \
  || fail "a ServiceMonitor renders on a cluster without the ServiceMonitor API"
[[ "$(sm_count --api-versions "$SM_API" --set agent.metrics.serviceMonitor.enabled=false)" == 0 ]] \
  || fail "enabled=false still renders a ServiceMonitor"
[[ "$(sm_count --set agent.metrics.serviceMonitor.enabled=true)" == 1 ]] \
  || fail "enabled=true does not render a ServiceMonitor without the API"
NOLABEL=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" --api-versions "$SM_API" \
  --set 'agent.metrics.serviceMonitor.labels.prometheus\.agent/servicemonitor-discover=null') \
  || fail "helm template with the default label dropped failed"
! grep -q "servicemonitor-discover" <<<"$NOLABEL" || fail "the default label cannot be dropped"
pass "agent ServiceMonitor selects the nvsnap-agent Service only, renders where the cluster serves the API, in monitoring with the discover label; the agent may create events"

# The health alerts always render as their own PrometheusRule beside the
# main one, and never without it. There is no switch for them.
PR_API=monitoring.coreos.com/v1/PrometheusRule
pr_names() { helm template "$RELEASE" "$CHART" --namespace "$NS" --api-versions "$PR_API" "${BASE[@]}" "$@" \
  | python3 -c '
import sys, yaml
print(" ".join(sorted(d["metadata"]["name"] for d in yaml.safe_load_all(sys.stdin) if d and d["kind"] == "PrometheusRule")))'; }
[[ "$(pr_names)" == "nvsnap nvsnap-health" ]] || fail "default PrometheusRules: $(pr_names), want nvsnap nvsnap-health"
[[ -z "$(pr_names --set agent.metrics.prometheusRule.enabled=false)" ]] \
  || fail "a PrometheusRule renders with prometheusRule.enabled=false"
! grep -rq healthAlerts "$CHART/values.yaml" "$CHART/templates" || fail "the chart still has a healthAlerts switch"
helm template "$RELEASE" "$CHART" --namespace "$NS" --api-versions "$PR_API" "${BASE[@]}" | python3 -c '
import sys, yaml
docs = [d for d in yaml.safe_load_all(sys.stdin) if d and d["kind"] == "PrometheusRule"]
main, health = sorted(docs, key=lambda d: d["metadata"]["name"])
if (health["metadata"]["namespace"], health["metadata"]["labels"].get("release")) != (main["metadata"]["namespace"], main["metadata"]["labels"].get("release")):
    sys.exit("nvsnap-health is not in the namespace, or lacks the labels, of nvsnap")
alerts = sorted(r["alert"] for g in health["spec"]["groups"] for r in g["rules"])
want = ["NvsnapHarm", "NvsnapHarmMetricMissing", "NvsnapHoldLong", "NvsnapNoCapture24h", "NvsnapRecordsMissing"]
if alerts != want:
    sys.exit("nvsnap-health alerts %s, want %s" % (alerts, want))
' || fail "nvsnap-health PrometheusRule is wrong"
pass "health alerts always render as PrometheusRule nvsnap-health beside nvsnap"

# 2. ClusterRole 'nvsnap-server' has the nvsnap.io rule block (nvsnap#54)
# Split the rendered output on '---\n' (YAML doc separators), then
# pick the document that's both a ClusterRole AND named nvsnap-server.
CR_BLOCK=$(echo "$RENDER" | awk 'BEGIN{RS="\n---\n"} /kind: ClusterRole/ && /name: nvsnap-server/ && !n++ {print}')
[[ -n "$CR_BLOCK" ]] || fail "no ClusterRole named 'nvsnap-server' in rendered output"
echo "$CR_BLOCK" | grep -q 'gpucheckpoints' \
  || fail "nvsnap-server ClusterRole missing gpucheckpoints rule (nvsnap#54 regression)"
echo "$CR_BLOCK" | grep -q 'gpucheckpoints/status' \
  || fail "nvsnap-server ClusterRole missing gpucheckpoints/status rule"
echo "$CR_BLOCK" | grep -q 'gpurestores' \
  || fail "nvsnap-server ClusterRole missing gpurestores rule"
echo "$CR_BLOCK" | grep -q 'gpurestores/status' \
  || fail "nvsnap-server ClusterRole missing gpurestores/status rule"
pass "nvsnap-server ClusterRole has nvsnap.io rules"

# services:get — the observability proxy probes whether grafana /
# jaeger / prometheus Services exist before rendering UI tiles.
# Without this rule the probe Forbidden-fails silently and every
# tile shows "not installed" even when the subcharts are deployed.
# Regression test for the GCP-H100-a outage 2026-06-02.
echo "$CR_BLOCK" | awk '
  /resources:.*services/ { in_svc_block = 1 }
  in_svc_block && /verbs:/ { print; in_svc_block = 0 }
' | grep -q 'get' \
  || fail "nvsnap-server ClusterRole missing services:get rule (observability discovery)"
pass "nvsnap-server ClusterRole has services:get rule"

# storageclasses:get on the agent ClusterRole — the L2 backend
# probes the configured SC at startup. Without this rule the
# probe Forbidden-fails and L2 silently disables itself.
# Regression test for GCP-H100-a 2026-06-02 post-MR-39.
AGENT_CR_BLOCK=$(echo "$RENDER" | awk 'BEGIN{RS="\n---\n"} /kind: ClusterRole/ && /name: nvsnap-agent/ && !n++ {print}')
[[ -n "$AGENT_CR_BLOCK" ]] || fail "no ClusterRole named 'nvsnap-agent' in rendered output"
echo "$AGENT_CR_BLOCK" | grep -q 'storageclasses' \
  || fail "nvsnap-agent ClusterRole missing storageclasses:get rule (L2 startup probe)"
pass "nvsnap-agent ClusterRole has storageclasses:get rule"

# 3. CRD manifests live in chart/crds/ so Helm installs them on
# `helm install` (nvsnap#54: CRDs were absent from the chart entirely).
[[ -d "$CHART/crds" ]]                           || fail "chart/crds directory missing"
[[ -f "$CHART/crds/nvsnap.io_gpucheckpoints.yaml" ]] || fail "chart/crds/nvsnap.io_gpucheckpoints.yaml missing"

# CRD file must declare both gpucheckpoints + gpurestores
CRD_FILE="$CHART/crds/nvsnap.io_gpucheckpoints.yaml"
grep -q 'name: gpucheckpoints.nvsnap.io' "$CRD_FILE" \
  || fail "CRD file missing gpucheckpoints.nvsnap.io"
grep -q 'name: gpurestores.nvsnap.io' "$CRD_FILE" \
  || fail "CRD file missing gpurestores.nvsnap.io"
pass "chart ships CRDs for gpucheckpoints + gpurestores"

# 4. The chart's CRD file must match the canonical source in deploy/crds/
# — otherwise drift can ship a stale CRD via Helm while kubectl-apply
# users get the fresh one. Comments and blank lines are ignored: the
# chart copy carries the license header.
SRC_CRD="$REPO_ROOT/deploy/crds/nvsnap.io_gpucheckpoints.yaml"
# Comments and blank lines (the license header) may differ; the schema may not.
diff -q <(grep -v -E '^ *(#|$)' "$SRC_CRD") <(grep -v -E '^ *(#|$)' "$CRD_FILE") >/dev/null \
  || fail "chart/crds/nvsnap.io_gpucheckpoints.yaml drifted from deploy/crds/nvsnap.io_gpucheckpoints.yaml"
pass "chart CRD matches deploy/crds/ source"

# 4b. GPUCheckpoint CRD must declare every status field nvsnap-server writes,
# else K8s silently drops unknown fields and the hash never reaches the
# CRD — NVCA Hook B reads the empty hash, refuses to mark Warm, and
# retries forever (nvsnap#80, GCP-H100-a 2026-06-02). Same for the
# InProgress phase setCheckpointStatus emits at the start.
GPUCHK_BLOCK=$(awk '/kind: CustomResourceDefinition/{f=0} /name: gpucheckpoints/{f=1} f' "$CRD_FILE")
for field in 'checkpointHash:' 'checkpointPath:' 'checkpointSize:' 'nodeName:'; do
  echo "$GPUCHK_BLOCK" | grep -q "$field" \
    || fail "GPUCheckpoint status schema missing field $field (nvsnap-server writes it; K8s will silently drop)"
done
for phase in 'Pending' 'InProgress' 'Completed' 'Failed' 'Restoring' 'Restored'; do
  echo "$GPUCHK_BLOCK" | grep -q "    - $phase\$" \
    || fail "GPUCheckpoint phase enum missing value '$phase' (nvsnap-server emits it; K8s will reject the update)"
done
pass "GPUCheckpoint status schema covers every field nvsnap-server writes"

# 5. Every rendered nvsnap image ref must have a non-empty tag. Catches
# regressions like the v0.0.5 blobstore ImagePullBackOff (helm fell
# back to .Chart.AppVersion when the tag was empty in values.yaml,
# but that tag was never built+pushed). The chart now fails the
# render explicitly on empty tag — verify both the happy path here
# (all tags non-empty + correctly substituted) and the failure path.
while IFS= read -r ref; do
  case "$ref" in
    *:) fail "rendered image ref has empty tag: $ref" ;;
    nvcr.io/0651155215864979/ncp-dev/nvsnap-*:*)
      tag="${ref##*:}"
      [[ -n "$tag" ]] || fail "rendered image ref has empty tag after colon: $ref"
      ;;
  esac
done < <(echo "$RENDER" | grep -E '^\s*image:\s+nvcr\.io/0651155215864979/ncp-dev/nvsnap-' | sed -E 's/^\s*image:\s+//')
pass "every nvsnap image ref has a non-empty tag"

# 6. Mutation: wiping any image tag must fail the render with a
# clear error, not silently fall back to AppVersion. This is the
# regression test for the v0.0.5 blobstore ImagePullBackOff.
for img in agent server; do
  if helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" --set "$img.image.tag=" >/dev/null 2>&1; then
    fail "empty $img.image.tag should fail the chart render but didn't"
  fi
done
pass "empty image tags fail the chart render with a clear error"

# 7. The server API gets no address outside the cluster: its Service is
# ClusterIP whatever server.service.type says, including a LoadBalancer
# that --reuse-values carries over from an older chart, and NOTES says the
# value is not read.
svc_type() {
  awk 'BEGIN{RS="\n---\n"} /kind: Service\n/ && /name: nvsnap-server\n/ {print; exit}' \
    | sed -n 's/^  type: //p'
}
[[ "$(svc_type <<<"$RENDER")" == ClusterIP ]] \
  || fail "nvsnap-server Service is not ClusterIP by default"
for t in LoadBalancer NodePort; do
  OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" --set "server.service.type=$t") \
    || fail "the chart should render with a leftover server.service.type=$t"
  [[ "$(svc_type <<<"$OUT")" == ClusterIP ]] \
    || fail "server.service.type=$t made the nvsnap-server Service other than ClusterIP"
done
# NOTES.txt, rendered without a cluster: helm template does not print it,
# so a copy of the chart renders it into a ConfigMap.
notes_render() {
  local tmp out rc
  tmp=$(mktemp -d)
  cp -r "$CHART" "$tmp/chart"
  cp "$CHART/templates/NOTES.txt" "$tmp/chart/notes-render.txt"
  printf '%s\n' 'apiVersion: v1' 'kind: ConfigMap' 'metadata:' '  name: notes-render' 'data:' '  notes: |' \
    '{{- tpl (.Files.Get "notes-render.txt") . | nindent 4 }}' >"$tmp/chart/templates/notes-render.yaml"
  out=$(helm template "$RELEASE" "$tmp/chart" --namespace "$NS" "${BASE[@]}" --show-only templates/notes-render.yaml "$@" 2>&1)
  rc=$?
  rm -rf "$tmp"
  echo "$out"
  return $rc
}
NOTES=$(notes_render --set server.service.type=LoadBalancer) \
  || fail "NOTES does not render with server.service.type=LoadBalancer: $NOTES"
grep -q 'server.service.type=LoadBalancer is no longer read' <<<"$NOTES" \
  || fail "NOTES does not say a leftover server.service.type is not read"
grep -q 'nvsnap-server (REST API + UI, port 8080, type ClusterIP)' <<<"$NOTES" \
  || fail "NOTES does not give nvsnap-server's type as ClusterIP when server.service.type=LoadBalancer"
NOTES=$(notes_render) || fail "NOTES does not render: $NOTES"
grep -q 'nvsnap-server (REST API + UI, port 8080, type ClusterIP)' <<<"$NOTES" \
  || fail "NOTES does not give nvsnap-server's type as ClusterIP"
grep -q 'port-forward svc/nvsnap-server' <<<"$NOTES" \
  || fail "NOTES does not say how to reach nvsnap-server"
grep -q 'is no longer read' <<<"$NOTES" \
  && fail "NOTES warns about server.service.type when it is not set"
pass "nvsnap-server is ClusterIP whatever server.service.type says"

# Namespace capture v2 (agent.namespaceCapture): always on, with no on/off
# switch (no --namespace-capture flag, no enabled value) and no namespace
# patch rule; the agent gets get on the /scale of the controller kinds it
# reads in every render, and the tuning values become its flags.
grep -qE -- '--namespace-capture(=|$|")' <<<"$RENDER" \
  && fail "the chart still renders the removed --namespace-capture switch"
grep -q 'namespaceCapture.enabled\|^ *enabled:.*namespace capture' "$CHART/values.yaml" \
  && fail "values.yaml still offers agent.namespaceCapture.enabled"
grep -q 'statefulsets/scale' <<<"$RENDER" \
  || fail "the default agent ClusterRole lacks /scale: namespace capture is always on"
NSCAP=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" \
  --set agent.namespaceCapture.edgeServiceSelector='nvsnap.io/edge=true' --set agent.namespaceCapture.restoreWait=5m) \
  || fail "helm template with agent.namespaceCapture tuning failed"
echo "$NSCAP" | python3 -c '
import sys, yaml
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
ds = [d for d in docs if d["kind"] == "DaemonSet" and d["metadata"]["name"] == "nvsnap-agent"][0]
args = [a for c in ds["spec"]["template"]["spec"]["containers"] for a in (c.get("args") or [])]
if "--namespace-capture" in args:
    sys.exit("agent args carry the removed --namespace-capture switch")
for want in ["--namespace-capture-edge-service-selector=nvsnap.io/edge=true", "--namespace-capture-restore-wait=5m"]:
    if want not in args:
        sys.exit("agent args lack %s" % want)
cr = [d for d in docs if d["kind"] == "ClusterRole" and d["metadata"]["name"] == "nvsnap-agent"][0]
def allows(group, res, verb):
    return any(group in r.get("apiGroups", []) and res in r.get("resources", []) and verb in r.get("verbs", []) for r in cr["rules"])
for group, res in [("apps", "statefulsets/scale"), ("apps", "replicasets/scale"), ("apps", "deployments/scale"),
                   ("grove.io", "podcliques/scale"), ("grove.io", "podcliquescalinggroups/scale"),
                   ("leaderworkerset.x-k8s.io", "leaderworkersets/scale")]:
    if not allows(group, res, "get"):
        sys.exit("the agent ClusterRole does not allow get %s/%s" % (group, res))
if allows("", "namespaces", "list"):
    sys.exit("the agent can list namespaces with replication disabled")
if allows("", "namespaces", "patch"):
    sys.exit("the agent ClusterRole allows patch on namespaces; namespace capture writes no namespace mark")
controllers = [("apps", "statefulsets"), ("apps", "replicasets"), ("apps", "deployments"), ("grove.io", "podcliques"),
               ("grove.io", "podcliquescalinggroups"), ("leaderworkerset.x-k8s.io", "leaderworkersets")]
for group, res in controllers:
    if not allows(group, res, "list"):
        sys.exit("the agent ClusterRole does not allow list %s/%s" % (group, res))
for r in cr["rules"]:
    for res in r.get("resources", []):
        if res.endswith("/scale") and set(r.get("verbs", [])) != {"get"}:
            sys.exit("the agent ClusterRole allows %s on %s; get only" % (r["verbs"], res))
' || fail "namespace capture flags or RBAC are wrong"
pass "namespace capture is always on, with no switch: its tuning flags, get on /scale and list on its controller kinds, and no namespace patch"

# 8. nvsnap host data never lands on the container runtime's image
# filesystem (/var/lib/containerd for containerd, /var/lib/containers for
# CRI-O). On a CRI-O GB300 cluster the chart put checkpoints under
# /var/lib/containers, the 4 TB image volume; restore copies filled it, the
# kubelet reported DiskPressure and evicted the agent mid-restore. Every data
# path (hostPath volume, agent flag, env) derives from agent.dataRoot, which
# the operator sets after checking the node's disks (no default: a default
# would silently move a cluster's bulk data on upgrade). The node bundle
# root (agent.l2.hostBundleRoot) is not bulk data: it holds the tools and is
# left out on purpose (values.yaml says why).
DATA_PATHS_CHECK='
import sys, yaml
root, want = sys.argv[1].rstrip("/") + "/", set(sys.argv[2].split(","))  # root "-": skip the location check
image_roots = ("/var/lib/containerd", "/var/lib/containers")
volumes = {"checkpoints", "nvsnap-cache", "nvsnap-staging", "nvsnap-overlays",
           "nvsnap-models", "nvsnap-model-cache", "tool-logs", "rails-jobs"}
flags = {"--checkpoint-host-dir=": "checkpoints", "--rootfs-cache-dir=": "nvsnap-cache",
         "--overlay-root=": "nvsnap-overlays", "--model-volume-host-root=": "nvsnap-models",
         "--node-model-cache-root=": "nvsnap-model-cache"}
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
ds = [d for d in docs if d["kind"] == "DaemonSet" and d["metadata"]["name"] == "nvsnap-agent"]
if len(ds) != 1:
    sys.exit("want one nvsnap-agent DaemonSet, got %d" % len(ds))
spec = ds[0]["spec"]["template"]["spec"]
agent = [c for c in spec["containers"] if c["name"] == "agent"][0]
paths, seen, host = [], set(), {}
for v in spec.get("volumes", []):
    if v["name"] in volumes:
        seen.add(v["name"])
        host[v["name"]] = v["hostPath"]["path"]
        paths.append(("volume " + v["name"], v["hostPath"]["path"]))
# Each data path agrees everywhere it is named: the hostPath volume, the
# agent mount (at the host path; checkpoints and tool-logs at a fixed
# in-container path),
# the agent flag and the env. A mismatch is a restore that mounts an empty
# directory.
mismatch = []
for m in agent.get("volumeMounts", []):
    if m["name"] in volumes and m["name"] not in ("checkpoints", "tool-logs"):
        paths.append(("mount " + m["name"], m["mountPath"]))
        if m["mountPath"] != host.get(m["name"]):
            mismatch.append("mount %s=%s, volume %s" % (m["name"], m["mountPath"], host.get(m["name"])))
env = {e["name"]: e.get("value", "") for e in agent.get("env", [])}
for a in agent.get("args", []):
    for f, vol in flags.items():
        if a.startswith(f):
            paths.append(("flag " + f.rstrip("="), a[len(f):]))
            if a[len(f):] != host.get(vol):
                mismatch.append("%s%s, volume %s" % (f, a[len(f):], host.get(vol)))
# The tool logs stay on the node: the agent writes them where tool-logs is
# mounted, no other container mounts them, and they are not under the
# checkpoints the node rails serve exports.
tl = [m["mountPath"] for m in agent.get("volumeMounts", []) if m["name"] == "tool-logs"]
tla = [a[len("--tool-log-dir="):] for a in agent.get("args", []) if a.startswith("--tool-log-dir=")]
if tl != ["/var/lib/nvsnap/tool-logs"] or tla not in ([], tl):
    mismatch.append("tool-logs mount %s, --tool-log-dir %s" % (tl, tla))
for c in spec["containers"] + spec.get("initContainers", []):
    if c["name"] != "agent" and any(m["name"] == "tool-logs" for m in c.get("volumeMounts", [])):
        mismatch.append("container %s mounts the tool logs" % c["name"])
tlh, ckh = host.get("tool-logs", ""), host.get("checkpoints", "")
if tlh and ckh and (tlh.rstrip("/") + "/").startswith(ckh.rstrip("/") + "/"):
    mismatch.append("tool-logs %s is under checkpoints %s" % (tlh, ckh))
if "NVSNAP_CHECKPOINT_HOST_PATH" in env:
    paths.append(("env NVSNAP_CHECKPOINT_HOST_PATH", env["NVSNAP_CHECKPOINT_HOST_PATH"]))
    if env["NVSNAP_CHECKPOINT_HOST_PATH"] != host.get("checkpoints"):
        mismatch.append("NVSNAP_CHECKPOINT_HOST_PATH=%s, volume %s" % (env["NVSNAP_CHECKPOINT_HOST_PATH"], host.get("checkpoints")))
else:
    mismatch.append("no NVSNAP_CHECKPOINT_HOST_PATH env")
# The guard: image storage from the runtime path, set through the env (an
# older image ignores an unknown env, it would exit on an unknown flag).
storage = [v for v in spec["volumes"] if v["name"] == "containerd-storage"][0]["hostPath"]["path"]
if env.get("NVSNAP_IMAGE_STORAGE_DIR") != storage:
    mismatch.append("NVSNAP_IMAGE_STORAGE_DIR=%s, runtime storage %s" % (env.get("NVSNAP_IMAGE_STORAGE_DIR"), storage))
if any(a.startswith(("--image-storage-dir", "--allow-data-on-image-fs")) for a in agent.get("args", [])):
    mismatch.append("guard settings passed as flags: an older image exits on them")
# Probes: readiness /health fails while the guard blocks the agent;
# liveness is TCP, so a blocked agent is not restarted in a loop.
rp = agent.get("readinessProbe", {}).get("httpGet", {}).get("path")
if rp != "/health":
    mismatch.append("readinessProbe path %s, want /health" % rp)
if "tcpSocket" not in agent.get("livenessProbe", {}):
    mismatch.append("livenessProbe is not tcpSocket")
if mismatch:
    sys.exit("agent data paths or probes disagree:\n  " + "\n  ".join(mismatch))
missing = want - seen
if missing:
    sys.exit("data volumes missing from the render (renamed? update this check): %s" % sorted(missing))
if sys.argv[1] == "-":  # consistency only: explicit paths, judged on the node
    sys.exit(0)
bad = [(w, p) for w, p in paths
       if not p.startswith(root) or p.startswith("/var/lib/kubelet/pods/")
       or any(p == r or p.startswith(r + "/") for r in image_roots)]
if bad:
    sys.exit("nvsnap data paths outside %s or on the image filesystem:\n  %s"
             % (root, "\n  ".join("%s: %s" % b for b in bad)))
print("%d data paths under %s" % (len(paths), root))
'
EXAMPLES="$REPO_ROOT/deploy/helm/examples"
BASE_VOLS=checkpoints,nvsnap-cache,nvsnap-staging,nvsnap-overlays,tool-logs
KUBELET_ROOT=/var/lib/kubelet/nvsnap
check_data_paths() { # <name> <root> <volumes> [helm args...]
  local name=$1 root=$2 vols=$3 out
  shift 3
  out=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "$@") \
    || fail "$name: helm template failed"
  python3 -c "$DATA_PATHS_CHECK" "$root" "$vols" <<<"$out" \
    || fail "$name: nvsnap data must live under $root (agent.dataRoot), never on the image filesystem"
}
# No default: the chart refuses to place the data until the operator says
# where, so an upgrade never moves a cluster's bulk data by itself.
if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" 2>&1); then
  fail "the chart rendered without agent.dataRoot; it must ask for it"
fi
grep -q "agent.dataRoot" <<<"$OUT" || fail "render without agent.dataRoot failed for another reason: $OUT"
check_data_paths "dataRoot on the kubelet volume" $KUBELET_ROOT "$BASE_VOLS" --set agent.dataRoot=$KUBELET_ROOT
check_data_paths "dataRoot on the kubelet volume, every data feature on" $KUBELET_ROOT \
  "$BASE_VOLS,nvsnap-model-cache" --set agent.dataRoot=$KUBELET_ROOT \
  --set agent.auth.enabled=true --set agent.auth.mode=required \
  --set agent.nodeModelCache.enabled=true --set agent.nodeModelCache.singleFlight=true
check_data_paths "CRI-O example" $KUBELET_ROOT "$BASE_VOLS,nvsnap-model-cache" \
  -f "$EXAMPLES/values-crio.yaml"
check_data_paths "containerd example" $KUBELET_ROOT "$BASE_VOLS,nvsnap-models" \
  -f "$EXAMPLES/values-containerd.yaml"
check_data_paths "agent.dataRoot on a dedicated disk" /mnt/nvme/nvsnap "$BASE_VOLS,nvsnap-model-cache" \
  -f "$EXAMPLES/values-crio.yaml" --set agent.dataRoot=/mnt/nvme/nvsnap/
# A dataRoot on the image filesystem, or relative, fails the render; the
# escape hatch (dev setups) lets it through.
for bad in /var/lib/containers/nvsnap /var/lib/containerd/nvsnap /var/lib/containers/storage/nvsnap var/lib/kubelet/nvsnap \
           "/mnt/nvme #1/nvsnap" "/mnt/a: b"; do
  if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" --set "agent.dataRoot=$bad" 2>&1); then
    fail "agent.dataRoot=$bad should fail the render but didn't"
  fi
  grep -q "agent.dataRoot" <<<"$OUT" || fail "agent.dataRoot=$bad failed the render for another reason: $OUT"
done
ALLOW=$(helm template "$RELEASE" "$CHART" --namespace "$NS" --set agent.dataRoot=/var/lib/containerd/nvsnap \
  --set agent.allowDataOnImageFs=true) \
  || fail "agent.allowDataOnImageFs=true should let a dataRoot on the image filesystem render"
grep -A1 'name: NVSNAP_ALLOW_DATA_ON_IMAGE_FS' <<<"$ALLOW" | grep -q '"true"' \
  || fail "agent.allowDataOnImageFs=true does not reach the agent"
# `helm upgrade --reuse-values` reuses the previous release's values, the
# old chart's defaults included, and ignores the new defaults: every
# per-path key set to a path under /var/lib/containerd or
# /var/lib/containers. Each per-path key gets the same refusal as dataRoot,
# so that upgrade fails with the key named (nothing moves, nothing renders
# onto the image filesystem); the escape hatch renders the old paths as
# they were, consistently.
OLD_DEFAULTS=$(mktemp)
trap 'rm -f "$OLD_DEFAULTS"' EXIT
cat >"$OLD_DEFAULTS" <<'EOF'
agent:
  nodeModelCache: {root: /var/lib/containers/nvsnap-model-cache}
  hostPaths:
    checkpoints: /var/lib/containerd/nvsnap-checkpoints
    nvsnapModels: /var/lib/containerd/nvsnap-models
    nvsnapCache: /var/lib/containerd/nvsnap-cache
    nvsnapStaging: /var/lib/containerd/nvsnap-staging
    nvsnapOverlays: /var/lib/containerd/nvsnap-overlays
EOF
MC=(--set agent.auth.enabled=true --set agent.auth.mode=required --set agent.nodeModelCache.enabled=true)
if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$OLD_DEFAULTS" "${MC[@]}" 2>&1); then
  fail "the previous chart's default paths (helm upgrade --reuse-values) rendered onto the image storage"
fi
grep -q "agent.hostPaths.checkpoints" <<<"$OUT" || fail "--reuse-values render failed without naming the key: $OUT"
# Each key alone, on CRI-O and containerd storage paths, and spelt oddly.
for kv in agent.hostPaths.checkpoints=/var/lib/containers/nvsnap-checkpoints \
          agent.hostPaths.nvsnapCache=/var/lib/containerd//nvsnap-cache \
          agent.hostPaths.nvsnapStaging=/var/lib/containers/storage/x \
          agent.hostPaths.nvsnapOverlays=/var/lib/containerd \
          agent.hostPaths.nvsnapModels=/var/lib/containerd/nvsnap-models/ \
          agent.hostPaths.toolLogs=/var/lib/containerd/nvsnap-tool-logs \
          agent.nodeModelCache.root=/var/lib/containers/nvsnap-model-cache \
          agent.hostPaths.checkpoints=relative/ckpt; do
  if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$EXAMPLES/values-crio.yaml" --set "$kv" 2>&1); then
    fail "$kv rendered; it must be refused"
  fi
  grep -qF "${kv%%=*}" <<<"$OUT" || fail "$kv failed the render without naming the key: $OUT"
done
# The previous chart had no tool-logs path: with no dataRoot to derive it
# from, the upgrade names one (it renders without it only with a dataRoot).
OVR=$(helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$OLD_DEFAULTS" "${MC[@]}" \
  --set agent.allowDataOnImageFs=true --set agent.hostPaths.toolLogs=/var/lib/containerd/nvsnap-tool-logs) \
  || fail "with agent.allowDataOnImageFs=true the previous default paths should render"
python3 -c "$DATA_PATHS_CHECK" - "$BASE_VOLS,nvsnap-model-cache" <<<"$OVR" >/dev/null \
  || fail "the previous chart's default paths render inconsistently"
for want in '--checkpoint-host-dir=/var/lib/containerd/nvsnap-checkpoints' \
            'path: /var/lib/containerd/nvsnap-checkpoints' \
            '--rootfs-cache-dir=/var/lib/containerd/nvsnap-cache' \
            '--overlay-root=/var/lib/containerd/nvsnap-overlays' \
            '--node-model-cache-root=/var/lib/containers/nvsnap-model-cache'; do
  grep -qF -- "$want" <<<"$OVR" || fail "previous default paths render lacks: $want"
done
# The tool logs never share a tree with a host directory that is served
# off the node or mounted into pods: the checkpoints, earlier checkpoint
# directories, cache, staging, overlays, model volumes, node model cache,
# kubelet pods directory and bundle root (either one inside the other).
TL_HOST_CASES=("agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/checkpoints/.logs"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/checkpoints/"
               "agent.hostPaths.checkpoints=/var/lib/kubelet/nvsnap/tool-logs/checkpoints"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/cache/logs"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/overlays/logs"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/staging/logs"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/model-cache/logs"
               "agent.hostPaths.nvsnapModels=/var/lib/kubelet/nvsnap/tool-logs/models --set agent.modelVolume.enabled=true --set agent.nodeModelCache.enabled=false"
               "agent.hostPaths.toolLogs=/var/lib/kubelet/pods/x/logs"
               "agent.hostPaths.toolLogs=/mnt/old-ckpt/logs --set agent.previousCheckpointDirs={/mnt/old-ckpt}"
               "agent.hostPaths.toolLogs=/mnt/bundle/logs --set agent.l2.hostBundleRoot=/mnt/bundle")
for kv in "${TL_HOST_CASES[@]}"; do
  # shellcheck disable=SC2086 # a case may carry a second --set
  if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$EXAMPLES/values-crio.yaml" --set $kv 2>&1); then
    fail "$kv rendered; the tool logs must not share a tree with a served directory"
  fi
  grep -qF "must not contain one another" <<<"$OUT" || fail "$kv failed the render for another reason: $OUT"
done
# A tool log directory beside them, sharing only a name prefix, renders.
helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$EXAMPLES/values-crio.yaml" \
  --set agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/cache-logs >/dev/null \
  || fail "a tool log directory beside the cache (name prefix only) was refused"
# The agent refuses a tool log directory that nests with a directory it
# serves, by their paths in its container (Config.CheckToolLogDir); the
# chart refuses the same before the agent starts (the container loop of
# agent-daemonset.yaml), and on the host compares the host directories
# the agent never sees (the host loop). Each case below is rendered twice:
# by the chart, for its verdict (ok, container or host), and by a copy
# without the two loops, for the args and env the agent would get. The
# Go test cmd/agent/chart_tool_log_test.go feeds those through the
# agent flag parsing and CheckToolLogDir: the agent accepts exactly when
# the chart says ok or host. The cases are kept in
# cmd/agent/testdata/chart-tool-log-cases.json (UPDATE_FIXTURES=1 writes
# it; otherwise a render that differs from it fails here).
TL_CASE_JSON='
import json, sys, yaml
name, verdict, sets = sys.argv[1], sys.argv[2], sys.argv[3]
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
ds = [d for d in docs if d["kind"] == "DaemonSet" and d["metadata"]["name"] == "nvsnap-agent"][0]
agent = [c for c in ds["spec"]["template"]["spec"]["containers"] if c["name"] == "agent"][0]
env = {e["name"]: e.get("value", "") for e in agent.get("env", []) if e["name"] == "NVSNAP_PREVIOUS_CHECKPOINT_DIRS"}
# Only the flags the tool log check reads (cmd/agent registerPathFlags),
# so an unrelated arg change leaves the cases alone.
args = [a for a in agent.get("args", []) if a == "--model-volume" or a.split("=")[0] == "--rails-image" or a.split("=")[0].endswith(("-dir", "-root", "-path"))]
# The image only turns rails on: a new digest leaves the cases alone.
args = ["--rails-image=set" if a.startswith("--rails-image=") else a for a in args]
print(json.dumps({"name": name, "helm": sets, "chart": verdict, "args": args, "env": env}, sort_keys=True))
'
TL_CASES=("reviewer-checkpoints-host|--set agent.dataRoot=/d --set agent.hostPaths.checkpoints=/var/lib/nvsnap --set agent.hostPaths.toolLogs=/srv/tl"
          "reviewer-model-volume-on|--set agent.dataRoot=/d --set agent.modelVolume.enabled=true --set agent.hostPaths.nvsnapModels=/var/lib/nvsnap"
          "reviewer-model-volume-off|--set agent.dataRoot=/d --set agent.hostPaths.nvsnapModels=/var/lib/nvsnap"
          "container-cache|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.nvsnapCache=/var/lib/nvsnap"
          "container-overlays|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.nvsnapOverlays=/var/lib/nvsnap/tool-logs/o"
          "container-model-cache|-f $EXAMPLES/values-crio.yaml --set agent.nodeModelCache.enabled=true --set agent.nodeModelCache.root=/var/lib/nvsnap"
          "container-bundle|-f $EXAMPLES/values-crio.yaml --set agent.l2.hostBundleRoot=/var/lib/nvsnap/tool-logs/b"
          "defaults|-f $EXAMPLES/values-crio.yaml"
          "prefix-sibling|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/cache-logs"
          "rails-jobs-default|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true"
          "rails-jobs-host-under-checkpoints|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.railsJobs=/var/lib/kubelet/nvsnap/checkpoints/jobs"
          "rails-jobs-host-around-checkpoints|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.railsJobs=/var/lib/kubelet"
          "rails-jobs-host-under-tool-logs|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.railsJobs=/var/lib/kubelet/nvsnap/tool-logs/jobs"
          "rails-jobs-host-under-cache|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.railsJobs=/var/lib/kubelet/nvsnap/cache/jobs"
          "rails-jobs-container-cache|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.nvsnapCache=/var/lib/nvsnap/rails-jobs/c"
          "rails-off-jobs-under-checkpoints|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.railsJobs=/var/lib/kubelet/nvsnap/checkpoints/jobs"
          "mount-staging-equal|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.nvsnapStaging=/var/lib/nvsnap/tool-logs"
          "mount-staging-under|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.nvsnapStaging=/var/lib/nvsnap/tool-logs/s"
          "mount-staging-around-rails-jobs|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.nvsnapStaging=/var/lib/nvsnap"
          "tl-in-models-off|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/models/logs"
          "tl-in-models-on|-f $EXAMPLES/values-crio.yaml --set agent.modelVolume.enabled=true --set agent.nodeModelCache.enabled=false --set agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/models/logs"
          "tl-in-modelcache-off|-f $EXAMPLES/values-crio.yaml --set agent.nodeModelCache.enabled=false --set agent.hostPaths.toolLogs=/var/lib/kubelet/nvsnap/model-cache/logs"
          "mount-sock-in-tool-logs|-f $EXAMPLES/values-crio.yaml --set agent.hostPaths.containerdSock=/var/lib/nvsnap/tool-logs/x.sock"
          "mount-sock-around-rails-jobs|-f $EXAMPLES/values-crio.yaml --set agent.rails.enabled=true --set agent.hostPaths.containerdSock=/var/lib/x.sock"
          "mount-sock-default|-f $EXAMPLES/values-crio.yaml")
i=0
for kv in "${TL_HOST_CASES[@]}"; do
  TL_CASES+=("host-$i|-f $EXAMPLES/values-crio.yaml --set $kv")
  i=$((i + 1))
done
tl_tmp=$(mktemp -d)
cp -r "$CHART" "$tl_tmp/chart"
sed -i '/tool-log-nesting-begin/,/tool-log-nesting-end/d' "$tl_tmp/chart/templates/agent-daemonset.yaml"
grep -q 'must not contain one another' "$tl_tmp/chart/templates/agent-daemonset.yaml" \
  && fail "the tool log loops were not stripped from the copy"
tl_lines=()
for c in "${TL_CASES[@]}"; do
  name=${c%%|*} sets=${c#*|}
  # shellcheck disable=SC2086 # $sets is a list of flags
  if OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" $sets 2>&1); then
    verdict=ok
  elif grep -qF "both are mounted in the agent container" <<<"$OUT"; then
    verdict=mount
  elif grep -qF "in the agent container" <<<"$OUT"; then
    verdict=container
  elif grep -qF "must not contain one another" <<<"$OUT"; then
    verdict=host
  else
    fail "$name: the chart failed for another reason: $OUT"
  fi
  # shellcheck disable=SC2086 # $sets is a list of flags
  STRIPPED=$(helm template "$RELEASE" "$tl_tmp/chart" --namespace "$NS" $sets) \
    || fail "$name: the chart without the tool log loops does not render"
  tl_lines+=("$(python3 -c "$TL_CASE_JSON" "$name" "$verdict" "${sets//$EXAMPLES/examples}" <<<"$STRIPPED")") \
    || fail "$name: no agent args"
done
rm -rf "$tl_tmp"
TL_FIXTURE="$REPO_ROOT/cmd/agent/testdata/chart-tool-log-cases.json"
TL_RENDERED=$(printf '%s\n' "${tl_lines[@]}" | python3 -c 'import json, sys; print(json.dumps([json.loads(l) for l in sys.stdin], indent=1, sort_keys=True))')
if [[ "${UPDATE_FIXTURES:-}" == 1 ]]; then
  printf '%s\n' "$TL_RENDERED" >"$TL_FIXTURE"
fi
diff <(printf '%s\n' "$TL_RENDERED") "$TL_FIXTURE" \
  || fail "the chart renders the tool log cases differently from $TL_FIXTURE: rerun with UPDATE_FIXTURES=1 and go test ./cmd/agent"
for want in "reviewer-checkpoints-host ok" "reviewer-model-volume-on container" "reviewer-model-volume-off ok" \
            "container-cache container" "container-overlays container" "container-model-cache container" \
            "container-bundle container" "defaults ok" "prefix-sibling ok" "host-0 host" "host-10 host" \
            "rails-jobs-default ok" "rails-jobs-host-under-checkpoints host" "rails-jobs-host-around-checkpoints host" \
            "rails-jobs-host-under-tool-logs host" "rails-jobs-host-under-cache host" "rails-jobs-container-cache container" \
            "rails-off-jobs-under-checkpoints ok" "mount-staging-equal mount" "mount-staging-under mount" \
            "mount-staging-around-rails-jobs mount" "tl-in-models-off ok" "tl-in-models-on host" "tl-in-modelcache-off ok" \
            "mount-sock-in-tool-logs mount" "mount-sock-around-rails-jobs mount" "mount-sock-default ok"; do
  python3 -c 'import json, sys; c = {x["name"]: x["chart"] for x in json.load(open(sys.argv[1]))}; n, v = sys.argv[2].split(); sys.exit(0 if c.get(n) == v else "%s: chart says %s, want %s" % (n, c.get(n), v))' "$TL_FIXTURE" "$want" \
    || fail "tool log case verdict"
done
# One explicit key off the image storage, the rest derived.
OVR=$(helm template "$RELEASE" "$CHART" --namespace "$NS" -f "$EXAMPLES/values-crio.yaml" \
  --set agent.hostPaths.checkpoints=/mnt/nvme/nvsnap-checkpoints) \
  || fail "an explicit per-path override should render"
for want in 'path: /mnt/nvme/nvsnap-checkpoints' '--rootfs-cache-dir=/var/lib/kubelet/nvsnap/cache' \
            'path: /var/lib/kubelet/nvsnap/tool-logs'; do
  grep -qF -- "$want" <<<"$OVR" || fail "explicit override render lacks: $want"
done
pass "nvsnap data paths derive from an explicit agent.dataRoot, agree across volume, mount, flag and env, and never render onto the image storage (dataRoot or any per-path key, --reuse-values included) without the escape hatch; probes fit the startup guard"
# 8b. The records startup recovery reads (pod holds, capture markers,
# restore records) live in a host directory no data root change can hide
# (/run/nvsnap, mounted read-write at the same path), and also under every
# earlier checkpoint directory, the previous chart default and
# agent.previousCheckpointDirs, never the current one: each one is a
# read-write host mount the env names, for an agent rolled back to it.
HOLDS=$(helm template t "$CHART" "${BASE[@]}" \
  --set 'agent.previousCheckpointDirs={/mnt/old/ckpt,/var/lib/kubelet/nvsnap/checkpoints/}' 2>&1) \
  || fail "render with agent.previousCheckpointDirs failed: $HOLDS"
grep -A1 'name: NVSNAP_RECORD_DIR$' <<<"$HOLDS" | grep -q 'value: /run/nvsnap$' \
  || fail "the agent is not told to keep its recovery records in /run/nvsnap"
grep -A1 'name: nvsnap-records$' <<<"$HOLDS" | grep -q 'mountPath: /run/nvsnap$' \
  || fail "the record directory is not mounted into the agent"
grep -A2 'name: nvsnap-records$' <<<"$HOLDS" | grep -q 'path: /run/nvsnap$' \
  || fail "the record directory is not a host path"
grep -A1 'name: NVSNAP_PREVIOUS_CHECKPOINT_DIRS' <<<"$HOLDS" \
  | grep -q 'value: "/var/lib/nvsnap/previous-checkpoints/0,/var/lib/nvsnap/previous-checkpoints/1"' \
  || fail "previous checkpoint directories wrong: $(grep -A1 NVSNAP_PREVIOUS_CHECKPOINT_DIRS <<<"$HOLDS")"
for i in 0 1; do
  dir=$( [ $i = 0 ] && echo /var/lib/containerd/nvsnap-checkpoints || echo /mnt/old/ckpt )
  grep -A1 "name: previous-checkpoints-$i\$" <<<"$HOLDS" | grep -q "mountPath: /var/lib/nvsnap/previous-checkpoints/$i\$" \
    || fail "previous checkpoint directory $i is not mounted at the path the env names"
  grep -A3 "name: previous-checkpoints-$i\$" <<<"$HOLDS" | grep -q "path: $dir\$" \
    || fail "previous checkpoint directory $i is not $dir on the host"
done
grep -q 'previous-checkpoints-2' <<<"$HOLDS" && fail "the current checkpoint directory is mounted as a previous one"
grep -B3 'readOnly' <<<"$HOLDS" | grep -qE 'nvsnap-records|previous-checkpoints' && fail "a record directory is mounted read-only"
for bad in relative "/mnt/a b"; do
  if helm template t "$CHART" "${BASE[@]}" --set "agent.previousCheckpointDirs={$bad}" >/dev/null 2>&1; then
    fail "agent.previousCheckpointDirs accepted $bad"
  fi
done
pass "recovery records are kept on the host outside the data root, and under every earlier checkpoint directory for a rollback"
# 9. Rails NIC modes. Device-plugin NICs (nicMode=resource) pass the
# resource, count and attachment to the agent and render no DRA claim
# template; the chart refuses resource mode without a resource name or with
# a count under 1, a resource name in another mode, and an unknown mode.
RAILS=("${BASE[@]}" --set agent.rails.enabled=true)
RES=("${RAILS[@]}" --set agent.rails.nicMode=resource
  --set agent.rails.nicResource.name=nvidia.com/mlnxnics
  --set agent.rails.nicResource.network=network-operator/sriov-net)
OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${RES[@]}") \
  || fail "rails with device-plugin NICs does not render"
for flag in --rails-nic-mode=resource --rails-nic-resource=nvidia.com/mlnxnics \
  --rails-nic-count=4 --rails-nic-network=network-operator/sriov-net; do
  grep -q -- "- $flag\$" <<<"$OUT" || fail "rails resource mode: agent lacks $flag"
done
grep -q '^kind: ResourceClaimTemplate' <<<"$OUT" \
  && fail "rails resource mode rendered a DRA claim template"
OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${RAILS[@]}") \
  || fail "rails with DRA NICs does not render"
grep -q '^kind: ResourceClaimTemplate' <<<"$OUT" \
  || fail "rails claim mode rendered no DRA claim template"
# A copy leaves more free than the kubelet's nodefs eviction line (10%):
# the checkpoint directory is on the kubelet volume.
grep -q -- '- --rails-keep-free-percent=20$' <<<"$OUT" \
  || fail "rails copies must leave 20% of the checkpoint filesystem free by default"
grep -q -- '--rails-nic-resource' <<<"$OUT" \
  && fail "rails claim mode passed a NIC resource"
for bad in "--set agent.rails.nicMode=resource" \
  "--set agent.rails.nicMode=resource --set agent.rails.nicResource.name=x --set agent.rails.nicResource.count=0" \
  "--set agent.rails.nicResource.name=nvidia.com/mlnxnics" \
  "--set agent.rails.nicMode=host --set agent.rails.nicResource.name=nvidia.com/mlnxnics" \
  "--set agent.rails.nicMode=bogus"; do
  # shellcheck disable=SC2086 # $bad is a list of flags
  if helm template "$RELEASE" "$CHART" --namespace "$NS" "${RAILS[@]}" $bad >/dev/null 2>&1; then
    fail "rails values should fail the render: $bad"
  fi
done
# Pod NICs, always on with resource mode (no switch): the agent gets the
# rails secret as a file, the tools directory and the rails-tools container
# (nvstor-peer image, unprivileged, the node's /dev/infiniband read-only).
! grep -rqE '^\s*podNICs:|rails\.podNICs [}|)]|[ (]\.podNICs' "$CHART/values.yaml" "$CHART/templates" \
  || fail "the chart still has an agent.rails.podNICs switch"
OUT=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${RES[@]}") \
  || fail "rails pod NICs do not render"
echo "$OUT" | python3 -c '
import sys, yaml
ds = [d for d in yaml.safe_load_all(sys.stdin) if d and d["kind"] == "DaemonSet" and d["metadata"]["name"] == "nvsnap-agent"][0]
spec = ds["spec"]["template"]["spec"]
cs = {c["name"]: c for c in spec["containers"]}
agent, tools = cs["agent"], cs.get("rails-tools")
if tools is None: sys.exit("no rails-tools container")
if "--rails-tools-dir=/run/nvsnap-rails" not in agent["args"]: sys.exit("agent lacks --rails-tools-dir")
if "--rails-pod-nics" in agent["args"]: sys.exit("agent still gets the removed --rails-pod-nics")
env = {e["name"]: e for e in agent["env"]}
if "NVSTOR_PEER_SECRET" in env: sys.exit("the rails secret is in the agent environment")
if "--rails-secret-file=/run/nvsnap-rails-secret/secret" not in agent["args"]: sys.exit("agent lacks --rails-secret-file")
vols = {v["name"]: v for v in spec["volumes"]}
if vols.get("rails-secret", {}).get("secret", {}).get("secretName") != "nvsnap-rails": sys.exit("no rails-secret volume")
am = {v["name"]: v for v in agent["volumeMounts"]}
if not am.get("rails-secret", {}).get("readOnly"): sys.exit("rails secret not mounted read-only in the agent")
for k, f in [("POD_NAME", "metadata.name"), ("POD_NAMESPACE", "metadata.namespace"), ("POD_UID", "metadata.uid")]:
    if env.get(k, {}).get("valueFrom", {}).get("fieldRef", {}).get("fieldPath") != f:
        sys.exit("agent lacks %s from %s: it finds rails-tools through the runtime by its own pod" % (k, f))
if "pid" in " ".join(tools.get("command", [])): sys.exit("rails-tools still writes a pid file")
sc = tools.get("securityContext", {})
if sc.get("privileged") or sc.get("allowPrivilegeEscalation") is not False or sc["capabilities"]["drop"] != ["ALL"]:
    sys.exit("rails-tools is not unprivileged: %r" % sc)
m = {v["name"]: v for v in tools["volumeMounts"]}
if not m["rails-dev-infiniband"].get("readOnly"): sys.exit("/dev/infiniband is writable in rails-tools")
if vols["rails-dev-infiniband"]["hostPath"].get("type") != "DirectoryOrCreate":
    sys.exit("/dev/infiniband must not keep the agent from starting on a node without RDMA devices")
if m["checkpoints"]["mountPath"] != "/data": sys.exit("checkpoints not at /data")
' || fail "rails pod NICs: agent pod spec"
# Captured first: with pipefail, grep -q closing the pipe early (or a
# failed render) would make the check pass without looking.
# Where pods' NICs cannot be used (claim or host mode, or no hostPID), no
# rails-tools: copies fall back to the rails pods.
for nope in "" "${RES[*]} --set agent.hostPID=false"; do
  # shellcheck disable=SC2086 # $nope is a list of flags
  RENDER=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${RAILS[@]}" $nope) \
    || fail "helm template failed: $nope"
  if grep -q 'rails-tools' <<<"$RENDER"; then
    fail "rails-tools rendered where pods' NICs cannot be used: ${nope:-claim mode}"
  fi
done
for bad in "${RES[*]} --set agent.rails.port=65530"; do
  # shellcheck disable=SC2086 # $bad is a list of flags
  if helm template "$RELEASE" "$CHART" --namespace "$NS" "${RAILS[@]}" $bad >/dev/null 2>&1; then
    fail "rails values should fail the render: $bad"
  fi
done
pass "rails NIC modes render, and bad NIC values fail the render"

# The driver pod remounts its root under /run/nvidia on every start: the
# agent's view of it must follow (HostToContainer), or an agent started
# before a driver restart finds no nvidia-smi or libcuda there.
AGENT_DS=$(awk '/^kind: DaemonSet/{d=1} /^---/{d=0} d' <<<"$RENDER")
grep -A3 'mountPath: /host/run/nvidia$' <<<"$AGENT_DS" | grep -q 'mountPropagation: HostToContainer' \
  || fail "the agent's /host/run/nvidia mount does not follow host remounts (mountPropagation: HostToContainer)"
pass "the agent sees driver-pod remounts under /host/run/nvidia"

# 10. The agent auth mode reaches the agent and the server exactly as set,
# and only exactly disabled, permissive or required renders. The server
# asks its callers for the agent token only on exactly "required": a near
# miss rendered as "required" on the agent and left the server open.
AUTH_VALUES=$(mktemp)
trap 'rm -f "$AUTH_VALUES"' EXIT
for mode in disabled permissive required; do
  AUTH=$(helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" \
    --set agent.auth.enabled=true --set agent.auth.mode="$mode") \
    || fail "agent.auth.mode=$mode does not render"
  AUTH_MODE="$mode" python3 -c '
import os, sys, yaml
mode = os.environ["AUTH_MODE"]
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
def container(kind, name):
    return next(c for d in docs if d["kind"] == kind for c in d["spec"]["template"]["spec"]["containers"] if c["name"] == name)
agent = [a.split("=", 1)[1] for a in container("DaemonSet", "agent")["args"] if a.startswith("--auth-mode=")]
server = [e["value"] for e in container("Deployment", "server")["env"] if e["name"] == "NVSNAP_AGENT_AUTH_MODE"]
if agent != [mode] or server != [mode]:
    sys.exit("mode %r: agent %r server %r" % (mode, agent, server))
' <<<"$AUTH" || fail "agent.auth.mode=$mode does not reach the agent and the server as set"
done
for mode in 'required ' $'required\n' Required bogus ''; do
  printf 'agent:\n  auth:\n    enabled: true\n    mode: %s\n' "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$mode")" >"$AUTH_VALUES"
  if helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" -f "$AUTH_VALUES" >/dev/null 2>&1; then
    fail "agent.auth.mode $(printf %q "$mode") should fail the render"
  fi
done
pass "agent.auth.mode reaches the agent and the server exactly, and a near miss fails the render"

# The agent credential belongs only to the release namespace. Mount-prep
# receives a scoped request from admission.
for prep in inline init-container; do
  helm template "$RELEASE" "$CHART" --namespace "$NS" "${BASE[@]}" \
    --set agent.auth.enabled=true --set agent.auth.mode=required \
    --set agent.auth.token=synthetic --set webhook.restorePrepStrategy="$prep" \
    --set 'agent.l2.restoreNamespaces[0]=workload' | python3 -c '
import base64, sys, yaml
docs = [d for d in yaml.safe_load_all(sys.stdin) if d]
secrets = [d for d in docs if d["kind"] == "Secret" and d["metadata"]["name"] == "nvsnap-agent-token"]
assert [d["metadata"]["namespace"] for d in secrets] == [sys.argv[1]], "agent token escaped release namespace"
assert base64.b64decode(secrets[0]["data"]["token"]) == b"synthetic"
for role in ("nvsnap-agent", "nvsnap-server"):
    rules = next(d["rules"] for d in docs if d["kind"] == "ClusterRole" and d["metadata"]["name"] == role)
    assert any(r.get("apiGroups") == ["apps"] and r.get("resources") == ["daemonsets"] and r.get("resourceNames") == ["nvsnap-agent"] and "get" in r["verbs"] for r in rules), role
' "$NS" || fail "agent credential distribution or discovery RBAC for $prep"
done
pass "only the release namespace has the agent token in either prep strategy"

echo "OK — all helm chart checks passed"
