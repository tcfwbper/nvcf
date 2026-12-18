{{/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/}}
{{/*
Chart name and a stable fullname. The "nvsnap.fullname" helper trims
release names so that "nvsnap-agent", "nvsnap-server" etc. remain readable.
*/}}
{{- define "nvsnap.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "nvsnap.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "nvsnap.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels applied to every object the chart creates.
*/}}
{{- define "nvsnap.labels" -}}
helm.sh/chart: {{ include "nvsnap.chart" . }}
app.kubernetes.io/name: {{ include "nvsnap.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
{{- end }}

{{/*
Per-component labels and selector labels.

Components: agent, server, webhook.

Selector labels include only stable identity (name + instance + component);
they're embedded in Deployment/DaemonSet.spec.selector which is immutable
after first apply. Full labels include version + managed-by, which are
expected to change on upgrades — fine on metadata.labels, fatal on selector.
*/}}
{{- define "nvsnap.agent.selectorLabels" -}}
app: nvsnap-agent
app.kubernetes.io/name: nvsnap-agent
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: agent
{{- end }}

{{- define "nvsnap.agent.labels" -}}
{{ include "nvsnap.labels" . }}
app: nvsnap-agent
app.kubernetes.io/component: agent
{{- end }}

{{- define "nvsnap.server.selectorLabels" -}}
app: nvsnap-server
app.kubernetes.io/name: nvsnap-server
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: server
{{- end }}

{{- define "nvsnap.server.labels" -}}
{{ include "nvsnap.labels" . }}
app: nvsnap-server
app.kubernetes.io/component: server
{{- end }}



{{/*
Image references. Each helper resolves <registry>/<repository>:<tag>
where registry defaults to .Values.nvsnap.imageRegistry but can be
overridden per-component. Tag defaults to the chart's appVersion.

Why .nvsnap.* and not .global.* — Helm auto-merges `global:` into every
subchart's `.Values.global`, so a top-level `global.imageRegistry` of
`nvcr.io/...` leaks into Jaeger / cert-manager / gpu-operator and
causes them to try to pull their upstream images from our private
registry. Keeping our registry under our own namespace prevents that.
*/}}
{{- define "nvsnap.image" -}}
{{- $registry := .registry | default .ctx.Values.nvsnap.imageRegistry -}}
{{- /* Image tags are mandatory. We used to fall back to .Chart.AppVersion
       when .tag was empty, but that silently drifts every image that
       isn't explicitly --set (notably blobstore) to whatever Chart.yaml
       says, even if no such tag was ever built+pushed. Fail loudly
       instead so the install/upgrade can't render a known-broken
       reference. See nvsnap MR following the v0.0.5 blobstore
       ImagePullBackOff on GCP-H100-a (2026-06-02). */ -}}
{{- if not .tag -}}
{{- fail (printf "nvsnap.image: tag is required for repository %q (set %s.image.tag in values.yaml or --set)" .repository .repository) -}}
{{- end -}}
{{- printf "%s/%s:%s" $registry .repository .tag -}}
{{- end }}

{{- define "nvsnap.agent.image" -}}
{{- include "nvsnap.image" (dict "ctx" . "registry" .Values.agent.image.registry "repository" .Values.agent.image.repository "tag" .Values.agent.image.tag) -}}
{{- end }}

{{- define "nvsnap.server.image" -}}
{{- include "nvsnap.image" (dict "ctx" . "registry" .Values.server.image.registry "repository" .Values.server.image.repository "tag" .Values.server.image.tag) -}}
{{- end }}


{{- /* nvsnap.l2wait.image — image ref for the nvsnap-l2-wait init
       container (nvsnap#147). Uses the agent.l2.waitImage block;
       falls through to nvsnap.imageRegistry like every other NvSnap
       image. */ -}}
{{- define "nvsnap.l2wait.image" -}}
{{- include "nvsnap.image" (dict "ctx" . "registry" .Values.agent.l2.waitImage.registry "repository" .Values.agent.l2.waitImage.repository "tag" .Values.agent.l2.waitImage.tag) -}}
{{- end }}

{{- /* nvsnap.restoreBundle.image helper was retired in nvsnap#184.
       The webhook no longer injects a per-pod init container that
       pulls a nvsnap image; instead the nvsnap-agent DaemonSet itself
       stages the restore bundle to /var/lib/nvsnap/bundle via its
       nvsnap-bundle-stage initContainer, and the webhook injects
       hostPath mounts from there onto function pods. No
       cross-registry mirror required. */ -}}

{{/*
Image-pull-secrets block, rendered if any are configured. Used at the
PodSpec level (not Deployment-level — Kubernetes requires it on pods).
*/}}
{{- define "nvsnap.imagePullSecrets" -}}
{{- with .Values.nvsnap.imagePullSecrets }}
imagePullSecrets:
{{- range . }}
  - name: {{ . }}
{{- end }}
{{- end }}
{{- end }}

{{- /* nvsnap node data paths. Every directory nvsnap writes bulk data to
       on a node derives from agent.dataRoot. It has no default: the
       operator sets it after checking the node's disks
       (docs/operate/INSTALL.md, "Node data paths"), so that an upgrade never
       moves a cluster's bulk data by itself (containerd's root is often the
       large local NVMe and /var/lib/kubelet a small boot disk). It must
       never be the container runtime's image filesystem
       (/var/lib/containerd, /var/lib/containers): image pulls and these
       writes then share one disk, and filling it puts the node in
       DiskPressure, which evicts the agent (restore copies of a large
       model are hundreds of GB each). A per-path key, when set, still
       wins and needs no dataRoot, but gets the same check: a key under
       /var/lib/containerd, /var/lib/containers or the configured runtime
       storage fails the render. So does `helm upgrade --reuse-values` from
       the previous chart, whose defaults were such paths: the upgrade stops
       and names the key, instead of moving the data or leaving it there.
       The agent checks the filesystems on the node as well
       (internal/agent/data_fs_guard.go). agent.allowDataOnImageFs lets
       both through, for dev setups. scripts/test-helm-chart.sh, check 8, holds
       the chart to this. */ -}}
{{- define "nvsnap.agent.dataRoot" -}}
{{- $root := required "agent.dataRoot is required: the node directory all nvsnap data derives from. Check the nodes' disks first (docs/operate/INSTALL.md, Node data paths); /var/lib/kubelet/nvsnap keeps it on the kubelet volume" .Values.agent.dataRoot | trimSuffix "/" -}}
{{- include "nvsnap.agent.validateDataPath" (dict "key" "agent.dataRoot" "path" $root "Values" .Values) -}}
{{- $root -}}
{{- end }}

{{- /* Refuses a data path (agent.dataRoot, or a per-path key) that is
       relative, or on the container runtime's image storage: under
       /var/lib/containerd, /var/lib/containers or
       agent.hostPaths.containerdStorage, after cleaning (// and /./),
       unless agent.allowDataOnImageFs. */ -}}
{{- define "nvsnap.agent.validateDataPath" -}}
{{- $key := .key -}}
{{- $given := .path -}}
{{- if not (hasPrefix "/" $given) -}}
{{- fail (printf "%s must be an absolute path, got %q" $key $given) -}}
{{- end -}}
{{- if not (regexMatch "^[A-Za-z0-9/._-]+$" $given) -}}
{{- fail (printf "%s %q: use only letters, digits, /, ., _ and - (the path is written unquoted into agent flags and mounts)" $key $given) -}}
{{- end -}}
{{- $p := clean $given -}}
{{- if not .Values.agent.allowDataOnImageFs -}}
{{- $storage := .Values.agent.hostPaths.containerdStorage | default "" -}}
{{- if $storage }}{{ $storage = clean $storage }}{{ end -}}
{{- range $img := list "/var/lib/containerd" "/var/lib/containers" $storage -}}
{{- if and $img (or (eq $p $img) (hasPrefix (printf "%s/" $img) $p)) -}}
{{- fail (printf "%s %q is on the container runtime's image storage (%s); keep nvsnap data off it: set agent.dataRoot (e.g. /var/lib/kubelet/nvsnap, or a dedicated local disk) and drop the per-path keys (helm upgrade --reset-then-reuse-values), or set agent.allowDataOnImageFs=true for a dev setup. See docs/operate/INSTALL.md, Node data paths" $key $given $img) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end }}

{{- /* A per-path key (checked as above), else <dataRoot>/<sub>. if/else,
       not `default`: default evaluates its fallback, which requires
       dataRoot. */ -}}
{{- define "nvsnap.agent.dataPath" -}}
{{- if .path -}}
{{- include "nvsnap.agent.validateDataPath" (dict "key" .key "path" .path "Values" .ctx.Values) -}}
{{- .path -}}
{{- else -}}
{{- printf "%s/%s" (include "nvsnap.agent.dataRoot" .ctx) .sub -}}
{{- end -}}
{{- end }}

{{- define "nvsnap.agent.checkpointsPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.checkpoints "sub" "checkpoints" "key" "agent.hostPaths.checkpoints" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.cachePath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.nvsnapCache "sub" "cache" "key" "agent.hostPaths.nvsnapCache" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.stagingPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.nvsnapStaging "sub" "staging" "key" "agent.hostPaths.nvsnapStaging" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.overlaysPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.nvsnapOverlays "sub" "overlays" "key" "agent.hostPaths.nvsnapOverlays" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.toolLogsPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.toolLogs "sub" "tool-logs" "key" "agent.hostPaths.toolLogs" "ctx" .) -}}
{{- end }}

{{- /* The host directories whose contents are served off the node,
       copied by L2 or mounted into pods (the chart side of the agent's
       Config.servedDirs), one "<key>=<path>" per line: the checkpoints,
       the earlier checkpoint directories, the cache, staging, overlays,
       model volumes (with agent.modelVolume on), node model cache (with
       agent.nodeModelCache on: the agent counts them only then), kubelet
       pods directory and bundle root. A data path left to derive is listed
       only with a dataRoot to derive it from, so a render without one
       fails where it did before. Paths are compared as written: a
       template cannot see the host's symlinks or mounts. The kubelet
       resolves a hostPath's symlinks when it mounts it, so a host alias
       reaches the agent as two mounts of one tree, which the agent's
       startup check refuses (Config.CheckToolLogDir reads the mount
       table). */ -}}
{{- define "nvsnap.agent.servedHostPaths" -}}
{{- $hp := .Values.agent.hostPaths }}
{{- $mc := .Values.agent.nodeModelCache | default dict }}
{{- $out := list }}
{{- $keys := list "checkpoints" "nvsnapCache" "nvsnapStaging" "nvsnapOverlays" }}
{{- if (.Values.agent.modelVolume).enabled }}{{ $keys = append $keys "nvsnapModels" }}{{ end }}
{{- range $k := $keys }}
{{- if or (index $hp $k) $.Values.agent.dataRoot }}
{{- $out = append $out (printf "agent.hostPaths.%s=%s" $k (include (printf "nvsnap.agent.%sPath" (get (dict "checkpoints" "checkpoints" "nvsnapCache" "cache" "nvsnapStaging" "staging" "nvsnapOverlays" "overlays" "nvsnapModels" "models") $k)) $)) }}
{{- end }}
{{- end }}
{{- if and $mc.enabled (or $mc.root .Values.agent.dataRoot) }}
{{- $out = append $out (printf "agent.nodeModelCache.root=%s" (include "nvsnap.agent.modelCachePath" .)) }}
{{- end }}
{{- range splitList "," (include "nvsnap.agent.previousCheckpointDirs" .) }}
{{- if . }}{{ $out = append $out (printf "agent.previousCheckpointDirs=%s" .) }}{{ end }}
{{- end }}
{{- $out = append $out (printf "agent.nodeModelCache.kubeletPodsDir=%s" ($mc.kubeletPodsDir | default "/var/lib/kubelet/pods")) }}
{{- $out = append $out (printf "agent.l2.hostBundleRoot=%s" (.Values.agent.l2.hostBundleRoot | default "/var/lib/containerd/nvsnap-bundle")) }}
{{- join "\n" $out }}
{{- end }}

{{/*
The agent container's served directories that a value can move, one
"--flag=path" per line, for the flags the chart renders with these values:
the agent compares its --tool-log-dir (/var/lib/nvsnap/tool-logs) against
them (Config.CheckToolLogDir in internal/agent/tool_run.go), so the chart
refuses what the agent would. The others are fixed paths beside the tool
logs (/var/lib/nvsnap/checkpoints, previous-checkpoints/<i>, kubelet-pods,
/run/nvsnap-rails). The host side is nvsnap.agent.servedHostPaths.
*/}}
{{- define "nvsnap.agent.servedContainerPaths" -}}
{{- $out := list (printf "--rootfs-cache-dir=%s" (include "nvsnap.agent.cachePath" .)) (printf "--overlay-root=%s" (include "nvsnap.agent.overlaysPath" .)) }}
{{- if and .Values.agent.modelVolume .Values.agent.modelVolume.enabled }}
{{- $out = append $out (printf "--model-volume-host-root=%s" (include "nvsnap.agent.modelsPath" .)) }}
{{- end }}
{{- if and .Values.agent.nodeModelCache .Values.agent.nodeModelCache.enabled }}
{{- $out = append $out (printf "--node-model-cache-root=%s" (include "nvsnap.agent.modelCachePath" .)) }}
{{- end }}
{{- with .Values.agent.l2.hostBundleRoot }}
{{- $out = append $out (printf "--webhook-host-bundle-root=%s" .) }}
{{- end }}
{{- join "\n" $out }}
{{- end }}

{{/*
Other host directories the agent container mounts at their host path,
which the agent does not compare (it has no flag for them), one
"<key>=<path>" per line: two mounts must not nest with the agent's
private directories there either.
*/}}
{{- define "nvsnap.agent.mountedContainerPaths" -}}
{{- $out := list (printf "agent.hostPaths.nvsnapStaging=%s" (include "nvsnap.agent.stagingPath" .)) }}
{{- with .Values.agent.hostPaths.containerdStorage }}
{{- $out = append $out (printf "agent.hostPaths.containerdStorage=%s" .) }}
{{- end }}
{{- with .Values.agent.hostPaths.containerdSock }}
{{- $out = append $out (printf "agent.hostPaths.containerdSock(dir)=%s" (dir .)) }}
{{- end }}
{{- join "\n" $out }}
{{- end }}

{{/*
The agent's private directories (bytes it did not write, kept on the
node), one "name=path" per line: in the agent container, as the agent's
flags (Config.privateDirs in internal/agent/tool_run.go), and on the host,
as the values keys. The rails jobs only with rails on.
*/}}
{{- define "nvsnap.agent.privateContainerPaths" -}}
{{- $out := list "--tool-log-dir=/var/lib/nvsnap/tool-logs" }}
{{- if (.Values.agent.rails).enabled }}
{{- $out = append $out "--rails-jobs-dir=/var/lib/nvsnap/rails-jobs" }}
{{- end }}
{{- join "\n" $out }}
{{- end }}

{{- define "nvsnap.agent.privateHostPaths" -}}
{{- $out := list }}
{{- if or .Values.agent.hostPaths.toolLogs .Values.agent.dataRoot }}
{{- $out = append $out (printf "agent.hostPaths.toolLogs=%s" (include "nvsnap.agent.toolLogsPath" .)) }}
{{- end }}
{{- if (.Values.agent.rails).enabled }}
{{- $out = append $out (printf "agent.hostPaths.railsJobs=%s" (include "nvsnap.agent.railsJobsPath" .)) }}
{{- end }}
{{- join "\n" $out }}
{{- end }}

{{- define "nvsnap.agent.railsJobsPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.railsJobs "sub" "rails-jobs" "key" "agent.hostPaths.railsJobs" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.modelsPath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" .Values.agent.hostPaths.nvsnapModels "sub" "models" "key" "agent.hostPaths.nvsnapModels" "ctx" .) -}}
{{- end }}

{{- define "nvsnap.agent.modelCachePath" -}}
{{- include "nvsnap.agent.dataPath" (dict "path" (.Values.agent.nodeModelCache | default dict).root "sub" "model-cache" "key" "agent.nodeModelCache.root" "ctx" .) -}}
{{- end }}

{{/*
"true" when rails copies run over the NICs pods already hold
(internal/agent/rails_netns.go): always, wherever they can, that is rails
on, device-plugin NICs (nicMode=resource) and an agent in the host PID
namespace, which enters pods' network namespaces by their processes.
Otherwise empty, and copies use the rails pods. There is no switch.
*/}}
{{- define "nvsnap.rails.podNICs" -}}
{{- $r := .Values.agent.rails -}}
{{- if and $r.enabled (eq ($r.nicMode | default "claim") "resource") .Values.agent.hostPID -}}true{{- end -}}
{{- end -}}

{{/*
Earlier checkpoint directories, comma-separated: the previous chart default
plus agent.previousCheckpointDirs, never the current one. Each one is
mounted read-write into the agent, which writes every record startup
recovery reads there too: an agent rolled back to that directory finds it.
*/}}
{{- define "nvsnap.agent.previousCheckpointDirs" -}}
{{- $cur := include "nvsnap.agent.checkpointsPath" . | clean }}
{{- $prev := list }}
{{- range concat (list "/var/lib/containerd/nvsnap-checkpoints") (.Values.agent.previousCheckpointDirs | default list) }}
{{- if or (not (isAbs .)) (not (regexMatch "^[A-Za-z0-9/._-]+$" .)) }}
{{- fail (printf "agent.previousCheckpointDirs: %q must be an absolute path of letters, digits and / . _ -" .) }}
{{- end }}
{{- if ne (clean .) $cur }}{{ $prev = append $prev (clean .) }}{{ end }}
{{- end }}
{{- $prev | uniq | join "," }}
{{- end }}

{{/*
nvsnap.agent.authMode is agent.auth.mode, refused unless exactly one of
disabled, permissive or required. The agent and the server both read it,
and the server asks its callers for the agent token only on exactly
"required": a near miss ("required " from a values file) would leave the
server open while the agent ran required.
*/}}
{{- define "nvsnap.agent.authMode" -}}
{{- $mode := .Values.agent.auth.mode -}}
{{- if not (has $mode (list "disabled" "permissive" "required")) -}}
{{- fail (printf "agent.auth.mode %q is not one of disabled, permissive, required" $mode) -}}
{{- end -}}
{{- $mode -}}
{{- end -}}
