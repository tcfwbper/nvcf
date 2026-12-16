// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// RestoreNeutral reports env of container c that carries its pod's
// namespace but that a restored process does not act on in a way the
// namespace changes: DYN_PARENT_DGD_K8S_NAMESPACE (read by neither
// Dynamo's runtime nor its engine workers), and GROVE_HEADLESS_SERVICE. The
// headless service is the domain of the names the pods of a Grove scaling
// group reach each other by (a multi-pod engine's leader,
// <leader>.<headless service>); a group restore points every captured
// member's names at the new pods (agent restore_hostnames.go), so those
// names follow the pods. A name under it that the container uses is judged
// by NamespaceDependence (Dependence.Follows) and DecideNamespace. A
// scaling-group size read from a reference (valueFrom), or possibly set by
// envFrom with no literal entry, cannot be told:
// the headless service then counts. The v1 webhook judges the same env
// with this function (webhook kubeDiscoveryExempt).
func RestoreNeutral(c *corev1.Container, name string) bool {
	switch name {
	case "DYN_PARENT_DGD_K8S_NAMESPACE":
		return true
	case "GROVE_HEADLESS_SERVICE":
		for _, e := range c.Env {
			if e.Name == GroveScalingGroupSizeEnv {
				return e.ValueFrom == nil // a literal wins over envFrom
			}
		}
		// Not set literally: envFrom may set it, to a size not known.
		return len(c.EnvFrom) == 0
	}
	return false
}

// groveHeadlessService is c's literal GROVE_HEADLESS_SERVICE when it is
// RestoreNeutral, "" otherwise, and whether c is a pod of a Grove scaling
// group of more than one pod (a literal GroveScalingGroupSizeEnv other
// than "" or "1"): the pods of such a group reach each other by name.
func groveHeadlessService(c *corev1.Container) (hs string, gang bool) {
	if !RestoreNeutral(c, "GROVE_HEADLESS_SERVICE") {
		return "", false
	}
	for _, e := range c.Env {
		switch e.Name {
		case "GROVE_HEADLESS_SERVICE":
			if e.ValueFrom == nil {
				hs = e.Value
			}
		case GroveScalingGroupSizeEnv:
			gang = e.Value != "" && e.Value != "1"
		}
	}
	return hs, gang && hs != ""
}

// podNameLabel is a DNS label, as a pod's hostname is.
var podNameLabel = regexp.MustCompile(`^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`)

// nameChar: a byte that may be part of a host name, or of an unexpanded
// variable reference beside one.
func nameChar(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9' ||
		strings.IndexByte("-._$(){}", b) >= 0
}

// followedNames returns s with each pod name under headless service hs
// (<label>.<hs>, standing alone: not part of a longer name, nor after an
// unexpanded reference) cut out, and those names. The headless service
// on its own, or a name under it of another shape (an SRV name, a name
// with a trailing dot), stays in s.
func followedNames(s, hs string) (string, []string) {
	if hs == "" || !strings.Contains(s, hs) {
		return s, nil
	}
	var b strings.Builder
	var names []string
	for {
		i := strings.Index(s, "."+hs)
		if i < 0 {
			b.WriteString(s)
			return b.String(), names
		}
		end := i + 1 + len(hs)
		j := i
		for j > 0 && (s[j-1] >= 'a' && s[j-1] <= 'z' || s[j-1] >= '0' && s[j-1] <= '9' || s[j-1] == '-') {
			j--
		}
		if podNameLabel.MatchString(s[j:i]) && (j == 0 || !nameChar(s[j-1])) && (end == len(s) || !nameChar(s[end])) {
			b.WriteString(s[:j])
			names = append(names, s[j:end])
		} else {
			b.WriteString(s[:end])
		}
		s = s[end:]
	}
}

// fieldRefValue is the value the kubelet gives an env fieldRef of pod
// (metadata.namespace aside), and whether it is one it gives.
func fieldRefValue(pod *corev1.Pod, path string) (string, bool) {
	switch path {
	case "metadata.name":
		return pod.Name, true
	case "metadata.uid":
		return string(pod.UID), true
	case "spec.nodeName":
		return pod.Spec.NodeName, true
	case "spec.serviceAccountName":
		return pod.Spec.ServiceAccountName, true
	case "status.podIP":
		return pod.Status.PodIP, true
	case "status.hostIP":
		return pod.Status.HostIP, true
	}
	for prefix, m := range map[string]map[string]string{"metadata.labels": pod.Labels, "metadata.annotations": pod.Annotations} {
		if strings.HasPrefix(path, prefix+"['") && strings.HasSuffix(path, "']") {
			return m[path[len(prefix)+2:len(path)-2]], true
		}
	}
	return "", false
}

// GroveScalingGroupSizeEnv is the env Grove sets to the number of pods of
// a pod's scaling group.
const GroveScalingGroupSizeEnv = "GROVE_PCSG_TEMPLATE_NUM_PODS"

// Dependence is how a restored container depends on its pod's namespace.
type Dependence struct {
	// Why names the first place it does ("<container>: <ENV>", "...:
	// args", "...: volume <name>"), "" when it does not. Names come
	// before reads.
	Why string
	// ByName: a string of it names the namespace (a literal, a value a
	// ConfigMap supplies, or an expansion), a name a restore elsewhere
	// would look up again and that would resolve to the old namespace or
	// not at all; or what it reads cannot be told. False when every
	// dependence is a read of the namespace itself from the downward API
	// (an env fieldRef or a downward-API volume file), as a Dynamo
	// component reads the namespace it registers in.
	ByName bool
	// Follows are the pod names under the container's Grove headless
	// service (<pod>.<headless service>) through which, and only through
	// which, it names the namespace where it does not otherwise depend on
	// it, sorted. A restore elsewhere follows them only when each is the
	// captured name of a member it restores (DecideNamespace).
	Follows []string
	// Gang: the container is a pod of a multi-pod Grove scaling group,
	// whose peers reach it by its name: a restore elsewhere needs its
	// captured names to point them at its new pod (DecideNamespace).
	Gang bool
}

// Ref is a ConfigMap or Secret as a capture read it.
type Ref struct {
	// Data is its content; Found is false for one that does not exist.
	Data  map[string]string
	Found bool
	// Changed is when it was last written (its newest managedFields
	// time, or its creation), zero when not known. A reference written
	// after the container started may not be what the container read:
	// it counts as unknown.
	Changed time.Time
}

// Refs reads what a container references in its pod's namespace:
// ConfigMap or Secret name (kind "ConfigMap" or "Secret"); err is set when
// it cannot be read. A nil Refs reads nothing: every reference is unknown.
type Refs func(kind, name string) (Ref, error)

// NamespaceDependence returns how container of pod depends on namespace
// ns once restored, reading the ConfigMaps and Secrets it references
// through refs.
//
// A restored process keeps the environment, arguments and namespace it
// was started with: CRIU restores its environment, so an env the downward
// API filled carries the old namespace, and so does what the process read
// from a downward-API volume, or a ConfigMap, at startup. The restored
// container's own spec counts:
//
//   - its env as the kubelet builds it: envFrom sources, then env
//     (literal values with $(VAR) references expanded, ConfigMap and
//     Secret keys, metadata.namespace fieldRefs);
//   - its command and args, with $(VAR) expanded as the kubelet does and
//     $VAR or ${VAR} as a shell would;
//   - the volumes mounted into it: a downward-API volume carrying
//     metadata.namespace, and a ConfigMap or Secret volume whose content
//     names it.
//
// A reference that cannot be read, or that is required and missing, is a
// dependence that cannot be told, as is a container that is not known
// ("", or not in the pod). The service-account volume Kubernetes mounts
// (isServiceAccountVolume) never counts: every pod has it, and its
// namespace file is the default namespace of the API client it
// authenticates. A process that builds Service names from that file
// (backend.<namespace>.svc) is covered by the restore instead: into
// another namespace it points the captured namespace's Services' names
// and addresses at the new namespace's, or refuses (Record.Services, the
// agent's restore_services.go). Every other container of the pod (init containers, native
// sidecars, other containers) starts again in the placeholder from the
// new namespace's spec. RestoreNeutral env never counts, and neither does
// a pod name under the container's neutral Grove headless service
// (Dependence.Follows): the kubelet's $(VAR) expansion of the pod's own
// fields (labels, name) is what makes a Grove leader's name.
func NamespaceDependence(pod *corev1.Pod, ns, container string, refs Refs) Dependence {
	if ns == "" {
		return Dependence{}
	}
	c := podContainer(pod, container)
	if c == nil {
		return Dependence{Why: "the dumped container " + strconv.Quote(container) + " is not one of the pod's: what it reads cannot be told", ByName: true}
	}
	// As a whole name or a part of one (<ns>-<name>, <name>.<ns>.svc). A
	// short namespace may match an unrelated word; the member is then
	// taken as depending on it.
	token := NamespacePattern(ns)
	// A pod name under a neutral headless service that names ns does not
	// count here: it is a name a restore can follow (Follows).
	hs, gang := groveHeadlessService(c)
	if !strings.Contains(hs, ns) || !token.MatchString(hs) {
		hs = ""
	}
	follows := map[string]bool{}
	names := func(s string) bool {
		if !strings.Contains(s, ns) {
			return false
		}
		rest, fs := followedNames(s, hs)
		if token.MatchString(rest) {
			return true
		}
		for _, f := range fs {
			follows[f] = true
		}
		return false
	}
	byName := func(why string) Dependence { return Dependence{Why: c.Name + ": " + why, ByName: true, Gang: gang} }
	read := func(kind, name string) (map[string]string, bool, string) {
		if refs == nil {
			return nil, false, kind + " " + name + " is not read"
		}
		r, err := refs(kind, name)
		switch {
		case err != nil:
			return nil, false, kind + " " + name + " cannot be read: " + err.Error()
		case !r.Found:
			return nil, false, ""
		}
		if started := containerStarted(pod, c.Name); !started.IsZero() && r.Changed.After(started) {
			return nil, false, kind + " " + name + " was written at " + r.Changed.UTC().Format(time.RFC3339) +
				", after the container started at " + started.UTC().Format(time.RFC3339) + ": what it read then cannot be told"
		}
		return r.Data, true, ""
	}
	var reads string
	env := map[string]string{}
	for _, f := range c.EnvFrom {
		kind, name, optional := "ConfigMap", "", false
		switch {
		case f.ConfigMapRef != nil:
			name, optional = f.ConfigMapRef.Name, f.ConfigMapRef.Optional != nil && *f.ConfigMapRef.Optional
		case f.SecretRef != nil:
			kind, name, optional = "Secret", f.SecretRef.Name, f.SecretRef.Optional != nil && *f.SecretRef.Optional
		default:
			continue
		}
		d, found, why := read(kind, name)
		if why != "" || (!found && !optional) {
			return byName("envFrom " + kind + " " + name + ": what it supplies cannot be told (" + orMissing(why) + ")")
		}
		keys := make([]string, 0, len(d))
		for k := range d {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			env[f.Prefix+k] = d[k]
			if !RestoreNeutral(c, f.Prefix+k) && names(d[k]) {
				return byName("envFrom " + kind + " " + name + " key " + k)
			}
		}
	}
	for _, e := range c.Env {
		var kind, name, key string
		optional := false
		switch {
		case e.ValueFrom == nil:
			env[e.Name] = expandEnv(e.Value, env)
			if !RestoreNeutral(c, e.Name) && names(env[e.Name]) {
				return byName(e.Name)
			}
			continue
		case e.ValueFrom.FieldRef != nil && e.ValueFrom.FieldRef.FieldPath == "metadata.namespace":
			env[e.Name] = ns
			if reads == "" && !RestoreNeutral(c, e.Name) {
				reads = c.Name + ": " + e.Name + " (downward API metadata.namespace)"
			}
			continue
		case e.ValueFrom.ConfigMapKeyRef != nil:
			r := e.ValueFrom.ConfigMapKeyRef
			kind, name, key, optional = "ConfigMap", r.Name, r.Key, r.Optional != nil && *r.Optional
		case e.ValueFrom.SecretKeyRef != nil:
			r := e.ValueFrom.SecretKeyRef
			kind, name, key, optional = "Secret", r.Name, r.Key, r.Optional != nil && *r.Optional
		case e.ValueFrom.FieldRef != nil:
			// The pod's own fields: not its namespace, but expanded into
			// later env and args (a Grove leader's name is made of labels).
			if v, ok := fieldRefValue(pod, e.ValueFrom.FieldRef.FieldPath); ok {
				env[e.Name] = v
			}
			continue
		default:
			continue // the container's resources: not its namespace
		}
		d, _, why := read(kind, name)
		v, has := d[key]
		if why != "" || (!has && !optional) {
			return byName(e.Name + " from " + kind + " " + name + ": what it supplies cannot be told (" + orMissing(why) + ")")
		}
		if !has {
			continue // optional and absent: unset
		}
		env[e.Name] = v
		if !RestoreNeutral(c, e.Name) && names(v) {
			return byName(e.Name + " from " + kind + " " + name)
		}
	}
	for _, a := range append(append([]string(nil), c.Command...), c.Args...) {
		if names(expandShell(expandEnv(a, env), env)) {
			return byName("args")
		}
	}
	if why, unknown := namespaceVolume(pod, c, names, read); why != "" && unknown {
		return byName(why)
	} else if why != "" && reads == "" {
		reads = c.Name + ": " + why
	}
	d := Dependence{Why: reads, Gang: gang}
	for f := range follows {
		d.Follows = append(d.Follows, f)
	}
	sort.Strings(d.Follows)
	return d
}

// containerStarted is when container name of pod last started running,
// zero when not known.
func containerStarted(pod *corev1.Pod, name string) time.Time {
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name == name && cs.State.Running != nil {
			return cs.State.Running.StartedAt.Time
		}
	}
	return time.Time{}
}

func orMissing(why string) string {
	if why == "" {
		return "required, and it does not exist"
	}
	return why
}

// shellVar is a shell parameter reference: $NAME or ${NAME...}.
var shellVar = regexp.MustCompile(`\$\{?([A-Za-z_][A-Za-z0-9_]*)`)

// expandShell replaces s's shell references to env's variables with
// their values, as a shell the container runs would: an env value that
// names the namespace then names it in the command. Unknown variables
// stay as written.
func expandShell(s string, env map[string]string) string {
	if !strings.Contains(s, "$") {
		return s
	}
	return shellVar.ReplaceAllStringFunc(s, func(m string) string {
		if v, ok := env[shellVar.FindStringSubmatch(m)[1]]; ok {
			return v
		}
		return m
	})
}

// podContainer is pod's container (or init container) name, nil when it
// has none of that name.
func podContainer(pod *corev1.Pod, name string) *corev1.Container {
	if name == "" {
		return nil
	}
	for _, cs := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for i := range cs {
			if cs[i].Name == name {
				return &cs[i]
			}
		}
	}
	return nil
}

// expandEnv expands s's $(VAR) references to env as the kubelet does:
// $$ is a literal $, and a reference to a variable env does not have
// stays as written.
func expandEnv(s string, env map[string]string) string {
	if !strings.Contains(s, "$") {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] != '$' || i+1 >= len(s) {
			b.WriteByte(s[i])
			continue
		}
		switch s[i+1] {
		case '$':
			b.WriteByte('$')
			i++
			continue
		case '(':
			if end := strings.IndexByte(s[i+2:], ')'); end >= 0 {
				name := s[i+2 : i+2+end]
				if v, ok := env[name]; ok {
					b.WriteString(v)
				} else {
					b.WriteString(s[i : i+3+end])
				}
				i += 2 + end
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// rootCAConfigMap is the ConfigMap of the cluster's CA bundle that
// Kubernetes publishes in every namespace, for the service-account volume.
const rootCAConfigMap = "kube-root-ca.crt"

// isServiceAccountVolume reports the service-account volume as Kubernetes
// mounts it into every pod: kube-api-access-<suffix>, projecting a
// service-account token, the kube-root-ca.crt CA bundle and the
// namespace file, and nothing else. Its namespace file is the default
// namespace of the in-cluster API client. A process that also builds the
// names it reaches its peers by from it (<service>.<namespace>.svc) keeps
// the captured namespace in memory, where no restore can rewrite it: a
// restore into another namespace points those names, and the Services'
// captured addresses, at the new namespace's Services instead
// (Record.Services), so they never reach the captured instance. A
// projected volume of any other shape counts as any volume does.
func isServiceAccountVolume(v corev1.Volume) bool {
	if v.Projected == nil || !strings.HasPrefix(v.Name, "kube-api-access-") || len(v.Projected.Sources) != 3 {
		return false
	}
	token, ca, nsFile := false, false, false
	for _, src := range v.Projected.Sources {
		switch {
		case src.ServiceAccountToken != nil:
			token = true
		case src.ConfigMap != nil && src.ConfigMap.Name == rootCAConfigMap:
			ca = true
		case src.DownwardAPI != nil && len(src.DownwardAPI.Items) == 1 && src.DownwardAPI.Items[0].FieldRef != nil &&
			src.DownwardAPI.Items[0].FieldRef.FieldPath == "metadata.namespace":
			nsFile = true
		}
	}
	return token && ca && nsFile
}

// ReferencedConfigMaps are the ConfigMaps container of pod references
// (envFrom, configMapKeyRef env, ConfigMap volumes and projected sources
// mounted into it), sorted, without the service-account volume's CA
// bundle. container "" is every regular container: the dump saves one of
// them. Init containers start again in a placeholder: never read.
func ReferencedConfigMaps(pod *corev1.Pod, container string) []string {
	set := map[string]bool{}
	mounted := map[string]bool{}
	for _, c := range pod.Spec.Containers {
		if container != "" && c.Name != container {
			continue
		}
		for _, f := range c.EnvFrom {
			if f.ConfigMapRef != nil {
				set[f.ConfigMapRef.Name] = true
			}
		}
		for _, e := range c.Env {
			if e.ValueFrom != nil && e.ValueFrom.ConfigMapKeyRef != nil {
				set[e.ValueFrom.ConfigMapKeyRef.Name] = true
			}
		}
		for _, m := range c.VolumeMounts {
			mounted[m.Name] = true
		}
	}
	for _, v := range pod.Spec.Volumes {
		if !mounted[v.Name] {
			continue
		}
		switch {
		case v.ConfigMap != nil:
			set[v.ConfigMap.Name] = true
		case v.Projected != nil && !isServiceAccountVolume(v):
			for _, src := range v.Projected.Sources {
				if src.ConfigMap != nil {
					set[src.ConfigMap.Name] = true
				}
			}
		}
	}
	out := make([]string, 0, len(set))
	for n := range set {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// namespaceVolume says how a volume mounted into c depends on the
// namespace: a downward-API volume (or projected downward-API source)
// carrying metadata.namespace (a read), or a ConfigMap or Secret volume
// (or projected source) whose content names it, or whose content cannot
// be read (unknown, by name). "" for none. The service-account volume
// (isServiceAccountVolume) is neutral.
func namespaceVolume(pod *corev1.Pod, c *corev1.Container, names func(string) bool,
	read func(kind, name string) (map[string]string, bool, string)) (why string, byName bool) {
	mounted := map[string]bool{}
	for _, m := range c.VolumeMounts {
		mounted[m.Name] = true
	}
	carries := func(items []corev1.DownwardAPIVolumeFile) bool {
		for _, it := range items {
			if it.FieldRef != nil && it.FieldRef.FieldPath == "metadata.namespace" {
				return true
			}
		}
		return false
	}
	content := func(vol, kind, name string, items []corev1.KeyToPath, optional bool) (string, bool) {
		d, found, why := read(kind, name)
		if why != "" || (!found && !optional) {
			return "volume " + vol + " (" + kind + " " + name + "): what it supplies cannot be told (" + orMissing(why) + ")", true
		}
		keys := make([]string, 0, len(d))
		if len(items) > 0 {
			for _, it := range items {
				keys = append(keys, it.Key)
			}
		} else {
			for k := range d {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			if names(d[k]) {
				return "volume " + vol + " (" + kind + " " + name + " key " + k + ")", true
			}
		}
		return "", false
	}
	var reads string
	for _, v := range pod.Spec.Volumes {
		if !mounted[v.Name] {
			continue
		}
		switch {
		case v.DownwardAPI != nil:
			if carries(v.DownwardAPI.Items) && reads == "" {
				reads = "volume " + v.Name + " (downward API metadata.namespace)"
			}
		case v.ConfigMap != nil:
			if why, ok := content(v.Name, "ConfigMap", v.ConfigMap.Name, v.ConfigMap.Items, v.ConfigMap.Optional != nil && *v.ConfigMap.Optional); ok {
				return why, true
			}
		case v.Secret != nil:
			if why, ok := content(v.Name, "Secret", v.Secret.SecretName, v.Secret.Items, v.Secret.Optional != nil && *v.Secret.Optional); ok {
				return why, true
			}
		case v.Projected != nil:
			if isServiceAccountVolume(v) {
				continue
			}
			for _, src := range v.Projected.Sources {
				switch {
				case src.DownwardAPI != nil:
					if carries(src.DownwardAPI.Items) && reads == "" {
						reads = "volume " + v.Name + " (downward API metadata.namespace)"
					}
				case src.ConfigMap != nil:
					if why, ok := content(v.Name, "ConfigMap", src.ConfigMap.Name, src.ConfigMap.Items, src.ConfigMap.Optional != nil && *src.ConfigMap.Optional); ok {
						return why, true
					}
				case src.Secret != nil:
					if why, ok := content(v.Name, "Secret", src.Secret.Name, src.Secret.Items, src.Secret.Optional != nil && *src.Secret.Optional); ok {
						return why, true
					}
				}
			}
		}
	}
	return reads, false
}
