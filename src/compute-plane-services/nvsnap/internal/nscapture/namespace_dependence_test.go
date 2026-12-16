// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// A restored process keeps what it read of its namespace at startup.
// The tests below pin how a member's restored container is judged
// (NamespaceDependence), what the capture records per member
// (DecideNamespace), and what a restore into another namespace makes of
// it (Record.For).

// repeated is a pod's connection samples: c in every one (the edge's
// probe samples before the capture does).
func repeated(c Conn) [][]Conn {
	out := make([][]Conn, 10)
	for i := range out {
		out[i] = []Conn{c}
	}
	return out
}

// testRefs are the ConfigMaps of sr-a the tests reference: names (whose
// key etcd names the namespace), nsonly (NS is the namespace), plain,
// broken (Forbidden), throttled (a transient error), edited (written after
// every container started); absent does not exist. Secrets are not read.
func testRefs(kind, name string) (Ref, error) {
	if kind != "ConfigMap" {
		return Ref{}, errors.New("secrets are not read")
	}
	switch name {
	case "names":
		return Ref{Data: map[string]string{"etcd": "http://etcd.sr-a.svc:2379"}, Found: true}, nil
	case "nsonly":
		return Ref{Data: map[string]string{"NS": "sr-a"}, Found: true}, nil
	case "plain":
		return Ref{Data: map[string]string{"x": "y"}, Found: true}, nil
	case "edited":
		return Ref{Data: map[string]string{"x": "y"}, Found: true, Changed: time.Now().Add(time.Hour)}, nil
	case "broken":
		return Ref{}, errors.New("configmaps \"broken\" is forbidden")
	case "throttled":
		return Ref{}, fmt.Errorf("%w: the server has received too many requests", ErrRefTransient)
	case "kube-root-ca.crt":
		return Ref{Data: map[string]string{"ca.crt": "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----"}, Found: true}, nil
	}
	return Ref{}, nil
}

// readTestRefs is testRefs as a Capturer reads it.
func readTestRefs(_ context.Context, _, name string) (Ref, error) {
	return testRefs("ConfigMap", name)
}

func cmKeyRef(env, cm, key string, optional bool) corev1.EnvVar {
	return corev1.EnvVar{Name: env, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
		LocalObjectReference: corev1.LocalObjectReference{Name: cm}, Key: key, Optional: &optional}}}
}

// serviceAccountVolume is the volume the ServiceAccount admission plugin
// adds to every pod.
func serviceAccountVolume() corev1.Volume {
	exp := int64(3607)
	return corev1.Volume{Name: "kube-api-access-x1", VolumeSource: corev1.VolumeSource{Projected: &corev1.ProjectedVolumeSource{Sources: []corev1.VolumeProjection{
		{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{ExpirationSeconds: &exp, Path: "token"}},
		{ConfigMap: &corev1.ConfigMapProjection{LocalObjectReference: corev1.LocalObjectReference{Name: "kube-root-ca.crt"}, Items: []corev1.KeyToPath{{Key: "ca.crt", Path: "ca.crt"}}}},
		{DownwardAPI: &corev1.DownwardAPIProjection{Items: []corev1.DownwardAPIVolumeFile{{Path: "namespace", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}}}},
	}}}}
}

func labelRef(name, label string) corev1.EnvVar {
	return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.labels['" + label + "']"}}}
}

func nsFieldRef(name string) corev1.EnvVar {
	return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}}
}

func TestNamespaceDependence(t *testing.T) {
	podinfo := corev1.Volume{Name: "podinfo", VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{
		Items: []corev1.DownwardAPIVolumeFile{{Path: "pod_namespace", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}}}}}
	projected := corev1.Volume{Name: "proj", VolumeSource: corev1.VolumeSource{Projected: &corev1.ProjectedVolumeSource{Sources: []corev1.VolumeProjection{{
		DownwardAPI: &corev1.DownwardAPIProjection{Items: []corev1.DownwardAPIVolumeFile{{Path: "ns", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}}}}}}}}
	annotations := corev1.Volume{Name: "ann", VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{
		Items: []corev1.DownwardAPIVolumeFile{{Path: "a", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.annotations"}}}}}}
	for _, tc := range []struct {
		name      string
		pod       func(p *corev1.Pod)
		container string // default "main"
		why       string // "" for none; else a substring
		byName    bool
		follows   string // Follows, joined by ","
		gang      bool
	}{
		{name: "nothing", why: ""},
		{name: "env fieldRef reads it", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"))
		}, why: "main: POD_NAMESPACE (downward API metadata.namespace)"},
		{name: "downward volume mounted reads it", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, podinfo)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "podinfo", MountPath: "/etc/podinfo"})
		}, why: "main: volume podinfo (downward API metadata.namespace)"},
		{name: "projected downward source mounted reads it", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, projected)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "proj", MountPath: "/p"})
		}, why: "main: volume proj"},
		{name: "downward volume another container mounts", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, podinfo)
			p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "side", VolumeMounts: []corev1.VolumeMount{{Name: "podinfo", MountPath: "/x"}}})
		}, why: ""},
		{name: "downward volume without the namespace", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, annotations)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "ann", MountPath: "/a"})
		}, why: ""},
		{name: "another container's fieldRef", pod: func(p *corev1.Pod) {
			p.Spec.InitContainers = append(p.Spec.InitContainers, corev1.Container{Name: "runtime", Env: []corev1.EnvVar{nsFieldRef("POD_NAMESPACE")}})
		}, why: ""},
		{name: "literal name", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "LEADER_ADDR", Value: "w-0.w.sr-a.svc"})
		}, why: "main: LEADER_ADDR", byName: true},
		{name: "a name before a read", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"), corev1.EnvVar{Name: "LEADER_ADDR", Value: "w-0.w.sr-a.svc"})
		}, why: "main: LEADER_ADDR", byName: true},
		// A3: the kubelet expands $(VAR) into the restored process's env
		// and argv.
		{name: "args expand a fieldRef into a name", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("NS"))
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--etcd=http://etcd.$(NS).svc:2379")
		}, why: "main: args", byName: true},
		// A pod name under the neutral headless service is a name a
		// restore can follow: DecideNamespace judges it against the
		// captured names.
		{name: "env expands a neutral env into a pod name", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: "LEADER", Value: "worker-0.$(GROVE_HEADLESS_SERVICE)"})
		}, why: "", follows: "worker-0.dsv-0.sr-a.svc.cluster.local"},
		// The Grove leader's name, made of the pod's labels as the kubelet
		// expands them, in env and args, with a port.
		{name: "Grove leader name from labels", pod: func(p *corev1.Pod) {
			p.Labels = map[string]string{"grove.io/podcliquescalinggroup": "dsv-0-decode", "grove.io/podcliquescalinggroup-replica-index": "0"}
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				labelRef("GROVE_PCSG_NAME", "grove.io/podcliquescalinggroup"), labelRef("GROVE_PCSG_INDEX", "grove.io/podcliquescalinggroup-replica-index"),
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, Value: "4"},
				corev1.EnvVar{Name: "DYNAMO_LEADER_ADDRESS", Value: "$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-decode-ldr-0.$(GROVE_HEADLESS_SERVICE)"})
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--data-parallel-address", "$(DYNAMO_LEADER_ADDRESS)", "--x=tcp://$(DYNAMO_LEADER_ADDRESS):29501")
		}, why: "", follows: "dsv-0-decode-0-decode-ldr-0.dsv-0.sr-a.svc.cluster.local", gang: true},
		// Not a pod name: the headless service itself resolves to the
		// captured namespace's pods.
		{name: "the headless service itself", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, Value: "4"})
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--peers=$(GROVE_HEADLESS_SERVICE)")
		}, why: "main: args", byName: true},
		{name: "an SRV name under the headless service", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: "SRV", Value: "_rpc._tcp.$(GROVE_HEADLESS_SERVICE)"})
		}, why: "main: SRV", byName: true},
		{name: "a name the kubelet leaves unexpanded", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: "LEADER", Value: "$(LATER)-0.$(GROVE_HEADLESS_SERVICE)"})
		}, why: "main: LEADER", byName: true},
		{name: "a pod name beside another name of the namespace", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: "PEERS", Value: "w-0.$(GROVE_HEADLESS_SERVICE),etcd.sr-a.svc"})
		}, why: "main: PEERS", byName: true},
		{name: "a referenced group size: no name follows", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "n"}}},
				corev1.EnvVar{Name: "LEADER", Value: "w-0.$(GROVE_HEADLESS_SERVICE)"})
		}, why: "main: GROVE_HEADLESS_SERVICE", byName: true},
		{name: "an escaped reference is not expanded", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("NS"))
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--x=etcd.$$(NS).svc")
		}, why: "main: NS (downward API"},
		{name: "a reference to a later env is not expanded", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append([]corev1.EnvVar{{Name: "A", Value: "etcd.$(B)"}}, corev1.EnvVar{Name: "B", Value: "x"})
		}, why: ""},
		{name: "neutral env alone", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: "DYN_PARENT_DGD_K8S_NAMESPACE", Value: "sr-a"})
		}, why: ""},
		// A5: a scaling-group size read from a reference cannot be told
		// to be one pod: the headless service names the leader of a group.
		{name: "headless service with a referenced group size", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "n"}}})
		}, why: "main: GROVE_HEADLESS_SERVICE", byName: true},
		// The service-account volume every pod mounts carries the
		// namespace for its API client: not a dependence.
		{name: "service-account volume", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, serviceAccountVolume())
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts,
				corev1.VolumeMount{Name: "kube-api-access-x1", MountPath: "/var/run/secrets/kubernetes.io/serviceaccount", ReadOnly: true})
		}, why: ""},
		// Only its namespace file and CA bundle are neutral: another
		// source projected beside the token still counts.
		{name: "service-account volume with a ConfigMap source that names it", pod: func(p *corev1.Pod) {
			v := serviceAccountVolume()
			v.Projected.Sources = append(v.Projected.Sources, corev1.VolumeProjection{ConfigMap: &corev1.ConfigMapProjection{LocalObjectReference: corev1.LocalObjectReference{Name: "names"}}})
			p.Spec.Volumes = append(p.Spec.Volumes, v)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts,
				corev1.VolumeMount{Name: "kube-api-access-x1", MountPath: "/var/run/secrets/kubernetes.io/serviceaccount", ReadOnly: true})
		}, why: "main: volume kube-api-access-x1 (ConfigMap names key etcd)", byName: true},
		// Only the shape Kubernetes mounts is neutral: a projected
		// volume of one's own with a token and the namespace file counts.
		{name: "a token volume of its own shape", pod: func(p *corev1.Pod) {
			v := serviceAccountVolume()
			v.Name = "bound-token"
			p.Spec.Volumes = append(p.Spec.Volumes, v)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "bound-token", MountPath: "/var/run/token"})
		}, why: "main: volume bound-token (downward API metadata.namespace)"},
		{name: "a kube-api-access volume with a namespace file of more fields", pod: func(p *corev1.Pod) {
			v := serviceAccountVolume()
			v.Projected.Sources[2].DownwardAPI.Items = append(v.Projected.Sources[2].DownwardAPI.Items,
				corev1.DownwardAPIVolumeFile{Path: "name", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}})
			p.Spec.Volumes = append(p.Spec.Volumes, v)
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "kube-api-access-x1", MountPath: "/var/run/secrets/kubernetes.io/serviceaccount"})
		}, why: "main: volume kube-api-access-x1 (downward API metadata.namespace)"},
		// What a ConfigMap supplies is read; a Secret, or a ConfigMap that
		// cannot be read, is unknown.
		{name: "env from a ConfigMap key that names it", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("ETCD_ENDPOINTS", "names", "etcd", false))
		}, why: "main: ETCD_ENDPOINTS from ConfigMap names", byName: true},
		{name: "env from a ConfigMap key that does not", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "plain", "x", false))
		}, why: ""},
		{name: "env from an optional ConfigMap that does not exist", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("NATS_SERVER", "absent", "NATS_SERVER", true))
		}, why: ""},
		{name: "env from a required ConfigMap that does not exist", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "absent", "x", false))
		}, why: "cannot be told (required", byName: true},
		// MINOR 2 (third review): a ConfigMap written after the container
		// started may not be what it read: unknown.
		{name: "env from a ConfigMap written after the container started", pod: func(p *corev1.Pod) {
			p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(time.Now())}}}}
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "edited", "x", false))
		}, why: "after the container started", byName: true},
		{name: "env from a ConfigMap written before the container started", pod: func(p *corev1.Pod) {
			p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(time.Now().Add(2 * time.Hour))}}}}
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "edited", "x", false))
		}, why: ""},
		{name: "env from a ConfigMap that cannot be read", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "broken", "x", false))
		}, why: "cannot be read", byName: true},
		{name: "env from a Secret", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "PW", ValueFrom: &corev1.EnvVarSource{
				SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "s"}, Key: "pw"}}})
		}, why: "main: PW from Secret s: what it supplies cannot be told", byName: true},
		{name: "envFrom a ConfigMap that names it", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].EnvFrom = append(p.Spec.Containers[0].EnvFrom, corev1.EnvFromSource{Prefix: "APP_",
				ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "names"}}})
		}, why: "main: envFrom ConfigMap names key etcd", byName: true},
		{name: "envFrom a ConfigMap that does not", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].EnvFrom = append(p.Spec.Containers[0].EnvFrom, corev1.EnvFromSource{
				ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "plain"}}})
		}, why: ""},
		{name: "an envFrom value expanded into args", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].EnvFrom = append(p.Spec.Containers[0].EnvFrom, corev1.EnvFromSource{
				ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "nsonly"}}})
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--etcd=etcd.$(NS).svc")
		}, why: "main: envFrom ConfigMap nsonly key NS", byName: true},
		{name: "a mounted ConfigMap that names it", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "cfg", VolumeSource: corev1.VolumeSource{ConfigMap: &corev1.ConfigMapVolumeSource{
				LocalObjectReference: corev1.LocalObjectReference{Name: "names"}}}})
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "cfg", MountPath: "/cfg"})
		}, why: "main: volume cfg (ConfigMap names key etcd)", byName: true},
		{name: "a mounted ConfigMap that does not", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "cfg", VolumeSource: corev1.VolumeSource{ConfigMap: &corev1.ConfigMapVolumeSource{
				LocalObjectReference: corev1.LocalObjectReference{Name: "plain"}}}})
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "cfg", MountPath: "/cfg"})
		}, why: ""},
		{name: "a mounted Secret", pod: func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "sec", VolumeSource: corev1.VolumeSource{Secret: &corev1.SecretVolumeSource{SecretName: "s"}}})
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "sec", MountPath: "/sec"})
		}, why: "main: volume sec (Secret s): what it supplies cannot be told", byName: true},
		// A shell the container runs expands $VAR and ${VAR}: a
		// fieldRef's namespace then forms a name.
		{name: "shell ${VAR} of a fieldRef forms a name", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("NS"))
			p.Spec.Containers[0].Command = []string{"sh", "-c", `exec engine --etcd=http://etcd.${NS}.svc:2379`}
		}, why: "main: args", byName: true},
		{name: "shell $VAR of a fieldRef forms a name", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("NS"))
			p.Spec.Containers[0].Command = []string{"sh", "-c", `exec engine --namespace $NS`}
		}, why: "main: args", byName: true},
		{name: "shell $VAR of another env", pod: func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("NS"))
			p.Spec.Containers[0].Command = []string{"sh", "-c", `exec engine "$@" --model $MODEL`}
		}, why: "main: NS (downward API"},
		// A4: the container the dump saved is not known.
		{name: "no container", container: "-", why: "is not one of the pod's", byName: true},
		{name: "a container the pod does not have", container: "gone", why: "is not one of the pod's", byName: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newPod("sr-a", "x")
			if tc.pod != nil {
				tc.pod(p)
			}
			ctr := tc.container
			switch ctr {
			case "":
				ctr = "main"
			case "-":
				ctr = ""
			}
			d := NamespaceDependence(p, "sr-a", ctr, testRefs)
			if (tc.why == "") != (d.Why == "") || !strings.Contains(d.Why, tc.why) || d.ByName != tc.byName {
				t.Fatalf("got %+v, want why ~%q byName %v", d, tc.why, tc.byName)
			}
			if !d.ByName && (strings.Join(d.Follows, ",") != tc.follows || d.Gang != tc.gang) {
				t.Fatalf("got %+v, want follows %q gang %v", d, tc.follows, tc.gang)
			}
			if NamespaceDependence(p, "", ctr, testRefs).Why != "" {
				t.Fatalf("no namespace: nothing depends")
			}
		})
	}
}

// A2: a complete record written before captures recorded their members'
// namespace dependence restores nowhere, says so without an empty "()",
// and its configuration is captured again.
func TestRecordUnderAnOlderRule(t *testing.T) {
	r := Record{Key: "ns2-x", State: StateComplete, Scope: "s", Slots: []Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: FingerprintRule + "-f", Index: "0"}}, Checkpoints: []string{"c"},
		BoundNamespace: "sr-a"}
	d := map[string]string{}
	r.Encode(d)
	if !RecordedUnderOlderRule(d) {
		t.Fatalf("older rule not recognised: %v", d)
	}
	back, _, err := DecodeRecord(r.Key, d)
	if err != nil {
		t.Fatal(err)
	}
	for _, ns := range []string{"sr-a", "sr-b"} {
		ok, why := back.Restorable(ns)
		if ok || !strings.Contains(why, "older rule") || strings.Contains(why, "()") {
			t.Fatalf("%s: restorable %v %q", ns, ok, why)
		}
	}
	// One that knows its namespace is not, and a bound one without a
	// reason prints none.
	r.Namespace, r.ServicesRecorded = "sr-a", true
	d = map[string]string{}
	r.Encode(d)
	if RecordedUnderOlderRule(d) {
		t.Fatal("a record with its namespace is not of the older rule")
	}
	if ok, why := r.Restorable("sr-b"); ok || strings.Contains(why, "()") {
		t.Fatalf("restorable %v %q", ok, why)
	}
	if ok, why := r.Restorable("sr-a"); !ok {
		t.Fatal(why)
	}
	// Being verified in its own namespace, a record restores there.
	v := Record{State: StateVerifying, SourceNamespace: "sr-a", Checkpoints: []string{"c"}}
	if ok, why := v.Restorable("sr-a"); !ok {
		t.Fatal(why)
	}
}

// groveDecide captures the Grove shape (frontend without GPUs; prefill and
// two decode pods with GPUs) in sr-a after set changes its pods, and
// returns the record.
func groveDecide(t *testing.T, set func(b *captureBed)) Record {
	t.Helper()
	b := newCaptureBed(t, shapes[1], "sr-a")
	b.cap.ReadRef = readTestRefs
	if set != nil {
		set(b)
	}
	for i := range b.eng.pods {
		b.eng.pods[i].Annotations[FingerprintAnnotation] = Fingerprint(&b.eng.pods[i].Spec, b.eng.pods[i].Namespace)
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
	rec := b.eng.records[res.Key]
	d := map[string]string{}
	rec.Encode(d)
	back, _, err := DecodeRecord(rec.Key, d)
	if err != nil {
		t.Fatal(err)
	}
	return back
}

// gangNames are the host names of the decode pods of groveGang, as
// kubelet's /etc/hosts gave them (<hostname>.<subdomain>.<ns>.svc.<domain>
// and the short hostname).
func gangNames(b *captureBed) map[string][]string {
	return map[string][]string{
		podNamed(b, "dsv-0-decode-q2w8").Name: {"ldr-0.dsv-0.sr-a.svc.cluster.local", "ldr-0"},
		podNamed(b, "dsv-0-decode-z5c1").Name: {"wkr-0.dsv-0.sr-a.svc.cluster.local", "wkr-0"},
	}
}

// groveGang makes the two decode pods a 2-pod Grove scaling group whose
// leader is ldr-0 (or leader, when set) under the headless service,
// captured with names (none when nil).
func groveGang(names func(b *captureBed) map[string][]string, leader string) func(b *captureBed) {
	if leader == "" {
		leader = "ldr-0"
	}
	return func(b *captureBed) {
		for _, n := range []string{"dsv-0-decode-q2w8", "dsv-0-decode-z5c1"} {
			p := podNamed(b, n)
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, Value: "2"},
				corev1.EnvVar{Name: "DYNAMO_LEADER_ADDRESS", Value: leader + ".$(GROVE_HEADLESS_SERVICE)"})
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--data-parallel-address", "$(DYNAMO_LEADER_ADDRESS)")
		}
		if names != nil {
			b.eng.hostNames = names(b)
		}
	}
}

func slotOf(t *testing.T, rec Record, prefix string) int {
	t.Helper()
	for i, s := range rec.Slots {
		if strings.Contains(s.Name, prefix) {
			return i
		}
	}
	t.Fatalf("no slot of %s in %s", prefix, DescribeSlots(rec.Slots))
	return -1
}

// Per member, as a restore into another namespace takes it: a member
// without GPU state that reads its namespace starts cold there, as a
// left-out member does; a GPU member restores when its restore can write
// its registration again (a Kubernetes discovery Dynamo worker reading its
// namespace from the downward API), and otherwise binds the capture to
// its namespace.
func TestCaptureDecidesEachMemberForAnotherNamespace(t *testing.T) {
	frontendReads := func(b *captureBed) {
		fe := podNamed(b, "dsv-0-frontend")
		fe.Spec.Containers[0].Env = append(fe.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"))
	}
	prefillReads := func(b *captureBed) {
		p := podNamed(b, "dsv-0-prefill")
		p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"))
	}
	registered := func(b *captureBed) {
		b.eng.registrations = map[string]string{podNamed(b, "dsv-0-prefill").Name: `{"podIP":"10.0.0.1","objects":[]}`}
	}
	clientOf := func(inbound bool) func(b *captureBed) {
		return func(b *captureBed) {
			fe := podNamed(b, "dsv-0-frontend")
			b.eng.inbound[podNamed(b, "dsv-0-prefill").Name] = repeated(Conn{Local: "10.0.1.1:40000", Remote: fe.Status.PodIP + ":8000", Inbound: inbound})
		}
	}
	all := func(fs ...func(b *captureBed)) func(b *captureBed) {
		return func(b *captureBed) {
			for _, f := range fs {
				f(b)
			}
		}
	}
	for _, tc := range []struct {
		name  string
		set   func(b *captureBed)
		bound string // "" for not bound; else a substring of BoundBy
		cold  bool   // the frontend starts cold in another namespace
		reg   bool   // the prefill's registration is kept for it
	}{
		{name: "nothing depends"},
		{name: "frontend reads its namespace: cold elsewhere", set: frontendReads, cold: true},
		{name: "frontend another member was a client of", set: all(frontendReads, clientOf(false)), bound: "held a connection to it as its client"},
		{name: "frontend another member serves", set: all(frontendReads, clientOf(true)), cold: true},
		{name: "GPU worker reads it, registration kept", set: all(prefillReads, registered), reg: true},
		// A kept registration is kept whatever the member's dependence:
		// the verify restore, into its own namespace, writes it too.
		{name: "GPU worker depends on nothing, registration kept", set: registered, reg: true},
		{name: "GPU worker reads it and takes a Secret: bound, registration kept", set: all(prefillReads, func(b *captureBed) {
			p := podNamed(b, "dsv-0-prefill")
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "TOKEN", ValueFrom: &corev1.EnvVarSource{
				SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "s"}, Key: "t"}}})
		}, registered), bound: "TOKEN from Secret s", reg: true},
		{name: "GPU worker reads it, no registration", set: prefillReads, bound: "no registration of it was kept"},
		{name: "GPU worker reads it from a volume, registration kept", set: all(func(b *captureBed) {
			p := podNamed(b, "dsv-0-prefill")
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "podinfo", VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{
				Items: []corev1.DownwardAPIVolumeFile{{Path: "pod_namespace", FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}}}}})
			p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "podinfo", MountPath: "/etc/podinfo"})
		}, registered), reg: true},
		{name: "GPU worker names it: no rewrite covers a name", set: all(func(b *captureBed) {
			p := podNamed(b, "dsv-0-prefill")
			p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--etcd=etcd.sr-a.svc:2379")
		}, registered), bound: "main: args", reg: true},
		// A multi-pod Grove gang reaches its leader by name under the
		// headless service: a restore elsewhere follows the names it
		// can point at the new pods, and only those.
		{name: "multi-pod Grove gang without captured host names binds", set: groveGang(nil, ""), bound: "captured without its host names"},
		{name: "multi-pod Grove gang with captured names restores", set: groveGang(gangNames, ""), bound: ""},
		{name: "a gang member without captured names binds", set: groveGang(func(b *captureBed) map[string][]string {
			m := gangNames(b)
			delete(m, podNamed(b, "dsv-0-decode-z5c1").Name)
			return m
		}, ""), bound: "captured without its host names"},
		{name: "a leader name no member was captured with binds", set: groveGang(func(b *captureBed) map[string][]string {
			m := gangNames(b)
			delete(m, podNamed(b, "dsv-0-decode-q2w8").Name)
			m[podNamed(b, "dsv-0-decode-q2w8").Name] = []string{"other-0.dsv-0.sr-a.svc.cluster.local"}
			return m
		}, ""), bound: "which no GPU member was captured with"},
		{name: "a name only a member without GPU state has binds", set: groveGang(func(b *captureBed) map[string][]string {
			m := gangNames(b)
			m[podNamed(b, "dsv-0-frontend").Name] = []string{"fe-0.dsv-0.sr-a.svc.cluster.local"}
			return m
		}, "fe-0"), bound: "fe-0.dsv-0.sr-a.svc.cluster.local, which no GPU member"},
		{name: "one-pod Grove scaling group restores", set: func(b *captureBed) {
			p := podNamed(b, "dsv-0-prefill")
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, Value: "1"})
		}},
		{name: "dumped container not known", set: func(b *captureBed) {
			b.eng.dumped = map[string]string{podNamed(b, "dsv-0-prefill").Name: ""}
		}, bound: "is not one of the pod's"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := groveDecide(t, tc.set)
			if rec.Namespace != "sr-a" || len(rec.DependsOn) != len(rec.Slots) || len(rec.Registrations) != len(rec.Slots) {
				t.Fatalf("per-member fields: %+v", rec)
			}
			if (rec.BoundNamespace != "") != (tc.bound != "") || !strings.Contains(rec.BoundBy, tc.bound) {
				t.Fatalf("bound %q by %q, want ~%q", rec.BoundNamespace, rec.BoundBy, tc.bound)
			}
			fe, pf := slotOf(t, rec, "frontend"), slotOf(t, rec, "prefill")
			if (rec.Registrations[pf] != "") != tc.reg {
				t.Fatalf("prefill registration %q, want kept %v", rec.Registrations[pf], tc.reg)
			}
			if got := len(rec.ColdElsewhere) == 1 && strings.Contains(rec.ColdElsewhere[0].Controller, "frontend"); got != tc.cold {
				t.Fatalf("cold elsewhere %+v, want frontend %v", rec.ColdElsewhere, tc.cold)
			}
			if tc.cold && !strings.Contains(rec.DependsOn[fe], "POD_NAMESPACE") {
				t.Fatalf("frontend depends %q", rec.DependsOn[fe])
			}
			rec.State, rec.SourceNamespace = StateComplete, ""
			// Its own namespace restores every member.
			own, ok, why := rec.For("sr-a")
			if !ok || len(own.Slots) != 4 || len(own.LeftOut) != 0 {
				t.Fatalf("own namespace: %v %s %s", ok, why, DescribeSlots(own.Slots))
			}
			other, ok, why := rec.For("sr-b")
			if ok == (tc.bound != "") {
				t.Fatalf("another namespace: restorable %v (%s)", ok, why)
			}
			if !ok {
				if strings.Contains(why, "()") {
					t.Fatal(why)
				}
				return
			}
			want := 4
			if tc.cold {
				want = 3
			}
			if len(other.Slots) != want || len(other.Checkpoints) != want || len(other.GPU) != want || len(other.Registrations) != want {
				t.Fatalf("another namespace slots %s", DescribeSlots(other.Slots))
			}
			if why, left := other.LeftOutController(rec.Slots[fe].ControllerKey()); left != tc.cold || (left && !strings.Contains(why, "starts cold outside it")) {
				t.Fatalf("frontend left out %v %q", left, why)
			}
			for i := range other.Slots {
				j := -1
				for k, c := range rec.Checkpoints {
					if c == other.Checkpoints[i] {
						j = k
					}
				}
				if j < 0 || other.Slots[i] != rec.Slots[j] || other.Checkpoints[i] != rec.Checkpoints[j] || other.Registrations[i] != rec.Registrations[j] || other.GPU[i] != rec.GPU[j] {
					t.Fatalf("slot %d is not record slot %d", i, j)
				}
			}
		})
	}
}

// A captured etcd that reads its namespace (its advertised name) starts
// cold elsewhere only when no worker is its client: a restored worker
// would find its server gone. The workers' connections to it bind the
// capture to its namespace.
func TestCaptureCompanionServerStaysBoundWhileItsClientsRestore(t *testing.T) {
	for _, client := range []bool{false, true} {
		b := newCaptureBed(t, shapes[0], "sr-a")
		e := podNamed(b, "etcd-0")
		e.Spec.Containers[0].Env = append(e.Spec.Containers[0].Env, nsFieldRef("MY_POD_NAMESPACE"),
			corev1.EnvVar{Name: "ETCD_ADVERTISE_CLIENT_URLS", Value: "http://etcd-0.etcd.$(MY_POD_NAMESPACE).svc:2379"})
		e.Annotations[FingerprintAnnotation] = Fingerprint(&e.Spec, e.Namespace)
		if client {
			b.eng.inbound["worker-0"] = repeated(Conn{Local: "10.0.1.1:51000", Remote: e.Status.PodIP + ":2379"})
		}
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureCaptured {
			t.Fatalf("%+v", res)
		}
		rec := b.eng.records[res.Key]
		if client != (rec.BoundNamespace == "sr-a") || client == (len(rec.ColdElsewhere) == 1) {
			t.Fatalf("client %v: bound %q (%s) cold %+v", client, rec.BoundNamespace, rec.BoundBy, rec.ColdElsewhere)
		}
		if client && !strings.Contains(rec.BoundBy, "etcd-0/main: ETCD_ADVERTISE_CLIENT_URLS; member worker-0 held a connection") {
			t.Fatalf("bound by %q", rec.BoundBy)
		}
	}
}

// A restore into another namespace admits the members that start cold
// there as left out, and restores the rest into the slots For gives.
func TestRestoreElsewhereStartsDependentMembersCold(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	b.rec.Namespace = "sr-src"
	etcdKey := ""
	for _, s := range b.rec.Slots {
		if s.Name == "etcd" {
			etcdKey = s.ControllerKey()
		}
	}
	b.rec.ColdElsewhere = []LeftOutMember{{Pod: "etcd-0", Controller: etcdKey, Why: "main: MY_POD_NAMESPACE (downward API metadata.namespace)"}}
	view, ok, why := b.rec.For("sr-new")
	if !ok || len(view.Slots) != 2 {
		t.Fatalf("%v %s %s", ok, why, DescribeSlots(view.Slots))
	}
	// The group checkpoint was of every member: its restore checks the
	// members restored against that size, not the slots restored.
	if view.GroupSize != 3 {
		t.Fatalf("group size %d, want the 3 members the capture dumped", view.GroupSize)
	}
	// ... and checks that it restores every GPU rank of it: only the
	// members without GPU state start cold.
	if view.GroupRanks != 2 {
		t.Fatalf("group ranks %d, want the 2 GPU workers the capture dumped", view.GroupRanks)
	}
	for _, p := range shapes[0].pods("sr-new", "9") {
		sub := submitted(p, "sr-new")
		a, err := b.s.Admit(context.Background(), sub, view, *pods)
		if err != nil {
			t.Fatal(err)
		}
		if p.Name == "etcd-0" {
			if a.Restore || !strings.Contains(a.Reason, "left out of the capture") || !strings.Contains(a.Reason, "starts cold outside it") {
				t.Fatalf("etcd: %+v", a)
			}
			*pods = append(*pods, *sub) // started cold: no slot
			continue
		}
		if !a.Restore {
			t.Fatalf("%s: %+v", p.Name, a)
		}
		*pods = append(*pods, admittedIn(sub, b.rec.Key, a, p.Name))
	}
	out, detail, err := d.Drive(context.Background(), "sr-new", view)
	if err != nil || out != OutcomeRestored {
		t.Fatalf("%s %s %v", out, detail, err)
	}
	if len(eng.restored) != 1 || len(eng.restored[0]) != 2 {
		t.Fatalf("restored %v", eng.restored)
	}
	// Into the captured namespace, every member restores.
	if own, ok, _ := b.rec.For("sr-src"); !ok || len(own.Slots) != 3 || own.GroupSize != 0 || own.GroupRanks != 0 {
		t.Fatalf("own namespace %s", DescribeSlots(own.Slots))
	}
}

// edgeFrontendBed is the Grove shape with its frontend as the edge and
// reading its namespace (a candidate to start cold elsewhere).
func edgeFrontendBed(t *testing.T) *captureBed {
	t.Helper()
	b := newCaptureBed(t, shapes[1], "sr-a")
	b.cap.Config.EdgeServiceSelector = "nvsnap-test/edge=true"
	b.eng.svcs = []corev1.Service{{ObjectMeta: metav1.ObjectMeta{Name: "frontend", Labels: map[string]string{"nvsnap-test/edge": "true"}},
		Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "frontend"}, ClusterIP: "172.20.0.10"}}}
	fe := podNamed(b, "dsv-0-frontend")
	fe.Spec.Containers[0].Env = append(fe.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"))
	fe.Annotations[FingerprintAnnotation] = Fingerprint(&fe.Spec, fe.Namespace)
	return b
}

// Whether a member is the client of one that would start cold elsewhere
// is read with the edge held (after MarkCapturing), from two samples: a
// connection in only one of them (a request's short dial-back to the
// frontend) is not a client; one in both is.
func TestClientSamplingIsHeldAndCountsOnlyLastingConnections(t *testing.T) {
	for _, tc := range []struct {
		name    string
		samples func(c Conn) [][]Conn
		bound   bool
	}{
		{name: "in one sample", samples: func(c Conn) [][]Conn { return [][]Conn{{c}, nil} }},
		{name: "in the second only", samples: func(c Conn) [][]Conn { return [][]Conn{nil, {c}} }},
		{name: "in both", samples: func(c Conn) [][]Conn { return [][]Conn{{c}, {c}} }, bound: true},
		{name: "in both, another local port", samples: func(c Conn) [][]Conn {
			d := c
			d.Local = "10.0.1.1:40001"
			return [][]Conn{{c}, {d}}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := edgeFrontendBed(t)
			fe, pf := podNamed(b, "dsv-0-frontend"), podNamed(b, "dsv-0-prefill")
			b.eng.inbound[pf.Name] = tc.samples(Conn{Local: "10.0.1.1:40000", Remote: fe.Status.PodIP + ":8000"})
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureCaptured {
				t.Fatalf("%+v", res)
			}
			rec := b.eng.records[res.Key]
			if (rec.BoundNamespace != "") != tc.bound || (len(rec.ColdElsewhere) == 1) == tc.bound {
				t.Fatalf("bound %q (%s) cold %+v", rec.BoundNamespace, rec.BoundBy, rec.ColdElsewhere)
			}
			for _, n := range b.eng.unmarkedSamples {
				if n == pf.Name {
					t.Fatalf("a member was sampled before the edge was held: %v", b.eng.unmarkedSamples)
				}
			}
			if b.eng.sampled[pf.Name] != 2 {
				t.Fatalf("prefill sampled %d times", b.eng.sampled[pf.Name])
			}
		})
	}
}

// A sample that cannot be read refuses the attempt, transiently: it is
// waited out and tried again, never recorded as bound.
func TestClientSamplingFailureIsTriedAgain(t *testing.T) {
	for _, err := range []error{fmt.Errorf("dial: %w", ErrAgentUnreachable), errors.New("boom")} {
		b := edgeFrontendBed(t)
		b.eng.inboundErrFor = map[string]error{podNamed(b, "dsv-0-prefill").Name: err}
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome == CaptureCaptured || len(b.eng.records) != 0 || len(b.eng.checkpoints) != 0 || res.Refusal == nil ||
			res.Refusal.Class() != Transient || !strings.Contains(res.Detail, "client of a member that depends on its namespace") {
			t.Fatalf("%v: %+v records %v", err, res, b.eng.records)
		}
		if b.eng.unmarks == 0 {
			t.Fatal("the edge was left marked as being captured")
		}
		// Not claimed: the attempt does not count against the
		// configuration's captures.
		if b.eng.claims != 0 {
			t.Fatalf("claimed %d times", b.eng.claims)
		}
	}
}

// MAJOR 2 (re-review): what the members reference is read before the edge
// is held or the record claimed. A read that fails (a throttle, a
// timeout) is a transient refusal, tried again: never a member recorded
// as depending on its namespace in a way that cannot be told, which
// would bind the capture for good. An absent ConfigMap is not an error.
func TestUnreadableReferenceIsTriedAgainNotBound(t *testing.T) {
	b := newCaptureBed(t, shapes[1], "sr-a")
	p := podNamed(b, "dsv-0-prefill")
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, nsFieldRef("POD_NAMESPACE"), cmKeyRef("X", "throttled", "x", false))
	p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, p.Namespace)
	b.eng.registrations = map[string]string{p.Name: `{"podIP":"10.0.0.1","objects":[]}`}
	b.cap.ReadRef = readTestRefs
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome == CaptureCaptured || len(b.eng.records) != 0 || res.Refusal == nil || res.Refusal.Class() != Transient ||
		!strings.Contains(res.Detail, "ConfigMap throttled it references cannot be read now") {
		t.Fatalf("%+v records %v", res, b.eng.records)
	}
	if b.eng.marks != 0 || b.eng.claims != 0 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("held %d, claimed %d, checkpointed %v before the references were read", b.eng.marks, b.eng.claims, b.eng.checkpoints)
	}
}

// MINOR 3 (re-review): one sweep reads the members at once, within
// SampleDeadline; a sweep past it is a transient refusal, so the edge is
// not held for a slow agent.
func TestClientSamplingSweepIsParallelAndBounded(t *testing.T) {
	b := edgeFrontendBed(t)
	b.cap.SampleDeadline = 400 * time.Millisecond
	b.eng.inboundDelay = map[string]time.Duration{}
	for _, p := range b.eng.pods {
		b.eng.inboundDelay[p.Name] = 150 * time.Millisecond
	}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
		t.Fatalf("members read one after another: %+v", res)
	}
	b = edgeFrontendBed(t)
	b.cap.SampleDeadline = 50 * time.Millisecond
	b.eng.inboundDelay = map[string]time.Duration{podNamed(b, "dsv-0-prefill").Name: time.Minute}
	t0 := time.Now()
	res := b.cap.Attempt(context.Background(), "sr-a")
	if time.Since(t0) > 10*time.Second || res.Refusal == nil || res.Refusal.Reason != ReasonAgentsUnsettled || !strings.Contains(res.Detail, "not read within") {
		t.Fatalf("%+v after %s", res, time.Since(t0))
	}
	if b.eng.unmarks == 0 || b.eng.claims != 0 {
		t.Fatalf("unmarked %d claimed %d", b.eng.unmarks, b.eng.claims)
	}
}

// MINOR 1 (third review): only the dumped container's references are
// read, at once and each within RefTimeout. A Forbidden one leaves that
// member unknown (here the GPU worker binds the capture) instead of
// refusing the namespace for ever; one of an init or another container
// is not read at all; a read past its time is transient.
func TestReferenceReadsAreTheDumpedContainersAndBounded(t *testing.T) {
	setup := func(t *testing.T, mod func(p *corev1.Pod)) *captureBed {
		b := newCaptureBed(t, shapes[1], "sr-a")
		p := podNamed(b, "dsv-0-prefill")
		mod(p)
		p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, p.Namespace)
		b.cap.ReadRef = readTestRefs
		return b
	}
	t.Run("Forbidden: unknown, captured and bound", func(t *testing.T) {
		b := setup(t, func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("X", "broken", "x", false))
		})
		res := b.cap.Attempt(context.Background(), "sr-a")
		rec := b.eng.records[res.Key]
		if res.Outcome != CaptureCaptured || !strings.Contains(rec.BoundBy, "ConfigMap broken cannot be read") {
			t.Fatalf("%+v bound %q by %q", res, rec.BoundNamespace, rec.BoundBy)
		}
	})
	t.Run("an init container's and another container's are not read", func(t *testing.T) {
		b := setup(t, func(p *corev1.Pod) {
			p.Spec.InitContainers = []corev1.Container{{Name: "init", Env: []corev1.EnvVar{cmKeyRef("X", "throttled", "x", false)}}}
			p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "sidecar", Env: []corev1.EnvVar{cmKeyRef("Y", "throttled", "y", false)}})
			for _, cs := range p.Status.ContainerStatuses {
				if cs.Name == "main" {
					cs.Name = "sidecar"
					p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, cs)
					break
				}
			}
		})
		b.eng.preflightContainers = map[string]string{podNamed(b, "dsv-0-prefill").Name: "main"}
		if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
			t.Fatalf("%+v", res)
		}
	})
	t.Run("a read past its time is transient, and reads run at once", func(t *testing.T) {
		b := setup(t, func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("A", "slow-a", "x", true), cmKeyRef("B", "slow-b", "x", true))
		})
		b.cap.RefTimeout, b.cap.RefDeadline = 300*time.Millisecond, time.Second
		b.cap.ReadRef = func(ctx context.Context, _, _ string) (Ref, error) {
			select {
			case <-time.After(200 * time.Millisecond):
				return Ref{}, nil
			case <-ctx.Done():
				return Ref{}, ctx.Err()
			}
		}
		b.cap.RefDeadline = 300 * time.Millisecond
		if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
			t.Fatalf("two 200 ms reads within a 300 ms deadline, read one after another: %+v", res)
		}
		b = setup(t, func(p *corev1.Pod) {
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, cmKeyRef("A", "hangs", "x", false))
		})
		b.cap.RefTimeout = 50 * time.Millisecond
		b.cap.ReadRef = func(ctx context.Context, _, _ string) (Ref, error) {
			<-ctx.Done()
			return Ref{}, ctx.Err()
		}
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Refusal == nil || res.Refusal.Class() != Transient || b.eng.marks != 0 || b.eng.claims != 0 {
			t.Fatalf("%+v marks %d claims %d", res, b.eng.marks, b.eng.claims)
		}
	})
}

// MAJOR (third review): a registration that cannot be read now is a
// transient refusal before the edge is held or the record claimed; one
// that can never be kept is structural. A read one is what the record
// keeps, whatever the Checkpoint results say.
func TestRegistrationsAreReadBeforeTheHold(t *testing.T) {
	for _, tc := range []struct {
		name  string
		r     *Refusal
		class Class
	}{
		{"cannot be read now", refuse(ReasonMemberChanged, "list DynamoWorkerMetadata: timeout"), Transient},
		{"can never be kept", refuse(ReasonNoRegistration, "no readiness probe"), Structural},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[1], "sr-a")
			b.cap.Registrations = func(context.Context, *Plan) ([]string, *Refusal) { return nil, tc.r }
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Refusal == nil || res.Refusal.Class() != tc.class || b.eng.marks != 0 || b.eng.claims != 0 || len(b.eng.checkpoints) != 0 {
				t.Fatalf("%+v marks %d claims %d", res, b.eng.marks, b.eng.claims)
			}
		})
	}
	b := newCaptureBed(t, shapes[1], "sr-a")
	b.eng.registrations = map[string]string{podNamed(b, "dsv-0-prefill").Name: "stale"}
	var plan *Plan
	b.cap.Registrations = func(_ context.Context, p *Plan) ([]string, *Refusal) {
		plan = p
		out := make([]string, len(p.Members))
		for i, m := range p.Members {
			if strings.Contains(m.Pod.Name, "prefill") {
				out[i] = "read"
			}
		}
		return out, nil
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	rec := b.eng.records[res.Key]
	if res.Outcome != CaptureCaptured || plan == nil || rec.Registrations[slotOf(t, rec, "prefill")] != "read" {
		t.Fatalf("%+v registrations %q", res, rec.Registrations)
	}
}

// Item 2 (final review): references are read for the container the
// preflight said the dump saves. A dump of another container was not
// judged on what it reads: the attempt is refused, transient
// (member-changed), and nothing is committed, rather than bound on a
// reference "not read".
func TestDumpOfAnotherContainerIsTriedAgain(t *testing.T) {
	b := newCaptureBed(t, shapes[1], "sr-a")
	p := podNamed(b, "dsv-0-prefill")
	p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "other", Env: []corev1.EnvVar{cmKeyRef("X", "plain", "x", false)}})
	for _, cs := range p.Status.ContainerStatuses {
		if cs.Name == "main" {
			cs.Name = "other"
			p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, cs)
			break
		}
	}
	p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, p.Namespace)
	b.cap.ReadRef = readTestRefs
	b.eng.preflightContainers = map[string]string{p.Name: "main"}
	b.eng.dumped = map[string]string{p.Name: "other"}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome == CaptureCaptured || res.Refusal == nil || res.Refusal.Reason != ReasonMemberChanged || res.Refusal.Class() != Transient ||
		len(b.eng.records) != 0 || !strings.Contains(res.Detail, `the dump saved container "other", not "main"`) {
		t.Fatalf("%+v records %v", res, b.eng.records)
	}
}

// A dump that saved another container than the preflight judged is not
// used; the dump itself succeeded and stopped the members. Nothing
// restores them, so none is deleted: do no harm.
func TestDumpOfAnotherContainerDeletesNoMember(t *testing.T) {
	b := newCaptureBed(t, shapes[1], "sr-a")
	p := podNamed(b, "dsv-0-prefill")
	p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "other", Env: []corev1.EnvVar{cmKeyRef("X", "plain", "x", false)}})
	for _, cs := range p.Status.ContainerStatuses {
		if cs.Name == "main" {
			cs.Name = "other"
			p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, cs)
			break
		}
	}
	p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, p.Namespace)
	b.cap.ReadRef = readTestRefs
	b.eng.preflightContainers = map[string]string{p.Name: "main"}
	b.eng.dumped = map[string]string{p.Name: "other"}
	b.eng.ckStoppedOK = true
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome == CaptureCaptured || res.Refusal == nil || res.Refusal.Reason != ReasonMemberChanged {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.deleted) != 0 {
		t.Fatalf("members deleted with no restore of them: %v", b.eng.deleted)
	}
	if len(b.eng.released) == 0 {
		t.Fatalf("edge not released into service: %+v", res)
	}
}

// The fingerprint leaves the namespace out of a dumped container's args,
// but its restore does not: a GPU worker whose args name its namespace
// has the same fingerprint in another namespace, and its capture is bound
// to its own, so nothing restores it there with the old name.
func TestNamespaceInDumpedArgsStillBindsTheCapture(t *testing.T) {
	pod := func(ns string) *corev1.Pod {
		p := newPod(ns, "w-0", ownedBy("apps/v1", "StatefulSet", "w"), gpu(8), label("apps.kubernetes.io/pod-index", "0"))
		p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--etcd=etcd."+ns+".svc:2379")
		p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, ns)
		return p
	}
	src, dst := pod("sr-a"), pod("sr-b")
	if src.Annotations[FingerprintAnnotation] != dst.Annotations[FingerprintAnnotation] {
		t.Fatal("the namespace in args changed the fingerprint")
	}
	c := DefaultConfig()
	s, err := c.SlotOf(src)
	if err != nil {
		t.Fatal(err)
	}
	rec := Record{Key: "ns2-x", State: StateComplete, Scope: "s", Slots: []Slot{s}, Checkpoints: []string{"c"}, GPU: []bool{true},
		Controllers: map[string]int{s.ControllerKey(): 1}}
	DecideNamespace(&rec, []Member{{Pod: src, Slot: s, GPU: true}}, "sr-a", []MemberResult{{CheckpointID: "c", Container: "main"}}, nil, nil)
	if rec.BoundNamespace != "sr-a" || !strings.Contains(rec.BoundBy, "args") {
		t.Fatalf("bound %q by %q: a worker naming its namespace in args must bind the capture", rec.BoundNamespace, rec.BoundBy)
	}
	if ok, _ := rec.Restorable("sr-b"); ok {
		t.Fatal("restorable into another namespace")
	}
	if _, ok, _ := rec.For("sr-b"); ok {
		t.Fatal("a view for another namespace")
	}
	if ok, why := rec.Restorable("sr-a"); !ok {
		t.Fatalf("not restorable in its own namespace: %s", why)
	}
}
