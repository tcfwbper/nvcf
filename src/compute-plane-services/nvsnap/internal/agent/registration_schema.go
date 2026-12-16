// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The schema of a Dynamo worker's Kubernetes registration
// (DynamoWorkerMetadata spec), the one source of truth for what a restore
// may publish of it.
//
// Every restore (in the capture's namespace, into another, and the
// namespace restore) moves a captured registration to its restored pod
// leaf by leaf, by the leaf's kind in registrationSchema:
//
//   - addr: where a peer connects. Parsed strictly as
//     [scheme://]host:port[/path]; the host must be one of the captured
//     pod's own addresses or names (podIdentity), and is rewritten to the
//     restored pod's. Anything else refuses the restore.
//   - file: a model card file's location: an http(s) URL is an addr; an
//     absolute filesystem path or an hf:// URL is copied as data.
//   - host: an addr that may also be a bare host, an address or a DNS
//     name with no port (the bootstrap host a decode worker reaches an
//     SGLang prefill worker at); the same host rule.
//   - dynns: the Dynamo namespace. Copied unchanged; a value that holds the
//     captured pod's Kubernetes namespace refuses a restore into another
//     namespace: the restored process answers under it there. Capture
//     keeps such a pod only for the identity restore
//     (identityBlocksCapture), which restores into the capture's namespace
//     alone (identityBeforeRestore), where the value still holds.
//   - data: names, numbers, checksums, flags. Copied unchanged, never read.
//
// A leaf the schema does not list refuses the restore with
// REGISTRATION_SCHEMA_UNKNOWN naming it: it could hold the captured pod's
// address. A capture keeps such a registration but records it as not
// restorable (rankRegistrations.Unrestorable). The schema lists every
// serde field reachable from Dynamo's DiscoveryMetadata (dynamo
// lib/runtime/src/discovery/metadata.rs:38): DiscoveryInstance
// (mod.rs:714), the ModelDeploymentCard a worker writes as card_json
// (lib/llm/src/model_card.rs:977), its ModelRuntimeConfig with the
// runtime_data keys the engines set, and EventTransport. Each is in
// testdata/dynamo_registration_fields.json with its Dynamo source line,
// at the commit that file names. A null may stand at any listed object or
// map position. When Dynamo adds a field, restores of that build start
// cold until the field is listed here.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/netip"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
	corev1 "k8s.io/api/core/v1"
)

// leafKind is what a registration leaf holds (registrationSchema).
type leafKind int

const (
	leafData leafKind = iota
	leafAddr
	leafDynns
	// leafHost is an addr whose value may be the host alone, without a
	// port (an SGLang prefill worker's bootstrap host).
	leafHost
	// leafFile is a model card file's location (a CheckedFile's path):
	// an http(s) URL is an addr; an absolute filesystem path or an hf://
	// URL is data; anything else refuses.
	leafFile
	// leafEmbeddedAddr is an addr behind a fixed prefix
	// (embeddedAddrPrefix): only the address part is moved, the prefix is
	// kept; a value without the prefix refuses.
	leafEmbeddedAddr
	// leafHostTag is <host>:<tag>, the host one of the pod's own names or
	// addresses, the tag a number that is not a port (a process ID): the
	// host is moved, the tag kept.
	leafHostTag
	// leafOwnName is a value a worker's deployment sets, by Dynamo's
	// documented recipe to the pod's own name: that name is moved as the
	// pod's hostname is; any other value is data.
	leafOwnName
	// leafService is an address of another service: one that names a
	// service in the captured pod's namespace
	// (<service>.<namespace>.svc[.<domain>]) names it in the restored
	// pod's; one of the captured pod's own is moved as an addr; any other
	// is copied.
	leafService
	// leafPlacement is a value Dynamo builds from the pod's own labels,
	// which carry its node's placement: a runtime_config's
	// topology_domains (one file per domain under DYN_TOPOLOGY_MOUNT_PATH,
	// a downward API projection of the pod's labels; dynamo
	// components/src/dynamo/common/utils/topology.py:62-91,
	// deploy/operator/internal/dynamo/component_worker.go:148-173) and
	// the dynamo.topology/<domain>=<value> taints built from them
	// (runtime_config.rs:838-852). The restored process keeps the
	// captured placement in memory, so a restore never rewrites them: it
	// copies them only when the restored pod's labels give exactly the
	// captured domains, and refuses otherwise (checkPlacement).
	leafPlacement
)

// embeddedAddrPrefix is the prefix of each leafEmbeddedAddr.
var embeddedAddrPrefix = map[string]string{
	// dist_init:<resolved dist_init_addr as tcp://ip:port> (dynamo
	// components/src/dynamo/sglang/_disagg.py:143, and
	// lib/sidecar/sglang/src/client.rs:204 alike).
	"data/model_cards/*/card_json/runtime_config/runtime_data/sglang_worker_group_id": "dist_init:",
}

// errRegistrationSourceNamespace refuses a restore into another namespace
// whose registration holds, in a leaf that no kind rewrites, a service
// name in the captured pod's namespace: the restored record would point
// the target namespace's workers at the source's service.
var errRegistrationSourceNamespace = errors.New("REGISTRATION_SOURCE_NAMESPACE_SERVICE")

// errRegistrationCapturedPod refuses a restore whose registration holds,
// in a service leaf, the address of a pod of the captured namespace that
// the group's map does not move (a companion's, outside the restored
// group): copied, the restored worker would advertise the captured pod,
// gone in place and the source namespace's across namespaces. The pod
// starts cold.
var errRegistrationCapturedPod = errors.New("REGISTRATION_CAPTURED_POD_ADDRESS")

// errRegistrationSchemaUnknown refuses a restore whose registration has a
// leaf registrationSchema does not list.
var errRegistrationSchemaUnknown = errors.New("REGISTRATION_SCHEMA_UNKNOWN")

// errRegistrationPlacementChanged refuses a restore whose registration
// carries topology domains that the restored pod's labels do not give
// exactly (checkPlacement): the restored process keeps the captured
// placement, so neither copying it nor rewriting it would be true. The
// pod starts cold, as Dynamo's worker would start there.
var errRegistrationPlacementChanged = errors.New("REGISTRATION_PLACEMENT_CHANGED")

// registrationMaps are the maps of a DynamoWorkerMetadata spec's data,
// each keyed by the path of the instance it holds (dynamo
// lib/runtime/src/discovery/metadata.rs:41-50 DiscoveryMetadata). A key
// names the Dynamo namespace (leafDynns); in a schema path it is "*".
var registrationMaps = map[string]bool{"endpoints": true, "model_cards": true, "event_channels": true, "event_sources": true}

// The schema lists every serde field reachable from Dynamo's
// DiscoveryMetadata at the commit testdata/dynamo_registration_fields.json
// names, with the Dynamo source line of each: that fixture is the
// reference, and TestRegistrationSchema_CoversEveryDynamoField holds the
// schema to it, both ways. Its paths: keys from the spec's root joined by
// "/", a map's own keys (registrationMapPositions) as "*", an array's
// elements as "[]" after its key.

// checkedFile lists the leaves of a CheckedFile at prefix (dynamo
// lib/llm/src/common/checked_file.rs:20-26): path, Either<PathBuf, Url>
// (written at :167-169), is a leafFile.
func checkedFile(prefix string) map[string]leafKind {
	return map[string]leafKind{prefix + "/path": leafFile, prefix + "/checksum": leafData, prefix + "/size": leafData}
}

// endpointID lists the leaves of an EndpointId at prefix (dynamo
// lib/runtime/src/protocols.rs:42-46).
func endpointID(prefix string) map[string]leafKind {
	return map[string]leafKind{prefix + "/namespace": leafDynns, prefix + "/component": leafData, prefix + "/name": leafData}
}

// eventScope lists the leaves of an EventScope at prefix (dynamo
// lib/runtime/src/discovery/mod.rs:249-261), tagged by kind.
func eventScope(prefix string) map[string]leafKind {
	s := map[string]leafKind{prefix + "/kind": leafData, prefix + "/name": leafDynns, prefix + "/namespace": leafDynns, prefix + "/component": leafData}
	for k, v := range endpointID(prefix + "/endpoint") {
		s[k] = v
	}
	return s
}

// instanceLeaves lists the leaves of a component::Instance at prefix
// (dynamo lib/runtime/src/component.rs:111-123).
func instanceLeaves(prefix string) map[string]leafKind {
	return map[string]leafKind{
		prefix + "/component": leafData, prefix + "/endpoint": leafData, prefix + "/namespace": leafDynns,
		prefix + "/instance_id": leafData, prefix + "/device_type": leafData, prefix + "/request_plane_codec": leafData,
		// TransportType (component.rs:77-83): Tcp is the request plane
		// address the worker serves at; Nats (nats_tcp) is a NATS subject,
		// <Dynamo namespace>_<component>.<endpoint>-<instance>
		// (lib/runtime/src/transports/nats.rs:1145).
		prefix + "/transport/tcp": leafAddr, prefix + "/transport/nats_tcp": leafDynns,
	}
}

// registrationMapPositions are the objects whose keys are names, not
// fields: Dynamo's four registration maps, and the maps of names inside a
// model card. A key there is "*" in a schema path.
var registrationMapPositions = func() map[string]bool {
	m := map[string]bool{}
	for k := range registrationMaps {
		m["data/"+k] = true
	}
	card := "data/model_cards/*/card_json/"
	for _, p := range []string{
		"tensor_model_config/inputs[]/parameters", "tensor_model_config/outputs[]/parameters",
		"indexer_identity/semantics", "indexer_identity/routing_scope",
		"runtime_config/topology_domains",
		"runtime_config/runtime_data/router_hint_source_control_endpoints",
		"runtime_config/runtime_data/trtllm_node/source_owners",
	} {
		m[card+p] = true
	}
	return m
}()

// registrationDataTrees are the values copied whole as data: a model
// card's user_data (model_card.rs:1072), JSON the user defines, and the
// SGLang preprocessing a video processor contract carries
// (lib/llm/src/preprocessor/mm_routing/mod.rs:66).
var registrationDataTrees = []string{
	"data/model_cards/*/card_json/user_data",
	"data/model_cards/*/card_json/runtime_config/runtime_data/vllm_qwen_video_processor_contract/sglang_preprocess",
}

// registrationSchema is every leaf a restore may publish, by its path.
var registrationSchema = func() map[string]leafKind {
	s := map[string]leafKind{}
	add := func(m map[string]leafKind) {
		for k, v := range m {
			s[k] = v
		}
	}
	data := func(prefix string, keys ...string) {
		for _, k := range keys {
			s[prefix+k] = leafData
		}
	}
	for k := range registrationMaps {
		// DiscoveryInstance's tag (mod.rs:713).
		s["data/"+k+"/*/type"] = leafData
	}
	// DiscoveryInstance::Endpoint (mod.rs:716).
	add(instanceLeaves("data/endpoints/*"))
	// DiscoveryInstance::EventChannel (mod.rs:730-737) and its
	// EventTransport (mod.rs:147-166): Zmq's endpoint is where the worker
	// publishes, an addr; Nats's subject prefix names the Dynamo namespace;
	// ZmqBroker's endpoints are a broker's, another service's, data.
	add(eventScope("data/event_channels/*/scope"))
	data("data/event_channels/*/", "topic", "instance_id", "transport/kind")
	s["data/event_channels/*/transport/config/xsub_endpoints[]"] = leafService
	s["data/event_channels/*/transport/config/xpub_endpoints[]"] = leafService
	s["data/event_channels/*/transport/config/endpoint"] = leafAddr
	s["data/event_channels/*/transport/config/subject_prefix"] = leafDynns
	// Not in EventChannel at that commit: the Dynamo builds of the corpus
	// wrote the channel's namespace and component beside its scope, and
	// newer readers ignore them.
	s["data/event_channels/*/namespace"] = leafDynns
	s["data/event_channels/*/component"] = leafData
	// DiscoveryInstance::EventSource (mod.rs:739-744); its metadata is the
	// KV publisher's KvEventSource (lib/llm/src/discovery/
	// kv_source_membership.rs:40-46, written by lib/llm/src/kv_router/
	// publisher/mod.rs:443), the only event source a worker advertises.
	add(eventScope("data/event_sources/*/scope"))
	data("data/event_sources/*/", "topic", "publisher_id", "metadata/publisher_id", "metadata/worker/worker_id", "metadata/worker/dp_rank")
	add(endpointID("data/event_sources/*/metadata/kv_state_endpoint"))
	add(instanceLeaves("data/event_sources/*/metadata/recovery_target"))
	// DiscoveryInstance::Model (mod.rs:717-728).
	s["data/model_cards/*/namespace"] = leafDynns
	data("data/model_cards/*/", "component", "endpoint", "instance_id", "model_suffix")

	// Its card_json, a ModelDeploymentCard (lib/llm/src/model_card.rs:977-1120).
	card := "data/model_cards/*/card_json/"
	data(card, "display_name", "slug", "source_path", "architectural_max_context_length", "context_length",
		"kv_cache_block_size", "migration_limit", "model_type", "model_input", "worker_type", "needs[][]",
		"aliases[]", "prompt_context[]", "lora/name", "lora/max_gpu_lora_count")
	// Its CheckedFiles: model_info (model_card.rs:381), tokenizer (407),
	// prompt_formatter and chat_template_file (450-461),
	// gen_config (506), extra_files.
	add(checkedFile(card + "model_info/hf_config_json"))
	add(checkedFile(card + "tokenizer/hf_tokenizer_json"))
	add(checkedFile(card + "tokenizer/tiktoken_model"))
	add(checkedFile(card + "gen_config/hf_generation_config_json"))
	add(checkedFile(card + "extra_files[]"))
	for _, pf := range []string{"prompt_formatter", "chat_template_file"} {
		add(checkedFile(card + pf + "/hf_tokenizer_config_json"))
		for _, v := range []string{"hf_chat_template", "hf_chat_template_jinja", "hf_chat_template_json"} {
			add(checkedFile(card + pf + "/" + v + "/file"))
			s[card+pf+"/"+v+"/is_custom"] = leafData
		}
	}
	// TensorModelConfig (lib/llm/src/protocols/tensor.rs:126-148).
	data(card+"tensor_model_config/", "name", "triton_model_config[]")
	for _, io := range []string{"inputs[]/", "outputs[]/"} {
		data(card+"tensor_model_config/"+io, "name", "data_type", "shape[]",
			"parameters/*/bool", "parameters/*/int64", "parameters/*/string", "parameters/*/double", "parameters/*/uint64")
	}
	// MediaDecoder and MediaFetcher (lib/llm/src/preprocessor/media/
	// decoders.rs:52, decoders/image.rs:42-95, decoders/video.rs:27-59,
	// loader.rs:175-194): allowed_media_domains is an allowlist, data.
	data(card+"media_decoder/", "image/limits/max_image_width", "image/limits/max_image_height", "image/limits/max_alloc",
		"video/limits/max_alloc", "video/fps", "video/max_frames", "video/num_frames", "video/strict")
	data(card+"media_fetcher/", "user_agent", "allow_direct_ip", "allow_direct_port", "allow_private_ips",
		"allowed_media_domains[]", "timeout/secs", "timeout/nanos")
	// RouterConfig (lib/llm/src/entrypoint.rs:46-58), its KvRouterConfig
	// (lib/kv-router/src/scheduling/config.rs:798-933, and the names its
	// deserializer KvRouterConfigSerde also reads, :697-742) and
	// LoadThresholdConfig (lib/llm/src/discovery/worker_monitor.rs:96-110).
	data(card+"router_config/", "router_mode", "enforce_disagg", "session_affinity_ttl_secs", "session_affinity_mode",
		"load_threshold_config/active_decode_blocks_threshold", "load_threshold_config/active_prefill_tokens_threshold",
		"load_threshold_config/active_prefill_tokens_threshold_frac")
	data(card+"router_config/kv_router_config/", "overlap_score_credit", "overlap_score_credit_decay", "prefill_load_scale",
		"decode_active_request_weight", "host_cache_hit_weight", "disk_cache_hit_weight", "router_temperature", "use_kv_events",
		"router_replica_sync", "router_track_active_blocks", "router_track_output_blocks", "router_assume_kv_reuse",
		"router_track_prefill_tokens", "router_tracking_hash", "router_tracking_key_file", "router_tracking_key_id",
		"router_prefill_load_model", "router_ttl_secs", "router_queue_threshold", "router_policy_config", "router_event_threads",
		"skip_initial_worker_wait", "router_queue_policy", "use_remote_indexer", "serve_indexer", "enable_session_prefix_index",
		"shared_cache_multiplier", "shared_cache_type", "router_predicted_ttl_secs", "conditional_disagg_enabled",
		"conditional_disagg_policy", "conditional_disagg_eff_isl_threshold", "conditional_disagg_eff_isl_ratio_threshold",
		"conditional_disagg_prefill_busy_threshold", "conditional_disagg_decode_busy_threshold",
		"overlap_score_weight", "durable_kv_events", "router_snapshot_threshold", "router_reset_states")
	// IndexerIdentitySpec (lib/kv-router/src/identity.rs:355-389).
	data(card+"indexer_identity/", "semantics/*", "routing_scope/*")

	// ModelRuntimeConfig (lib/llm/src/local_model/runtime_config.rs:266-418).
	rc := card + "runtime_config/"
	data(rc, "context_length", "total_kv_blocks", "max_num_seqs", "max_num_batched_tokens", "tool_call_parser",
		"reasoning_parser", "tool_call_arguments_format", "tokenizer_backend", "tokenizer_fallback_enabled",
		"structural_tag_mode", "structural_tag_scope", "structural_tag_schema", "exclude_tools_when_tool_choice_none",
		"data_parallel_start_rank", "data_parallel_size", "enable_local_indexer", "kv_event_publishing_enabled",
		"kv_event_source_mode", "enable_eagle",
		"kv_transfer_domain", "kv_transfer_enforcement", "kv_transfer_preferred_weight", "max_gpu_lora_count",
		"structural_tag/scope", "structural_tag/schema", "structural_tag/allow_tool_calls_with_structured_output",
		"structural_tag/exclude_special_tokens", "structural_tag/reasoning_boundary", "structural_tag/tool_arguments_any_order",
		"disaggregated_endpoint/bootstrap_port")
	add(endpointID(rc + "kv_state_endpoint"))
	s[rc+"topology_domains/*"], s[rc+"taints[]"] = leafPlacement, leafPlacement
	// A prefill worker's DisaggregatedEndpoint (runtime_config.rs:237-243,
	// published by lib/backend-common/src/worker.rs:2185): where a decode
	// worker bootstraps the KV transfer from.
	s[rc+"disaggregated_endpoint/bootstrap_host"] = leafHost
	// DYN_STABLE_ROUTING_ID (runtime_config.rs:866), the pod's name by
	// Dynamo's recipe (runtime_config.rs:378-385: metadata.name).
	s[rc+"stable_routing_id"] = leafOwnName
	// runtime_data: what the workers' engines set (set_engine_specific,
	// runtime_config.rs:767), key by key. Every leaf a writer builds from
	// the pod's address or hostname is moved, whatever it is used for:
	// the KV routing hint's source control endpoints
	// (components/src/dynamo/vllm/kv_hints.py:160), the SGLang group ID
	// (dist_init:<leader's address>, sglang/_disagg.py:143) and gateway
	// engine (<hostname>:<pid>, sglang/gateway.py:217). The Mooncake KV
	// events endpoint (DYN_MOONCAKE_KV_EVENTS_ENDPOINT,
	// sglang/register.py:464) is the Mooncake master's, a service.
	rd := rc + "runtime_data/"
	s[rd+"router_hint_source_control_endpoints/*"] = leafAddr
	s[rd+"sglang_worker_group_id"] = leafEmbeddedAddr
	s[rd+"dynamo.sglang.gateway_engine"] = leafHostTag
	s[rd+"sglang_hicache_mooncake/kv_events_endpoint"] = leafService
	data(rd, "spec_decode/nextn", "spec_decode/source", "spec_decode/method",
		"tool_call_structural_tag_excludes_reasoning", "tool_call_structural_tag_reasoning_gate", "default_thinking_mode",
		"stream_interval", "vllm_inference_v1_generate", "vllm_enable_tower_connector_lora", "sglang_generate",
		"disagg_prefill_cancel_anytime_v1", "token_budget/combined_limit", "token_budget/reject_prompt_overflow",
		"token_budget/reject_total_overflow", "router_hint", "router_hint_worker_type",
		"vllm_qwen_video_processor_contract/placeholder_target", "vllm_qwen_video_processor_contract/resize_mode",
		"vllm_qwen_video_processor_contract/runless_boundary_hash", "vllm_nemotron_video_processor_contract/video_pruning_rate",
		"sglang_qwen_video_processor_contract/placeholder_target", "sglang_qwen_video_processor_contract/resize_mode",
		"sglang_qwen_video_processor_contract/runless_boundary_hash",
		"dynamo.sglang.gateway_workers",
		"native_offloading_capacity/total_tokens", "output_replay_consumer", "encoder_result_handoff",
		"lora_requires_registration", "grpc_service",
		"trtllm_node/version", "trtllm_node/engine_id", "trtllm_node/node_id", "trtllm_node/leader", "trtllm_node/node_count",
		"trtllm_node/kv_block_size", "trtllm_node/local_dp_ranks[]", "trtllm_node/source_owners/*",
		"sglang_sidecar_kv_events/block_size", "sglang_sidecar_kv_events/local_dp_ranks[]")
	for _, k := range []string{"image_factor", "video_min_pixels", "video_max_pixels", "video_total_pixels", "frame_factor", "fps", "min_frames", "max_frames"} {
		s[rd+"sglang_qwen_video_processor_contract/sglang_preprocess/"+k] = leafData
	}
	for _, k := range []string{"backend", "tenant_id", "page_size", "tp_size", "pp_size", "is_mla_model", "is_eagle", "tp_lcm_size",
		"should_split_heads", "extra_backend_tag", "key_prefix"} {
		s[rd+"sglang_hicache_mooncake/"+k] = leafData
	}
	return s
}()

// registrationObjects are the positions that hold an object or a map in a
// registration: every proper prefix of a listed path. A null there, as
// Kubernetes server-side apply writes an empty map back (dynamo
// lib/runtime/src/discovery/metadata.rs:14-33), carries nothing and is
// copied.
var registrationObjects = func() map[string]bool {
	m := map[string]bool{}
	for p := range registrationSchema {
		for i := 0; i < len(p); i++ {
			if p[i] == '/' {
				m[p[:i]] = true
			}
		}
	}
	for p := range registrationMapPositions {
		m[p] = true
	}
	return m
}()

// schemaLeaf is the kind of the leaf at schema path at: a listed leaf, or
// one inside a data tree (registrationDataTrees).
func schemaLeaf(at string) (leafKind, bool) {
	if k, ok := registrationSchema[at]; ok {
		return k, true
	}
	for _, t := range registrationDataTrees {
		if at == t || strings.HasPrefix(at, t+"/") || strings.HasPrefix(at, t+"[]") {
			return leafData, true
		}
	}
	return 0, false
}

// schemaNull reports whether a null may stand at schema path at: at a
// listed leaf, object or map, or inside a data tree.
func schemaNull(at string) bool {
	_, leaf := schemaLeaf(at)
	return leaf || registrationObjects[at]
}

// schemaPath is the schema path of the key k under path: a map's own key
// (registrationMapPositions) is "*".
func schemaPath(path []string, k string) []string {
	if registrationMapPositions[strings.Join(path, "/")] {
		k = "*"
	}
	return append(append([]string(nil), path...), k)
}

// moveRegistration returns spec (JSON) as the restored pod's (to), leaf by
// leaf by registrationSchema, from the captured pod's (from): addr leaves
// rewritten from from's host to to's, everything else copied. It fails
// when a leaf is not listed (errRegistrationSchemaUnknown), when an addr
// leaf does not name one of from's hosts or to has no match for it, and
// when a Dynamo namespace holds from's Kubernetes namespace and to is in
// another (checkDynns). A leaf the schema does not list is found before
// any other refusal, so its code is the one reported. Numbers are
// decoded exactly (instance IDs are integers of up to 64 bits) and
// returned as an unstructured object holds them.
func moveRegistration(spec json.RawMessage, from, to podIdentity) (map[string]any, error) {
	d := json.NewDecoder(bytes.NewReader(spec))
	d.UseNumber()
	var v map[string]any
	if err := d.Decode(&v); err != nil {
		return nil, fmt.Errorf("registration spec: %w", err)
	}
	if leaf := unknownLeaf(spec); leaf != "" {
		return nil, fmt.Errorf("%w: %s is not a registration field the restore knows (registrationSchema)", errRegistrationSchemaUnknown, leaf)
	}
	out, err := moveLeaves(v, nil, from, to)
	if err != nil {
		return nil, err
	}
	if err := checkPlacement(out.(map[string]any), to.Placement); err != nil {
		return nil, err
	}
	return out.(map[string]any), nil
}

// moveLeaves is moveRegistration below path. Maps are walked in key
// order, so the leaf a refusal names is always the same.
func moveLeaves(v any, path []string, from, to podIdentity) (any, error) {
	switch t := v.(type) {
	case map[string]any:
		keys := make([]string, 0, len(t))
		for k := range t {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			p := schemaPath(path, k)
			if len(path) == 2 && path[0] == "data" && registrationMaps[path[1]] {
				// The instance's path: names the Dynamo namespace.
				if err := checkDynns(k, strings.Join(p, "/")+" (key)", from, to); err != nil {
					return nil, err
				}
			}
			// A name in a map is copied: one naming a service of the
			// captured pod's namespace refuses, as a copied value does.
			if err := checkSourceService(k, strings.Join(p, "/")+" (key)", from, to); err != nil {
				return nil, err
			}
			e, err := moveLeaves(t[k], p, from, to)
			if err != nil {
				return nil, err
			}
			t[k] = e
		}
		return t, nil
	case []any:
		if len(path) == 0 {
			return nil, fmt.Errorf("%w: a registration spec that is a list", errRegistrationSchemaUnknown)
		}
		p := append(append([]string(nil), path[:len(path)-1]...), path[len(path)-1]+"[]")
		for i, e := range t {
			x, err := moveLeaves(e, p, from, to)
			if err != nil {
				return nil, err
			}
			t[i] = x
		}
		return t, nil
	}
	at := strings.Join(path, "/")
	if v == nil {
		if !schemaNull(at) {
			return nil, fmt.Errorf("%w: %s is not a registration field the restore knows (registrationSchema)", errRegistrationSchemaUnknown, at)
		}
		return nil, nil
	}
	kind, ok := schemaLeaf(at)
	if !ok {
		return nil, fmt.Errorf("%w: %s is not a registration field the restore knows (registrationSchema)", errRegistrationSchemaUnknown, at)
	}
	switch kind {
	case leafAddr:
		s, isString := v.(string)
		if !isString {
			return nil, fmt.Errorf("%s: an address that is not a string", at)
		}
		moved, err := moveAddr(s, from, to)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", at, err)
		}
		return moved, nil
	case leafHost:
		h, isString := v.(string)
		if !isString {
			return nil, fmt.Errorf("%s: a host that is not a string", at)
		}
		// The host alone, or host:port[/path] as an addr.
		e, err := moveEndpoint(h, shapeBareHost, from, to, refuseForeign)
		if errors.Is(err, errNotThisShape) {
			e, err = moveEndpoint(h, shapeAddr, from, to, refuseForeign)
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", at, err)
		}
		return e.String(), nil
	case leafFile:
		f, isString := v.(string)
		if !isString {
			return nil, fmt.Errorf("%s: a file location that is not a string", at)
		}
		moved, err := moveFile(f, from, to)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", at, err)
		}
		return moved, nil
	case leafEmbeddedAddr:
		e, isString := v.(string)
		prefix := embeddedAddrPrefix[at]
		if !isString || prefix == "" || !strings.HasPrefix(e, prefix) {
			return nil, fmt.Errorf("%s: %v is not %s<address>", at, v, prefix)
		}
		moved, err := moveAddr(strings.TrimPrefix(e, prefix), from, to)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", at, err)
		}
		return prefix + moved, nil
	case leafHostTag:
		s, isString := v.(string)
		if !isString {
			return nil, fmt.Errorf("%s: %v is not <host>:<tag>", at, v)
		}
		e, err := moveEndpoint(s, shapeHostTag, from, to, refuseForeign)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", at, err)
		}
		return e.String(), nil
	case leafOwnName:
		if n, isString := v.(string); isString {
			if moved, own, err := moveOwnName(n, from, to); own {
				if err != nil {
					return nil, fmt.Errorf("%s: %w", at, err)
				}
				return moved, nil
			}
		}
	case leafPlacement:
		if _, isString := v.(string); !isString {
			return nil, fmt.Errorf("%s: a placement value that is not a string", at)
		}
		// Checked as data here; copied only under checkPlacement.
	case leafService:
		if a, isString := v.(string); isString {
			moved, err := moveService(a, from, to)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", at, err)
			}
			return moved, nil
		}
	case leafDynns:
		if s, isString := v.(string); isString {
			if err := checkDynns(s, at, from, to); err != nil {
				return nil, err
			}
		}
	}
	if s, isString := v.(string); isString && kind != leafDynns {
		if err := checkSourceService(s, at, from, to); err != nil {
			return nil, err
		}
	}
	if n, isNumber := v.(json.Number); isNumber {
		// As an unstructured object holds numbers.
		if i, err := n.Int64(); err == nil {
			return i, nil
		}
		f, _ := n.Float64()
		return f, nil
	}
	return v, nil
}

// checkDynns refuses a Dynamo namespace s that holds the captured pod's
// Kubernetes namespace (webhook.NamesNamespace, the rule capture's
// ownInstanceBlocks applies to DYN_NAMESPACE) when the restore moves the
// pod to another namespace: the restored process answers under it, which
// the restored pod's frontend does not look under. In the capture's own
// namespace the value still holds, and is copied.
func checkDynns(s, at string, from, to podIdentity) error {
	if !strings.EqualFold(from.Namespace, to.Namespace) && webhook.NamesNamespace(s, from.Namespace) {
		return fmt.Errorf("%s: the Dynamo namespace %q names the captured pod's namespace %q", at, s, from.Namespace)
	}
	return nil
}

// checkSourceService refuses s, a leaf no kind rewrote (data, or a value
// of leafOwnName that is not the pod's name), when the restore moves the
// pod to another namespace and s names a service in the captured pod's
// namespace in any form a pod's resolver expands (sourceServiceAt, alone
// or in a URL): copied, the restored record would point at the source
// namespace's service.
func checkSourceService(s, at string, from, to podIdentity) error {
	if strings.EqualFold(from.Namespace, to.Namespace) || from.Namespace == "" {
		return nil
	}
	if _, ok := sourceServiceAt(s, from.Namespace); ok {
		return fmt.Errorf("%w: %s: %q names a service in the captured pod's namespace %q", errRegistrationSourceNamespace, at, s, from.Namespace)
	}
	return nil
}

// sourceServiceAt returns the index in s of ".<ns>" where s names a name
// of namespace ns, ok false when s has none. A pod's resolver expands a
// name through its search path (<its namespace>.svc.<domain>,
// svc.<domain>, <domain>), so every one of these names a service (or a
// pod of a headless service) in namespace ns: <name>.<ns>,
// <name>.<ns>.svc and <name>.<ns>.svc.<domain>, <name> being one or more
// DNS labels. Found as a whole host: ".<ns>" follows a label, and is the
// host's end (hostEnds: the end of s, a final ".", or any byte that
// cannot continue a DNS name) or is followed by ".svc" that is, or by
// ".svc." and a domain. A bare <name> is relative to the pod's own
// namespace and names none. ".<ns>" is the host's namespace label only
// (namespaceLabelAt): never inside an IP address, nor a label of the
// domain after another name's "svc". Without case.
func sourceServiceAt(s, ns string) (int, bool) {
	if ns == "" {
		return 0, false
	}
	l, needle := strings.ToLower(s), "."+strings.ToLower(ns)
	for off := 0; ; {
		i := strings.Index(l[off:], needle)
		if i < 0 {
			return 0, false
		}
		i += off
		rest := l[i+len(needle):]
		if i > 0 && isLabelByte(l[i-1]) && (hostEnds(rest) || strings.HasPrefix(rest, ".svc") && (hostEnds(rest[len(".svc"):]) || rest[len(".svc")] == '.')) && namespaceLabelAt(l, i) {
			return i, true
		}
		off = i + 1
	}
}

// namespaceLabelAt reports whether the label after the "." at i of l is
// the namespace label of its host: the host (the run of label bytes and
// dots around it) is no IP address and the label precedes its DNS
// suffix. The "svc" of that suffix follows at least two labels, the
// service and namespace. Either name can itself be "svc", as can the
// service of a headless pod (<pod>.svc.<namespace>.svc).
func namespaceLabelAt(l string, i int) bool {
	j, e := i, i+1
	for j > 0 && (isLabelByte(l[j-1]) || l[j-1] == '.') {
		j--
	}
	for e < len(l) && (isLabelByte(l[e]) || l[e] == '.') {
		e++
	}
	if _, err := netip.ParseAddr(strings.TrimSuffix(l[j:e], ".")); err == nil {
		return false
	}
	before := strings.Split(l[j:i], ".")
	if len(before) < 2 {
		return true
	}
	return !slices.Contains(before[2:], "svc") && strings.TrimSuffix(l[i+1:e], ".") != "svc"
}

// hostEnds reports whether rest, what follows a DNS label, ends the host:
// nothing, or a byte that cannot continue a DNS name (a port, a path, a
// query, a separator, white space, a bracket's close), after a fully
// qualified name's final dot or not.
func hostEnds(rest string) bool {
	t := strings.TrimPrefix(rest, ".")
	return t == "" || !isLabelByte(t[0]) && t[0] != '.'
}

func isLabelByte(b byte) bool {
	return b == '-' || b >= 'a' && b <= 'z' || b >= '0' && b <= '9'
}

// endpointShape is the shape of a value with a host part.
type endpointShape int

const (
	// shapeAddr is [scheme://]host:port[/path], the port 1-65535.
	shapeAddr endpointShape = iota
	// shapeHostTag is host:tag, the tag a number that is not a port (a
	// process ID).
	shapeHostTag
	// shapeBareHost is the host alone.
	shapeBareHost
)

// endpoint is a value with a host part, in its parts.
type endpoint struct {
	shape                    endpointShape
	scheme, host, port, path string
	// bracketed: a host written in brackets, kept so (String).
	bracketed bool
}

// errEndpointHost is a value of an endpoint's shape whose host is neither
// an address nor a DNS name: refused.
var errEndpointHost = errors.New("not an address or a DNS name")

// errNotThisShape is a value that is not of the shape asked for.
var errNotThisShape = errors.New("not of this shape")

// parseEndpoint is the one parse of every value with a host part, by its
// shape: the host an IP address without a zone (an IPv6 one in brackets
// where a port or tag follows) or a DNS name (dnsName), and anything else
// refused (errEndpointHost); a port or tag in canonical decimal; no
// userinfo, query, fragment or white space anywhere. The path is the
// server's.
func parseEndpoint(s string, shape endpointShape) (endpoint, error) {
	e := endpoint{shape: shape}
	if strings.ContainsFunc(s, unicode.IsSpace) {
		return e, fmt.Errorf("address %q: white space: %w", s, errNotThisShape)
	}
	if shape == shapeBareHost {
		h := s
		if b, ok := strings.CutPrefix(h, "["); ok {
			if h, ok = strings.CutSuffix(b, "]"); !ok {
				return e, fmt.Errorf("address %q: %w", s, errNotThisShape)
			}
			e.bracketed = true
		}
		e.host = h
		if a, err := netip.ParseAddr(h); err == nil && a.Zone() == "" && (!e.bracketed || a.Is6()) {
			return e, nil
		}
		if e.bracketed || !dnsName(h) {
			return e, fmt.Errorf("address %q: not a host: %w", s, errNotThisShape)
		}
		return e, nil
	}
	rest := s
	if i := strings.Index(s, "://"); i >= 0 && shape == shapeAddr {
		e.scheme, rest = s[:i+3], s[i+3:]
		if !uriSchemeRe.MatchString(s[:i]) {
			return e, fmt.Errorf("address %q: not a URL scheme: %w", s, errNotThisShape)
		}
	}
	auth := rest
	if j := strings.IndexByte(rest, '/'); j >= 0 && shape == shapeAddr {
		auth, e.path = rest[:j], rest[j:]
	}
	if strings.ContainsAny(auth, "@?#/") || strings.ContainsAny(e.path, "?#") {
		// One endpoint and its path: no userinfo, query, fragment or
		// second address.
		return e, fmt.Errorf("address %q: more than [scheme://]host:port[/path]: %w", s, errNotThisShape)
	}
	var err error
	e.bracketed = strings.HasPrefix(auth, "[")
	if e.host, e.port, err = net.SplitHostPort(auth); err != nil {
		return e, fmt.Errorf("address %q: %v: %w", s, err, errNotThisShape)
	}
	if shape == shapeHostTag {
		if n, err := strconv.ParseUint(e.port, 10, 64); err != nil || strconv.FormatUint(n, 10) != e.port {
			return e, fmt.Errorf("address %q: tag %q is not a number: %w", s, e.port, errNotThisShape)
		}
	} else if n, err := strconv.Atoi(e.port); err != nil || n < 1 || n > 65535 || strconv.Itoa(n) != e.port {
		return e, fmt.Errorf("address %q: port %q: %w", s, e.port, errNotThisShape)
	}
	if a, err := netip.ParseAddr(e.host); err == nil {
		if a.Zone() != "" {
			return e, fmt.Errorf("address %q: %w", s, errEndpointHost)
		}
	} else if !dnsName(e.host) {
		return e, fmt.Errorf("address %q: host %q: %w", s, e.host, errEndpointHost)
	}
	return e, nil
}

// String reassembles e in its shape; an IPv6 host is bracketed where a
// port or tag follows it, or where it was, and any host written in
// brackets before a port or tag keeps them.
func (e endpoint) String() string {
	if e.shape == shapeBareHost {
		if e.bracketed && strings.Contains(e.host, ":") {
			return "[" + e.host + "]"
		}
		return e.host
	}
	if e.bracketed && !strings.Contains(e.host, ":") {
		return e.scheme + "[" + e.host + "]:" + e.port + e.path
	}
	return e.scheme + net.JoinHostPort(e.host, e.port) + e.path
}

// moveEndpoint parses s in shape and moves its host (moveHost, foreign).
func moveEndpoint(s string, shape endpointShape, from, to podIdentity, foreign foreignHost) (endpoint, error) {
	e, err := parseEndpoint(s, shape)
	if err != nil {
		return e, err
	}
	if e.host, err = moveHost(e.host, from, to, foreign); err != nil {
		return e, fmt.Errorf("address %q: %w", s, err)
	}
	return e, nil
}

// foreignHost is what moveHost does with a host of no member of the group.
type foreignHost int

const (
	// refuseForeign refuses it: an address the worker serves at.
	refuseForeign foreignHost = iota
	// serviceForeign names a service of the captured pod's namespace in
	// the restored pod's (only its namespace label changes) and copies
	// any other: another service's address.
	serviceForeign
)

// moveHost is the one move of a host part of a value, whatever its kind
// (addr, host, embedded_addr, host_tag, service): host as captured is
// first moved as one of the group's own addresses or names
// (moveOwnHost: the pod's, or another member's, by the group's map);
// only a host of no member is then judged by foreign. A namespace
// rewrite never runs first, so it never hides a member's name from its
// move.
func moveHost(host string, from, to podIdentity, foreign foreignHost) (string, error) {
	if groupOwnsHost(from, host) || foreign == refuseForeign {
		return moveOwnHost(host, from, to)
	}
	// A Kubernetes pod DNS name carries the same address as a
	// literal. Only a name in the captured namespace identifies
	// one of its pods. Members have already moved above.
	addr, _ := netip.ParseAddr(host)
	if ip, pod := podDNSAddr(host); pod && strings.EqualFold(strings.Split(host, ".")[1], from.Namespace) {
		addr = ip
	}
	if addr.IsValid() && containsAddr(parseAddrs(from.CapturedIPs), addr.Unmap()) {
		return "", fmt.Errorf("%w: %s was a captured pod's address, outside the restored group", errRegistrationCapturedPod, host)
	}
	if a, err := netip.ParseAddr(host); err == nil && from.ServiceIPs[a.Unmap().String()] != "" {
		return from.ServiceIPs[a.Unmap().String()], nil
	}
	if from.Namespace != "" && !strings.EqualFold(from.Namespace, to.Namespace) {
		if i, ok := sourceServiceAt(host, from.Namespace); ok {
			return host[:i+1] + to.Namespace + host[i+1+len(from.Namespace):], nil
		}
	}
	return host, nil
}

// groupOwnsHost reports whether host is an address or name of from or of
// a member of its group.
func groupOwnsHost(from podIdentity, host string) bool {
	if ownsHost(from, host) {
		return true
	}
	for _, m := range from.Members {
		if ownsHost(m.From, host) {
			return true
		}
	}
	return false
}

// moveService returns a, a leafService value, as the restored pod's, its
// parts moved from the value as captured (moveHost, serviceForeign): an
// endpoint ([scheme://]host:port[/path]) or a bare host whose host is a
// member's moves to that member's; one naming a service of the captured
// pod's namespace names it in the restored pod's; any other is copied. A
// cross-namespace value that still names a service of the source
// namespace after (in its path, or a shape that is neither) refuses, as
// checkSourceService does.
func moveService(a string, from, to podIdentity) (string, error) {
	for _, shape := range []endpointShape{shapeAddr, shapeBareHost} {
		e, err := moveEndpoint(a, shape, from, to, serviceForeign)
		if err == nil {
			if _, ok := sourceServiceAt(e.path, from.Namespace); ok && !strings.EqualFold(from.Namespace, to.Namespace) {
				return "", fmt.Errorf("%w: %q names more than one service in the captured pod's namespace %q", errRegistrationSourceNamespace, a, from.Namespace)
			}
			return e.String(), nil
		}
		if !errors.Is(err, errNotThisShape) {
			// A host that is not one (errEndpointHost), or a member's
			// that does not move: refused.
			return "", err
		}
	}
	// No endpoint at all: copied, unless it names a source service.
	if err := checkSourceService(a, "a service address", from, to); err != nil {
		return "", err
	}
	return a, nil
}

// moveAddr returns s, an addr leaf (parseEndpoint), with its host, one of
// the group's own addresses or names, as the restored one (moveHost,
// refuseForeign). The path is the server's and is kept. Any other shape,
// or a host of no member, fails.
func moveAddr(s string, from, to podIdentity) (string, error) {
	e, err := moveEndpoint(s, shapeAddr, from, to, refuseForeign)
	if err != nil {
		return "", err
	}
	return e.String(), nil
}

// moveFile returns f, a model card file's location, as the restored
// pod's. A worker that hosts its model files serves them at
// http://<its address>:<system port>/v1/metadata/... (dynamo
// lib/llm/src/local_model.rs:745-760, move_to_self_host): an http(s) URL
// is an addr. Without self-hosting it publishes the file's path on its
// disk, or hf://<repo>/<file> when the model is not on its disk
// (local_model.rs:705-727): neither is an address of the pod, and Dynamo
// reads them locally or from the hub, so they are copied. Any other shape
// refuses.
func moveFile(f string, from, to podIdentity) (string, error) {
	switch {
	case strings.HasPrefix(f, "http://") || strings.HasPrefix(f, "https://"):
		// The URL as Dynamo writes it (the url crate) drops the scheme's
		// default port: http://<address>/v1/... for system port 80.
		scheme := f[:strings.Index(f, "://")+3]
		rest := f[len(scheme):]
		auth := rest
		if j := strings.IndexByte(rest, '/'); j >= 0 {
			auth = rest[:j]
		}
		if _, _, err := net.SplitHostPort(auth); err != nil && auth != "" && !strings.ContainsAny(auth, "@?#") {
			def := map[string]string{"http://": "80", "https://": "443"}[scheme]
			moved, err := moveAddr(scheme+net.JoinHostPort(strings.TrimSuffix(strings.TrimPrefix(auth, "["), "]"), def)+rest[len(auth):], from, to)
			if err != nil {
				return "", err
			}
			mrest := moved[len(scheme):]
			mauth := mrest
			if j := strings.IndexByte(mrest, '/'); j >= 0 {
				mauth = mrest[:j]
			}
			return scheme + strings.TrimSuffix(mauth, ":"+def) + mrest[len(mauth):], nil
		}
		return moveAddr(f, from, to)
	case strings.HasPrefix(f, "hf://"), strings.HasPrefix(f, "/"):
		return f, nil
	}
	return "", fmt.Errorf("file location %q: neither an http(s) URL, an hf:// URL nor an absolute path", f)
}

// moveOwnHost returns host, one of from's addresses or names, as to's: an
// address as to's of the same family (an IPv4-mapped one keeps its form),
// a name as to's matching name (moveName). A host of another member of
// from's group (from.Members: the namespace of pods restored as one, such
// as an SGLang multi-node instance whose every rank names its leader's
// address) moves to that member's restored address or name the same way.
// A host that is no member's fails.
func moveOwnHost(host string, from, to podIdentity) (string, error) {
	if !ownsHost(from, host) {
		for _, m := range from.Members {
			if ownsHost(m.From, host) {
				return moveOwnHost(host, m.From.alone(), m.To)
			}
		}
	}
	if a, err := netip.ParseAddr(host); err == nil {
		if a.Zone() != "" || !containsAddr(parseAddrs(from.IPs), a.Unmap()) {
			return "", fmt.Errorf("%s is not the captured pod's address %v", host, from.IPs)
		}
		dst, ok := sameFamily(to, a.Unmap())
		if !ok {
			return "", fmt.Errorf("the restored pod has no address of %s's family", host)
		}
		if a.Is4In6() {
			return netip.AddrFrom16(dst.As16()).String(), nil
		}
		return dst.String(), nil
	}
	kind, own := from.nameKind(host)
	if !dnsName(host) || !own {
		return "", fmt.Errorf("%s is not one of the captured pod's addresses %v or names", host, from.IPs)
	}
	n, ok := moveName(host, from, to)
	if !ok {
		return "", fmt.Errorf("the restored pod has no name matching %s", host)
	}
	if to.needsHeadless != nil && kind == 'h' && !strings.EqualFold(strings.TrimSuffix(host, "."), from.Hostname) {
		*to.needsHeadless = true
	}
	return n, nil
}

// moveOwnName returns n, a leafOwnName value, as the restored pod's when
// it is one of the captured pod's own names, own true: its pod name
// (metadata.name, as Dynamo's recipe sets stable_routing_id) as the
// restored pod's name, else one of its hostname's names (ownName) as
// moveName moves it. A name of another member of the group (from.Members)
// moves to that member's restored pod the same way. The pod name is
// matched first: with a custom hostname, the name and the hostname
// differ, and each moves as itself. own false: no member's name, the
// value is data.
func moveOwnName(n string, from, to podIdentity) (string, bool, error) {
	moves := []podMove{{From: from.alone(), To: to.alone()}}
	for _, m := range from.Members {
		moves = append(moves, m)
	}
	for _, m := range moves {
		if m.From.Name != "" && n == m.From.Name {
			if m.To.Name == "" {
				return "", true, fmt.Errorf("the restored pod has no name for %s", n)
			}
			return m.To.Name, true, nil
		}
	}
	for _, m := range moves {
		if m.From.ownName(n) {
			moved, ok := moveName(n, m.From, m.To)
			if !ok {
				return "", true, fmt.Errorf("the restored pod has no name matching %s", n)
			}
			return moved, true, nil
		}
	}
	return "", false, nil
}

// ownsHost reports whether host is one of id's own addresses or names.
func ownsHost(id podIdentity, host string) bool {
	if a, err := netip.ParseAddr(host); err == nil {
		return a.Zone() == "" && containsAddr(parseAddrs(id.IPs), a.Unmap())
	}
	return dnsName(host) && id.ownName(host)
}

func containsAddr(l []netip.Addr, a netip.Addr) bool {
	for _, x := range l {
		if x == a {
			return true
		}
	}
	return false
}

// unknownLeaf is the first leaf of spec registrationSchema does not list,
// "" when there is none: what a capture records as not restorable.
func unknownLeaf(spec json.RawMessage) string {
	var v any
	if err := json.Unmarshal(spec, &v); err != nil {
		return "the spec does not parse"
	}
	var walk func(v any, path []string) string
	walk = func(v any, path []string) string {
		switch t := v.(type) {
		case map[string]any:
			keys := make([]string, 0, len(t))
			for k := range t {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				if u := walk(t[k], schemaPath(path, k)); u != "" {
					return u
				}
			}
			return ""
		case []any:
			if len(path) == 0 {
				return "the spec is a list"
			}
			p := append(append([]string(nil), path[:len(path)-1]...), path[len(path)-1]+"[]")
			for _, e := range t {
				if u := walk(e, p); u != "" {
					return u
				}
			}
			return ""
		}
		at := strings.Join(path, "/")
		if v == nil {
			if !schemaNull(at) {
				return at
			}
			return ""
		}
		if _, ok := schemaLeaf(at); !ok {
			return at
		}
		return ""
	}
	return walk(v, nil)
}

// podIdentity is what names a pod in a registration: its addresses, and
// the names Kubernetes gives it (as kubelet writes them into its
// /etc/hosts: <hostname>, and <hostname>.<subdomain>.<namespace>.svc.<domain>
// under a headless service; and its pod DNS name,
// <address with dashes>.<namespace>.pod.<domain>), with the node it runs
// on. The names follow the pod across a restore, as its addresses do.
type podIdentity struct {
	IPs []string
	// Name is the pod's own name (metadata.name); Hostname is its
	// hostname (spec.hostname, the name when unset). Both are kept: a
	// custom hostname leaves the name, which Dynamo's recipes publish
	// (stable_routing_id), as the pod's.
	Name, Hostname, Subdomain, Namespace, Node string
	// Members are the members of the captured pod's group, each as
	// captured and as restored (the pod itself among them): a
	// registration may name any of them (moveOwnHost). Built once per
	// restore (groupMoves); a lone restore's group is the pod alone.
	Members []podMove
	// CapturedIPs are the addresses of every pod of the captured
	// namespace (rankRegistrations.NamespaceIPs), set only on a restore's
	// captured identity: one that no member owns refuses (moveHost).
	CapturedIPs []string
	// ServiceIPs maps a captured Service's cluster address to its
	// counterpart's in the restored pod's namespace, set only on a
	// namespace restore's captured identity into another namespace
	// (writeNamespaceRegistrations): moveHost names the counterpart.
	ServiceIPs map[string]string
	// Placement is the restored pod's labels and annotations, set only
	// on a restored identity (checkPlacement); nil, a capture's check,
	// copies the placement leaves.
	Placement *podLabels
	// needsHeadless is set by moveOwnHost when a network address
	// uses this restored member's subdomain. A stable ID that looks
	// like a DNS name needs no Service.
	needsHeadless *bool
}

// podMove is a member of a group as captured (From) and as restored (To).
type podMove struct{ From, To podIdentity }

// alone is id without its group.
func (id podIdentity) alone() podIdentity {
	id.Members = nil
	return id
}

// groupMoves is the group of the members moved from froms[i] to tos[i]:
// each From carries the whole group (podIdentity.Members), so the
// registration of any one moves an address of any other.
func groupMoves(froms, tos []podIdentity) []podIdentity {
	ms := make([]podMove, len(froms))
	for i := range froms {
		ms[i] = podMove{From: froms[i].alone(), To: tos[i].alone()}
	}
	out := make([]podIdentity, len(froms))
	for i := range froms {
		out[i] = froms[i].alone()
		out[i].Members = ms
	}
	return out
}

// podIdentityOf is pod's podIdentity.
func podIdentityOf(pod *corev1.Pod) podIdentity {
	h := pod.Spec.Hostname
	if h == "" {
		h = pod.Name
	}
	return podIdentity{IPs: podIPsOf(pod), Name: pod.Name, Hostname: h, Subdomain: pod.Spec.Subdomain, Namespace: pod.Namespace, Node: pod.Spec.NodeName}
}

// ownName reports whether name is one of the pod's own names: its
// hostname; <hostname>.<subdomain>, with its namespace and anything after
// .svc; or its pod DNS name in its namespace. DNS names compare without
// case. None without a hostname.
func (id podIdentity) ownName(name string) bool {
	_, ok := id.nameKind(name)
	return ok
}

// nameKind is ownName, with the kind of name it is: 'h' a hostname name,
// 'p' a pod DNS name.
func (id podIdentity) nameKind(name string) (byte, bool) {
	if id.Hostname == "" {
		return 0, false
	}
	l := strings.Split(strings.TrimSuffix(name, "."), ".")
	// The hostname whole: a pod name used as its hostname may hold dots.
	hl := strings.Split(id.Hostname, ".")
	if len(l) >= len(hl) && slices.EqualFunc(l[:len(hl)], hl, strings.EqualFold) {
		r := l[len(hl):]
		switch {
		case len(r) == 0:
			return 'h', true
		case id.Subdomain == "" || !strings.EqualFold(r[0], id.Subdomain):
			return 0, false
		case len(r) == 1:
			return 'h', true
		case !strings.EqualFold(r[1], id.Namespace):
			return 0, false
		case len(r) == 2 || strings.EqualFold(r[2], "svc"):
			return 'h', true
		}
		return 0, false
	}
	if a, pod := podDNSAddr(name); pod && strings.EqualFold(l[1], id.Namespace) && slices.Contains(parseAddrs(id.IPs), a) {
		return 'p', true
	}
	return 0, false
}

// moveName returns n, one of from's own names (ownName), as to's matching
// name: the hostname, its subdomain and namespace, or the pod DNS name's
// address and namespace. ok is false when n is none of from's names, or
// to has no match for it (no subdomain, no address of the family).
func moveName(n string, from, to podIdentity) (string, bool) {
	if from.Hostname == "" || to.Hostname == "" {
		return "", false
	}
	kind, ok := from.nameKind(n)
	if !ok {
		return "", false
	}
	l := strings.Split(n, ".")
	switch kind {
	case 'h':
		r := l[len(strings.Split(from.Hostname, ".")):]
		if len(r) > 0 && r[0] != "" {
			if to.Subdomain == "" {
				return "", false
			}
			r[0] = to.Subdomain
		}
		if len(r) > 1 && r[1] != "" {
			r[1] = to.Namespace
		}
		l = append([]string{to.Hostname}, r...)
	case 'p':
		a, _ := podDNSAddr(n)
		dst, ok := sameFamily(to, a)
		if !ok {
			return "", false
		}
		l[0], l[1] = dashedAddr(dst), to.Namespace
	}
	return strings.Join(l, "."), true
}

// podDNSAddr is the address a pod's DNS name spells
// (<address with dashes>.<namespace>.pod[.<domain>]: 10-0-0-5 for
// 10.0.0.5, fd00--5 for fd00::5), which resolves to that pod. pod is
// false for any other name.
func podDNSAddr(host string) (a netip.Addr, pod bool) {
	labels := strings.Split(strings.TrimSuffix(host, "."), ".")
	if len(labels) < 3 || !strings.EqualFold(labels[2], "pod") || !strings.Contains(labels[0], "-") {
		return netip.Addr{}, false
	}
	if a, err := netip.ParseAddr(strings.ReplaceAll(labels[0], "-", ".")); err == nil && a.Is4() {
		return a, true
	}
	if a, err := netip.ParseAddr(strings.ReplaceAll(labels[0], "-", ":")); err == nil && a.Is6() && a.Zone() == "" {
		return a.Unmap(), true
	}
	return netip.Addr{}, false
}

// sameFamily is id's first address of a's family.
func sameFamily(id podIdentity, a netip.Addr) (netip.Addr, bool) {
	for _, x := range parseAddrs(id.IPs) {
		if x.Is4() == a.Is4() {
			return x, true
		}
	}
	return netip.Addr{}, false
}

// dashedAddr is a as a pod DNS name's first label spells it.
func dashedAddr(a netip.Addr) string {
	return strings.NewReplacer(".", "-", ":", "-").Replace(a.String())
}

// parseAddrs returns the addresses of ips that parse, unmapped (an
// IPv4-mapped IPv6 address as its IPv4 address).
func parseAddrs(ips []string) []netip.Addr {
	var out []netip.Addr
	for _, s := range ips {
		if a, err := netip.ParseAddr(s); err == nil {
			out = append(out, a.Unmap())
		}
	}
	return out
}

// dnsName reports whether s is a DNS name as a resolver takes it: labels
// of 1 to 63 letters, digits and hyphens, of either case, neither starting
// nor ending with a hyphen, a label may start with a digit (RFC 1123), and
// a single trailing dot. It does not tell a name from an address:
// callers try the address first.
func dnsName(s string) bool {
	s = strings.TrimSuffix(s, ".")
	if s == "" || len(s) > 253 {
		return false
	}
	for _, l := range strings.Split(s, ".") {
		if len(l) == 0 || len(l) > 63 || l[0] == '-' || l[len(l)-1] == '-' {
			return false
		}
		for i := 0; i < len(l); i++ {
			c := l[i]
			if c != '-' && !(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') {
				return false
			}
		}
	}
	return true
}

// uriSchemeRe matches a URI scheme (RFC 3986).
var uriSchemeRe = regexp.MustCompile(`^[A-Za-z][-+.A-Za-z0-9]*$`)

// The labels Dynamo's topology label controller copies onto a worker
// pod from its node, and the pod's own topology domains are read from
// (deploy/operator/internal/consts/consts.go:163-177, 320-323;
// internal/controller/topology_label_controller.go:241-300).
const (
	// topologyLabelPrefix + domain holds the domain's value, the
	// ClusterTopology shape (component_worker.go:163-172).
	topologyLabelPrefix = "nvidia.com/dynamo-topology."
	// topologyLabelKeyAnnotation names the one node label copied under
	// its own key, the single-domain shape (component_worker.go:152-160).
	topologyLabelKeyAnnotation = "nvidia.com/topology-label-key"
)

// podLabels is a restored pod's placement data. For a single label
// the operator projects its value to a file named for the domain
// (component_worker.go:152-160). The domain is independent of the key.
type podLabels struct {
	Labels, Annotations map[string]string
	SingleDomain        string
}

func podLabelsOf(pod *corev1.Pod) *podLabels {
	pl := &podLabels{Labels: pod.Labels, Annotations: pod.Annotations}
	key := pod.Annotations[topologyLabelKeyAnnotation]
	if key == "" {
		return pl
	}
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name != "topology-labels" {
			continue
		}
		if pl.SingleDomain != "" || v.DownwardAPI == nil || len(v.DownwardAPI.Items) != 1 {
			pl.SingleDomain = ""
			return pl
		}
		item := v.DownwardAPI.Items[0]
		if item.FieldRef == nil || item.FieldRef.FieldPath != "metadata.labels['"+key+"']" ||
			item.Path == "" || strings.HasPrefix(item.Path, ".") || strings.Contains(item.Path, "/") {
			return pl
		}
		pl.SingleDomain = item.Path
	}
	return pl
}

// topologyDomainsOf returns the domains of the restored pod. The
// worker reads a nonempty file's stripped value under its file name
// (topology.py:62-89). An absent or ambiguous single-label projection
// supplies no domain, even if the captured value matches the label.
func topologyDomainsOf(pl *podLabels) map[string]string {
	got := map[string]string{}
	if key := pl.Annotations[topologyLabelKeyAnnotation]; key != "" {
		if v := strings.TrimSpace(pl.Labels[key]); pl.SingleDomain != "" && v != "" {
			got[pl.SingleDomain] = v
		}
		return got
	}
	for k, v := range pl.Labels {
		if d, ok := strings.CutPrefix(k, topologyLabelPrefix); ok && d != "" {
			if v = strings.TrimSpace(v); v != "" {
				got[d] = v
			}
		}
	}
	return got
}

// checkPlacement is the placement precondition of a restore: each model
// card's runtime_config that carries topology domains is restored only
// when the restored pod's labels (pl) give exactly those domains
// (topologyDomainsOf), and its placement leaves are then copied as
// captured; otherwise the restore refuses with
// errRegistrationPlacementChanged and the pod starts cold. The restored
// process keeps the captured placement in memory and publishes it again
// if it re-registers, so a registration rewritten to the new placement
// would disagree with the process. A runtime_config without topology
// domains is left as captured; a nil pl (a capture's check) copies.
func checkPlacement(spec map[string]any, pl *podLabels) error {
	if pl == nil {
		return nil
	}
	data, _ := spec["data"].(map[string]any)
	cards, _ := data["model_cards"].(map[string]any)
	for _, name := range slices.Sorted(maps.Keys(cards)) {
		card, _ := cards[name].(map[string]any)
		cj, _ := card["card_json"].(map[string]any)
		rc, _ := cj["runtime_config"].(map[string]any)
		captured, _ := rc["topology_domains"].(map[string]any)
		if len(captured) == 0 {
			continue
		}
		got := topologyDomainsOf(pl)
		want := map[string]string{}
		for d, v := range captured {
			s, _ := v.(string)
			want[d] = s
		}
		if !maps.Equal(got, want) {
			return fmt.Errorf("%w: data/model_cards/%s/card_json/runtime_config: captured topology domains %v, the restored pod's labels give %v", errRegistrationPlacementChanged, name, want, got)
		}
	}
	return nil
}
