#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Move the corpus's etcd instance records under Dynamo's own maps.

internal/agent/testdata/kube_discovery_corpus.json kept 22 etcd instance
records under data.x, a key Dynamo never writes: a DynamoWorkerMetadata
spec's data holds only endpoints, model_cards, event_channels and
event_sources (dynamo lib/runtime/src/discovery/metadata.rs:38). Each such
record is moved, unchanged, under endpoints or event_channels by its type,
keyed as Dynamo keys them:

  endpoints:      <namespace>/<component>/<endpoint>/<instance_id hex>
  event_channels: namespace/<ns>/component/<c>/endpoint/<e>/topic/<t>/<instance_id hex>

Run once, from src/compute-plane-services/nvsnap:

  scripts/convert-kube-discovery-corpus.py internal/agent/testdata/kube_discovery_corpus.json

A record with no data.x is left as it is; a second run changes nothing.
"""

import json
import sys


def key_of(rec):
    t = rec.get("type")
    if t == "Endpoint":
        return "endpoints", "%s/%s/%s/%x" % (rec["namespace"], rec["component"], rec["endpoint"], rec["instance_id"])
    if t == "EventChannel":
        ep = rec["scope"]["endpoint"]
        return "event_channels", "namespace/%s/component/%s/endpoint/%s/topic/%s/%x" % (
            ep["namespace"], ep["component"], ep["name"], rec["topic"], rec["instance_id"])
    raise SystemExit("a data.x record of type %r: not an Endpoint or an EventChannel" % t)


def main(path):
    with open(path) as f:
        corpus = json.load(f)
    moved = 0
    for r in corpus:
        data = r["spec"]["data"]
        x = data.pop("x", None)
        if x is None:
            continue
        m, k = key_of(x)
        data.setdefault(m, {})[k] = x
        moved += 1
    with open(path, "w") as f:
        f.write(json.dumps(corpus, indent=1))
    print("moved %d records" % moved)


if __name__ == "__main__":
    main(sys.argv[1])
