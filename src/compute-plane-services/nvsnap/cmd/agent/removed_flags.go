// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"

	"github.com/sirupsen/logrus"
)

// removedFlags are boolean flags an earlier release took and this one
// ignores. They stay defined so that an agent image upgraded under the
// previous chart, whose DaemonSet args still pass them, starts instead of
// exiting on an unknown flag; a flag that was passed gets a warning
// (warnRemovedFlags). Drop an entry once no supported chart passes it.
var removedFlags = []struct{ name, now string }{
	// Group placeholders always skip the setup of volumes no restored
	// process uses (internal/webhook/unused_volumes.go).
	{"webhook-skip-unused-inits", "group restores always skip setup no restored process uses"},
	// The webhook gives every pod under the gpushare library the bundled
	// verbs library (internal/webhook/gpushare.go).
	{"webhook-gpushare-ibv", "every pod under the gpushare library gets libnvsnap_ibv.so for NCCL " +
		"unless it is annotated nvsnap.io/gpushare-ibv: \"false\""},
}

// registerRemovedFlags defines removedFlags on fs, as booleans, so that both
// "--name" and "--name=value" parse and neither takes the next argument.
func registerRemovedFlags(fs *flag.FlagSet) {
	for _, f := range removedFlags {
		fs.Bool(f.name, false, "Deprecated and ignored: "+f.now+".")
	}
}

// warnRemovedFlags logs one warning for each removed flag fs was given.
func warnRemovedFlags(fs *flag.FlagSet, log logrus.FieldLogger) {
	fs.Visit(func(fl *flag.Flag) {
		for _, f := range removedFlags {
			if fl.Name == f.name {
				log.WithField("flag", "--"+f.name+"="+fl.Value.String()).
					Warn("ignoring a removed flag (" + f.now + "); drop it from the agent's args")
			}
		}
	})
}
