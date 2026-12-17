# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks that every git [patch.crates-io] entry in Cargo.toml is what Cargo.lock resolves.

Cargo can resolve a newer compatible crates.io release instead of a patch whose
version is lower, for example after `cargo update`. The lock then records the
patch under [[patch.unused]], and the build silently goes back to the registry
crate. This test fails in that case, and when the locked git revision differs
from the one in Cargo.toml.
"""

import pathlib
import sys
import tomllib


def lock_errors(manifest: dict, lock: dict) -> list[str]:
    errors = []
    patches = manifest.get("patch", {}).get("crates-io", {})
    for unused in lock.get("patch", {}).get("unused", []):
        errors.append(
            f"Cargo.lock does not use the [patch.crates-io] entry for {unused['name']}"
            f" (listed under [[patch.unused]])"
        )
    for name, spec in patches.items():
        if not isinstance(spec, dict) or "git" not in spec:
            continue
        if "rev" not in spec:
            errors.append(f"[patch.crates-io] {name} must pin a full commit with rev")
            continue
        expected = f"git+{spec['git']}?rev={spec['rev']}#{spec['rev']}"
        sources = [p.get("source") for p in lock.get("package", []) if p["name"] == name]
        if not sources:
            errors.append(f"Cargo.lock has no {name} package")
        for source in sources:
            if source != expected:
                errors.append(f"Cargo.lock resolves {name} from {source}, expected {expected}")
    return errors


def main() -> int:
    manifest_path, lock_path = (pathlib.Path(arg) for arg in sys.argv[1:3])
    errors = lock_errors(
        tomllib.loads(manifest_path.read_text(encoding="utf-8")),
        tomllib.loads(lock_path.read_text(encoding="utf-8")),
    )
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(
            "Point the patch at a commit whose version is at least the newest "
            "compatible crates.io release, or remove the patch once a release "
            "includes the fix. Then update Cargo.lock and repin Bazel.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
