# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pathlib
import sys


def main() -> int:
    binary_path = pathlib.Path(sys.argv[1])
    version_env_path = pathlib.Path(sys.argv[2])

    stamped = dict(
        line.split("=", 1)
        for line in version_env_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if set(stamped) != {"PYLON_BUILD_VERSION", "PYLON_BUILD_COMMIT"}:
        raise ValueError(f"unexpected version keys: {sorted(stamped)}")
    # Pylon has no --version output, so check that the binary carries both
    # values. A non-release version (mr-<commit>) also holds the commit, so
    # look for the commit with the version removed.
    version = stamped["PYLON_BUILD_VERSION"]
    commit = stamped["PYLON_BUILD_COMMIT"]
    if not version or not commit:
        raise ValueError(f"empty stamp values: {stamped}")
    binary = binary_path.read_bytes()
    if version.encode() not in binary:
        raise AssertionError(f"binary does not contain PYLON_BUILD_VERSION={version!r}")
    if commit.encode() not in binary.replace(version.encode(), b""):
        raise AssertionError(f"binary does not contain PYLON_BUILD_COMMIT={commit!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
