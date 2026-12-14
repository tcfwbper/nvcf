# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pathlib
import subprocess
import sys


def main() -> int:
    binary_path = pathlib.Path(sys.argv[1])
    version_env_path = pathlib.Path(sys.argv[2])

    stamped = dict(
        line.split("=", 1)
        for line in version_env_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if set(stamped) != {"STARGATE_BUILD_VERSION", "STARGATE_BUILD_COMMIT"}:
        raise ValueError(f"unexpected version keys: {sorted(stamped)}")
    if not stamped["STARGATE_BUILD_COMMIT"]:
        raise ValueError("STARGATE_BUILD_COMMIT is empty")
    version = stamped["STARGATE_BUILD_VERSION"]

    completed = subprocess.run(
        [binary_path, "--version"],
        check=False,
        capture_output=True,
    )
    expected_stdout = f"stargate {version}\n".encode()
    if completed.returncode != 0:
        sys.stderr.buffer.write(completed.stderr)
        return completed.returncode
    if completed.stdout != expected_stdout:
        raise AssertionError(
            f"unexpected version output: {completed.stdout!r}; expected {expected_stdout!r}"
        )
    # The commit has no command-line output, so look for it in the binary. A
    # non-release version (mr-<commit>) also holds it, so remove the version first.
    commit = stamped["STARGATE_BUILD_COMMIT"].encode()
    if commit not in binary_path.read_bytes().replace(version.encode(), b""):
        raise AssertionError(f"binary does not contain the stamped commit {commit!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
