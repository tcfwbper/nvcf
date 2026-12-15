#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import subprocess
import sys
from pathlib import Path


ROOTS = [".cursor", ".codex", ".claude"]
SKIPPED_DIRS = {"vendor", "node_modules", ".git"}
# The exact bytes written by: printf '@AGENTS.md\n' > CLAUDE.md
COMPANION_CONTENT = b"@AGENTS.md\n"
GUIDANCE_NAMES = {"AGENTS.md", "CLAUDE.md"}
# Variables that point git at a repository, worktree, or index. A caller may
# export them for another repository, and `git -C` does not override them.
GIT_LOCATION_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
)
FANOUTS = {
    "skills": {
        "required_file": "SKILL.md",
    },
    "hooks": {
        "required_file": None,
    },
}


def source_roots(repo: Path, kind: str) -> list[Path]:
    return sorted(path.resolve() for path in repo.glob(f"*/dev/{kind}") if path.is_dir())


def is_under(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def guidance_files(repo: Path) -> set[Path]:
    """AGENTS.md and CLAUDE.md files that git lists, as paths relative to repo.

    That is tracked files plus untracked files that no ignore rule matches.
    Both sides of every pair check use this one set, so a file that exists
    only in a local checkout cannot satisfy a file that CI sees.
    """
    env = {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARIABLES}
    # Explicit glob magic, so a GIT_LITERAL_PATHSPECS or GIT_NOGLOB_PATHSPECS
    # setting inherited from the caller cannot hide nested files.
    listing = subprocess.run(
        [
            "git", "--no-literal-pathspecs", "-C", str(repo),
            "ls-files", "-z", "--cached", "--others", "--exclude-standard",
            "--", ":(glob)**/AGENTS.md", ":(glob)**/CLAUDE.md",
        ],
        check=True,
        capture_output=True,
        env=env,
    ).stdout
    # Bytes, not text: text mode rewrites a carriage return inside a path and
    # raises on a name that is not valid UTF-8.
    paths = (Path(os.fsdecode(raw)) for raw in listing.split(b"\0") if raw)
    # The index still lists files deleted from the worktree but not yet staged.
    # lexists keeps a dangling symlink, so it is reported instead of dropped.
    # The name test drops files inside a directory that is itself named
    # AGENTS.md or CLAUDE.md, which the pathspecs also match.
    return {
        path
        for path in paths
        if path.name in GUIDANCE_NAMES
        and not SKIPPED_DIRS.intersection(path.parts)
        and os.path.lexists(repo / path)
    }


def display(path: Path) -> str:
    """A path on one line, with control characters and undecodable bytes escaped."""
    return "".join(
        char if char.isprintable() else ascii(char)[1:-1] for char in path.as_posix()
    )


def git_failure_detail(error: Exception) -> str:
    """One line of detail, whatever git or the operating system reported."""
    if isinstance(error, subprocess.CalledProcessError):
        detail = os.fsdecode(error.stderr or b"")
        fallback = f"git exited with status {error.returncode}"
    else:
        # str() keeps the file name, so a missing git executable is named.
        detail = str(error)
        fallback = type(error).__name__
    return " ".join(detail.split()) or fallback


def claude_companion_problems(repo: Path) -> list[str]:
    """Claude Code loads AGENTS.md only through a sibling CLAUDE.md import."""
    try:
        listed = guidance_files(repo)
    except (OSError, subprocess.CalledProcessError) as error:
        return [
            "could not list the `AGENTS.md` and `CLAUDE.md` files with git, so the "
            f"`CLAUDE.md` companion check did not run: {git_failure_detail(error)}"
        ]

    problems = []
    for rel in sorted(listed):
        shown = display(rel)
        if rel.name == "CLAUDE.md":
            sibling = rel.parent / "AGENTS.md"
            if sibling in listed:
                continue
            if os.path.lexists(repo / sibling):
                problems.append(
                    f"`{shown}` has a sibling `AGENTS.md` that git does not list, most "
                    "likely because an ignore rule matches it, so CI will not see it"
                )
            else:
                problems.append(f"`{shown}` has no sibling `AGENTS.md`")
            continue

        companion = rel.parent / "CLAUDE.md"
        companion_shown = display(companion)
        if companion not in listed:
            if os.path.isdir(repo / companion) and not os.path.islink(repo / companion):
                problems.append(
                    f"`{companion_shown}` is a directory, but it must be a regular file"
                )
            elif os.path.lexists(repo / companion):
                problems.append(
                    f"`{companion_shown}` exists but git does not list it, most likely "
                    "because an ignore rule matches it, so CI will not see it and Claude "
                    f"Code never loads `{shown}` there"
                )
            else:
                problems.append(
                    f"`{companion_shown}` is missing, so Claude Code never loads `{shown}`; "
                    "create it with: printf '@AGENTS.md\\n' > CLAUDE.md"
                )
            continue
        if os.path.islink(repo / companion):
            problems.append(f"`{companion_shown}` is a symlink, but it must be a regular file")
            continue
        if not os.path.isfile(repo / companion):
            problems.append(f"`{companion_shown}` must be a regular file")
            continue
        try:
            content = (repo / companion).read_bytes()
        except OSError as error:
            problems.append(
                f"`{companion_shown}` could not be read: {error.strerror or error}"
            )
            continue
        if content != COMPANION_CONTENT:
            problems.append(
                f"`{companion_shown}` must be exactly `@AGENTS.md` followed by one newline; "
                "rewrite it with: printf '@AGENTS.md\\n' > CLAUDE.md"
            )
    return problems


def fanout_problems(repo: Path) -> list[str]:
    """Root skill and hook fanouts must be matching symlinks to dev sources."""
    problems = []

    for kind, config in FANOUTS.items():
        targets_by_name = {}
        allowed_sources = source_roots(repo, kind)

        for root in ROOTS:
            fanout_dir = repo / root / kind
            if not fanout_dir.exists():
                problems.append(f"`{root}/{kind}/` is missing")
                continue
            if not fanout_dir.is_dir():
                problems.append(f"`{root}/{kind}/` is not a directory")
                continue

            for entry in sorted(fanout_dir.iterdir(), key=lambda path: path.name):
                rel = f"{root}/{kind}/{entry.name}"
                if not entry.is_symlink():
                    problems.append(
                        f"`{rel}` is source content, but root {kind} fanouts must contain only symlinks"
                    )
                    continue

                target = os.readlink(entry)
                target_path = (entry.parent / target).resolve()
                if not is_under(target_path, allowed_sources):
                    problems.append(
                        f"`{rel}` points outside the discovered `dev/{kind}` source trees"
                    )
                    continue

                if not target_path.exists():
                    problems.append(f"`{rel}` points to a missing source target")
                elif config["required_file"] and not (
                    target_path / config["required_file"]
                ).exists():
                    problems.append(
                        f"`{rel}` target is missing `{config['required_file']}`"
                    )

                targets_by_name.setdefault(entry.name, {})[root] = target

        for name, roots in sorted(targets_by_name.items()):
            missing = [root for root in ROOTS if root not in roots]
            if missing:
                problems.append(
                    f"`{kind}/{name}` is exposed in only {sorted(roots)}, missing {missing}"
                )
                continue
            if len(set(roots.values())) != 1:
                problems.append(f"`{kind}/{name}` fanout targets differ across tools")

    return problems


def run(repo: Path, argv: list[str]) -> int:
    try:
        problems = fanout_problems(repo)
    except OSError as error:
        # Keep the exit-code and output contract when a fanout cannot be read.
        problems = [f"could not read the skill and hook fanouts: {error}"]
    problems.extend(claude_companion_problems(repo))

    # --check is the CI and command-line form: plain output, non-zero on problems.
    check_mode = "--check" in argv

    if not problems:
        print("agent fanout: clean" if check_mode else json.dumps({}))
        return 0

    message = "\n".join(f"- {problem}" for problem in problems)
    if check_mode:
        print(message, file=sys.stderr)
        return 1

    response = (
        "Fix the NVCF agent fanouts before finishing. "
        "Root skill and hook fanout entries under `.cursor`, `.codex`, "
        "and `.claude` must be matching symlinks to their source trees "
        "under a discovered `dev/skills` or `dev/hooks` source tree. "
        "Every `AGENTS.md` needs a sibling `CLAUDE.md` containing only "
        "`@AGENTS.md`.\n\n"
        f"{message}"
    )
    print(
        json.dumps(
            {
                "followup_message": response,
                "decision": "block",
                "reason": response,
            }
        )
    )
    return 0


def main() -> int:
    # Anchor on the script's resolved location so the hook works no matter
    # which subdirectory the invoking agent is running from. The script lives
    # at <repo>/ai-tooling/dev/hooks/validate-skill-fanout.py.
    return run(Path(__file__).resolve().parents[3], sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
