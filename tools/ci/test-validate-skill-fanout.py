#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_RELATIVE = Path("ai-tooling/dev/hooks/validate-skill-fanout.py")
SCRIPT_PATH = REPO_ROOT / SCRIPT_RELATIVE
ROOTS = (".cursor", ".codex", ".claude")
KINDS = ("skills", "hooks")
EXACT = b"@AGENTS.md\n"


def load_validator():
    loader = importlib.machinery.SourceFileLoader("validate_skill_fanout", str(SCRIPT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    # Loading by path would otherwise leave a __pycache__ beside the hook.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


class ValidatorTestCase(unittest.TestCase):
    """Runs the validator against a throwaway repository, never the real tree."""

    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fanout-test-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo = self.tmp / "repo"
        home = self.tmp / "home"
        home.mkdir()

        # The validator's git call inherits this environment. No GIT_* variable
        # from an enclosing hook, no global or system config, and no per-user
        # ignore file may change what git lists.
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_SYSTEM=os.devnull,
            GIT_CEILING_DIRECTORIES=str(self.tmp),
            HOME=str(home),
            XDG_CONFIG_HOME=str(home / "config"),
        )
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.make_layout(self.repo)
        self.git("init", "--quiet")

    def make_layout(self, root):
        """The smallest tree the fanout half of the validator accepts."""
        for tool in ROOTS:
            for kind in KINDS:
                (root / tool / kind).mkdir(parents=True)

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True)

    def write(self, relative, content=b""):
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def pair(self, directory, content=EXACT):
        self.write(Path(directory) / "AGENTS.md", b"# Guide\n")
        self.write(Path(directory) / "CLAUDE.md", content)

    def run_validator(self, *argv, repo=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = self.validator.run(repo or self.repo, list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def problems(self, repo=None):
        """Problem lines from --check, after asserting its failure contract."""
        code, stdout, stderr = self.run_validator("--check", repo=repo)
        if code == 0:
            self.assertEqual((stdout, stderr), ("agent fanout: clean\n", ""))
            return []
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        lines = stderr.splitlines()
        for line in lines:
            self.assertTrue(line.startswith("- "), line)
        return [line[2:] for line in lines]

    def assert_one_problem(self, *fragments, repo=None):
        problems = self.problems(repo=repo)
        self.assertEqual(len(problems), 1, problems)
        for fragment in fragments:
            self.assertIn(fragment, problems[0])
        return problems[0]


class CompanionPairTests(ValidatorTestCase):
    def test_clean_pairs(self):
        self.pair(".")
        self.pair("src/service")
        self.assertEqual(self.problems(), [])

    def test_no_guidance_files_is_clean(self):
        self.assertEqual(self.problems(), [])

    def test_missing_companion(self):
        self.write("src/service/AGENTS.md", b"# Guide\n")
        self.assert_one_problem(
            "`src/service/CLAUDE.md` is missing",
            "never loads `src/service/AGENTS.md`",
            "printf '@AGENTS.md\\n' > CLAUDE.md",
        )

    def test_missing_root_companion(self):
        self.write("AGENTS.md", b"# Guide\n")
        self.assert_one_problem("`CLAUDE.md` is missing", "never loads `AGENTS.md`")

    def test_orphan_claude_md(self):
        self.write("src/service/CLAUDE.md", EXACT)
        self.assert_one_problem("`src/service/CLAUDE.md` has no sibling `AGENTS.md`")

    def test_symlink_companion(self):
        self.write("src/service/AGENTS.md", EXACT)
        os.symlink("AGENTS.md", self.repo / "src/service/CLAUDE.md")
        self.assert_one_problem("`src/service/CLAUDE.md` is a symlink")

    def test_dangling_symlink_companion(self):
        self.write("src/service/AGENTS.md", b"# Guide\n")
        os.symlink("nowhere.md", self.repo / "src/service/CLAUDE.md")
        problem = self.assert_one_problem("`src/service/CLAUDE.md` is a symlink")
        self.assertNotIn("missing", problem)

    def test_ignored_claude_md_beside_visible_agents_md(self):
        self.pair("src/service")
        self.write(".gitignore", b"src/service/CLAUDE.md\n")
        problem = self.assert_one_problem(
            "`src/service/CLAUDE.md` exists but git does not list it",
            "CI will not see it",
            "`src/service/AGENTS.md`",
        )
        self.assertNotIn("is missing", problem)

    def test_ignored_agents_md_beside_visible_claude_md(self):
        self.pair("src/service")
        self.write(".gitignore", b"src/service/AGENTS.md\n")
        problem = self.assert_one_problem(
            "`src/service/CLAUDE.md` has a sibling `AGENTS.md` that git does not list",
            "CI will not see it",
        )
        self.assertNotIn("has no sibling", problem)

    def test_ignored_pair_is_not_checked(self):
        self.write("scratch/AGENTS.md", b"# Guide\n")
        self.write(".gitignore", b"scratch/\n")
        self.assertEqual(self.problems(), [])

    def test_tracked_file_matching_an_ignore_rule_still_counts(self):
        self.pair("src/service")
        self.git("add", "src/service/AGENTS.md", "src/service/CLAUDE.md")
        self.write(".gitignore", b"CLAUDE.md\n")
        self.assertEqual(self.problems(), [])

    def test_exact_content_passes(self):
        self.pair("src/service", EXACT)
        self.assertEqual(self.problems(), [])

    def test_content_variants_fail(self):
        variants = {
            "crlf": b"@AGENTS.md\r\n",
            "no trailing newline": b"@AGENTS.md",
            "leading space": b" @AGENTS.md\n",
            "leading blank line": b"\n@AGENTS.md\n",
            "trailing space": b"@AGENTS.md \n",
            "extra line": b"@AGENTS.md\nmore\n",
            "extra blank line": b"@AGENTS.md\n\n",
            "empty": b"",
            "other import": b"@README.md\n",
        }
        for name, content in variants.items():
            with self.subTest(name):
                self.pair("src/service", content)
                self.assert_one_problem(
                    "`src/service/CLAUDE.md` must be exactly `@AGENTS.md` followed by one newline"
                )

    def test_unreadable_companion_is_a_problem_not_a_crash(self):
        self.pair("src/service")
        denied = PermissionError(13, "Permission denied")
        with mock.patch.object(Path, "read_bytes", side_effect=denied):
            self.assert_one_problem("`src/service/CLAUDE.md` could not be read", "Permission denied")
            code, stdout, stderr = self.run_validator()
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(json.loads(stdout)["decision"], "block")

    def test_problems_are_reported_together_in_path_order(self):
        self.write("a/AGENTS.md", b"# Guide\n")
        self.write("b/CLAUDE.md", EXACT)
        self.pair("c", b"@AGENTS.md")
        # Enough further entries that an unsorted set cannot pass by chance.
        extra = [f"d{index:02d}" for index in range(12)]
        for name in extra:
            self.write(f"{name}/AGENTS.md", b"# Guide\n")
        problems = self.problems()
        self.assertEqual(len(problems), 3 + len(extra), problems)
        self.assertIn("`a/CLAUDE.md` is missing", problems[0])
        self.assertIn("`b/CLAUDE.md` has no sibling", problems[1])
        self.assertIn("`c/CLAUDE.md` must be exactly", problems[2])
        for name, problem in zip(extra, problems[3:]):
            self.assertIn(f"`{name}/CLAUDE.md` is missing", problem)

    def test_companion_that_is_a_directory(self):
        self.write("svc/AGENTS.md", b"# Guide\n")
        self.write("svc/CLAUDE.md/note.txt", b"note\n")
        self.git("add", "-A")
        self.assert_one_problem("`svc/CLAUDE.md` is a directory, but it must be a regular file")

    def test_companion_that_is_not_a_regular_file(self):
        self.pair("svc")
        self.git("add", "-A")
        (self.repo / "svc/CLAUDE.md").unlink()
        try:
            os.mkfifo(self.repo / "svc/CLAUDE.md")
        except (AttributeError, OSError) as error:
            self.skipTest(f"cannot create a FIFO here: {error}")
        self.assert_one_problem("`svc/CLAUDE.md` must be a regular file")


class EligibilityTests(ValidatorTestCase):
    def test_vendor_and_node_modules_are_skipped(self):
        self.write("vendor/lib/AGENTS.md", b"# Guide\n")
        self.write("src/service/vendor/lib/AGENTS.md", b"# Guide\n")
        self.write("node_modules/pkg/CLAUDE.md", b"anything\n")
        self.write("src/ui/node_modules/pkg/AGENTS.md", b"# Guide\n")
        self.assertEqual(self.problems(), [])

    def test_names_that_only_resemble_skipped_directories_are_checked(self):
        self.write("vendored/AGENTS.md", b"# Guide\n")
        self.assert_one_problem("`vendored/CLAUDE.md` is missing")

    def test_pair_deleted_from_disk_but_still_in_index_is_ignored(self):
        self.pair("src/service", b"@AGENTS.md")
        self.git("add", "src/service/AGENTS.md", "src/service/CLAUDE.md")
        shutil.rmtree(self.repo / "src/service")
        self.assertEqual(self.problems(), [])

    def test_index_entry_does_not_satisfy_a_companion_deleted_from_disk(self):
        self.pair("src/service")
        self.git("add", "src/service/AGENTS.md", "src/service/CLAUDE.md")
        (self.repo / "src/service/CLAUDE.md").unlink()
        self.assert_one_problem("`src/service/CLAUDE.md` is missing")

    def test_files_inside_a_directory_named_like_guidance_are_not_guidance(self):
        self.write("AGENTS.md/README.txt", b"not guidance\n")
        self.write("CLAUDE.md/sub/deep.txt", b"not guidance\n")
        self.assertEqual(self.problems(), [])

    def test_inherited_pathspec_settings_do_not_hide_nested_files(self):
        self.write("a/b/AGENTS.md", b"# Guide\n")
        for variable in ("GIT_LITERAL_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_GLOB_PATHSPECS"):
            with self.subTest(variable=variable), mock.patch.dict(os.environ, {variable: "1"}):
                self.assert_one_problem("`a/b/CLAUDE.md` is missing")

    def test_inherited_repository_location_does_not_redirect_the_check(self):
        self.write("svc/AGENTS.md", b"# Guide\n")
        foreign = self.tmp / "foreign"
        (foreign / "other").mkdir(parents=True)
        (foreign / "other/AGENTS.md").write_bytes(b"# Guide\n")
        subprocess.run(["git", "-C", str(foreign), "init", "--quiet"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(foreign), "add", "-A"], check=True, capture_output=True)
        overrides = {
            "GIT_DIR": str(foreign / ".git"),
            "GIT_WORK_TREE": str(foreign),
            "GIT_INDEX_FILE": str(foreign / ".git/index"),
            "GIT_COMMON_DIR": str(foreign / ".git"),
        }
        with mock.patch.dict(os.environ, overrides):
            self.assert_one_problem("`svc/CLAUDE.md` is missing")

    def test_non_ascii_directory_name(self):
        self.pair("docs/caf\u00e9")
        self.assertEqual(self.problems(), [])
        (self.repo / "docs/caf\u00e9/CLAUDE.md").unlink()
        self.assert_one_problem("`docs/caf\u00e9/CLAUDE.md` is missing")

    def test_carriage_return_in_directory_name(self):
        try:
            self.write("odd\rname/AGENTS.md", b"# Guide\n")
        except OSError as error:
            self.skipTest(f"filesystem rejects a carriage return in a name: {error}")
        # Escaped, so the name cannot split one problem across two lines.
        self.assert_one_problem("`odd\\rname/CLAUDE.md` is missing", "`odd\\rname/AGENTS.md`")
        self.write("odd\rname/CLAUDE.md", EXACT)
        self.assertEqual(self.problems(), [])

    def test_directory_name_that_is_not_utf8(self):
        directory = os.fsencode(self.repo) + b"/bad-\xff-name"
        try:
            os.mkdir(directory)
        except OSError as error:
            self.skipTest(f"filesystem rejects a name that is not UTF-8: {error}")
        with open(directory + b"/AGENTS.md", "wb") as handle:
            handle.write(b"# Guide\n")
        shown = "bad-\\udcff-name/CLAUDE.md"
        self.assert_one_problem(f"`{shown}` is missing")

        with open(directory + b"/CLAUDE.md", "wb") as handle:
            handle.write(b"@AGENTS.md")
        self.assert_one_problem(f"`{shown}` must be exactly")
        code, stdout, _ = self.run_validator()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["decision"], "block")

        with open(directory + b"/CLAUDE.md", "wb") as handle:
            handle.write(EXACT)
        self.assertEqual(self.problems(), [])


class GitFailureTests(ValidatorTestCase):
    def not_a_repository(self):
        plain = self.tmp / "plain"
        self.make_layout(plain)
        # Present on disk, so the removed recursive-scan fallback would report it.
        (plain / "src").mkdir()
        (plain / "src/AGENTS.md").write_bytes(b"# Guide\n")
        return plain

    def test_git_failing_is_one_problem(self):
        plain = self.not_a_repository()
        problem = self.assert_one_problem("could not list", "with git", repo=plain)
        self.assertIn("not a git repository", problem)

    def test_git_unavailable_is_one_problem(self):
        empty = self.tmp / "empty-path"
        empty.mkdir()
        with mock.patch.dict(os.environ, {"PATH": str(empty)}):
            problem = self.assert_one_problem("could not list", "with git")
        self.assertIn("'git'", problem)

    def test_git_failure_blocks_in_hook_mode(self):
        code, stdout, stderr = self.run_validator(repo=self.not_a_repository())
        self.assertEqual((code, stderr), (0, ""))
        payload = json.loads(stdout)
        self.assertEqual(payload["decision"], "block")
        self.assertEqual(payload["reason"].count("\n- "), 1)
        self.assertIn("could not list", payload["reason"])


class OutputContractTests(ValidatorTestCase):
    def test_check_mode_clean(self):
        self.pair("src/service")
        self.assertEqual(self.run_validator("--check"), (0, "agent fanout: clean\n", ""))

    def test_check_mode_problems_go_to_stderr(self):
        self.write("src/service/AGENTS.md", b"# Guide\n")
        code, stdout, stderr = self.run_validator("--check")
        self.assertEqual((code, stdout), (1, ""))
        self.assertTrue(stderr.startswith("- `src/service/CLAUDE.md` is missing"), stderr)
        self.assertTrue(stderr.endswith("\n"))

    def test_hook_mode_clean(self):
        self.pair("src/service")
        self.assertEqual(self.run_validator(), (0, "{}\n", ""))

    def test_hook_mode_blocks_and_still_exits_zero(self):
        self.write("src/service/AGENTS.md", b"# Guide\n")
        code, stdout, stderr = self.run_validator()
        self.assertEqual((code, stderr), (0, ""))
        payload = json.loads(stdout)
        self.assertEqual(sorted(payload), ["decision", "followup_message", "reason"])
        self.assertEqual(payload["decision"], "block")
        self.assertEqual(payload["followup_message"], payload["reason"])
        self.assertIn("- `src/service/CLAUDE.md` is missing", payload["reason"])

    def test_script_finds_its_repository_through_a_fanout_symlink(self):
        source = self.repo / SCRIPT_RELATIVE
        source.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT_PATH, source)
        for tool in ROOTS:
            os.symlink(
                Path("../..") / SCRIPT_RELATIVE,
                self.repo / tool / "hooks" / SCRIPT_RELATIVE.name,
            )
        hook = self.repo / ".cursor/hooks" / SCRIPT_RELATIVE.name
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()

        def invoke(*argv):
            return subprocess.run(
                [sys.executable, "-B", str(hook), *argv],
                cwd=elsewhere,
                capture_output=True,
                text=True,
            )

        self.pair("src/service")
        clean = invoke()
        self.assertEqual((clean.returncode, clean.stdout, clean.stderr), (0, "{}\n", ""))
        check = invoke("--check")
        self.assertEqual((check.returncode, check.stdout, check.stderr), (0, "agent fanout: clean\n", ""))

        (self.repo / "src/service/CLAUDE.md").unlink()
        blocked = invoke()
        self.assertEqual((blocked.returncode, blocked.stderr), (0, ""))
        self.assertEqual(json.loads(blocked.stdout)["decision"], "block")
        failed = invoke("--check")
        self.assertEqual((failed.returncode, failed.stdout), (1, ""))
        self.assertIn("`src/service/CLAUDE.md` is missing", failed.stderr)


class FanoutRuleTests(ValidatorTestCase):
    """Pins the skill and hook fanout rules that predate the companion check."""

    def add_skill(self, name="demo"):
        self.write(f"ai-tooling/dev/skills/{name}/SKILL.md", b"# Skill\n")
        return Path("../../ai-tooling/dev/skills") / name

    def test_matching_symlinks_are_clean(self):
        target = self.add_skill()
        for tool in ROOTS:
            os.symlink(target, self.repo / tool / "skills/demo")
        self.assertEqual(self.problems(), [])

    def test_regular_file_in_a_fanout_is_reported(self):
        self.write(".cursor/skills/stray.md", b"# Stray\n")
        self.assert_one_problem(
            "`.cursor/skills/stray.md` is source content, "
            "but root skills fanouts must contain only symlinks"
        )

    def test_entry_missing_from_one_tool_is_reported(self):
        target = self.add_skill()
        for tool in (".cursor", ".codex"):
            os.symlink(target, self.repo / tool / "skills/demo")
        self.assert_one_problem("`skills/demo` is exposed in only", "missing ['.claude']")

    def test_symlink_outside_the_source_trees_is_reported(self):
        self.write("elsewhere/demo/SKILL.md", b"# Skill\n")
        for tool in ROOTS:
            os.symlink(Path("../../elsewhere/demo"), self.repo / tool / "skills/demo")
        problems = self.problems()
        self.assertEqual(len(problems), 3, problems)
        for problem in problems:
            self.assertIn("points outside the discovered `dev/skills` source trees", problem)

    def test_skill_target_without_skill_md_is_reported(self):
        (self.repo / "ai-tooling/dev/skills/demo").mkdir(parents=True)
        for tool in ROOTS:
            os.symlink(Path("../../ai-tooling/dev/skills/demo"), self.repo / tool / "skills/demo")
        problems = self.problems()
        self.assertEqual(len(problems), 3, problems)
        for problem in problems:
            self.assertIn("target is missing `SKILL.md`", problem)

    def test_missing_fanout_directory_is_reported(self):
        (self.repo / ".codex/hooks").rmdir()
        self.assert_one_problem("`.codex/hooks/` is missing")

    def test_fanout_path_that_is_not_a_directory_is_reported(self):
        (self.repo / ".codex/hooks").rmdir()
        (self.repo / ".codex/hooks").write_bytes(b"")
        self.assert_one_problem("`.codex/hooks/` is not a directory")

    def test_targets_that_differ_across_tools_are_reported(self):
        self.add_skill("demo")
        other = self.add_skill("other")
        for tool in (".cursor", ".codex"):
            os.symlink(Path("../../ai-tooling/dev/skills/demo"), self.repo / tool / "skills/demo")
        os.symlink(other, self.repo / ".claude/skills/demo")
        self.assert_one_problem("`skills/demo` fanout targets differ across tools")

    def test_symlink_to_a_missing_source_is_reported(self):
        (self.repo / "ai-tooling/dev/skills").mkdir(parents=True)
        for tool in ROOTS:
            os.symlink(Path("../../ai-tooling/dev/skills/gone"), self.repo / tool / "skills/gone")
        problems = self.problems()
        self.assertEqual(len(problems), 3, problems)
        for problem in problems:
            self.assertIn("points to a missing source target", problem)

    def test_unreadable_fanout_is_a_problem_not_a_crash(self):
        with mock.patch.object(
            self.validator, "fanout_problems", side_effect=PermissionError(13, "Permission denied")
        ):
            self.assert_one_problem("could not read the skill and hook fanouts")
            code, stdout, stderr = self.run_validator()
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(json.loads(stdout)["decision"], "block")


if __name__ == "__main__":
    unittest.main()
