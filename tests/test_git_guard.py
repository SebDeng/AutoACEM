"""The repository guards (CLAUDE.md): what an agent and git refuse.

Two layers, both tested for real: the Claude Code PreToolUse guard
(``.claude/hooks/guard_git.py``) as a decision function and through its
stdin/exit-code contract, and the git hooks (``.githooks/``) in a scratch
repository with a bare remote.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / ".claude" / "hooks" / "guard_git.py"
HOOKS = ROOT / ".githooks"

_spec = importlib.util.spec_from_file_location("guard_git", GUARD)
assert _spec is not None and _spec.loader is not None
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def _on(branch: str | None):
    return lambda cwd: branch


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'fix'",
        "git commit -am 'fix'",
        "git merge feature",
        "git cherry-pick abc123",
        "git revert HEAD",
        "cd sub && git commit -m 'x'",
        "git -C . commit -m x",
    ],
)
def test_no_commit_is_made_on_main(command: str) -> None:
    reason = guard.check(command, "/repo", _on("main"))
    assert reason and "branch" in reason


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'fix'",
        "git merge main",
        "git commit -m 'push to main && force'",  # words inside a message are not commands
        "git commit -F - <<'EOF'\nnever git push --force origin main\nEOF",
    ],
)
def test_work_on_a_branch_commits_freely(command: str) -> None:
    assert guard.check(command, "/repo", _on("alice/drift-fix")) is None


def test_main_may_still_be_updated_from_the_remote() -> None:
    for command in ("git pull", "git merge --ff-only origin/main", "git fetch origin"):
        assert guard.check(command, "/repo", _on("main")) is None


@pytest.mark.parametrize(
    ("command", "branch"),
    [
        ("git push origin main", "alice/x"),
        ("git push origin HEAD:main", "alice/x"),
        ("git push origin alice/x:refs/heads/main", "alice/x"),
        ("git push origin HEAD", "main"),
        ("git push", "main"),
        ("git push --all origin", "alice/x"),
        ("git push --mirror origin", "alice/x"),
    ],
)
def test_main_is_never_pushed_to(command: str, branch: str) -> None:
    assert guard.check(command, "/repo", _on(branch)) is not None


def test_deleting_main_is_refused_locally_and_remotely() -> None:
    for command in ("git push origin :main", "git push origin --delete main", "git branch -D main"):
        reason = guard.check(command, "/repo", _on("alice/x"))
        assert reason and "main" in reason


@pytest.mark.parametrize(
    "command",
    ["git push --force origin alice/x", "git push -f", "git push origin +alice/x"],
)
def test_plain_force_push_is_refused_even_on_a_branch(command: str) -> None:
    reason = guard.check(command, "/repo", _on("alice/x"))
    assert reason and "force-with-lease" in reason


def test_a_branch_is_pushed_and_rebased_onto_with_a_lease() -> None:
    for command in (
        "git push -u origin HEAD",
        "git push origin alice/x",
        "git push --force-with-lease origin alice/x",
        "git push origin --delete alice/old",
    ):
        assert guard.check(command, "/repo", _on("alice/x")) is None


@pytest.mark.parametrize(
    "command",
    [
        "git commit --no-verify -m x",
        "git commit -n -m x",
        "git push --no-verify origin alice/x",
        "git -c core.hooksPath=/dev/null commit -m x",
        "git config core.hooksPath ''",
        "git filter-repo --path secrets --invert-paths",
        "git filter-branch --tree-filter 'rm x' HEAD",
        "gh pr merge 12 --admin --merge",
        "gh repo delete alice/x --yes",
    ],
)
def test_the_hooks_and_the_history_are_not_bypassed(command: str) -> None:
    assert guard.check(command, "/repo", _on("alice/x")) is not None


@pytest.mark.parametrize(
    "command",
    [
        "bash -c 'git push origin main'",
        "sh -lc \"cd sub && git commit -m x\"",
        "zsh -c 'git push --force origin alice/x'",
        "eval \"git push origin main\"",
        "bash -c \"bash -c 'git push origin main'\"",
    ],
)
def test_a_shell_wrapper_does_not_hide_the_command(command: str) -> None:
    assert guard.check(command, "/repo", _on("main")) is not None


def test_a_harmless_shell_wrapper_passes() -> None:
    assert guard.check("bash -c 'echo hi && uv run pytest'", "/repo", _on("main")) is None


@pytest.mark.parametrize(
    "command",
    [
        "git config alias.p push",
        "git config --global alias.sync '!git push origin main'",
        "git -c alias.p=push p origin main",
    ],
)
def test_an_agent_does_not_define_aliases(command: str) -> None:
    reason = guard.check(command, "/repo", _on("alice/x"))
    assert reason and "alias" in reason


def test_the_persons_own_aliases_are_expanded_before_judging() -> None:
    aliases = {"p": "push", "ci": "commit -m", "sync": "!git push origin main"}

    def alias_of(cwd: str, name: str) -> str | None:
        return aliases.get(name)

    assert guard.check("git p origin main", "/repo", _on("alice/x"), alias_of) is not None
    assert guard.check("git sync", "/repo", _on("alice/x"), alias_of) is not None
    assert guard.check("git ci 'fix'", "/repo", _on("main"), alias_of) is not None
    assert guard.check("git p origin alice/x", "/repo", _on("alice/x"), alias_of) is None
    assert guard.check("git config --get alias.p", "/repo", _on("alice/x"), alias_of) is None


def test_only_the_repositorys_hooks_path_may_be_set() -> None:
    allowed = "git config core.hooksPath .githooks"
    assert guard.check(allowed, "/repo", _on("main")) is None
    assert guard.check("git config --get core.hooksPath", "/repo", _on("main")) is None
    for command in (
        "git config core.hooksPath /tmp/nothing",
        "git config --unset core.hooksPath",
        "git config --global core.hooksPath .githooks",
    ):
        assert guard.check(command, "/repo", _on("main")) is not None


def test_everything_else_passes() -> None:
    for command in (
        "uv run pytest tests/ -q",
        "gh pr create --fill",
        "gh pr merge 12 --merge",
        "git status && git diff --stat",
        "echo 'git push origin main'",
    ):
        assert guard.check(command, "/repo", _on("main")) is None


def _run_guard(command: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd)}
    return subprocess.run(
        [sys.executable, str(GUARD)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_the_hook_contract_blocks_with_exit_2_and_says_why(tmp_path: Path) -> None:
    blocked = _run_guard("git push origin main", tmp_path)
    assert blocked.returncode == 2
    assert "CLAUDE.md" in blocked.stderr and "pull request" in blocked.stderr
    assert _run_guard("ls", tmp_path).returncode == 0
    # A payload it cannot read never blocks: the guard fails open on itself.
    garbled = subprocess.run(
        [sys.executable, str(GUARD)], input="not json", capture_output=True, text=True,
        timeout=30, check=False,
    )
    assert garbled.returncode == 0


def test_claude_code_runs_the_guard_and_installs_the_git_hooks() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    pre = settings["hooks"]["PreToolUse"]
    assert any(
        entry["matcher"] == "Bash" and "guard_git.py" in hook["command"]
        for entry in pre
        for hook in entry["hooks"]
    )
    start = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    assert "core.hooksPath .githooks" in start


# -- the git hooks, in a scratch repository ------------------------------------------

needs_bash = pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32",
    reason="the hook scripts are bash; Windows runs them through Git's own bash",
)


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
        check=check,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    _git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "init", "-b", "main", str(work))
    (work / "README").write_text("seed\n")
    _git(work, "add", "README")
    _git(work, "commit", "-m", "seed")  # before the hooks: the repository's first commit
    _git(work, "remote", "add", "origin", str(remote))
    _git(work, "push", "origin", "main")
    _git(work, "config", "core.hooksPath", str(HOOKS))
    return work


@needs_bash
def test_git_refuses_a_commit_on_main(repo: Path) -> None:
    (repo / "a.txt").write_text("a\n")
    _git(repo, "add", "a.txt")
    result = _git(repo, "commit", "-m", "a", check=False)
    assert result.returncode != 0 and "no commits on 'main'" in result.stderr


@needs_bash
def test_git_takes_a_branch_commit_and_its_push_but_never_a_push_to_main(repo: Path) -> None:
    _git(repo, "switch", "-c", "alice/a")
    (repo / "a.txt").write_text("a\n")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "a")
    assert _git(repo, "push", "origin", "alice/a", check=False).returncode == 0
    to_main = _git(repo, "push", "origin", "alice/a:main", check=False)
    assert to_main.returncode != 0 and "pull request" in to_main.stderr
    forced = _git(repo, "push", "--force", "origin", "HEAD:main", check=False)
    assert forced.returncode != 0


@needs_bash
def test_git_refuses_large_files_and_keys(repo: Path) -> None:
    _git(repo, "switch", "-c", "alice/b")
    (repo / "frames.bin").write_bytes(b"\0" * (6 * 1024 * 1024))
    _git(repo, "add", "frames.bin")
    big = _git(repo, "commit", "-m", "data", check=False)
    assert big.returncode != 0 and "limit is 5 MB" in big.stderr
    _git(repo, "rm", "--cached", "-q", "frames.bin")
    token = "sk-" + "ant-" + "a1B2" * 8  # built here so this file holds no token
    (repo / "keys.py").write_text(f"KEY = '{token}'\n")
    _git(repo, "add", "keys.py")
    key = _git(repo, "commit", "-m", "keys", check=False)
    assert key.returncode != 0 and "API token" in key.stderr


# -- autoacem doctor ----------------------------------------------------------------


def test_doctor_reports_whether_the_hooks_are_active(monkeypatch) -> None:
    from autoacem import cli

    answers = iter([".githooks\n", ""])

    def fake_run(args, **kwargs):
        assert args[-2:] == ["--get", "core.hooksPath"]
        return subprocess.CompletedProcess(args, 0, stdout=next(answers), stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli._check_git_hooks().startswith("pre-commit and pre-push active")
    detail = cli._check_git_hooks()
    assert detail.startswith("NOT active") and "config core.hooksPath .githooks" in detail

