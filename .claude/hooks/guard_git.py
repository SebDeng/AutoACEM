"""Claude Code PreToolUse guard: the git moves an agent may not make here.

Wired in ``.claude/settings.json`` for every Bash call. It reads the hook
payload on stdin and exits 2 with the reason on stderr (Claude Code shows
that to the agent and cancels the call) when a command would:

* create a commit on ``main`` — commit, merge without ``--ff-only``,
  cherry-pick, revert, am;
* push to ``main`` — an explicit refspec, ``HEAD`` or a bare ``git push``
  while on ``main``, ``--all`` / ``--mirror``;
* force-push — ``--force``, ``-f`` or a ``+refspec`` anywhere;
  ``--force-with-lease`` stays allowed on a branch that is not ``main``;
* skip the git hooks (``--no-verify``, ``commit -n``) or repoint them
  (``core.hooksPath`` anywhere but ``.githooks``);
* define a git alias, which could hide any of the above;
* delete ``main``, rewrite history (``filter-repo`` / ``filter-branch``), or
  merge a pull request past the branch rules (``gh pr merge --admin``).

A command inside ``bash -c`` / ``sh -c`` / ``eval`` is checked the same way,
and an alias the person already has (``git p`` for ``git push``) is expanded
before it is judged. A script file or a program that calls git itself is
not visible here; ``.githooks/`` and the GitHub ruleset catch those.

Everything else passes. The guard binds the agent, not the person: a human
in their own terminal is not affected, which is the escape hatch. CLAUDE.md
("Collaboration") states the rules; ``.githooks/`` enforces the commit and
push half for every git client, Codex and hand-typed commands included.

Stdlib only, so it runs under any Python 3.9+ (``uv run --no-project``).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable

PROTECTED = frozenset({"main", "master"})
_OPERATORS = frozenset({"&&", "||", ";", "|", "&", "(", ")", "|&", ";;"})
# git options that take a separate value: skipped when looking for the subcommand.
_GIT_VALUE_OPTIONS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace"})
_PUSH_VALUE_OPTIONS = frozenset(
    {"--repo", "-o", "--push-option", "--receive-pack", "--exec", "--signed"}
)
_COMMIT_VALUE_OPTIONS = frozenset(
    {
        "-m", "--message", "-F", "--file", "-c", "-C", "--reuse-message",
        "--reedit-message", "--author", "--date", "--fixup", "--squash",
        "--trailer", "-t", "--template", "--cleanup",
    }
)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\s*(?=\n|$)", re.DOTALL)

_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh"})
_PREFIXES = frozenset({"env", "command", "builtin", "exec", "nohup", "time", "sudo"})
# Subcommands that are never aliases worth looking up (saves a git call each).
_BUILTINS = frozenset(
    {
        "add", "am", "apply", "bisect", "blame", "branch", "checkout", "cherry-pick",
        "clean", "clone", "commit", "config", "describe", "diff", "fetch", "filter-branch",
        "filter-repo", "grep", "init", "log", "ls-files", "ls-remote", "merge", "merge-base",
        "mv", "pull", "push", "rebase", "reflog", "remote", "reset", "restore", "rev-list",
        "rev-parse", "revert", "rm", "show", "stash", "status", "switch", "symbolic-ref",
        "tag", "worktree", "cat-file", "for-each-ref", "check-ignore", "shortlog",
    }
)
_CONFIG_READS = frozenset({"--get", "--get-all", "--get-regexp", "--list", "-l", "get", "list"})
_MAX_DEPTH = 5

BranchOf = Callable[[str], "str | None"]
AliasOf = Callable[[str, str], "str | None"]


def current_branch(cwd: str) -> str | None:
    """The branch checked out in ``cwd``; None when detached or not a repository."""
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "symbolic-ref", "--quiet", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    name = out.stdout.strip()
    return name or None


def git_alias(cwd: str, name: str) -> str | None:
    """The person's git alias ``name`` as seen from ``cwd``, or None."""
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "config", "--get", f"alias.{name}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip()
    return value or None


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple commands, as token lists.

    Heredoc bodies are dropped (a commit message is not a command), newlines
    become separators, and quoting is respected so ``-m "a && b"`` stays one
    token. A command shlex cannot read comes back as one raw segment.
    """
    text = _HEREDOC.sub("", command).replace("\n", " ; ")
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return [text.split()]
    out: list[list[str]] = [[]]
    for token in tokens:
        if token in _OPERATORS:
            out.append([])
        else:
            out[-1].append(token)
    return [s for s in out if s]


def _short(ref: str) -> str:
    return ref.removeprefix("refs/heads/")


def _check_git(
    args: list[str], cwd: str, branch_of: BranchOf, alias_of: AliasOf, depth: int = 0
) -> str | None:
    """Reason to refuse ``git <args>`` run in ``cwd``, or None."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        option = args[i]
        if option == "-C" and i + 1 < len(args):
            cwd = os.path.join(cwd, args[i + 1])
        if option == "-c" and i + 1 < len(args):
            setting = args[i + 1].lower()
            if "hookspath" in setting:
                return "repointing core.hooksPath bypasses the repository's git hooks"
            if setting.startswith("alias."):
                return "an agent does not define git aliases; run the git command itself"
        i += 2 if option in _GIT_VALUE_OPTIONS else 1
    if i >= len(args):
        return None
    sub, rest = args[i], args[i + 1 :]

    if sub not in _BUILTINS and depth < _MAX_DEPTH:
        alias = alias_of(cwd, sub)
        if alias:
            if alias.startswith("!"):
                inner = alias[1:] + " " + " ".join(shlex.quote(a) for a in rest)
                return check(inner, cwd, branch_of, alias_of, depth + 1)
            try:
                expanded = shlex.split(alias)
            except ValueError:
                expanded = alias.split()
            return _check_git(expanded + rest, cwd, branch_of, alias_of, depth + 1)

    def on_main() -> str | None:
        branch = branch_of(cwd)
        return branch if branch in PROTECTED else None

    if sub in {"filter-repo", "filter-branch"}:
        return f"`git {sub}` rewrites history; ask your human to do it, if at all"
    if sub == "config" and any("hookspath" in a.lower() for a in rest):
        values = [a for a in rest if not a.startswith("-") and "hookspath" not in a.lower()]
        reading = any(a in _CONFIG_READS for a in rest)
        widened = any(a in {"--global", "--system", "--file", "-f"} for a in rest)
        if not reading and (values != [".githooks"] or widened or "--unset" in rest):
            return "core.hooksPath belongs to the repository: only `.githooks` is allowed"
    defines_alias = any(a.lower().startswith("alias.") for a in rest)
    if sub == "config" and defines_alias and not any(a in _CONFIG_READS for a in rest):
        return "an agent does not define git aliases; run the git command itself"
    if sub == "commit":
        skip = False
        for a in rest:
            if skip:
                skip = False
                continue
            if a in _COMMIT_VALUE_OPTIONS:
                skip = True
                continue
            if a == "--no-verify" or (
                a.startswith("-") and not a.startswith("--") and "n" in a[1:].split("=")[0]
                and not any(a.startswith(o) for o in ("-m", "-F", "-c", "-C", "-t"))
            ):
                return "`--no-verify` skips the repository's git hooks"
    if sub in {"commit", "cherry-pick", "revert", "am"} or (
        sub == "merge" and "--ff-only" not in rest and "--abort" not in rest
    ):
        branch = on_main()
        if branch:
            return (
                f"this would create a commit on `{branch}`. Work on a branch: "
                "`git switch -c <your-name>/<topic>`, then open a pull request"
            )
    if sub == "branch" and any(a in {"-D", "-d", "--delete"} for a in rest):
        named = [a for a in rest if not a.startswith("-")]
        if any(_short(a) in PROTECTED for a in named):
            return "deleting `main` is not something an agent does"
    if sub == "push":
        return _check_push(rest, cwd, branch_of)
    return None


def _check_push(rest: list[str], cwd: str, branch_of: BranchOf) -> str | None:
    positional: list[str] = []
    force = delete = everything = False
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a in _PUSH_VALUE_OPTIONS:
            skip = True
            continue
        if a in {"--force", "-f"} or (a.startswith("-") and not a.startswith("--") and "f" in a):
            force = True
        elif a in {"--delete", "-d"}:
            delete = True
        elif a in {"--all", "--mirror", "--branches"}:
            everything = True
        elif a == "--no-verify":
            return "`--no-verify` skips the repository's pre-push hook"
        elif not a.startswith("-"):
            positional.append(a)
    if everything:
        return "`git push --all/--mirror` pushes `main` too; push your branch by name"
    refspecs = positional[1:]
    if not refspecs:
        branch = branch_of(cwd)
        refspecs = [branch] if branch else []
    for spec in refspecs:
        plus = spec.startswith("+")
        spec = spec.lstrip("+")
        source, _, dest = spec.partition(":")
        if not dest:
            dest = source
        if dest == "HEAD":
            dest = branch_of(cwd) or "HEAD"
        dest = _short(dest)
        if dest in PROTECTED:
            if delete or (source == "" and ":" in spec):
                return "deleting `main` on the remote is not something an agent does"
            return (
                f"pushing to `{dest}` is not allowed; push your branch and open a pull "
                "request (`gh pr create`)"
            )
        if plus:
            force = True
    if force:
        return (
            "plain force-push is not allowed; on your own branch use "
            "`git push --force-with-lease`"
        )
    return None  # --force-with-lease off main is allowed: it never matched `force`


def _check_gh(args: list[str]) -> str | None:
    if args[:2] == ["pr", "merge"] and "--admin" in args:
        return "`gh pr merge --admin` merges past the branch rules"
    if args[:2] == ["repo", "delete"]:
        return "deleting a repository is not something an agent does"
    return None


def check(
    command: str,
    cwd: str,
    branch_of: BranchOf = current_branch,
    alias_of: AliasOf = git_alias,
    depth: int = 0,
) -> str | None:
    """The reason to refuse ``command`` (a Bash tool call in ``cwd``), or None."""
    for tokens in _segments(command):
        # `env X=1 git ...`, `X=1 git ...`, `sudo git ...` and the like
        while tokens and (
            tokens[0] in _PREFIXES or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0])
        ):
            tokens = tokens[1:]
        if not tokens:
            continue
        head = os.path.basename(tokens[0])
        reason = None
        if head == "cd" and len(tokens) > 1:
            cwd = os.path.join(cwd, os.path.expanduser(tokens[1]))
            continue
        if head in {"git", "git.exe"}:
            reason = _check_git(tokens[1:], cwd, branch_of, alias_of, depth)
        elif head in {"gh", "gh.exe"}:
            reason = _check_gh(tokens[1:])
        elif depth < _MAX_DEPTH and head == "eval":
            reason = check(" ".join(tokens[1:]), cwd, branch_of, alias_of, depth + 1)
        elif depth < _MAX_DEPTH and head in _SHELLS:
            # bash -c 'cmd', bash -lc 'cmd': the string after the option holding `c`
            for j, token in enumerate(tokens[1:-1], start=1):
                if token.startswith("-") and not token.startswith("--") and "c" in token:
                    reason = check(tokens[j + 1], cwd, branch_of, alias_of, depth + 1)
                    break
        if reason:
            return reason
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0  # not a payload we understand: never block on our own failure
    if payload.get("tool_name") != "Bash":
        return 0
    command = (payload.get("tool_input") or {}).get("command") or ""
    cwd = payload.get("cwd") or os.getcwd()
    reason = check(command, cwd)
    if reason is None:
        return 0
    print(
        f"Blocked by the repository's git guard (.claude/hooks/guard_git.py): {reason}. "
        "The rules are in CLAUDE.md, section Collaboration. If this is genuinely "
        "needed, ask your human to run it in their own terminal.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
