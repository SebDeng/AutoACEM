"""The four standalone tools, called in this process (DESIGN §3.34).

A call is the tool's own ``main(argv)`` with ``--json``, so the code that runs is the code a
person runs by hand, and no tool changes for it. The tool's one JSON object is the result; a
refusal probetune prints as a line on stderr becomes the reason. Each tool keeps its own
AutoScript connection, policy, stop file and run record: the step journals the call, with its
authority and the record's path.

Before a column call, the tool's local policy must name ``tem.stop_flag`` as its ``stop_file``,
so the operator's E-stop stops the tool too, and the site's backend must match: a tool's
simulator only on the twin, a tool's column only off it.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from ..errors import SafetyError

if TYPE_CHECKING:
    from ..config import SiteConfig

#: The tools the package steps call, by their import names.
TOOLS: tuple[str, ...] = ("stemnav", "stemfocus", "zonewalk", "probetune")


class ToolRefused(SafetyError):
    """A tool call the trial will not make: not configured, the wrong backend, no E-stop."""


@dataclass
class ToolReply:
    """What one call of a tool gave: its exit code and its one result object."""

    tool: str
    argv: list[str]
    code: int
    result: dict[str, Any]
    stderr: str = ""

    @property
    def command(self) -> str:
        return self.argv[0] if self.argv else ""

    @property
    def status(self) -> str:
        return str(self.result.get("status") or "failed")

    @property
    def reason(self) -> str:
        return str(self.result.get("reason") or "")

    @property
    def done(self) -> bool:
        return self.status == "done"

    @property
    def record(self) -> str | None:
        value = self.result.get("record")
        return str(value) if value else None


class _Tee(io.TextIOBase):
    """Keep what a tool says on stderr, and still show it as it comes."""

    encoding = "utf-8"

    def __init__(self, shown: TextIO) -> None:
        self.kept = io.StringIO()
        self._shown = shown

    def write(self, text: str) -> int:
        self.kept.write(text)
        with contextlib.suppress(Exception):
            self._shown.write(text)
        return len(text)

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            self._shown.flush()


def _last_object(text: str) -> dict[str, Any] | None:
    """The tool's result: its one JSON object, the last line that is one."""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def call(tool: str, argv: list[str]) -> ToolReply:
    """Run ``<tool> argv`` in this process and return its result object."""
    if tool not in TOOLS:
        raise ToolRefused(f"{tool!r} is not one of the trial's tools: {', '.join(TOOLS)}")
    main = importlib.import_module(f"{tool}.cli").main
    out, err = io.StringIO(), _Tee(sys.stderr)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = int(main(list(argv)) or 0)
        except SystemExit as exc:  # argparse's usage error; probetune's has no JSON form
            code = exc.code if isinstance(exc.code, int) else 2
    said = err.kept.getvalue()
    result = _last_object(out.getvalue())
    if result is None:
        lines = [line.strip() for line in said.splitlines() if line.strip()]
        last = lines[-1] if lines else f"{tool} {argv[0] if argv else ''} printed no result"
        refused = last.startswith("refused:") or "error:" in last or "usage:" in last
        reason = last.removeprefix("refused:").strip()
        result = {"status": "refused" if refused else "failed", "reason": reason}
    return ToolReply(tool, list(argv), code, result, said)


def _same_file(a: str | Path, b: str | Path) -> bool:
    def norm(p: str | Path) -> str:
        return os.path.normcase(os.path.abspath(os.path.expanduser(str(p))))

    return norm(a) == norm(b)


def check(config: SiteConfig, tool: str) -> None:
    """Refuse a call of ``tool`` the site is not set up for; nothing is sent on a refusal."""
    cfg = getattr(config.trial, tool, None)
    if cfg is None:
        raise ToolRefused(
            f"trial.{tool} is not configured: the site config names no backend for {tool} "
            "(DESIGN §3.34), so nothing was sent"
        )
    twin = config.backend.kind == "twin"
    if cfg.backend == "sim" and not twin:
        raise ToolRefused(
            f"trial.{tool} is the tool's simulator, but the site's backend is "
            f"{config.backend.kind}: the step would report what a simulator did"
        )
    if cfg.backend == "column" and twin:
        raise ToolRefused(f"trial.{tool} drives a column, but the site's backend is the twin")
    if cfg.backend != "column":
        return
    flag = config.tem.stop_flag
    if flag is None:
        raise ToolRefused(
            f"tem.stop_flag is not configured: the operator's E-stop could not stop {tool}, "
            "so it will not run. Set tem.stop_flag in the site config"
        )
    try:
        profiles = importlib.import_module(f"{tool}.profile")
        default = importlib.import_module(f"{tool}.cli").DEFAULT_PROFILE
        profile = profiles.Profile.load(cfg.profile or default, policy=cfg.policy)
    except Exception as exc:  # any failure to read it is a refusal, said
        raise ToolRefused(
            f"{tool}'s profile or policy ({cfg.policy}) could not be read: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    named = profile.policy.stop_file
    if not named or not _same_file(named, flag):
        raise ToolRefused(
            f"{tool}'s policy {cfg.policy} names stop_file {named or 'none'}, not the E-stop "
            f"flag {flag}: the operator's E-stop would not stop it. Set stop_file to {flag} "
            "in that policy"
        )


def argv_for(
    config: SiteConfig,
    tool: str,
    command: str,
    args: list[str],
    *,
    ledger: Path | None = None,
    started_by: str | None = None,
) -> list[str]:
    """The arguments a call of the tool takes from the site config.

    probetune's gateway and AutoScript addresses come from ``corrector:`` and ``backend:``, and
    its ledger is the journal's (``autoacem corrector``'s); the other three tools read their
    host from their own policy file.
    """
    check(config, tool)
    cfg = getattr(config.trial, tool)
    out = [command]
    if tool == "probetune" and cfg.backend == "column":
        corrector = config.corrector
        if corrector is None:
            raise ToolRefused("probetune needs the corrector: block (its gateway's host and port)")
        out += ["--backend", "ceos", "--host", corrector.host, "--port", str(corrector.port)]
        host = getattr(config.backend, "host", None)
        if host:
            out += ["--autoscript-host", str(host)]
            port = getattr(config.backend, "port", None)
            if port:
                out += ["--autoscript-port", str(port)]
        if ledger is not None:
            out += ["--ledger", str(ledger)]
    else:
        out += ["--backend", cfg.backend]
    if cfg.policy is not None:
        out += ["--policy", str(cfg.policy)]
    if cfg.state_dir is not None:
        out += ["--state-dir", str(cfg.state_dir)]
    if cfg.profile:
        out += ["--profile", cfg.profile]
    if cfg.seed is not None:
        out += ["--seed", str(cfg.seed)]
    if cfg.scenario:
        out += ["--scenario", cfg.scenario]
    out += list(args)
    if tool == "probetune":
        # ``measure`` prints its JSON by itself and takes neither flag.
        if command == "tune":
            if started_by:
                out += ["--started-by", started_by]
            out.append("--json")
    else:
        out.append("--json")
    return out


__all__ = ["TOOLS", "ToolRefused", "ToolReply", "argv_for", "call", "check"]
