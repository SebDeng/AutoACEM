"""The step log: every observation, decision and column action, why, and on whose word.

The log is ``<root>/runs/<date>/log.jsonl``, one JSON object per line, so a
day's log continues across processes. Each entry answers:

* ``what``    the observation, decision or action;
* ``why``     the reason, in the agent's words at the time (never rewritten);
* ``src``     where the reason came from, each tagged ``guide`` (field guide,
  SOP), ``screen`` (a frame), ``user`` (the people running the experiment),
  ``repo`` (AutoACEM code or docs) or ``knowledge`` (general knowledge);
* ``expect``  what should be seen afterwards; ``saw`` what was seen;
* ``verdict`` ``ok`` | ``unexpected`` | ``failed`` | ``unverified`` | ``n/a``.

An action entry is written by ``autoacem tem`` from the plan driver's own
provenance (``PlanDriver.provenance``), never from a separate narration: the
exact messages the column received and how each ended ride in ``steps``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..plans.messages import SOURCE_KINDS

KINDS: tuple[str, ...] = ("observe", "plan", "act", "verify", "deviation", "note", "estop")
VERDICTS: tuple[str, ...] = ("ok", "unexpected", "failed", "unverified", "n/a")


def parse_src(items: Any) -> list[dict[str, str]]:
    """``"kind:ref"`` strings (or ready dicts) as ``[{"type", "ref"}]``; an unknown kind raises."""
    out: list[dict[str, str]] = []
    for item in items or []:
        if isinstance(item, dict):
            kind, ref = str(item.get("type", "")), str(item.get("ref", ""))
        else:
            kind, _, ref = str(item).partition(":")
        kind = kind.strip()
        if kind not in SOURCE_KINDS:
            raise ValueError(f"source type {kind!r} is not one of {SOURCE_KINDS} (write kind:ref)")
        out.append({"type": kind, "ref": ref.strip()})
    return out


def src_pairs(items: Any) -> tuple[tuple[str, str], ...]:
    """The same sources as the ``(kind, ref)`` pairs an ``Intent`` carries."""
    return tuple((s["type"], s["ref"]) for s in parse_src(items))


class Journal:
    """One day's append-only step log under ``root``."""

    def __init__(self, root: Path | None = None, date: str | None = None) -> None:
        self.root = Path(root) if root is not None else Path.cwd()
        self.date = date

    def run_dir(self) -> Path:
        folder = self.root / "runs" / (self.date or time.strftime("%Y-%m-%d"))
        (folder / "frames").mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def path(self) -> Path:
        return self.run_dir() / "log.jsonl"

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _next_seq(self) -> int:
        if not self.path.exists():
            return 1
        text = self.path.read_text(encoding="utf-8")
        return sum(1 for line in text.splitlines() if line.strip()) + 1

    def add(
        self,
        kind: str,
        what: str,
        why: str = "",
        src: Any = None,
        expect: str = "",
        saw: str = "",
        verdict: str = "n/a",
        frames: Any = None,
        cmd: str = "",
        result: str = "",
        t: str | None = None,
        backfilled: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        """Append one entry; the field order and names are fixed."""
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r} is not one of {KINDS}")
        if verdict not in VERDICTS:
            raise ValueError(f"verdict {verdict!r} is not one of {VERDICTS}")
        entry: dict[str, Any] = {
            "seq": self._next_seq(),
            "t": t or time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
            "what": what,
            "why": why,
            "src": parse_src(src),
            "expect": expect,
            "saw": saw,
            "verdict": verdict,
            "frames": list(frames or []),
            "cmd": cmd,
            "result": result,
        }
        if backfilled:
            entry["backfilled"] = True
        entry.update(extra)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def report(self) -> Path:
        """``runs/<date>/report.md``: every entry, its reasons, results and frames."""
        folder = self.run_dir()
        entries = self.entries()
        counts = dict.fromkeys(SOURCE_KINDS, 0)
        for entry in entries:
            for source in entry.get("src", []):
                counts[source["type"]] = counts.get(source["type"], 0) + 1
        lines = [
            f"# Agent-driven experiment log, {folder.name}",
            "",
            f"{len(entries)} entries. Reasons cited by source: "
            + ", ".join(f"{k} {v}" for k, v in counts.items()),
            "",
        ]
        for entry in entries:
            tag = " *(backfilled)*" if entry.get("backfilled") else ""
            lines.append(f"## {entry['seq']}. [{entry['kind']}] {entry['what']}{tag}")
            lines.append(f"`{entry['t']}` · verdict: **{entry['verdict']}**")
            if entry.get("why"):
                lines.append(f"\n**Why:** {entry['why']}")
            for source in entry.get("src", []):
                lines.append(f"- *{source['type']}*: {source['ref']}")
            for key, label in (
                ("cmd", "Command"),
                ("result", "Result"),
                ("expect", "Expected"),
                ("saw", "Saw"),
            ):
                if entry.get(key):
                    value = f"`{entry[key]}`" if key == "cmd" else entry[key]
                    lines.append(f"\n**{label}:** {value}")
            for warning in entry.get("frame_warnings", []):
                lines.append(f"\n**Frame warning:** {warning}")
            for frame in entry.get("frames", []):
                lines.append(f"\n![{frame}]({frame})")
            lines.append("")
        out = folder / "report.md"
        out.write_text("\n".join(lines), encoding="utf-8")
        return out


__all__ = ["KINDS", "VERDICTS", "Journal", "parse_src", "src_pairs"]
