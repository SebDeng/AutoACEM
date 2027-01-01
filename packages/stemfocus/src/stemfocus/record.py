"""A run's record, and what a report makes of it.

A run writes one JSON object per line as it happens, so a crash leaves everything up to the crash. The first
line holds the whole profile and configuration, and the last says what still stands.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def now() -> datetime:
    """The wall clock, as an aware local time: a record says which day and which zone it means."""
    return datetime.now(UTC).astimezone()


class EventLog:
    """A sink: appends each event as one line, flushed."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, event: dict[str, Any]) -> None:
        self._fh.write(json.dumps(event, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_events(path: Path) -> list[dict[str, Any]]:
    """Every complete event in a record; a half-written last line is left out."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summary(path: Path) -> dict[str, Any]:
    """What a record says, as one object. A record with no end is said to have none."""
    events = read_events(path)
    end = next((e for e in reversed(events) if e.get("event") == "end"), None)
    start = next((e for e in events if e.get("event") == "start"), {})
    out: dict[str, Any] = {
        "record": str(path),
        "run": start.get("run"),
        "column": start.get("column"),
        "start": start.get("config", {}).get("start"),
        "pairs": [_pair(e) for e in events if e.get("event") == "pair"],
        "sweeps": [
            {k: e.get(k) for k in ("centre_m", "peak_m", "bracketed", "contrast", "texture_at_best")}
            for e in events
            if e.get("event") == "sweep"
        ],
        "walks": [
            {k: e.get(k) for k in ("peak_z_m", "bracketed", "contrast", "frames")}
            for e in events
            if e.get("event") == "walk"
        ],
        "fallback": next((e.get("why") for e in events if e.get("event") == "fallback"), None),
        "frames": sum(1 for e in events if e.get("event") == "frame"),
    }
    if end is None:
        out.update(status="unfinished", reason="the record has no end: the run died or is running")
        return out
    for key in ("status", "reason", "stands", "minutes", "near_focus", "objective_m",
                "rings_objective_m", "rulers_differ_m", "walked"):
        if key in end:
            out[key] = end[key]
    return out


def _pair(event: dict[str, Any]) -> dict[str, Any]:
    keys = ("stage", "axis", "start_m", "step_m", "focus_m", "at_edge", "texture_a", "texture_b")
    return {k: event.get(k) for k in keys}


def _num(value: float | None, spec: str, scale: float = 1.0) -> str:
    """A number that a record may hold as null: a score it could not take is not a number."""
    return "unread" if value is None else format(value * scale, spec)


def report_text(s: dict[str, Any]) -> str:
    """A person's reading of :func:`summary`."""
    lines = [f"{s.get('status')}: {s.get('reason') or 'near focus'}", f"record: {s.get('record')}"]
    for p in s.get("pairs", []):
        unit, scale = ("um", 1e6) if p.get("axis") == "z" else ("nm", 1e9)
        edge = "  ON THE END OF ITS SEARCH" if p.get("at_edge") else ""
        lines.append(
            f"  {p.get('stage'):7s} from {_num(p['start_m'], '+9.3f', scale)} {unit}: focus at "
            f"{_num(p['focus_m'], '+9.3f', scale)} {unit}; texture {_num(p['texture_a'], '.2f')}, "
            f"{_num(p['texture_b'], '.2f')}{edge}"
        )
    if s.get("fallback"):
        lines.append(f"  fell back on the Z walk: {s['fallback']}")
    for w in s.get("walks", []):
        lines.append(
            f"  walk   {w['frames']} frames: peak at Z {_num(w['peak_z_m'], '+.3f', 1e6)} um, "
            f"contrast {_num(w['contrast'], '.2f')}"
        )
    for w in s.get("sweeps", []):
        lines.append(
            f"  sweep  around {_num(w['centre_m'], '+.1f', 1e9)} nm: peak at "
            f"{_num(w['peak_m'], '+.1f', 1e9)} nm, contrast {_num(w['contrast'], '.2f')}, "
            f"texture {_num(w['texture_at_best'], '.1f')}"
        )
    stands = s.get("stands") or {}
    if stands:
        lines.append("what stands:")
        lines.append(f"  beam closed and read back: {stands.get('beam_closed')}")
        if "objective_m" in stands:
            lines.append(
                f"  objective {_num(stands['objective_m'], '+.1f', 1e9)} nm, "
                f"Z {_num(stands['z_m'], '+.3f', 1e6)} um, "
                f"field {_num(stands['field_m'], '.1f', 1e9)} nm"
            )
        dose = stands.get("dose_e_per_a2")
        lines.append(
            f"  {stands.get('frames')} frames, dose "
            + ("unknown" if dose is None else f"{dose:.0f} e/A^2 on the smallest field")
        )
        lines.append(f"  holds: {stands.get('holds')}")
    return "\n".join(lines)


__all__ = ["EventLog", "now", "read_events", "report_text", "summary"]
