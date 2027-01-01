"""A run's record, and what a report makes of it.

A run writes one JSON object per line as it happens, so a crash leaves everything up to the crash. The first line
holds the whole profile and configuration, and the last says what still stands.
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
        self._fh.write(json.dumps(event, default=str, allow_nan=False) + "\n")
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
    start = next((e for e in events if e.get("event") == "start"), {})
    end = next((e for e in reversed(events) if e.get("event") == "end"), None)
    out: dict[str, Any] = {
        "record": str(path),
        "run": start.get("run"),
        "command": start.get("command"),
        "column": start.get("column"),
        "config": start.get("config", {}),
        "frames": sum(1 for e in events if e.get("event") == "frame"),
        "stage_moves": [
            {k: e.get(k) for k in ("dx_um", "dy_um", "legs", "why")}
            for e in events
            if e.get("event") == "stage"
        ],
        "moves": [e for e in events if e.get("event") == "round"],
        "test_moves": [e for e in events if e.get("event") == "test_move"],
        "stopped_by": next((e.get("reason") for e in events if e.get("event") == "stop"), None),
    }
    if end is None:
        out.update(status="unfinished", reason="the record has no end: the run died or is running")
        return out
    for key, value in end.items():
        if key not in ("event", "t_min", "at"):
            out.setdefault(key, value)
    out["status"], out["reason"] = end.get("status"), end.get("reason")
    return out


def _num(value: Any, spec: str, scale: float = 1.0) -> str:
    return "unread" if not isinstance(value, (int, float)) else format(value * scale, spec)


def _vec(value: Any, spec: str = "+.0f") -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return "unread"
    return f"({_num(value[0], spec)}, {_num(value[1], spec)})"


def report_text(s: dict[str, Any]) -> str:
    """A person's reading of :func:`summary`, or of a run's result."""
    lines = [f"{s.get('status')}: {s.get('reason') or ''}".rstrip(": ")]
    if s.get("record"):
        lines.append(f"record: {s['record']}")
    if s.get("reference"):
        lines.append(f"reference: {s['reference']}")
    start = s.get("start")
    if isinstance(start, dict):
        lines.append(
            f"  first frame: the reference's features {_vec(start.get('shift_nm'))} nm from where they were; "
            f"the target {_vec(start.get('target_from_centre_nm'))} nm from the centre"
        )
    for r in s.get("moves") or []:
        if isinstance(r, dict) and "round" in r:
            lines.append(
                f"  move {r['round']}: {_vec(r.get('move_um'), '+.3f')} um; picture moved "
                f"{_vec(r.get('seen_shift_nm'))} nm for {_vec(r.get('predicted_shift_nm'))} predicted "
                f"(agreement {_num(r.get('agreement'), '.2f')}); target now {_vec(r.get('off_after_nm'))} nm "
                f"(quality {_num(r.get('quality'), '.0f')})"
            )
    for t in s.get("test_moves", []):
        lines.append(
            f"  test move {t.get('axis')}: column {_vec(t.get('column'), '+.3f')}, out and back "
            f"{_num(t.get('disagreement'), '.0%')} apart"
        )
    if s.get("matrix"):
        lines.append(f"  map: {s['matrix']}")
    stands = s.get("stands") or {}
    if stands:
        lines.append("what stands:")
        lines.append(f"  beam closed and read back: {stands.get('beam_closed')}")
        if stands.get("stage_um"):
            st = stands["stage_um"]
            lines.append(
                f"  stage x {_num(st.get('x'), '.3f')}, y {_num(st.get('y'), '.3f')}, z "
                f"{_num(st.get('z'), '.3f')} um; field {_num(stands.get('field_nm'), '.0f')} nm; scan rotation "
                f"{_num(stands.get('scan_rotation_deg'), '+.2f')} deg"
            )
        lines.append(f"  {stands.get('frames')} frames, {stands.get('stage_legs')} stage legs")
        if stands.get("focus"):
            lines.append(f"  focus: {stands['focus']}")
        if stands.get("note"):
            lines.append(f"  {stands['note']}")
    return "\n".join(lines)


__all__ = ["EventLog", "now", "read_events", "report_text", "summary"]
