"""One trial's record: one JSONL file, a row per step, and the phase.

A first row ``{"step": "trial", "number", "driver", "at"}``, then one row per step,
``{"step", "start", "end", "data"}``, with ``start`` and ``end`` as ``HH:MM:SS``. Each row also
carries the full ISO time with its date (``start_at``, ``end_at``).
Phase changes and refusals are rows of their own (``"phase"``, ``"refused"``).

The record lives in the work session (``<session>/.autoacem/trials/trial_<n>.jsonl``). Which
trial is current is a small pointer file beside the step log, written by ``autoacem trial new``,
so later steps find the record by name and never by "the newest file".
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import SafetyError

#: The current trial's pointer, under the step log's root.
POINTER = "trial-current.json"


class TrialRefused(SafetyError):
    """The trial's record or pointer refuses what was asked: nothing ran."""


def now() -> datetime:
    return datetime.now().astimezone()


def hms(t: datetime) -> str:
    return t.strftime("%H:%M:%S")


class TrialRecord:
    """Append-only rows of one trial."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @classmethod
    def create(
        cls, folder: Path, number: int, driver: str, *, src: list[str], phase: str
    ) -> TrialRecord:
        folder = Path(folder)
        path = folder / f"trial_{number}.jsonl"
        if path.exists():
            raise TrialRefused(f"trial {number} already has a record ({path}); use another number")
        folder.mkdir(parents=True, exist_ok=True)
        t = now()
        head = {
            "step": "trial",
            "number": number,
            "driver": driver,
            "at": hms(t),
            "at_iso": t.isoformat(timespec="seconds"),
            "src": list(src),
            "phase": phase,
        }
        path.write_text(json.dumps(head) + "\n", encoding="utf-8")
        return cls(path)

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            raise TrialRefused(f"no trial record at {self.path}")
        text = self.path.read_text(encoding="utf-8-sig")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    @property
    def head(self) -> dict[str, Any]:
        return self.rows()[0]

    @property
    def number(self) -> Any:
        return self.head.get("number")

    @property
    def phase(self) -> str | None:
        phase = None
        for row in self.rows():
            if row.get("step") in ("trial", "phase"):
                phase = row.get("phase")
        return phase

    def _append(self, row: dict[str, Any]) -> dict[str, Any]:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        return row

    def log(self, step: str, start: datetime, data: dict[str, Any]) -> dict[str, Any]:
        """One step's row, with the dated times beside."""
        end = now()
        return self._append(
            {
                "step": step,
                "start": hms(start),
                "end": hms(end),
                "data": data,
                "start_at": start.isoformat(timespec="seconds"),
                "end_at": end.isoformat(timespec="seconds"),
            }
        )

    def set_phase(self, phase: str, *, previous: str | None, why: str, src: list[str]) -> None:
        t = now()
        self._append(
            {
                "step": "phase",
                "phase": phase,
                "from": previous,
                "at": hms(t),
                "at_iso": t.isoformat(timespec="seconds"),
                "why": why,
                "src": list(src),
            }
        )

    def refused(self, step: str, phase: str | None, why: str) -> None:
        t = now()
        self._append(
            {
                "step": "refused",
                "refused": step,
                "phase": phase,
                "why": why,
                "at": hms(t),
                "at_iso": t.isoformat(timespec="seconds"),
            }
        )


def write_pointer(root: Path, record: TrialRecord, session_door: Path | None) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / POINTER
    data = {
        "record": str(record.path.resolve()),
        "number": record.number,
        "session": None if session_door is None else str(session_door),
    }
    pointer.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return pointer


def current(root: Path) -> TrialRecord | None:
    """The current trial's record, or ``None`` when no trial was started here."""
    pointer = Path(root) / POINTER
    if not pointer.is_file():
        return None
    data = json.loads(pointer.read_text(encoding="utf-8"))
    return TrialRecord(Path(data["record"]))


__all__ = [
    "POINTER",
    "TrialRecord",
    "TrialRefused",
    "current",
    "hms",
    "now",
    "write_pointer",
]
