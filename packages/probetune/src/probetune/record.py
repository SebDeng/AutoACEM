"""A run's record, and what a window or a report makes of it.

A run writes one JSON object per line as it happens, so a crash leaves everything up to the crash,
and a window in another process can follow a run an agent started. The first line holds the whole
profile and configuration, so the record says what rules it was made under.

``RunModel`` folds those events into rounds and writes. The window, the watcher and the report all
read the same model, so they cannot disagree about what happened.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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


class Tail:
    """Reads what has been added to a record since last asked: how a run is watched."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._offset = 0

    def poll(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as fh:
            fh.seek(self._offset)
            data = fh.read()
        complete = data.rfind(b"\n") + 1
        self._offset += complete
        out = []
        for line in data[:complete].decode("utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out


@dataclass
class WriteView:
    """One planned step and what became of it."""

    round: str
    term: str
    each: list[float]
    pieces: int
    fraction: float
    why: str
    #: planned, pending, sent, partial, skipped, dry, or unsent (the run ended first)
    status: str = "planned"
    ledger: list[int] = field(default_factory=list)


@dataclass
class RoundView:
    """One reading: a tune's round or a check."""

    label: str
    kind: str
    t_min: float
    d50_pm: float
    state: dict[str, list[float]]
    dose_total: float | None = None
    planned_d50_pm: float | None = None
    offset_how: str = ""
    writes: list[WriteView] = field(default_factory=list)

    @property
    def is_check(self) -> bool:
        return self.kind == "Check"


@dataclass
class LookView:
    """One look at the crystal: a stack on the small field, with the columns' shape."""

    round: str
    tag: str
    t_min: float
    #: By harmonic: m, c, size, coherence, trusted, term.
    shapes: dict[str, dict[str, Any]]
    score: float
    px_nm: float
    fold: int = 4
    offset: list[float] | None = None
    limit_pm: float | None = None
    image: str | None = None
    cell: str | None = None
    dose_total: float | None = None
    #: Where a look through focus stood, from the focus it began at.
    focus_m: float | None = None

    @property
    def label(self) -> str:
        return f"{self.round} {self.tag}" if self.tag != self.round else self.tag

    def size(self, m: int) -> float:
        return float(self.shapes[str(m)]["size"])


class RunModel:
    """Everything known about a run so far."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.rounds: list[RoundView] = []
        self.notes: list[str] = []
        self.checks: dict[str, Any] = {}
        self.end: dict[str, Any] = {}
        self.stop_reason: str = ""
        self.beam_s: float = 0.0
        self.dose_total: float | None = None
        self.last_t_min: float = 0.0
        #: What the run is doing now, in a few words.
        self.activity: str = ""
        # A fine tune.
        self.lattices: list[dict[str, Any]] = []
        self.looks: list[LookView] = []
        self.scores: list[dict[str, Any]] = []
        self.fits: list[dict[str, Any]] = []
        self.scans: list[dict[str, Any]] = []
        self.knobs: list[dict[str, Any]] = []
        self.kicks: list[dict[str, Any]] = []

    @classmethod
    def from_file(cls, path: Path) -> RunModel:
        model = cls()
        for event in read_events(path):
            model.feed(event)
        return model

    @property
    def status(self) -> str:
        if self.end:
            return str(self.end.get("status", "?"))
        return "running" if self.meta else "not started"

    @property
    def profile(self) -> dict[str, Any]:
        return dict(self.meta.get("profile", {}))

    @property
    def config(self) -> dict[str, Any]:
        return dict(self.meta.get("config", {}))

    def round_named(self, label: str) -> RoundView | None:
        for r in reversed(self.rounds):
            if r.label == label:
                return r
        return None

    @property
    def is_fine(self) -> bool:
        return self.config.get("mode") == "fine"

    def writes_sent(self) -> int:
        tune = sum(len(w.ledger) for r in self.rounds for w in r.writes)
        return tune + sum(len(k.get("ledger", [])) for k in self.kicks)

    def pending(self) -> WriteView | None:
        for r in reversed(self.rounds):
            for w in r.writes:
                if w.status == "pending":
                    return w
        return None

    def feed(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        self.last_t_min = float(event.get("t_min", self.last_t_min))
        if kind == "start":
            self.meta = event
            self.activity = "Starting"
        elif kind == "tableau":
            if event.get("kind") == "Look":
                self.activity = f"Scanning {event.get('tag')}"
            else:
                self.activity = f"{event.get('kind')} tableau, beam open"
        elif kind == "measure":
            self.activity = "Reading it"
            self.beam_s += float(event.get("elapsed_s") or 0.0)
            if event.get("dose_total") is not None:
                self.dose_total = float(event["dose_total"])
        elif kind == "round":
            self.rounds.append(
                RoundView(
                    label=str(event["round"]),
                    kind=str(event["kind"]),
                    t_min=float(event["t_min"]),
                    d50_pm=float(event["d50_pm"]),
                    state=dict(event["state"]),
                    dose_total=self.dose_total,
                )
            )
        elif kind == "offset":
            r = self.round_named(str(event["round"]))
            if r is not None:
                r.offset_how = str(event.get("how", ""))
        elif kind == "plan":
            r = self.round_named(str(event["round"]))
            if r is not None:
                r.planned_d50_pm = event.get("planned_d50_pm")
                r.writes = [
                    WriteView(
                        round=r.label,
                        term=w["term"],
                        each=list(w["each"]),
                        pieces=int(w["pieces"]),
                        fraction=float(w["fraction"]),
                        why=str(w["why"]),
                    )
                    for w in event.get("writes", [])
                ]
        elif kind in ("pending", "write"):
            self._update_write(event)
            self.activity = (
                f"Waiting for you: {event.get('term')}"
                if kind == "pending"
                else f"Wrote {event.get('term')}"
            )
        elif kind == "note":
            self.notes.append(str(event.get("text", "")))
        elif kind == "lattice":
            self.lattices.append(event)
        elif kind == "look":
            self.looks.append(
                LookView(
                    round=str(event["round"]),
                    tag=str(event["tag"]),
                    t_min=float(event["t_min"]),
                    shapes=dict(event["shapes"]),
                    score=float(event["score"]),
                    px_nm=float(event["px_nm"]),
                    fold=int(event.get("fold", 4)),
                    offset=event.get("offset"),
                    limit_pm=event.get("limit_pm"),
                    image=event.get("image"),
                    cell=event.get("cell"),
                    dose_total=self.dose_total,
                    focus_m=event.get("focus_m"),
                )
            )
        elif kind == "score":
            self.scores.append(event)
        elif kind == "fit":
            self.fits.append(event)
        elif kind == "scan":
            self.scans.append(event)
        elif kind == "kick":
            # On the record whatever became of it; a kick that was refused moved nothing.
            if event.get("ledger"):
                self.kicks.append(event)
                self.activity = f"Moved {event.get('term')}"
        elif kind == "knob":
            self.knobs.append(event)
            self.activity = "Moved the stigmator" if event.get("name") == "stig" else "Moved the focus"
        elif kind == "checks":
            self.checks = event
        elif kind == "stop":
            self.stop_reason = str(event.get("reason", ""))
        elif kind == "end":
            self.end = event
            for r in self.rounds:
                for w in r.writes:
                    if w.status in ("planned", "pending"):
                        w.status = "unsent"

    def _update_write(self, event: dict[str, Any]) -> None:
        r = self.round_named(str(event["round"]))
        if r is None:
            return
        for w in r.writes:
            if w.term != event["term"] or w.status not in ("planned", "pending"):
                continue
            if event["event"] == "pending":
                w.status = "pending"
            elif event.get("partial"):
                w.status = "partial"
                w.ledger = list(event.get("ledger", []))
            elif event.get("sent"):
                w.status = "sent"
                w.ledger = list(event.get("ledger", []))
            elif event.get("skipped"):
                w.status = "skipped"
            else:
                w.status = "dry"
            return


__all__ = ["EventLog", "LookView", "RoundView", "RunModel", "Tail", "WriteView", "read_events"]
