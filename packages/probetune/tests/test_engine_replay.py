"""The whole tune against the column, not only its planner.

Each tune below ran on a column with the settings its record holds (``whole``). Fed what
the column read, in order, the engine must ask for the same tableaux, in the same order, send the
same writes, and end on the same round.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from probetune.engine import (
    Elapsed,
    Emit,
    KeepOffset,
    Measure,
    Stats,
    TuneConfig,
    Write,
    WriteResult,
)
from probetune.engine import quick_or_full as tune
from probetune.profile import Profile
from probetune.terms import to_state

_DATA = json.loads((Path(__file__).parent / "data" / "replay_2026-11-04.json").read_text("utf-8"))
_PROFILE = Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")  # the gains those tunes ran on
_WHOLE = [t for t in _DATA["tunes"] if t["whole"]]


class _Book:
    """Answers with the offset the tune's first round really used."""

    def __init__(self, tune_record: dict) -> None:
        self.offset = tune_record["rounds"][0].get("fast_offset")
        self.measured = "fast_same_state" in tune_record["rounds"][0]

    def stored(self, exposure_s, *, mean=False):
        if self.measured or self.offset is None:
            return None
        return {k: np.array(v) for k, v in self.offset.items()}

    def for_s3(self, exposure_s, s3):
        return None


def _replies(tune_record: dict) -> list[tuple[str, dict]]:
    """The tableaux the tune took, in order, with what each read."""
    out = []
    for rec in tune_record["rounds"]:
        kind = rec.get("kind", "Standard")
        if kind == "Standard":
            out.append(("Standard", rec["state"]))
            if "fast_same_state" in rec:
                out.append(("Fast", rec["fast_same_state"]))
        else:
            out.append(("Fast", rec["fast"]))
    return out


def _drive(tune_record: dict) -> tuple[list[str], list[str], dict]:
    settings = tune_record["whole"]
    cfg = TuneConfig(verify_n=0, **settings)
    plan = tune(cfg, _PROFILE, _Book(tune_record))
    replies = iter(_replies(tune_record))
    asked: list[str] = []
    writes: list[str] = []
    answer = None
    while True:
        try:
            intent = plan.send(answer)
        except StopIteration as stop:
            return asked, writes, stop.value
        answer = None
        if isinstance(intent, Measure):
            kind, state = next(replies)
            assert intent.kind == kind
            asked.append(kind)
            answer = to_state(state)
        elif isinstance(intent, Write):
            writes.append(intent.why)
            answer = WriteResult(sent=True)
        elif isinstance(intent, Elapsed):
            answer = 0.0
        elif isinstance(intent, Stats):
            answer = {}
        else:
            assert isinstance(intent, (Emit, KeepOffset))


@pytest.mark.parametrize("record", _WHOLE, ids=[t["stamp"] for t in _WHOLE])
def test_a_recorded_tune_runs_the_same_way(record: dict) -> None:
    asked, writes, summary = _drive(record)
    assert asked == [k for k, _ in _replies(record)]
    recorded = [line for r in record["rounds"] for line in r.get("decisions", [])]
    assert len(writes) == len(recorded)
    for ours, theirs in zip(writes, recorded, strict=True):
        assert theirs.split("write ", 1)[1].split(" ", 1)[0] == ours.split(" ", 1)[0]
        assert ours in theirs
    assert summary["final_d50_pm"] == pytest.approx(record["final_d50_pm"], abs=1e-6)
    assert summary["stopped_at_noise"] == record["stopped_at_noise"]


def test_the_replay_covers_both_modes() -> None:
    assert {t["whole"]["mode"] for t in _WHOLE} == {"quick", "full"}
    assert len(_WHOLE) >= 8
