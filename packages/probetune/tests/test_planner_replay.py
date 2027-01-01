"""The planner against the column: fed what the column read, it must plan what the column was sent.

The fixture holds the records of 18 tunes on one corrected column. Every round that reached the
planner is replayed and its writes compared to four decimals, the precision they were logged at.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from probetune.planner import d50_of, make_plan
from probetune.profile import Profile
from probetune.terms import to_state

_DATA = json.loads((Path(__file__).parent / "data" / "replay_2026-11-04.json").read_text("utf-8"))
_PROFILE = Profile.load("acem_spectra_ultra_300kv", response="2026-11-03")  # the gains those tunes ran on
_WRITE = re.compile(r"\s*write (\S+) (\d+) x (.*?) (nm|mrad):")


def _rounds():
    for tune in _DATA["tunes"]:
        for rec in tune["rounds"]:
            if "planned_d50_pm" in rec:
                yield pytest.param(tune, rec, id=f"{tune['stamp']}-{rec['round']}")


def _recorded(rec: dict) -> list[tuple[str, int, list[float]]]:
    out = []
    for line in rec.get("decisions", []):
        m = _WRITE.match(line)
        if m:
            out.append((m.group(1), int(m.group(2)), [float(x) for x in m.group(3).split()]))
    return out


def _sent(write) -> tuple[str, int, list[float]]:
    factor = 1e3 if write.term == "WD" else 1e9
    values = write.each[:1] if write.term in ("C1", "C3") else write.each
    return write.term, write.pieces, [round(float(v) * factor, 4) for v in values]


def _allowed_sets(rec: dict) -> list[tuple[str, ...] | None]:
    """The term sets this round may have been planned over."""
    if rec.get("kind", "Standard") == "Standard":
        return [None]
    quick = _PROFILE.planner.quick_allowed
    # --blind-high widened a quick round's terms when the high orders held the D50 at the goal.
    # The records do not say which runs had that flag, so such a round may match either set.
    return [quick, None] if rec.get("floor_d50_pm", 0.0) > 53.9 else [quick]


@pytest.mark.parametrize(("tune", "rec"), list(_rounds()))
def test_a_recorded_round_plans_the_writes_it_sent(tune: dict, rec: dict) -> None:
    sigma = _PROFILE.sigma(tune["exposure_s"])
    state = to_state(rec["state"])
    plans = [make_plan(state, _PROFILE, sigma, allowed=a) for a in _allowed_sets(rec)]
    matches = [p for p in plans if [_sent(w) for w in p.writes] == _recorded(rec)]
    assert matches, ([_sent(w) for w in plans[0].writes], _recorded(rec))
    assert matches[0].planned_d50_pm == pytest.approx(rec["planned_d50_pm"], abs=1e-6)


def test_the_fixture_holds_the_rounds_it_should() -> None:
    planned = [r for t in _DATA["tunes"] for r in t["rounds"] if "planned_d50_pm" in r]
    assert len(_DATA["tunes"]) >= 18 and len(planned) >= 30
    assert any(_recorded(r) for r in planned)


def test_the_d50_of_a_recorded_reading_matches_its_record() -> None:
    tune = next(t for t in _DATA["tunes"] if t["stamp"] == "062223")
    for rec in tune["rounds"]:
        assert d50_of(to_state(rec["state"]), _PROFILE) == pytest.approx(rec["d50_pm"], abs=1e-6)


def test_the_aberration_free_probe_is_about_the_floor_of_every_tune() -> None:
    # Low orders can balance high ones, so a reading may fall a little under it, but not by much.
    floor = _PROFILE.probe.d50_pm({})
    assert floor == pytest.approx(51.93, abs=0.01)
    recorded = [r["d50_pm"] for t in _DATA["tunes"] for r in t["rounds"]]
    assert min(recorded) > floor - 1.0


def test_a_probe_image_is_centred_and_normalised() -> None:
    image, px = _PROFILE.probe.image({"A1": [2e-9, 0.0]}, n=128, field_m=1.28e-9)
    assert image.max() == pytest.approx(1.0)
    assert np.unravel_index(int(np.argmax(image)), image.shape) == (64, 64)
    assert px == pytest.approx(1e-11)
