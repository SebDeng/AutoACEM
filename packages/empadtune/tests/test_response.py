"""Gains, turns and handedness recovered from pulses on a corrector that is not what it says."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from empadtune import Calibration, Shot, fit, plan, respond, to_corrector
from empadtune.cli import main
from empadtune.data import Disc
from empadtune.fit import Fit
from empadtune.plan import Move
from empadtune.sim import SimColumn, demo_column

NM = 1e-9
#: Per component, metres: about what the synthetic scans of TOOL-CARD.md give.
NOISE = {"C10": 0.3e-9, "C12": 0.2e-9, "C21": 10e-9, "C23": 7e-9, "C30": 0.2e-6, "C32": 0.7e-6,
         "C34": 0.3e-6}
#: How far the probe drifts between two fits.
DRIFT = {"C10": 2e-9, "C12": 2e-9 - 1e-9j, "C21": 20e-9j, "C23": 15e-9 + 0j}
#: What a B2 value also does to A1: this part of it acts as an A1 value.
LEAK = 0.05
A1 = [("A1", 20 * NM), ("A1", 20j * NM)]
B2 = [("B2", 150 * NM), ("B2", 150j * NM)]
A2 = [("A2", 200 * NM), ("A2", 200j * NM)]


def measured(column: SimColumn, rng: np.random.Generator, shot: int) -> Fit:
    """A fit of the column's probe with the noise and the drift of its place in the list."""
    values = {}
    for term, sigma in NOISE.items():
        error = sigma * complex(*rng.standard_normal(2)) + shot * DRIFT.get(term, 0)
        value = column.probe.get(term, 0) + error
        values[term] = complex(value.real) if term in ("C10", "C30") else value
    return Fit(values, dict(NOISE), Disc(64.0, 64.0, 60.0), 100, 100, 0.5, 1e-11, 0.9e-9, 0.02)


def pulsed(column: SimColumn, pulses, seed: int = 0) -> list[Shot]:
    """Fit, pulse, fit, take it back, fit, ... as on a column."""
    rng = np.random.default_rng(seed)
    shots = [Shot(measured(column, rng, 0))]
    for term, value in pulses:
        kick(column, term, value)
        shots.append(Shot(measured(column, rng, len(shots)), term, value))
        kick(column, term, -value)
        shots.append(Shot(measured(column, rng, len(shots))))
    return shots


def kick(column: SimColumn, term: str, value: complex) -> None:
    column.send(Move(term, value, 0j, False))
    if term == "B2":
        column.send(Move("A1", LEAK * value, 0j, False))


@pytest.mark.parametrize("mirrored", [False, True])
def test_pulses_give_the_gains_the_turns_and_the_mirror(mirrored) -> None:
    column = demo_column()
    column.calibration = replace(column.calibration, mirrored=mirrored)
    shots = pulsed(column, A1 + B2 + A2)
    r = respond(shots, Calibration(turn_deg=40.0))
    assert r.mirrored is mirrored
    if mirrored:
        assert any("set wrongly" in w for w in r.warnings)
    told = column.calibration
    for term in ("A1", "B2", "A2"):
        one = r.terms[term]
        true_gain = told.gain[term] * column.gain_error.get(term, 1.0)
        assert not one.refused
        assert one.gain == pytest.approx(true_gain, abs=min(4 * one.gain_sigma, 0.06)), term
        assert one.turn_deg == pytest.approx(told.response_turn_deg.get(term, 0.0),
                                             abs=min(4 * one.turn_sigma_deg, 4)), term


def test_the_knock_on_is_seen_where_it_is_and_nowhere_else() -> None:
    r = respond(pulsed(demo_column(), A1 + B2 + A2), Calibration(turn_deg=40.0))
    leak = r.terms["B2"].knock_on["A1"]
    assert leak.clear
    assert leak.size == pytest.approx(LEAK, abs=4 * leak.sigma)
    clear = {(t, k) for t, one in r.terms.items() for k, m in one.knock_on.items() if m.clear}
    assert clear == {("B2", "A1")}


def test_the_errors_are_the_size_of_the_misses() -> None:
    """Over many columns the gain misses by about its printed error, not by several."""
    misses = []
    for seed in range(40):
        one = respond(pulsed(demo_column(), A1, seed), Calibration(turn_deg=40.0)).terms["A1"]
        misses.append((one.gain - 1.0) / one.gain_sigma)
    assert 0.6 < np.std(misses) < 1.3


def test_a_wrong_axis_turn_shows_as_2_minus_1_3_and_still_plans_right() -> None:
    column = demo_column()
    column.calibration = replace(column.calibration, response_turn_deg={})
    r = respond(pulsed(column, A1 + B2 + A2), Calibration(turn_deg=50.0))
    turns = [r.terms[t].turn_deg for t in ("A1", "B2", "A2")]
    assert turns == pytest.approx([20, -10, 30], abs=4)
    built = Calibration(50.0, gain={t: one.gain for t, one in r.terms.items()},
                        response_turn_deg={t: one.turn_deg for t, one in r.terms.items()},
                        max_step={"A1": 1.0, "B2": 1.0, "A2": 1.0})
    before = dict(column.probe)
    for move in plan(to_corrector(column.probe, built), built, fraction=1.0):
        column.send(move)
    assert all(abs(column.probe[t]) < 0.08 * abs(before[t]) for t in ("C12", "C21", "C23"))


def test_one_line_of_pulses_does_not_call_the_turn() -> None:
    along_x = [("A1", 20 * NM), ("A1", -20 * NM)]
    r = respond(pulsed(demo_column(), along_x + B2), Calibration(turn_deg=40.0))
    assert "one line only" in r.terms["A1"].refused
    assert r.terms["A1"].gain == pytest.approx(1.0, abs=0.05)
    assert "\nA1 =" not in r.toml()
    assert "\nB2 =" in r.toml()


def test_a_pulse_with_no_closing_fit_keeps_the_drift_and_says_so() -> None:
    shots = pulsed(demo_column(), A1)
    closed = respond(shots, Calibration(turn_deg=40.0))
    opened = respond(shots[:-1], Calibration(turn_deg=40.0))
    assert not any("only one fit" in w for w in closed.warnings)
    assert any("A1 pulse, fit 4: only one fit" in w for w in opened.warnings)
    with pytest.raises(ValueError, match="no fit without a pulse"):
        respond([shots[1], shots[3]], Calibration(turn_deg=40.0))


def test_a_pulse_lost_in_the_noise_gives_no_gain() -> None:
    r = respond(pulsed(demo_column(), [("A1", 0.3 * NM), ("A1", 0.3j * NM)]),
                Calibration(turn_deg=40.0))
    assert not r.called()
    assert "lost in the noise" in r.terms["A1"].refused


def test_terms_that_disagree_about_the_mirror_are_refused() -> None:
    shots = pulsed(demo_column(), A1 + B2)
    wrong = [replace(s, value=s.value.conjugate()) if s.term == "B2" else s for s in shots]
    with pytest.raises(ValueError, match="disagree"):
        respond(wrong, Calibration(turn_deg=40.0))


def test_a_scanned_and_fitted_pulse_gives_its_gain() -> None:
    """The whole way, from frames: B2 along x and y on the synthetic column."""
    column = demo_column(10)
    shots = []
    for value in (0, 150 * NM, 0, 150j * NM, 0):
        column.send(Move("B2", value, 0j, False))
        f = fit(column.scan(), step_m=column.step_m, rad_per_px=column.rad_per_px,
                rotation_deg=0.0, grid_px=10)
        column.send(Move("B2", -value, 0j, False))
        shots.append(Shot(f, "B2" if value else None, complex(value)))
    one = respond(shots, Calibration(turn_deg=40.0)).terms["B2"]
    assert one.gain == pytest.approx(1.2 * 0.85, abs=0.06)
    assert one.turn_deg == pytest.approx(2.0, abs=4)


def write_list(folder, shots: list[Shot]) -> list[dict]:
    """The fits as files, and the list that names them."""
    entries = []
    for k, s in enumerate(shots):
        (folder / f"{k}.json").write_text(json.dumps(s.fit.to_dict()))
        sent = {"sent": [s.term, s.value.real / NM, s.value.imag / NM]} if s.term else {}
        entries.append({"file": f"{k}.json", **sent})
    return entries


def test_the_command_writes_a_calibration_that_loads(tmp_path, capsys) -> None:
    entries = write_list(tmp_path, pulsed(demo_column(), A1 + B2))
    (tmp_path / "start.toml").write_text("turn_deg = 40.0\n")
    (tmp_path / "pulses.toml").write_text("".join(
        f"[[fit]]\n{''.join(f'{k} = {json.dumps(v)}' + chr(10) for k, v in e.items())}"
        for e in entries))
    (tmp_path / "pulses.json").write_text(json.dumps(entries))
    out = tmp_path / "new.toml"
    use = ["--calibration", str(tmp_path / "start.toml")]
    assert main(["response", str(tmp_path / "pulses.toml"), *use, "--out", str(out)]) == 0
    assert "B2 into A1" in capsys.readouterr().out
    built = Calibration.load(out)
    assert set(built.gain) == set(built.response_turn_deg) == {"A1", "B2"}
    assert not built.max_step
    assert main(["response", str(tmp_path / "pulses.json"), *use]) == 0
    assert out.read_text() in capsys.readouterr().out
    (tmp_path / "pulses.json").write_text(json.dumps(entries[:3]))
    assert main(["response", str(tmp_path / "pulses.json"), *use]) == 2
    assert "one line only" in capsys.readouterr().err
