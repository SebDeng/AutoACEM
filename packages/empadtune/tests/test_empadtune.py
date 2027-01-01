"""The estimator against synthetic scans with known aberrations, and its arithmetic alone."""

from __future__ import annotations

import cmath
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from empadtune import (
    Calibration,
    NoFit,
    fit,
    load_empad,
    plan,
    read_geometry,
    separate,
    terms,
    to_corrector,
)
from empadtune.cli import main
from empadtune.sim import SimColumn, synthetic_scan

STEP, SCALE, APERTURE, ROTATION = 0.9e-9, 0.35e-3, 21.4e-3, 25.0


def polar(size: float, deg: float, m: int) -> complex:
    return size * cmath.exp(1j * m * math.radians(deg))


PROBE = {
    "C10": 300e-9 + 0j,
    "C12": polar(20e-9, 30, 2),
    "C21": polar(0.6e-6, -40, 1),
    "C23": polar(0.3e-6, 20, 3),
}


@pytest.fixture(scope="module")
def scan() -> np.ndarray:
    return synthetic_scan(PROBE, step_m=STEP, rad_per_px=SCALE, aperture_rad=APERTURE,
                          shape=(14, 14), rotation_deg=ROTATION, oversample=3)


@pytest.fixture(scope="module")
def fitted(scan):
    return fit(scan, step_m=STEP, rad_per_px=SCALE, rotation_deg=ROTATION)


def test_the_gradient_is_the_surface_s_derivative() -> None:
    rng = np.random.default_rng(0)
    at = rng.uniform(-20e-3, 20e-3, (7, 2))
    for n, m in [t for group in terms.ORDERS.values() for t in group]:
        values = {terms.name(n, m): polar(1.0, 17, m) if m else 1.0 + 0j}
        h = 1e-6
        for axis in range(2):
            e = h * np.eye(2)[axis]
            slope = (terms.surface(at + e, values) - terms.surface(at - e, values)) / (2 * h)
            assert terms.gradient(at, values)[:, axis] == pytest.approx(slope, rel=1e-5, abs=1e-12)


def test_a_term_has_its_written_shape() -> None:
    at = np.array([[3e-3, 4e-3]])
    a, phi = 5e-3, math.atan2(3, 4)
    want = 2e-6 * a**3 / 3 * math.cos(3 * (phi - math.radians(20)))
    assert terms.surface(at, {"C23": polar(2e-6, 20, 3)})[0] == pytest.approx(want)


def test_the_geometry_is_read_from_the_shadows(scan) -> None:
    g = read_geometry(scan, step_m=STEP, rad_per_px=SCALE)
    assert g.rotation_deg == pytest.approx(ROTATION, abs=4)
    assert not g.flipped
    assert g.defocus_m == pytest.approx(300e-9, rel=0.2)


def test_a_mirrored_scan_is_seen(scan) -> None:
    assert read_geometry(scan[:, ::-1], step_m=STEP, rad_per_px=SCALE).flipped


def test_the_fit_returns_the_probe(fitted) -> None:
    assert abs(fitted.values["C10"] - PROBE["C10"]) < 2e-9
    assert abs(fitted.values["C12"] - PROBE["C12"]) < 2e-9
    assert abs(fitted.values["C21"] - PROBE["C21"]) < 0.06e-6
    assert abs(fitted.values["C23"] - PROBE["C23"]) < 0.03e-6
    assert fitted.kept > 0.8 * fitted.patches


def test_a_wrong_step_ratio_looks_like_a1(scan, fitted) -> None:
    """The degeneracy TOOL-CARD warns of: 4 % of ratio is 2 % of C10 in C12."""
    wrong = fit(scan, step_m=STEP, rad_per_px=SCALE, rotation_deg=ROTATION, slow_over_fast=1.04)
    moved = abs(wrong.values["C12"] - fitted.values["C12"])
    assert moved == pytest.approx(fitted.a1_floor_m(0.04), rel=0.3)


def test_frames_without_texture_give_no_fit() -> None:
    yy, xx = np.indices((128, 128)) - 63.5
    flat = np.broadcast_to((np.hypot(yy, xx) < 60).astype(np.float32), (4, 4, 128, 128))
    with pytest.raises(NoFit):
        fit(flat, step_m=STEP, rad_per_px=SCALE, rotation_deg=0.0)


def test_a_series_takes_the_detector_s_share_out(fitted) -> None:
    from dataclasses import replace

    def at(c10: float):
        values = {"C10": c10 + 0j, "C12": 5e-9 + 0.02j * c10, "C30": 1e-6 + 4.0 * c10 + 0j}
        return replace(fitted, values=values)

    s = separate([at(300e-9), at(400e-9), at(600e-9)])
    assert s.values["C12"] == pytest.approx(5e-9, abs=1e-14)
    assert s.values["C30"] == pytest.approx(1e-6, abs=1e-12)
    assert s.correct(at(500e-9))["C12"] == pytest.approx(5e-9, abs=1e-14)
    with pytest.raises(ValueError, match="50 nm"):
        separate([at(300e-9), at(310e-9)])


def test_the_corrector_s_convention() -> None:
    """A rotated probe read through the matching turn gives the same corrector terms."""
    probe = {**PROBE, "C30": 2e-6 + 0j, "C32": polar(4e-6, 10, 2), "C34": polar(3e-6, 15, 4)}
    plain = to_corrector(probe, Calibration(turn_deg=0.0))
    turned = {t: v * cmath.exp(1j * terms.parse_name(t)[1] * math.radians(35))
              for t, v in probe.items()}
    again = to_corrector(turned, Calibration(turn_deg=-35.0))
    assert all(again[t] == pytest.approx(plain[t]) for t in plain)
    assert plain["C1"] == pytest.approx(-300e-9)
    assert abs(plain["B2"]) == pytest.approx(0.2e-6)


def test_a_plan_never_guesses_a_gain_or_a_bound() -> None:
    cal = Calibration(turn_deg=0.0, gain={"A1": 1.0, "B2": 1.0}, max_step={"B2": 100e-9})
    moves = plan({"A1": 1e-9, "B2": 400e-9, "C3": 1e-6}, cal, fraction=1.0)
    assert [m.term for m in moves] == ["B2"]
    assert moves[0].capped
    assert abs(moves[0].value) == pytest.approx(100e-9)


def test_measure_and_correct_closes_the_loop() -> None:
    """Two rounds on a corrector whose gains are 15 % and 10 % off the calibration."""
    cal = Calibration(turn_deg=40.0, gain={"A1": 1.0, "B2": 1.2, "A2": 1.25},
                      response_turn_deg={"B2": 2.0, "A2": -4.0},
                      max_step={"A1": 50e-9, "B2": 300e-9, "A2": 500e-9})
    column = SimColumn(dict(PROBE), cal, {"B2": 0.85, "A2": 1.1}, shape=(12, 12), oversample=3)
    before = to_corrector(column.probe, cal)
    for _ in range(2):
        f = fit(column.scan(), step_m=column.step_m, rad_per_px=column.rad_per_px,
                rotation_deg=0.0)
        for move in plan(to_corrector(f.values, cal), cal):
            column.send(move)
    after = to_corrector(column.probe, cal)
    for term in ("A1", "B2", "A2"):
        assert abs(after[term]) < 0.25 * abs(before[term]), term


def test_the_shipped_calibration_loads_and_bounds_every_gain_it_plans() -> None:
    path = Path(__file__).parents[1] / "calibrations" / "acem_300kv.toml"
    cal = Calibration.load(path)
    assert set(cal.max_step) <= set(cal.gain)
    assert "C3" not in cal.max_step


def test_a_calibration_with_a_typo_is_refused(tmp_path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("turn_deg = 1.0\n[gains]\nA1 = 1.0\n")
    with pytest.raises(ValueError, match="gains"):
        Calibration.load(path)
    path.write_text("[gain]\nA1 = 1.0\n")
    with pytest.raises(ValueError, match="turn_deg"):
        Calibration.load(path)


def test_the_command_line_from_raw_file_to_plan(scan, tmp_path, capsys) -> None:
    raw = tmp_path / "scan_x14_y14.raw"
    frames = np.zeros((14 * 14, 130, 128), np.float32)
    frames[:, :128] = scan.reshape(-1, 128, 128)
    frames.tofile(raw)
    assert load_empad(raw).shape == (14, 14, 128, 128)
    where = [str(raw), "--step-nm", "0.9", "--mrad-per-px", "0.35", "--json"]
    assert main(["look", *where]) == 0
    looked = json.loads(capsys.readouterr().out)
    out = tmp_path / "fit.json"
    assert main(["fit", *where, "--rotation-deg", str(ROTATION), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"
    assert looked["rotation_deg"] == pytest.approx(ROTATION, abs=4)
    cal = Path(__file__).parents[1] / "calibrations" / "acem_300kv.toml"
    assert main(["plan", str(out), "--calibration", str(cal), "--json"]) == 0
    moves = json.loads(capsys.readouterr().out)["moves"]
    assert {m["term"] for m in moves} == {"A1", "B2", "A2"}
    assert main(["fit", str(tmp_path / "scan_x9_y9.raw"), *where[1:], "--rotation-deg", "0"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_it_imports_nothing_but_numpy() -> None:
    code = ("import sys, empadtune.cli, empadtune.sim; "
            "print([m for m in ('autoacem', 'probetune', 'scipy', 'PySide6') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
