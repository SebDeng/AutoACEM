"""Tilt compensation against a simulated double-tilt holder.

Geometry (um): alpha rotates about the lab x axis through the eucentric point.
The beta axis lies along the holder's y axis, 30 um below the specimen plane
and 100 um to its side — Z = 100 sin(beta), 2.3 um for 1.3 deg. The region sits
1 um off eucentric height. Readings carry +-3 px of noise and 50 nm of stage
noise.

The twin's stage goes where it is told; the walk is this file's model. So the
test is the one that matters on the column: after ``autoacem tem tilt-comp``,
does the feature sit where it started?
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    SiteConfig,
    TemBoundsConfig,
    TemSurfaceConfig,
    TiltCompConfig,
    TwinBackendConfig,
    TwinTemConfig,
)
from autoacem.instrument.types import StagePosition
from autoacem.tem.runner import TemSession, run_action
from autoacem.tem.tiltcomp import CalibrationStore, TiltCompRefused, fit, predict

H_BELOW, L_SIDE, DZ0 = 30.0, 100.0, 1.0
K = 206.0  # px/um at SA 11000 x
T0 = [228.7, 395.6, 20.0]
CONFIG = TiltCompConfig()


def lab(alpha: float, beta: float, stage_um: list[float]) -> np.ndarray:
    """Lab position of the feature for tilts (deg) and stage translation (um)."""
    a, b = math.radians(alpha), math.radians(beta)
    p = np.array([0.0, 0.0, DZ0])
    axis = np.array([-L_SIDE, 0.0, -H_BELOW])  # a point on the beta axis (along y)
    rb = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    ra = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return ra @ (rb @ (p - axis) + axis) + np.asarray(stage_um, float)


def pixel(
    alpha: float, beta: float, stage_um: list[float], rng: np.random.Generator
) -> list[float]:
    x, y, _ = lab(alpha, beta, stage_um)
    x, y = x + rng.normal(0, 0.05), y + rng.normal(0, 0.05)
    u, v = -K * x + 453, K * y + 453  # +X stage = image left, +Y = image down
    return [float(u + rng.normal(0, 3)), float(v + rng.normal(0, 3))]


def z_needed(alpha: float, beta: float, stage_um: list[float]) -> float:
    return float(stage_um[2] - lab(alpha, beta, stage_um)[2])


@pytest.fixture(scope="module")
def points() -> list[dict[str, Any]]:
    rng = np.random.default_rng(1)
    out = []
    for a, b in [(0, 0), (0, 4), (0, -4), (4, 0), (-4, 0), (4, 4), (-4, -4), (0, 0)]:
        out.append(
            {
                "alpha": a,
                "beta": b,
                "stage_um": T0,
                "mag": "SA 11000 x",
                "nominal": 11000.0,
                "px": pixel(a, b, T0, rng),
                "px_per_um": K,
                "z_um": z_needed(a, b, T0) + rng.normal(0, 0.3),
            }
        )
    return out


@pytest.fixture(scope="module")
def model(points: list[dict[str, Any]]) -> dict[str, Any]:
    return fit(points)


def test_the_fit_predicts_the_0929_zone_move(model: dict[str, Any]) -> None:
    a1, b1 = -3.91, -1.30
    c = predict(0, 0, a1, b1, model, CONFIG)
    truth_xy = lab(0, 0, T0)[:2] - lab(a1, b1, T0)[:2]
    truth_z = z_needed(a1, b1, T0) - z_needed(0, 0, T0)
    error = math.hypot(c["dx_um"] - truth_xy[0], c["dy_um"] - truth_xy[1])
    assert error < 0.25
    assert abs(c["dz_um"] - truth_z) < 0.6
    # Uncompensated, the feature walks ~0.76 um (157 px at SA 11000 x): three times the error.
    assert np.hypot(*truth_xy) > 3 * error


def test_a_chain_of_small_steps_accumulates_no_drift(model: dict[str, Any]) -> None:
    stage = list(T0)
    path = [(0, 0), (-1, 0), (-2, 0), (-3, 0), (-3, -1), (-4, -1), (-4, -1.5), (-3.9, -1.3)]
    for (fa, fb), (ta, tb) in itertools.pairwise(path):
        s = predict(fa, fb, ta, tb, model, CONFIG)
        stage = [stage[0] + s["dx_um"], stage[1] + s["dy_um"], stage[2] + s["dz_um"]]
    assert np.hypot(*(lab(-3.9, -1.3, stage)[:2] - lab(0, 0, T0)[:2])) < 0.3


def test_predictions_outside_the_calibrated_range_are_refused(model: dict[str, Any]) -> None:
    with pytest.raises(TiltCompRefused, match="outside the calibrated range"):
        predict(0, 0, -8, 0, model, CONFIG)
    predict(0, 0, -4.9, 0, model, CONFIG)  # within 1.25 x the +-4 deg half-range


def test_one_misread_point_is_named_by_leave_one_out(points: list[dict[str, Any]]) -> None:
    bad = [dict(p) for p in points]
    bad[3]["px"] = [bad[3]["px"][0] + 400, bad[3]["px"][1]]  # a 2 um misreading: point 4
    with pytest.raises(TiltCompRefused, match="point 4"):
        predict(0, 0, -2, -1, fit(bad), CONFIG)


def test_too_few_or_too_narrow_points_do_not_fit(points: list[dict[str, Any]]) -> None:
    with pytest.raises(TiltCompRefused, match="at least 4"):
        fit(points[:3])
    flat = [dict(p, beta=0) for p in points]
    with pytest.raises(TiltCompRefused, match="2 deg"):
        fit(flat)


def _session(
    tmp_path: Path, model: dict[str, Any], **bounds: float
) -> tuple[TemSession, TwinMicroscope]:
    config = SiteConfig(
        name="tiltcomp",
        backend=TwinBackendConfig(tem=TwinTemConfig(start_optical_mode="tem")),
        tem=TemSurfaceConfig(journal_root=tmp_path, bounds=TemBoundsConfig(**bounds)),
    )
    twin = TwinMicroscope(config.backend)
    twin.move_stage(StagePosition(x=T0[0] * 1e-6, y=T0[1] * 1e-6, z=T0[2] * 1e-6))
    session = TemSession(config, microscope=twin, hard_exit=False)
    store = CalibrationStore(session.journal)
    store.save({"points": [], "model": model})
    return session, twin


def _stage_um(twin: TwinMicroscope) -> list[float]:
    s = twin.get_stage()
    return [s.x * 1e6, s.y * 1e6, s.z * 1e6]


def _tilt_comp(session: TemSession, alpha: float, beta: float):
    return run_action(
        session,
        "tilt-comp",
        {"alpha_deg": alpha, "beta_deg": beta},
        why="keep the region in view",
        src=["repo:tiltcomp"],
    )


def test_tilt_comp_keeps_the_feature_in_place(tmp_path: Path, model: dict[str, Any]) -> None:
    session, twin = _session(tmp_path, model)
    outcome = _tilt_comp(session, -3.91, -1.30)
    assert outcome.ok, outcome.result
    assert "compensated" in outcome.result
    left = np.hypot(*(lab(-3.91, -1.30, _stage_um(twin))[:2] - lab(0, 0, T0)[:2]))
    assert left < 0.25
    assert [s["kind"] for s in outcome.entry["steps"]][:3] == ["ReadStage", "Move", "Move"]
    # Alpha then beta, never both in one Move.
    moves = [s for s in outcome.entry["steps"] if s["kind"] == "Move"]
    assert [list(m["axes"]) for m in moves[:2]] == [["alpha"], ["beta"]]
    session.close()


def test_small_corrections_are_owed_then_paid(tmp_path: Path, model: dict[str, Any]) -> None:
    session, twin = _session(tmp_path, model)
    assert _tilt_comp(session, -3.91, -1.30).ok
    for beta in (-1.5, -1.7, -1.9, -2.1, -2.3):
        assert _tilt_comp(session, -3.91, beta).ok
    owed = CalibrationStore(session.journal).load()["owed_um"]
    assert all(abs(v) < CONFIG.min_xy_step_um for v in owed.values())
    off = lab(-3.91, -2.3, _stage_um(twin))[:2] + np.array([owed["x"], owed["y"]])
    assert np.hypot(*(off - lab(0, 0, T0)[:2])) < 0.3
    session.close()


def test_tilt_comp_refuses_past_the_tilt_cap_and_without_a_model(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    session, twin = _session(tmp_path, model)
    outcome = _tilt_comp(session, 0.0, -20.0)
    assert not outcome.ok and "exceeds +-15.0 deg" in outcome.result
    CalibrationStore(session.journal).save({"points": [], "model": None})
    outcome = _tilt_comp(session, 0.0, -1.0)
    assert not outcome.ok and "calibrate first" in outcome.result
    assert twin.get_stage().beta == 0.0  # nothing moved
    session.close()


def test_a_nan_in_the_calibration_is_refused_before_the_tilt(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    """`abs(nan) > cap` is False, so an unchecked NaN height would pass every check
    before the tilt, and the compensation be refused only after both axes had moved."""
    session, twin = _session(tmp_path, model)
    store = CalibrationStore(session.journal)
    calibration = store.load()
    calibration["model"]["coef_z"] = [math.nan] * len(calibration["model"]["coef_x"])
    store.save(calibration)
    outcome = _tilt_comp(session, -3.91, -1.30)
    assert not outcome.ok and "not a number" in outcome.result
    assert outcome.column_changed == "no"
    assert twin.get_stage().alpha == 0.0 and twin.get_stage().beta == 0.0
    session.close()


def test_an_over_cap_compensation_is_refused_before_the_tilt(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    """Refusing it after the tilt would leave the region walked."""
    session, twin = _session(tmp_path, model, max_stage_step_um=0.5)
    outcome = _tilt_comp(session, -3.91, -1.30)
    assert not outcome.ok and "nothing was moved" in outcome.result
    assert outcome.column_changed == "no"
    assert twin.get_stage().alpha == 0.0 and twin.get_stage().beta == 0.0
    session.close()


def test_the_calibration_commands_take_finite_numbers_only() -> None:
    import argparse

    from autoacem.tem.cli import _finite

    assert _finite("-3.91") == -3.91
    for text in ("nan", "inf", "-inf"):
        with pytest.raises(argparse.ArgumentTypeError, match="not a finite number"):
            _finite(text)
