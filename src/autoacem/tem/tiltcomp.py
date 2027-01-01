"""Tilt compensation: predict where a region walks when alpha/beta change, and move it back.

Why: after an alpha/beta tilt in diffraction the region has left the field of
view, and every return to imaging is a trip to find it again. The beta axis of a
double-tilt holder does not pass through the region, so beta walks it sideways
and in Z; alpha walks it too when the height is off. The walk is smooth and
repeatable apart from under 100 nm of hysteresis: calibrate it once per
region, then compensate every tilt.

Calibration, in image mode at a magnification where the feature stays in view
over the tilt range (SA 5-11 kx), on a TILT-INVARIANT feature (a window corner,
a hole, a contamination dot — never a bend contour, which moves with
orientation): tilt to e.g. (0,0) (0,+4) (0,-4) (+4,0) (-4,0) (+4,+4) (-4,-4)
(0,0), read the feature's FluCam-crop pixel at each (``mark`` draws a cross to
check the reading by eye), ``add`` the point, then ``fit``. Predictions beyond
``extrapolate`` x the calibrated range are refused, as is a fit whose residual
or leave-one-out error says a point was misread.

Pixel -> stage: +X stage moves the image LEFT and +Y moves it
DOWN, so a feature u px right and v px down of its reference needs
dX = +u/k, dY = -v/k um to come back; k is px/um at the calibration's
magnification. The calibration file is ``runs/<date>/tiltcomp.json``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import TemBoundsConfig, TiltCompConfig
from ..errors import RecipeError
from ..instrument.types import StagePosition
from ..plans.messages import Move, Plan, ReadStage, StageBound
from .journal import Journal

TERM_NAMES = ["1", "alpha", "beta", "beta^2", "alpha*beta", "alpha^2"]


class TiltCompRefused(RecipeError):
    """The model will not predict this tilt: calibrate (more) first."""


class CalibrationStore:
    """``runs/<date>/tiltcomp.json`` in the journal's run folder."""

    def __init__(self, journal: Journal) -> None:
        self._journal = journal

    @property
    def path(self) -> Path:
        return self._journal.run_dir() / "tiltcomp.json"

    def load(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"points": [], "model": None}

    def save(self, data: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def reset(self) -> Path | None:
        """Start a new calibration; the old one is kept as ``tiltcomp.<time>.json``."""
        if not self.path.exists():
            return None
        kept = self.path.with_name(f"tiltcomp.{time.strftime('%H%M%S')}.json")
        self.path.rename(kept)
        return kept


def scale_for(nominal: float, config: TiltCompConfig) -> float:
    """FluCam-crop px per micrometre at a nominal magnification."""
    return config.px_per_um_per_nominal * float(nominal)


def walk_um(points: list[dict[str, Any]]) -> np.ndarray:
    """Stage (x, y) at which the feature would sit at its reference pixel, relative
    to the first point — the walk. One row per point."""
    ref = points[0]
    rows = []
    for p in points:
        k = p["px_per_um"]
        du, dv = p["px"][0] - ref["px"][0], p["px"][1] - ref["px"][1]
        rows.append(
            [
                p["stage_um"][0] + du / k - ref["stage_um"][0],
                p["stage_um"][1] - dv / k - ref["stage_um"][1],
            ]
        )
    return np.array(rows)


def _terms(a: np.ndarray, b: np.ndarray, n_terms: int) -> np.ndarray:
    cols = [np.ones_like(a), a, b, b * b, a * b, a * a][:n_terms]
    return np.vstack(cols).T


def fit(points: list[dict[str, Any]]) -> dict[str, Any]:
    """Least squares over at most five terms, with a leave-one-out check per point."""
    if len(points) < 4:
        raise TiltCompRefused(f"need at least 4 calibration points, have {len(points)}")
    a = np.array([p["alpha"] for p in points], dtype=float)
    b = np.array([p["beta"] for p in points], dtype=float)
    if np.ptp(a) < 2 or np.ptp(b) < 2:
        raise TiltCompRefused("calibrate over at least 2 deg in both alpha and beta")
    # At most 5 terms (alpha is near-linear at eucentric height), and n - 2 so
    # every leave-one-out subset still has a spare degree of freedom.
    n_terms = min(5, len(points) - 2)
    design = _terms(a, b, n_terms)
    walk = walk_um(points)
    model: dict[str, Any] = {
        "terms": TERM_NAMES[:n_terms],
        "n_points": len(points),
        "alpha_range": [float(a.min()), float(a.max())],
        "beta_range": [float(b.min()), float(b.max())],
        "fitted": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for i, axis in enumerate(("x", "y")):
        coef, *_ = np.linalg.lstsq(design, walk[:, i], rcond=None)
        resid = walk[:, i] - design @ coef
        model[f"coef_{axis}"] = coef.tolist()
        model[f"resid_rms_{axis}_um"] = float(np.sqrt(np.mean(resid**2)))
    # Leave-one-out: one misread feature cannot hide in the fit here.
    loo = []
    for j in range(len(points)):
        keep = np.arange(len(points)) != j
        errors = []
        for i in range(2):
            coef, *_ = np.linalg.lstsq(design[keep], walk[keep, i], rcond=None)
            errors.append(walk[j, i] - design[j] @ coef)
        loo.append(float(np.hypot(*errors)))
    model["loo_um"] = [round(v, 3) for v in loo]
    model["loo_max_um"] = max(loo)
    model["loo_worst_point"] = int(np.argmax(loo)) + 1
    with_z = [p for p in points if p.get("z_um") is not None]
    if len(with_z) >= 4:
        az = np.array([p["alpha"] for p in with_z], dtype=float)
        bz = np.array([p["beta"] for p in with_z], dtype=float)
        nz = min(n_terms, len(with_z) - 1)
        design_z = _terms(az, bz, nz)
        z = np.array([p["z_um"] for p in with_z], dtype=float)
        coef, *_ = np.linalg.lstsq(design_z, z, rcond=None)
        model["coef_z"] = coef.tolist()
        model["terms_z"] = TERM_NAMES[:nz]
        model["resid_rms_z_um"] = float(np.sqrt(np.mean((z - design_z @ coef) ** 2)))
    return model


def model_usable(model: dict[str, Any], config: TiltCompConfig) -> bool:
    worst = max(model["resid_rms_x_um"], model["resid_rms_y_um"])
    return worst <= config.max_resid_um and model["loo_max_um"] <= config.max_loo_um


def _evaluate(coef: list[float], a: float, b: float) -> float:
    t = _terms(np.array([a], dtype=float), np.array([b], dtype=float), len(coef))[0]
    return float(t @ np.array(coef))


def predict(
    a0: float, b0: float, a1: float, b1: float, model: dict[str, Any] | None, config: TiltCompConfig
) -> dict[str, Any]:
    """Stage correction (um) after tilting from (a0, b0) to (a1, b1), degrees, so the
    feature stays put. ``dz_um`` is ``None`` when the calibration had no heights."""
    if not model:
        raise TiltCompRefused(
            "no tilt-compensation model: calibrate first (autoacem tem tiltcomp add ..., fit)"
        )
    for name, value, (lo, hi) in (
        ("alpha", a1, model["alpha_range"]),
        ("beta", b1, model["beta_range"]),
    ):
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        if abs(value - mid) > config.extrapolate * half + 1e-9:
            raise TiltCompRefused(
                f"{name} {value} deg is outside the calibrated range {lo}..{hi} "
                f"(x{config.extrapolate}); extend the calibration first"
            )
    # Every gate is written as "not within", so a NaN in the calibration fails it.
    if not model.get("loo_max_um", 0.0) <= config.max_loo_um:
        raise TiltCompRefused(
            f"calibration point {model['loo_worst_point']} disagrees with the others by "
            f"{model['loo_max_um']:.2f} um (leave-one-out); re-read it with 'mark' or re-take it"
        )
    resid = (model["resid_rms_x_um"], model["resid_rms_y_um"])
    worst = max(resid) if all(math.isfinite(r) for r in resid) else math.nan
    if not worst <= config.max_resid_um:
        raise TiltCompRefused(
            f"calibration residual {worst:.2f} um > {config.max_resid_um} um; re-read the "
            "feature positions (mark + look) or re-calibrate"
        )
    out: dict[str, Any] = {
        "dx_um": _evaluate(model["coef_x"], a1, b1) - _evaluate(model["coef_x"], a0, b0),
        "dy_um": _evaluate(model["coef_y"], a1, b1) - _evaluate(model["coef_y"], a0, b0),
        "dz_um": None,
        "resid_rms_um": worst,
    }
    if "coef_z" in model:
        out["dz_um"] = _evaluate(model["coef_z"], a1, b1) - _evaluate(model["coef_z"], a0, b0)
    for key in ("dx_um", "dy_um", "dz_um"):
        if out[key] is not None and not math.isfinite(out[key]):
            raise TiltCompRefused(
                f"the calibration predicts {key} = {out[key]}: one of its values is not a "
                "number; reset it or re-take the point"
            )
    return out


#: A tilt change smaller than this is not sent: the encoders read back to ~0.01 deg.
_TILT_EPS_DEG = 0.005


def tilt_one_axis_at_a_time(
    stage: StagePosition, alpha_deg: float | None, beta_deg: float | None, bound: StageBound
) -> Plan[None]:
    """Alpha first, then beta: never both in one Move.

    A combined move of several degrees on both axes can jump the specimen by
    micrometres with the stage readout unchanged; the same corners reached one
    axis per move do not. The encoders do not see such a jump, so the split is
    made here rather than left to the caller.

    Both targets are checked before either axis moves: the driver's StageBound
    checks each Move as it comes, which would refuse beta only after alpha had
    moved.
    """
    cap = bound.max_tilt_rad
    for name, value in (("alpha", alpha_deg), ("beta", beta_deg)):
        if value is None:
            continue
        if not math.isfinite(value):
            raise TiltCompRefused(f"{name} {value} deg is not a number; nothing was moved")
        # The driver's own test, slack included: a tilt to exactly the cap is allowed.
        if cap is not None and abs(math.radians(value)) > cap + 1e-12:
            raise TiltCompRefused(
                f"{name} {value} deg is outside the authorised +-{math.degrees(cap):.1f} deg "
                f"({bound.reason}); nothing was moved"
            )
    if alpha_deg is not None and abs(alpha_deg - math.degrees(stage.alpha or 0.0)) > _TILT_EPS_DEG:
        yield Move(position=StagePosition(alpha=math.radians(alpha_deg)), bound=bound)
    if beta_deg is not None and abs(beta_deg - math.degrees(stage.beta or 0.0)) > _TILT_EPS_DEG:
        yield Move(position=StagePosition(beta=math.radians(beta_deg)), bound=bound)


def plan_tilt_comp(
    alpha_deg: float | None,
    beta_deg: float | None,
    calibration: dict[str, Any],
    bounds: TemBoundsConfig,
    config: TiltCompConfig,
) -> Plan[dict[str, Any]]:
    """Tilt, then move the stage by the prediction, as one step.

    x/y corrections below ``min_xy_step_um`` are lost in the stage,
    so they are owed and paid once they add up; z is always moved when the
    model predicts it. Returns the result line and the new ``owed_um``, which
    the caller saves only once both moves have landed.
    """
    stage = yield ReadStage()
    if stage.alpha is None:
        raise TiltCompRefused("the stage reports no alpha: is a tilt holder in?")
    a0 = math.degrees(stage.alpha)
    b0 = math.degrees(stage.beta or 0.0)
    a1 = alpha_deg if alpha_deg is not None else a0
    b1 = beta_deg if beta_deg is not None else b0
    for name, value in (("alpha", a1), ("beta", b1)):
        if abs(value) > bounds.max_tilt_deg:
            raise TiltCompRefused(f"{name} {value} deg exceeds +-{bounds.max_tilt_deg} deg")
    correction = predict(a0, b0, a1, b1, calibration.get("model"), config)
    owed = calibration.get("owed_um") or {"x": 0.0, "y": 0.0}
    want = {
        "x": correction["dx_um"] + owed["x"],
        "y": correction["dy_um"] + owed["y"],
        "z": correction["dz_um"] or 0.0,
    }
    if not all(math.isfinite(v) for v in want.values()):
        raise TiltCompRefused(f"the correction {want} is not a number; nothing was moved")
    move = {
        k: (v if (k == "z" or abs(v) >= config.min_xy_step_um) else 0.0) for k, v in want.items()
    }
    # Before the tilt, not after: a compensation refused once alpha/beta have
    # moved leaves the region walked and uncorrected (the driver's StageBound
    # on the second Move stays as the backstop).
    for axis, value in move.items():
        if abs(value) > bounds.max_stage_step_um:
            raise TiltCompRefused(
                f"the compensation {axis} {value:+.2f} um exceeds the "
                f"{bounds.max_stage_step_um} um stage step; nothing was moved. "
                "Tilt in smaller steps"
            )
    limit = StageBound(
        max_step_m=bounds.max_stage_step_um * 1e-6,
        max_tilt_rad=math.radians(bounds.max_tilt_deg),
        reason="tem.bounds in the site config",
    )
    yield from tilt_one_axis_at_a_time(stage, a1, b1, limit)
    if any(move.values()):
        offsets = {k: v * 1e-6 for k, v in move.items() if v}
        yield Move(position=StagePosition(**offsets), relative=True, bound=limit)
    now = yield ReadStage()
    new_owed = {k: want[k] - move[k] for k in ("x", "y")}
    z_note = ", z not modelled: re-check height" if correction["dz_um"] is None else ""
    result = (
        f"tilt {a0:.2f},{b0:.2f} -> {math.degrees(now.alpha):.2f},"
        f"{math.degrees(now.beta or 0.0):.2f} deg; compensated x {move['x']:+.2f} "
        f"y {move['y']:+.2f} z {move['z']:+.2f} um (model rms "
        f"{correction['resid_rms_um']:.2f} um{z_note}); owed x {new_owed['x']:+.2f} "
        f"y {new_owed['y']:+.2f} um (below {config.min_xy_step_um} um); stage now "
        f"x={now.x * 1e6:.2f} y={now.y * 1e6:.2f} z={now.z * 1e6:.2f} um"
    )
    return {"result": result, "owed_um": new_owed, "correction": correction}


def mark(frame: Path, x: float, y: float, box: tuple[int, int, int, int], out: Path) -> Path:
    """Draw a cross at FluCam-crop pixel (x, y) so a reading can be checked by eye."""
    from PIL import Image, ImageDraw

    image = Image.open(frame).convert("RGB").crop(box)
    draw = ImageDraw.Draw(image)
    for r, colour in ((14, (0, 255, 255)), (2, (255, 255, 0))):
        draw.line([(x - 30, y), (x - r, y)], fill=colour, width=2)
        draw.line([(x + r, y), (x + 30, y)], fill=colour, width=2)
        draw.line([(x, y - 30), (x, y - r)], fill=colour, width=2)
        draw.line([(x, y + r), (x, y + 30)], fill=colour, width=2)
    image.save(out)
    return out


__all__ = [
    "CalibrationStore",
    "TiltCompRefused",
    "fit",
    "mark",
    "model_usable",
    "plan_tilt_comp",
    "predict",
    "scale_for",
    "walk_um",
]
