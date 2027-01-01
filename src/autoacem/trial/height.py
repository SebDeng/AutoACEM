"""The eucentric height from raw FluCam frames.

A specimen dZ off the tilt axis moves about 2 dZ sin(A) between frames at alpha = +A and -A. With
a measured pair at two heights the sign needs no guessing: the shift is linear in Z, so the height
where it vanishes follows from both. The frames are the raw counts, with no overlay to mask; the
FluCam's afterglow stays still between frames, so a small patch on the lamella is matched, not
the whole frame. Every column action is an ``autoacem tem`` command.

* The scale is the look's own (``pixel_size_m`` in its JSON).
* Alpha goes back to 0 when a pair breaks off as well as when it ends.
* A pair that gives no slope (the same Z twice, or no shift) stops the step before any move.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .context import StepFailed, TrialContext
from .record import now
from .results import HeightResult, PairResult
from .steps import look


def smooth(a: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """A separable Gaussian, 13 taps."""
    x = np.arange(-6, 7)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a.astype(float))
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, a)


def match(
    a: np.ndarray, b: np.ndarray, cx: int, cy: int, half: int, reach: int
) -> tuple[float, float, float]:
    """Where a's patch at (cx, cy) went in b, by normalised cross-correlation: (dx, dy, score),
    parabola-refined."""
    t = a[cy - half : cy + half, cx - half : cx + half]
    t = (t - t.mean()) / (t.std() + 1e-9)
    scores = np.full((2 * reach + 1, 2 * reach + 1), -2.0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            y0, x0 = cy - half + dy, cx - half + dx
            if y0 < 0 or x0 < 0 or y0 + 2 * half > b.shape[0] or x0 + 2 * half > b.shape[1]:
                continue
            w = b[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
            scores[dy + reach, dx + reach] = float(((w - w.mean()) / (w.std() + 1e-9) * t).mean())
    j, i = np.unravel_index(np.argmax(scores), scores.shape)

    def refine(lo: float, mid: float, hi: float) -> float:
        d = lo - 2 * mid + hi
        return 0.0 if d >= 0 else 0.5 * (lo - hi) / d

    fx = refine(scores[j, i - 1], scores[j, i], scores[j, i + 1]) if 0 < i < 2 * reach else 0.0
    fy = refine(scores[j - 1, i], scores[j, i], scores[j + 1, i]) if 0 < j < 2 * reach else 0.0
    return i - reach + fx, j - reach + fy, float(scores[j, i])


def against(out: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """The height from two pairs at two heights, on the rounded numbers a pair reports."""
    s0, s1 = np.array(other["shift_um"]), np.array(out["shift_um"])
    z0, z1 = other["z_um"], out["z_um"]
    alpha = out["alpha_deg"]
    # The shift is linear in Z along its own direction: least squares over both components.
    slope = float((s1 - s0) @ (s1 - s0)) ** 0.5 / (z1 - z0) if z1 != z0 else float("nan")
    along = (s1 - s0) / (np.linalg.norm(s1 - s0) + 1e-12)
    eucentric = z1 - float(s1 @ along) / slope if math.isfinite(slope) and slope else float("nan")
    return {
        "um_of_shift_per_um_z": round(slope, 4),
        "expected_per_um_z": round(2 * math.sin(math.radians(alpha)), 4),
        "eucentric_z_um": round(eucentric, 3),
        "move_z_um": round(eucentric - z1, 3),
    }


def pair(
    ctx: TrialContext, cu: int, cv: int, label: str, other: dict[str, Any] | None = None
) -> PairResult:
    """One pair at alpha +-A, then alpha back to 0; with ``other``, the height from both."""
    cfg = ctx.trial.height
    alpha = cfg.alpha_deg
    why = f"eucentric pair, alpha +-{alpha:g}"
    tilted = False
    try:
        ctx.tem("tilt", why, alpha_deg=alpha)
        tilted = True
        ctx.sleep(cfg.settle_s)
        plus = look(ctx, f"{why}: +")
        ctx.tem("tilt", why, alpha_deg=-alpha)
        ctx.sleep(cfg.settle_s)
        minus = look(ctx, f"{why}: -")
        ctx.tem("tilt", f"{why}: back to 0", alpha_deg=0.0)
        tilted = False
    except BaseException:
        if tilted:
            with contextlib.suppress(Exception):
                ctx.tem("tilt", f"{why}: back to 0 after a failure", alpha_deg=0.0)
        raise
    if not plus.npy or not minus.npy or plus.nm_per_px is None:
        raise StepFailed("a look of the pair saved no frame, or no scale", "maybe")
    a, b = smooth(np.load(plus.npy)), smooth(np.load(minus.npy))
    dx, dy, score = match(a, b, cu, cv, cfg.half_px, cfg.reach_px)
    um = plus.nm_per_px / 1000.0
    state = ctx.state("eucentric pair: where the stage is")
    z_um = 0.0 if state.stage is None or state.stage.z is None else state.stage.z * 1e6
    out: dict[str, Any] = {
        "label": label,
        "alpha_deg": alpha,
        "z_um": round(z_um, 3),
        "shift_px": [round(dx, 2), round(dy, 2)],
        "shift_um": [round(dx * um, 3), round(dy * um, 3)],
        "score": round(score, 3),
        "um_per_px": um,
        "abs_dz_um": round(math.hypot(dx, dy) * um / (2 * math.sin(math.radians(alpha))), 3),
        "frames": [plus.npy, minus.npy],
        "blanked": state.blanked,
    }
    if other is not None:
        out.update(against(out, other))
    Path(plus.npy).with_name(f"euc_{label}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    return PairResult.model_validate(out)


def height(ctx: TrialContext, cu: int, cv: int) -> HeightResult:
    """Alpha +-A pairs at two heights, the move, and a check. (cu, cv): a patch on the lamella."""
    cfg = ctx.trial.height
    t = now()
    tag = "h" + time.strftime("%H%M%S")
    lines: list[str] = []
    p0 = pair(ctx, cu, cv, f"{tag}0")
    lines.append(f"pair at Z {p0.z_um}: shift {p0.shift_um[0]}, {p0.shift_um[1]} um, score {p0.score}")
    ctx.tem("stage-rel", "trial height, overshoot below", dz_um=cfg.probe_dz_um)
    ctx.tem("stage-rel", "approach from below", dz_um=cfg.approach_um)
    p1 = pair(ctx, cu, cv, f"{tag}1", p0.model_dump())
    lines.append(
        f"pair at Z {p1.z_um}: shift {p1.shift_um[0]}, {p1.shift_um[1]} um, "
        f"eucentric {p1.eucentric_z_um}, move {p1.move_z_um}"
    )
    move = p1.move_z_um
    if move is None or not math.isfinite(move):
        reason = "the two pairs gave no slope (the same Z, or no shift): no height, and no move"
        lines.append(f"STOP: {reason}")
        ctx.log("height", t, {"z_um": None, "abs_dz_um": None, "slope": p1.um_of_shift_per_um_z})
        return HeightResult(
            step="height",
            status="stop",
            reason=reason,
            column_changed="maybe",
            lines=lines,
            pairs=[p0, p1],
            slope=p1.um_of_shift_per_um_z,
        )
    ctx.tem(
        "stage-rel",
        "to the eucentric height, overshoot below",
        dz_um=round(move - cfg.approach_um, 3),
    )
    ctx.tem("stage-rel", "approach from below", dz_um=cfg.approach_um)
    p2 = pair(ctx, cu, cv, f"{tag}2")
    lines.append(f"check at Z {p2.z_um}: |dZ| {p2.abs_dz_um} um, score {p2.score}")
    slope = p1.um_of_shift_per_um_z
    ctx.log("height", t, {"z_um": p2.z_um, "abs_dz_um": p2.abs_dz_um, "slope": slope})
    return HeightResult(
        step="height",
        lines=lines,
        pairs=[p0, p1, p2],
        z_um=p2.z_um,
        abs_dz_um=p2.abs_dz_um,
        slope=slope,
    )


__all__ = ["against", "height", "match", "pair", "smooth"]
