"""Is a lattice peak of the object in the diffraction patterns? Two ways of asking.

In detector px, an object frequency g (cycles per object px) is a disc displaced by D = window * g,
rows mirrored when the patterns were flipped up-down for the reconstruction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .arrays import Array, bilinear, gaussian, vertex

_PHI = np.radians(np.arange(0, 360, 1.5))
_BLOCK = 2048


def mean_pattern(data: Array) -> Array:
    total = np.zeros(data.shape[1:])
    for k in range(0, len(data), _BLOCK):
        total += np.asarray(data[k : k + _BLOCK], float).sum(axis=0)
    return total / len(data)


def bright_disc(mean: Array) -> tuple[float, float, float]:
    """The bright-field disc's centre (y, x) and radius, px."""
    lit = mean > 0.5 * np.percentile(mean, 99)
    yy, xx = np.nonzero(lit)
    return float(yy.mean()), float(xx.mean()), float(np.sqrt(lit.sum() / np.pi))


def scan_component(data: Array, scan_shape: tuple[int, int], slow: float, fast: float) -> Array:
    """The complex amplitude of one scan frequency (cycles per step) at every detector pixel."""
    i, j = np.indices(scan_shape, dtype=float)
    win = np.outer(np.hanning(scan_shape[0]), np.hanning(scan_shape[1]))
    wave = (win * np.exp(-2j * np.pi * (slow * i + fast * j))).ravel()
    out = np.zeros(data.shape[1] * data.shape[2], complex)
    for k in range(0, len(data), _BLOCK):
        block = np.asarray(data[k : k + _BLOCK], np.float32).reshape(-1, out.size)
        w = wave[k : k + len(block)]
        out += w.real @ block + 1j * (w.imag @ block)
    return out.reshape(data.shape[1:]) / win.sum()


def _arc_score(mag: Array, disc: tuple[float, float, float], dy: float, dx: float) -> float:
    """The mean step of `mag` across the edges of the two discs displaced by +-(dy, dx), read
    inside the bright-field disc."""
    cy, cx, radius = disc
    uy, ux = np.sin(_PHI), np.cos(_PHI)
    total, count = 0.0, 0
    for sign in (1.0, -1.0):
        y, x = cy + sign * dy + radius * uy, cx + sign * dx + radius * ux
        inside = np.hypot(y - cy, x - cx) < radius - 3.5
        # the other disc's edge splits the arc into parts whose steps can have either sign
        other = np.hypot(y - cy + sign * dy, x - cx + sign * dx) < radius
        for part in (inside & other, inside & ~other):
            if part.sum() < 8:
                continue
            py, px, vy, vx = y[part], x[part], 1.5 * uy[part], 1.5 * ux[part]
            step = bilinear(mag, py - vy, px - vx) - bilinear(mag, py + vy, px + vx)
            total += abs(float(step.mean())) * int(part.sum())
            count += int(part.sum())
    return total / count if count >= 16 else 0.0


def overlap_test(
    data: Array,
    scan_shape: tuple[int, int],
    g: Array,
    basis: Array,
    window_px: int,
    dx_a: float,
    flip_ud: bool,
    mean: Array | None = None,
    reach: int = 2,
) -> dict[str, Any]:
    """Which member g + h b1 + k b2 of a peak's alias family the patterns hold.

    All members share one scan frequency; only the detector tells them apart. That frequency's
    amplitude steps across the edges of the discs displaced by +-D of the true member.
    """
    slow, fast = (np.asarray(g) @ basis).tolist()
    if np.hypot(slow - round(slow), fast - round(fast)) < 0.02:
        return {"tested": False, "why": "a raster harmonic: every pattern holds it alike"}
    disc = bright_disc(mean_pattern(data) if mean is None else mean)
    cy, cx, radius = disc
    mag = gaussian(np.abs(scan_component(data, scan_shape, slow, fast)), 0.7)
    yy, xx = np.indices(mag.shape, dtype=float)
    level = float(np.median(mag[np.hypot(yy - cy, xx - cx) < radius - 2])) + 1e-12
    recip, mirror = np.linalg.inv(basis), -1.0 if flip_ud else 1.0
    members = []
    for h in range(-reach, reach + 1):
        for k in range(-reach, reach + 1):
            v = (g + h * recip[0] + k * recip[1]) * window_px * (mirror, 1.0)
            if 4.0 <= np.hypot(*v) <= 1.9 * radius:
                members.append(
                    {
                        "hk": [h, k],
                        "disc_px": v.tolist(),
                        "score": _arc_score(mag, disc, *v) / level,
                    }
                )
    if len(members) < 2:
        return {"tested": False, "why": "fewer than two members fall where discs overlap"}
    members.sort(key=lambda m: -m["score"])
    best = members[0]
    offsets = np.arange(-3.0, 3.01, 0.5)
    y0, x0 = best["disc_px"]
    near = np.array([[_arc_score(mag, disc, y0 + a, x0 + b) for b in offsets] for a in offsets])
    weight = np.clip(near - np.median(near), 0, None) ** 2
    found, expected = None, float(np.hypot(y0, x0))
    if weight.sum() > 0:
        found = float(
            np.hypot(
                y0 + (weight.sum(axis=1) @ offsets) / weight.sum(),
                x0 + (weight.sum(axis=0) @ offsets) / weight.sum(),
            )
        )
    return {
        "tested": True,
        "true_member": best["hk"] == [0, 0],
        "best_hk": best["hk"],
        "best_score": best["score"],
        "runner_up_score": members[1]["score"],
        "own_score": next((m["score"] for m in members if m["hk"] == [0, 0]), None),
        "disc_expected_px": expected,
        "disc_found_px": found,
        "d_in_data_a": None if found is None else window_px * dx_a / found,
        "scan_scale_implied": None if found is None else expected / found,
    }


def _disc_scores(
    mean: Array, disc: tuple[float, float, float], reach: float
) -> tuple[Array, Array]:
    """For every trial disc centre g, the mean fall of log(mean) across the disc's edge outside
    the bright field, in robust deviations from the other azimuths at that |g|."""
    cy, cx, radius = disc
    rows, cols = mean.shape
    log = np.log(np.maximum(mean, 1e-6 * mean.max()))
    gs = np.arange(-reach, reach + 0.01, 0.5)
    uy, ux = np.sin(_PHI), np.cos(_PHI)
    score = np.full((gs.size, gs.size), np.nan)
    for i, gy in enumerate(gs):
        y = cy + gy + radius * uy[None, :]
        x = cx + gs[:, None] + radius * ux[None, :]
        use = (np.hypot(y - cy, x - cx) > 1.08 * radius) & (y > 3) & (y < rows - 4)
        use &= (x > 3) & (x < cols - 4)
        step = bilinear(log, y - 1.5 * uy, x - 1.5 * ux) - bilinear(log, y + 1.5 * uy, x + 1.5 * ux)
        count = use.sum(axis=1)
        ok = (count >= 12) & (np.hypot(gy, gs) >= 5.0) & (np.hypot(gy, gs) <= reach)
        score[i, ok] = (step * use).sum(axis=1)[ok] / count[ok]
    far = np.hypot(gs[:, None], gs[None, :])
    z = np.zeros_like(score)
    for r in np.arange(5.0, reach + 0.5, 0.5):
        ring = (np.abs(far - r) <= 0.75) & np.isfinite(score)
        own = (np.abs(far - r) <= 0.25) & np.isfinite(score)
        if ring.sum() >= 20 and own.any():
            median = np.median(score[ring])
            z[own] = (score[own] - median) / (
                1.4826 * np.median(np.abs(score[ring] - median)) + 1e-9
            )
    return gs, z


def disc_check(
    result: dict[str, Any],
    data: Array,
    flip_ud: bool,
    z_min: float = 5.0,
    tolerance_px: float = 1.2,
    reach_px: float = 30.0,
) -> dict[str, Any]:
    """Look for each off-raster peak of a `raster.raster_test` result as a diffracted disc of the
    position-averaged pattern; an aliased copy has none. Ask `raster.verdict` again afterwards."""
    mean = mean_pattern(data)
    gs, z = _disc_scores(mean, bright_disc(mean), reach_px)
    window, along = result["window_px"], np.arange(-5.0, 5.01, 0.25)
    lattice, confirmed, unconfirmed = [], 0.0, 0.0
    for peak in result["lattice"]:
        v = np.array(peak["g_px"]) * window * (-1.0 if flip_ud else 1.0, 1.0)
        r = float(np.hypot(*v))
        if not 8.0 <= r <= reach_px - 2.0:
            lattice.append({**peak, "disc_px": r, "in_data": None})
            continue
        best_z, best_r = -np.inf, r
        for sign in (1.0, -1.0):  # off a zone axis one of the two can be weak
            rr = np.clip(r + along, 5.0, reach_px)
            line = bilinear(
                z, (sign * v[0] / r * rr - gs[0]) / 0.5, (sign * v[1] / r * rr - gs[0]) / 0.5
            )
            k = int(np.argmax(line))
            if line[k] > best_z:
                shift = vertex(*line[k - 1 : k + 2]) if 0 < k < len(line) - 1 else 0.0
                best_z, best_r = float(line[k]), float(r + along[k] + 0.25 * shift)
        ok = best_z >= z_min and abs(best_r - r) <= tolerance_px
        lattice.append(
            {**peak, "disc_px": r, "disc_found_px": best_r, "disc_z": best_z, "in_data": ok}
        )
        if ok:
            confirmed += peak["amp_rad"] ** 2
        else:
            unconfirmed += peak["amp_rad"] ** 2
    return {
        **result,
        "lattice": lattice,
        "confirmed_rms_rad": float(np.sqrt(confirmed / 2)),
        "unconfirmed_rms_rad": float(np.sqrt(unconfirmed / 2)),
    }
