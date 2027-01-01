"""Do two half-scan reconstructions hold the same lattice? Fourier phases, no registration.

If both hold one object, their coefficients at every lattice peak g differ only by the ramp of the
shift s between the arrays, dphi(g) = -2 pi g.s. So for peaks with g3 = g1 + g2 the closure
dphi(g3) - dphi(g1) - dphi(g2) is 0, whatever s is.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .arrays import Array, centre_crop, gaussian, hann2, local_maxima, wrap


def _peaks(fa: Array, dx_a: float, dmin: float, dmax: float, top: int, ratio: float) -> list[dict]:
    """The strongest spectrum peaks of `fa` over their ring's median, one of each Friedel pair."""
    n = fa.shape[0]
    yy, xx = np.indices((n, n)) - n // 2
    radius = np.hypot(yy, xx)
    ring = np.round(radius).astype(int)
    power = gaussian(np.abs(fa) ** 2, 1.5)
    lo, hi = n * dx_a / dmax, n * dx_a / dmin
    near = (radius > lo) & (radius < hi)
    median = np.ones(ring.max() + 1)
    for r in range(max(int(lo) - 1, 0), min(int(hi) + 2, ring.max() + 1)):
        median[r] = np.median(power[ring == r])
    relative = np.where(near, power / median[ring], 0.0)
    upper = (yy > 0) | ((yy == 0) & (xx > 0))
    ys, xs = np.nonzero(local_maxima(relative, 11) & near & upper & (relative >= ratio))
    order = np.argsort(relative[ys, xs])[::-1][:top]
    return [
        {
            "at": (int(ys[t]), int(xs[t])),
            "g": np.array([ys[t] - n // 2, xs[t] - n // 2], float),
            "over_ring": float(relative[ys[t], xs[t]]),
        }
        for t in order
    ]


def _closures(g: Array, dphi: Array, tolerance: float) -> list[dict[str, Any]]:
    """Every g1 + g2 = g3 among the peaks (g1 = g2 included), with its phase."""
    n = len(g)
    signed = np.concatenate([g, -g])
    phases = np.concatenate([dphi, -dphi])
    found: dict[frozenset, dict[str, Any]] = {}
    for i, j in itertools.combinations_with_replacement(range(2 * n), 2):
        if i % n == j % n and i != j:
            continue
        gap = np.hypot(*(signed - signed[i] - signed[j]).T)
        m = int(np.argmin(gap))
        if gap[m] >= tolerance or m % n in (i % n, j % n):
            continue
        key = frozenset([i % n, j % n, m % n])
        found.setdefault(
            key,
            {
                "peaks": [i % n, j % n, m % n],
                "deg": float(np.degrees(wrap(phases[m] - phases[i] - phases[j]))),
            },
        )
    return list(found.values())


def _common_shift(g: Array, dphi: Array, weight: Array, span: float) -> tuple[Array, float]:
    """The shift (y, x) in A whose phase ramp fits the peaks best, and its weighted mean cos."""
    step = 1 / np.hypot(*g.T).max() / 8
    s = np.arange(-np.ceil(span / step), np.ceil(span / step) + 1) * step
    weight = weight / weight.sum()
    total = np.zeros((len(s), len(s)))
    for (gy, gx), p, w in zip(g, dphi, weight, strict=True):
        ramp = np.exp(2j * np.pi * gy * s)[:, None] * np.exp(2j * np.pi * gx * s)[None, :]
        total += w * (ramp * np.exp(1j * p)).real
    i, j = np.unravel_index(np.argmax(total), total.shape)
    shift = np.array([s[i], s[j]])
    if len(g) > 2:
        residual = wrap(dphi + 2 * np.pi * g @ shift)
        root = np.sqrt(weight)
        design = -2 * np.pi * g * root[:, None]
        shift = shift + np.linalg.lstsq(design, residual * root, rcond=None)[0]
    return shift, float(weight @ np.cos(dphi + 2 * np.pi * g @ shift))


def compare_halves(
    a: Array,
    b: Array,
    dx_a: float,
    dmin: float,
    dmax: float,
    top: int = 10,
    ratio: float = 20.0,
    span_a: float = 60.0,
) -> dict[str, Any]:
    """Compare the Fourier phases of two reconstructions at the strongest peaks of `a`.

    The peaks lie between `dmin` and `dmax` A and stand `ratio` times over their ring's median.
    """
    if dmin < 2 * dx_a:
        raise ValueError(f"dmin {dmin} A is beyond the object's own limit, {2 * dx_a:.3f} A")
    n = min(a.shape + b.shape)
    win = hann2((n, n))
    crops = (centre_crop(x, n) for x in (a, b))
    fa, fb = (np.fft.fftshift(np.fft.fft2((c - c.mean()) * win)) for c in crops)
    peaks = _peaks(fa, dx_a, dmin, dmax, top, ratio)
    if not peaks:
        raise ValueError(f"no peak {ratio:g} times over its ring: there is no lattice to compare")
    rows, cols = np.array([p["at"] for p in peaks]).T
    g = np.array([p["g"] for p in peaks]) / (n * dx_a)
    dphi = np.asarray(wrap(np.angle(fb[rows, cols]) - np.angle(fa[rows, cols])))
    closures = _closures(g, dphi, 1.5 / (n * dx_a))
    weight = np.array([p["over_ring"] for p in peaks])
    shift, mean_cos = _common_shift(g, dphi, weight, span_a)
    return {
        "peaks": [
            {
                "d_a": float(1 / np.hypot(*v)),
                "angle_deg": float(np.degrees(np.arctan2(v[0], v[1]))),
                "over_ring": p["over_ring"],
                "dphi_deg": float(np.degrees(q)),
            }
            for v, p, q in zip(g, peaks, dphi, strict=True)
        ],
        "closures": closures,
        "mean_abs_closure_deg": (
            float(np.mean([abs(c["deg"]) for c in closures])) if closures else None
        ),
        "common_shift_a": shift.tolist(),
        "mean_cos": mean_cos,
    }
