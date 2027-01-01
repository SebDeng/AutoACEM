"""Atomic columns on a square lattice, for the trial's last frame (DESIGN §3.35, piece 5).

The trial ends on an atomic-resolution HAADF image of the crystal down its zone. What decides
whether that image is there is everything before it: the crystal on its zone, the probe in
focus, the corrector tuned. This module is only the specimen's part, the columns themselves, as
a contrast about one that multiplies the window's grey level. The probe, the focus and the noise
are the twin's own, applied after.

A column is a Gaussian of ``sigma`` (what the specimen itself adds to a perfect probe: thermal
motion, channelling's width). A cell holds a motif of columns with weights. The pattern is
summed as its Fourier series, which is exact for a periodic pattern and never needs the cells
enumerated::

    P(r) = sum_hk c_hk exp(2 pi i (h u + k v) / a),    c_00 = 1
    c_hk = [sum_j w_j exp(-2 pi i (h x_j + k y_j))] / [sum_j w_j] * exp(-2 pi^2 sigma^2 (h^2 + k^2) / a^2)

A pixel integrates over its own width, which multiplies each term by a sinc, and a term finer
than two pixels is left out, since a frame cannot hold it. So a frame whose pixel is half a
cell or more shows no lattice and costs nothing.

**What it is not.** Not a scattering calculation. HAADF of a zone-axis crystal is channelling
along columns; this draws where the columns are and how much each scatters, by weights and a
width chosen to give what real frames gave (probetune's simulator, whose [001] SrTiO3 motif and
28 pm width these defaults are). How the contrast falls off the zone is one number
(:func:`visibility`), not dynamical theory.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

#: A term under this share of the mean is left out.
_MIN_TERM = 2e-3


def coefficients(
    motif: Sequence[tuple[float, float, float]],
    a_m: float,
    sigma_m: float,
    pixel_m: float = 0.0,
) -> list[tuple[int, int, complex]]:
    """The series' terms ``(h, k, c_hk)`` over the half plane, ``(0, 0)`` left out.

    ``c_-h-k`` is the conjugate of ``c_hk``, so half the plane is enough; a term is kept
    while its size, after the pixel's own averaging, is over ``_MIN_TERM``.
    """
    total = sum(w for _, _, w in motif)
    if not total > 0.0:
        raise ValueError("a motif needs a positive total weight")
    decay = 2.0 * math.pi**2 * (sigma_m / a_m) ** 2
    reach = 1 + int(math.sqrt(max(-math.log(_MIN_TERM / 4.0) / max(decay, 1e-9), 1.0)))
    reach = min(reach, 16)
    out: list[tuple[int, int, complex]] = []
    for h in range(reach + 1):
        for k in range(-reach, reach + 1):
            if h == 0 and k <= 0:
                continue
            structure = sum(w * np.exp(-2j * math.pi * (h * x + k * y)) for x, y, w in motif)
            c = complex(structure) / total * math.exp(-decay * (h * h + k * k))
            if pixel_m > 0.0:
                if math.hypot(h, k) * pixel_m / a_m > 0.5:
                    continue  # finer than the frame can hold: it would alias, not show
                c *= float(np.sinc(h * pixel_m / a_m) * np.sinc(k * pixel_m / a_m))
            if abs(c) >= _MIN_TERM:
                out.append((h, k, c))
    return out


def pattern(
    u: np.ndarray,
    v: np.ndarray,
    *,
    motif: Sequence[tuple[float, float, float]],
    a_m: float,
    sigma_m: float,
    pixel_m: float = 0.0,
) -> np.ndarray:
    """The columns at lattice coordinates ``(u, v)``, metres: mean 1, peaked on each column."""
    terms = coefficients(motif, a_m, sigma_m, pixel_m)
    u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    out = np.ones(u.shape)
    if not terms:
        return out
    eu = np.exp(2j * math.pi * u / a_m)
    ev = np.exp(2j * math.pi * v / a_m)
    reach_h = max(h for h, _, _ in terms)
    reach_k = max(abs(k) for _, k, _ in terms)
    powers_u = [np.ones_like(eu)]
    for _ in range(reach_h):
        powers_u.append(powers_u[-1] * eu)
    powers_v = {0: np.ones_like(ev)}
    for k in range(1, reach_k + 1):
        powers_v[k] = powers_v[k - 1] * ev
        powers_v[-k] = np.conj(powers_v[k])
    by_h: dict[int, np.ndarray] = {}
    for h, k, c in terms:
        by_h[h] = by_h.get(h, 0.0) + c * powers_v[k]
    for h, inner in by_h.items():
        out += 2.0 * np.real(powers_u[h] * inner)
    return out


def pattern_of(
    terms: Sequence[tuple[int, int, complex]],
    u: np.ndarray,
    v: np.ndarray,
    *,
    a_m: float,
    pixel_m: float = 0.0,
    plane_g_per_m: np.ndarray | None = None,
) -> np.ndarray:
    """A pattern about one from its own terms ``(h, k, c_hk)`` over a half plane, as a
    computed object gives them (``autoacem_optics.wave.columns``). A pixel averages over its
    width and a term finer than two pixels is left out, as in :func:`coefficients`.

    The term ``(h, k)`` is at ``h G1 + k G2``: ``plane_g_per_m`` gives ``G1`` and ``G2`` as rows
    (1/m, along ``u`` and ``v``), the projected cell of any zone; without it the cell is the
    square one of side ``a_m``."""
    g = np.diag([1.0 / a_m, 1.0 / a_m]) if plane_g_per_m is None else np.asarray(plane_g_per_m, float)
    kept = []
    for h, k, c in terms:
        gu, gv = h * g[0] + k * g[1]
        if pixel_m > 0.0:
            if math.hypot(gu, gv) * pixel_m > 0.5:
                continue
            c = c * float(np.sinc(gu * pixel_m) * np.sinc(gv * pixel_m))
        kept.append((h, k, c))
    u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    out = np.ones(u.shape)
    if not kept:
        return out
    eu = np.exp(2j * math.pi * (u * g[0, 0] + v * g[0, 1]))
    ev = np.exp(2j * math.pi * (u * g[1, 0] + v * g[1, 1]))
    powers_u = [np.ones_like(eu)]
    for _ in range(max(h for h, _, _ in kept)):
        powers_u.append(powers_u[-1] * eu)
    powers_v = {0: np.ones_like(ev)}
    for k in range(1, max(abs(k) for _, k, _ in kept) + 1):
        powers_v[k] = powers_v[k - 1] * ev
        powers_v[-k] = np.conj(powers_v[k])
    by_h: dict[int, np.ndarray] = {}
    for h, k, c in kept:
        by_h[h] = by_h.get(h, 0.0) + c * powers_v[k]
    for h, inner in by_h.items():
        out += 2.0 * np.real(powers_u[h] * inner)
    return out


def visibility(off_zone_rad: float, half_width_rad: float) -> float:
    """How much of the columns' contrast is left ``off_zone_rad`` from the zone: 1 on it, a half
    at ``half_width_rad``. Off the zone the beam stops channelling and the columns fade into
    the mass-thickness background."""
    return float(0.5 ** ((off_zone_rad / half_width_rad) ** 2))


__all__ = ["coefficients", "pattern", "pattern_of", "visibility"]
