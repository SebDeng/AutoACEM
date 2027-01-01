"""How much of a reconstructed phase is the scan's raster, and which periodicities are not.

A raster with basis vectors a_slow, a_fast prints at g = h b1 + k b2, b its reciprocal basis. A
probe times exp(i b.r) and an object times exp(-i b.r) give the same exit wave at every position of
the raster, so a lattice peak g can also come out at g - b: an aliased copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrays import Array, gaussian, hann2
from .frc import near_vectors
from .recon import Recon

STRONG = 4.0  # times over the ring's median: a peak
GRID_MAX = 0.05
ALIAS_MAX = 0.05


def scan_basis(positions: Array, scan_shape: tuple[int, int]) -> tuple[Array, Array]:
    """The least-squares raster of the positions: a 2 x 2 matrix in object px per scan step, rows
    (y, x), columns (slow, fast); and what it leaves of each position."""
    slow, fast = np.divmod(np.arange(scan_shape[0] * scan_shape[1]), scan_shape[1])
    design = np.stack([np.ones(slow.size), slow, fast], axis=1).astype(float)
    coef, *_ = np.linalg.lstsq(design, np.asarray(positions, float), rcond=None)
    return coef[1:].T, positions - design @ coef


def harmonics(basis: Array, kmax: float) -> tuple[Array, Array]:
    """The raster's harmonics up to `kmax` cycles per px: (h, k) and the vectors g (y, x)."""
    reach = int(np.ceil(kmax * np.linalg.norm(basis, axis=0).max())) + 1
    hk = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1).reshape(
        -1, 2
    )
    hk = hk[hk.any(axis=1)]
    g = hk @ np.linalg.inv(basis)
    keep = np.hypot(*g.T) <= kmax
    return hk[keep], g[keep]


@dataclass(frozen=True)
class Spectrum:
    """The Fourier transform of the scanned area, zero frequency at the centre."""

    view: Array
    ft: Array
    amp: Array  # of each pixel's sinusoid, rad
    smooth: Array
    _radii: Array
    _values: Array

    @property
    def side(self) -> int:
        return self.view.shape[0]

    def ring_median(self, k: float) -> float:
        i, j = np.searchsorted(self._radii, [k * 0.93, k * 1.07])
        return max(float(np.median(self._values[i:j])), 1e-12) if j > i else 1e-12

    def k_grid(self) -> tuple[Array, Array]:
        k = np.fft.fftshift(np.fft.fftfreq(self.side))
        return k[:, None], k[None, :]


def spectrum(recon: Recon, highpass_a: float) -> Spectrum:
    """The phase over the scanned area (half a window in from its edge), less its slow part."""
    positions, _, window = recon.scan()
    centre = positions + window / 2
    lo = np.ceil(centre.min(axis=0) + window / 4).astype(int)
    hi = np.floor(centre.max(axis=0) - window / 4).astype(int)
    side = int(min(hi - lo)) // 2 * 2
    if side < 64:
        raise ValueError(f"the scan covers {max(side, 0)} px clear of its edge; 64 are the least")
    y0, x0 = (lo + hi) // 2 - side // 2
    view = recon.phase[y0 : y0 + side, x0 : x0 + side]
    if y0 < 0 or x0 < 0 or view.shape != (side, side):
        raise ValueError("the scanned area runs off the object: are the positions in object px?")
    win = hann2((side, side))
    ft = np.fft.fftshift(np.fft.fft2((view - gaussian(view, highpass_a / recon.dx_a)) * win))
    amp = 2 * np.abs(ft) / win.sum()
    smooth = gaussian(amp, 1.0)
    k = np.fft.fftshift(np.fft.fftfreq(side))
    radii = np.hypot(k[:, None], k[None, :]).ravel()
    order = np.argsort(radii)
    return Spectrum(view, ft, amp, smooth, radii[order], smooth.ravel()[order])


def _raster_peaks(s: Spectrum, hk: Array, g: Array, dx_a: float) -> list[dict[str, Any]]:
    """Each harmonic's amplitude (one of each Friedel pair) and its ratio to its ring."""
    out = []
    for (h, k), v in zip(hk.tolist(), g, strict=True):
        if (h, k) < (0, 0):
            continue
        near = near_vectors(s.side, v[None], 1.5)
        kr = float(np.hypot(*v))
        amp = float(s.amp[near].max()) if near.any() else 0.0
        out.append(
            {"hk": [h, k], "d_a": dx_a / kr, "amp_rad": amp, "over_ring": amp / s.ring_median(kr)}
        )
    return out


def _lattice_peaks(s: Spectrum, allowed: Array, dx_a: float, count: int) -> list[dict[str, Any]]:
    """The strongest peaks among the `allowed` Fourier pixels, Friedel pairs merged."""
    ky, kx = s.k_grid()
    level = gaussian(s.view, 15)
    bright, dim = level > np.percentile(level, 75), level < np.percentile(level, 50)
    left = np.where(allowed, s.smooth, 0.0)
    out = []
    for _ in range(count):
        i, j = np.unravel_index(int(np.argmax(left)), left.shape)
        g = np.array([ky[i, 0], kx[0, j]])
        over = float(s.smooth[i, j]) / s.ring_median(float(np.hypot(*g)))
        if left[i, j] <= 0 or over < STRONG:
            break
        near = near_vectors(s.side, g[None], 2.0)
        weight = np.where(near, np.clip(s.amp - s.ring_median(float(np.hypot(*g))), 0, None), 0.0)
        if weight.sum() > 0:
            g = np.array([(weight * ky).sum(), (weight * kx).sum()]) / weight.sum()
        sigma = 2.0 / s.side
        lobes = sum(
            np.exp(-((ky - q * g[0]) ** 2 + (kx - q * g[1]) ** 2) / (2 * sigma**2)) for q in (1, -1)
        )
        where = gaussian(np.abs(np.fft.ifft2(np.fft.ifftshift(s.ft * lobes))), 10)
        out.append(
            {
                "d_a": dx_a / float(np.hypot(*g)),
                "angle_deg": float(np.degrees(np.arctan2(g[0], g[1]))),
                "amp_rad": float(s.amp[i, j]),
                "over_ring": over,
                "bright_over_dim": float(where[bright].mean() / max(where[dim].mean(), 1e-12)),
                "g_px": g.tolist(),
            }
        )
        left[near_vectors(s.side, np.array([g, -g]), 6.0)] = 0
    return out


def _alias_pairs(peaks: list[dict[str, Any]], basis: Array, tolerance: float) -> list[dict]:
    """Pairs of off-raster peaks that differ by a raster vector: at most one is the crystal."""
    recip, out = np.linalg.inv(basis), []
    for i, p in enumerate(peaks):
        for q in peaks[i + 1 :]:
            for sign in (1, -1):
                hk = (np.array(p["g_px"]) - sign * np.array(q["g_px"])) @ basis
                whole = np.round(hk)
                if whole.any() and np.hypot(*((hk - whole) @ recip)) <= tolerance:
                    out.append(
                        {
                            "d_a": [p["d_a"], q["d_a"]],
                            "hk": whole.astype(int).tolist(),
                            "amp_rad": [p["amp_rad"], q["amp_rad"]],
                        }
                    )
                    p["alias_of_a"], q["alias_of_a"] = q["d_a"], p["d_a"]
    return out


def raster_test(
    recon: Recon, dmin: float, dmax: float, peaks: int = 10, highpass_a: float = 8.0
) -> dict[str, Any]:
    """Measure the raster's harmonics and the off-raster peaks between `dmin` and `dmax` A.

    The result ends with `pass` and `why`; `patterns.disc_check` can add what the data say of each
    peak, and then `verdict` is to be asked again.
    """
    if not 2 * recon.dx_a <= dmin < dmax:
        raise ValueError(f"need {2 * recon.dx_a:.3f} A (two object px) <= dmin < dmax")
    positions, shape, window = recon.scan()
    basis, _ = scan_basis(positions, shape)
    s = spectrum(recon, highpass_a)
    kmin, kmax = recon.dx_a / dmax, recon.dx_a / dmin
    ky, kx = s.k_grid()
    kr = np.hypot(ky, kx)
    band = (kr >= kmin) & (kr <= kmax)
    win_power = (hann2((s.side, s.side)) ** 2).sum()
    band_rms = float(np.sqrt((np.abs(s.ft[band]) ** 2).sum() / (s.side**2 * win_power)))
    hk, g = harmonics(basis, kmax + 5 / s.side)
    inside = (np.hypot(*g.T) >= kmin) & (np.hypot(*g.T) <= kmax)
    printed = _raster_peaks(s, hk[inside], g[inside], recon.dx_a)
    strong = [p for p in printed if p["over_ring"] >= STRONG]
    grid_rms = float(np.sqrt(sum(p["amp_rad"] ** 2 for p in strong) / 2))
    lattice = _lattice_peaks(s, band & ~near_vectors(s.side, g, 5.0), recon.dx_a, peaks)
    aliases = _alias_pairs(lattice, basis, 4.0 / s.side)
    alias_rms = float(np.sqrt(sum(min(p["amp_rad"]) ** 2 for p in aliases) / 2))
    steps = np.linalg.norm(basis, axis=0) * recon.dx_a
    out = {
        "dx_a": recon.dx_a,
        "window_px": window,
        "side_px": s.side,
        "step_slow_a": float(steps[0]),
        "step_fast_a": float(steps[1]),
        "basis_px": basis.tolist(),
        "harmonics_in_band": len(printed),
        "band_rms_rad": band_rms,
        "grid_rms_rad": grid_rms,
        "grid_fraction": grid_rms / max(band_rms, 1e-12),
        "grid_strongest": sorted(strong, key=lambda p: -p["amp_rad"])[:4],
        "lattice": lattice,
        "alias_pairs": aliases,
        "alias_fraction": alias_rms / max(band_rms, 1e-12),
    }
    return verdict(out)


def verdict(
    result: dict[str, Any],
    grid_max: float = GRID_MAX,
    alias_max: float = ALIAS_MAX,
    unconfirmed_max: float = 0.3,
) -> dict[str, Any]:
    """`result` with `pass` and the reasons against it."""
    why = []
    if not result["harmonics_in_band"]:
        coarse = max(result["step_slow_a"], result["step_fast_a"])
        why.append(
            f"no raster harmonic lies in the band, so the raster was not tested: "
            f"take dmin below {coarse:.2f} A"
        )
    if result["grid_fraction"] > grid_max:
        why.append(f"raster print {result['grid_fraction']:.2f} of the band")
    if result["alias_fraction"] > alias_max:
        why.append(f"aliased pairs {result['alias_fraction']:.2f} of the band")
    if "confirmed_rms_rad" in result:
        yes, no = result["confirmed_rms_rad"], result["unconfirmed_rms_rad"]
        top = next((p for p in result["lattice"] if p.get("in_data") is not None), None)
        if top is not None and not top["in_data"]:
            why.append(f"the strongest peak that can be judged ({top['d_a']:.3f} A) has no disc in the data")
        elif no > unconfirmed_max * yes and no > 0.02 * result["band_rms_rad"]:
            why.append(
                f"peaks without a disc hold {1e3 * no:.0f} mrad, those with one {1e3 * yes:.0f}"
            )
    return {**result, "pass": not why, "why": why}


def scan_report(recon: Recon) -> dict[str, Any]:
    """The raster the reconstruction started with and the one it ended with, in A."""
    positions, shape, _ = recon.scan()

    def describe(pos: Array) -> dict[str, Any]:
        basis, rest = scan_basis(pos, shape)
        slow, fast = (basis * recon.dx_a).T
        return {
            "matrix_a": (basis * recon.dx_a).tolist(),
            "slow_a": float(np.hypot(*slow)),
            "fast_a": float(np.hypot(*fast)),
            "slow_from_fast_deg": float(
                np.degrees(np.arctan2(slow[0] * fast[1] - slow[1] * fast[0], slow @ fast))
            ),
            "fast_direction_deg": float(np.degrees(np.arctan2(fast[0], fast[1]))),
            "not_affine_rms_px": float(np.sqrt((rest**2).sum(axis=1).mean())),
        }

    out: dict[str, Any] = {"end": describe(positions)}
    if recon.start is not None:
        out["start"] = describe(recon.start)
        out["moved_rms_px"] = float(np.sqrt(((positions - recon.start) ** 2).sum(axis=1).mean()))
    return out
