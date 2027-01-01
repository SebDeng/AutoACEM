"""The FFT resolution of a lattice image: the finest lattice spacing whose spot stands out of the noise. The reference
``autoacem.trial.image.judge`` is checked against.

    python fft_resolution.py IMAGE.npy [--px-nm 0.03619] [--a-nm 0.3905] [--snr 5] [--kv 300 --alpha-mrad 30]

The power spectrum (Hann window); the {100} reciprocal vectors from cell_average.peaks_100, refined by a least-
squares fit to the strongest spots up to (3,3); then at every (h, k) inside Nyquist and outside the scan-line
streak: the brightest pixel within 1.5 px of the predicted position against an annulus 5-10 px around it - the
signal-to-noise (peak - median) / (1.4826 MAD). A spacing counts when both of its Friedel spots pass --snr.

A real image's power spectrum is symmetric, so a Friedel spot is the mirror copy of its mate, not a second look;
and the brightest of a few pixels of noise passes SNR 5 about one time in ten. So a single pair is weak: it can
read finer than the aperture passes. The spacing its family backs is the finest pair that passes with more than
half of its {h k} family (the pairs with the same |h|, |k| in either order: up to eight spots of the square
lattice) passing too. With --kv and --alpha-mrad, the incoherent aperture cutoff lambda / (2 alpha) bounds it and
the consistent limit as well, and the pairs past the cutoff, where no lattice can pass, give the noise's own pass
rate.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cell_average as ca
import numpy as np


def wavelength_pm(kv: float) -> float:
    """The relativistic electron wavelength, pm."""
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 2.99792458e8
    v = kv * 1e3
    return 1e12 * h / math.sqrt(2 * m0 * e * v * (1 + e * v / (2 * m0 * c * c)))


def aperture_cutoff_pm(kv: float, alpha_mrad: float) -> float:
    """The finest spacing a round probe-forming aperture passes in an incoherent (HAADF) image: lambda / (2 alpha)."""
    return wavelength_pm(kv) / (2e-3 * alpha_mrad)


def family_backed(pairs: list[dict], snr: float, cut_pm: float | None) -> tuple[dict, int, int] | None:
    """The finest pair passing ``snr`` with more than half of its {h k} family passing, inside the cutoff if given.

    Returns (pair, family pairs passing, family pairs) or None.
    """
    inside = [p for p in pairs if cut_pm is None or p["d_pm"] >= cut_pm]
    family: dict[tuple[int, int], list[dict]] = {}
    for p in inside:
        family.setdefault(tuple(sorted((abs(p["hk"][0]), abs(p["hk"][1])))), []).append(p)
    for p in sorted(inside, key=lambda q: q["d_pm"]):
        if p["snr_min"] < snr:
            continue
        f = family[tuple(sorted((abs(p["hk"][0]), abs(p["hk"][1]))))]
        n_pass = sum(q["snr_min"] >= snr for q in f)
        if n_pass > len(f) / 2:
            return p, n_pass, len(f)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--px-nm", type=float, default=None)
    ap.add_argument("--a-nm", type=float, default=0.3905)
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--kv", type=float, default=None, help="the high tension; with --alpha-mrad, bounds by the cutoff")
    ap.add_argument("--alpha-mrad", type=float, default=None, help="the probe's convergence semi-angle")
    a = ap.parse_args()
    if (a.kv is None) != (a.alpha_mrad is None):
        ap.error("--kv and --alpha-mrad go together")
    cut = aperture_cutoff_pm(a.kv, a.alpha_mrad) if a.kv is not None else None
    img = np.load(a.image).astype(float)
    px = a.px_nm
    if px is None:
        meta = a.image.with_suffix(".json")
        px = json.loads(meta.read_text(encoding="utf-8")).get("px_nm") if meta.exists() else 0.03619
    n = img.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    dk = 1.0 / (n * px)                                    # nm^-1 per FFT pixel
    c = n // 2
    g = ca.peaks_100(img[n // 4:3 * n // 4, n // 4:3 * n // 4], px, a.a_nm)

    def at(gv: np.ndarray) -> tuple[float, float]:
        return c + gv[1] / dk, c + gv[0] / dk                # (row, col)

    def peak(r: float, q: float, rad: float = 1.5) -> tuple[float, float, float]:
        i0, j0 = round(r), round(q)
        best = (-1.0, r, q)
        for i in range(i0 - 2, i0 + 3):
            for j in range(j0 - 2, j0 + 3):
                if math.hypot(i - r, j - q) <= rad and 0 <= i < n and 0 <= j < n and f[i, j] > best[0]:
                    best = (float(f[i, j]), i, j)
        return best

    # refine g1, g2 on the strong low orders
    rows, obs = [], []
    for h in range(-3, 4):
        for k in range(-3, 4):
            if (h, k) == (0, 0):
                continue
            gv = h * g[0] + k * g[1]
            r, q = at(gv)
            _, i, j = peak(r, q, 2.5)
            rows.append([h, k])
            obs.append([(j - c) * dk, (i - c) * dk])
    hk, ob = np.array(rows, float), np.array(obs)
    sol, *_ = np.linalg.lstsq(hk, ob, rcond=None)           # ob = hk @ [g1; g2]
    g = sol
    nyq = 0.5 / px
    yy, xx = np.mgrid[-10:11, -10:11]
    ring = (np.hypot(xx, yy) >= 5) & (np.hypot(xx, yy) <= 10)
    spots = []
    for h in range(-9, 10):
        for k in range(-9, 10):
            if (h, k) == (0, 0):
                continue
            gv = h * g[0] + k * g[1]
            if abs(gv[0]) > 0.97 * nyq or abs(gv[1]) > 0.97 * nyq:
                continue
            ang = math.degrees(math.atan2(gv[1], gv[0])) % 180
            if 85 < ang < 95:
                continue                                    # the scan-line streak along ky
            r, q = at(gv)
            pk, i, j = peak(r, q)
            i0, j0 = round(r), round(q)
            if not (10 <= i0 < n - 10 and 10 <= j0 < n - 10):
                continue
            bg = f[i0 - 10:i0 + 11, j0 - 10:j0 + 11][ring]
            med = float(np.median(bg))
            mad = float(np.median(np.abs(bg - med))) * 1.4826
            spots.append({"hk": [h, k], "d_pm": 1e3 / float(np.hypot(*gv)), "snr": (pk - med) / max(mad, 1e-12)})
    by = {}
    for s in spots:
        key = tuple(sorted([tuple(s["hk"]), tuple(-x for x in s["hk"])]))
        by.setdefault(key, []).append(s)
    pairs = []
    for key, ss in by.items():
        if len(ss) == 2:
            pairs.append({"hk": list(key[1]), "d_pm": ss[0]["d_pm"], "snr_min": min(s["snr"] for s in ss)})
    pairs.sort(key=lambda p: p["d_pm"])
    passed = [p for p in pairs if p["snr_min"] >= a.snr]
    print(f"{a.image}: pixel {px * 1e3:.1f} pm, Nyquist {1e3 * px * 2:.1f} pm (along the axes); |g1| "
          f"{np.hypot(*g[0]):.4f}, |g2| {np.hypot(*g[1]):.4f} nm^-1 (1/a = {1 / a.a_nm:.4f})")
    print("finest spacings, Friedel pair's weaker spot's signal-to-noise:")
    for p in pairs[:22]:
        mark = "  <- passes" if p["snr_min"] >= a.snr else ""
        if cut is not None and p["d_pm"] < cut:
            mark += "  (past the cutoff)"
        print(f"  ({p['hk'][0]:+d},{p['hk'][1]:+d})  d {p['d_pm']:6.1f} pm   SNR {p['snr_min']:7.1f}{mark}")
    if passed:
        best = passed[0]
        print(f"finest single Friedel pair with SNR >= {a.snr}: {best['d_pm']:.1f} pm, spot "
              f"({best['hk'][0]:+d},{best['hk'][1]:+d}); {len(passed)} of {len(pairs)} pairs pass")
    if cut is not None:
        past = [p for p in pairs if p["d_pm"] < cut]
        print(f"aperture cutoff lambda/(2 alpha) at {a.kv:g} kV, {a.alpha_mrad:g} mrad: {cut:.1f} pm; past it "
              f"{sum(p['snr_min'] >= a.snr for p in past)} of {len(past)} pairs pass at SNR >= {a.snr} "
              "(no lattice passes there: the noise's own rate)")
    backed = family_backed(pairs, a.snr, cut)
    if backed:
        p, n_pass, n_fam = backed
        print(f"finest spacing its family backs (more than half of its {{h k}} pairs at SNR >= {a.snr}): "
              f"{p['d_pm']:.1f} pm, spot ({p['hk'][0]:+d},{p['hk'][1]:+d}); {n_pass} of {n_fam} family pairs pass")
    # the power spectrum's noise is heavy-tailed: among many weak pairs a few pass by chance. The limit that holds is where
    # the pairs pass consistently: the finest 4 pm bin with >= half its pairs passing, every coarser bin too.
    edges = np.arange(np.floor(pairs[0]["d_pm"] / 4) * 4, pairs[-1]["d_pm"] + 4, 4.0)
    print("by spacing (pm): pairs, passing at SNR >= 5, >= 10")
    limit = None
    ok_so_far = True
    for hi_ in edges[::-1][:-1]:
        lo_ = hi_ - 4
        b = [p for p in pairs if lo_ <= p["d_pm"] < hi_]
        if not b:
            continue
        f5 = np.mean([p["snr_min"] >= 5 for p in b])
        f10 = np.mean([p["snr_min"] >= 10 for p in b])
        past = cut is not None and lo_ < cut  # a bin reaching past the cutoff cannot set the limit
        if ok_so_far and f5 >= 0.5 and not past:
            limit = lo_
        else:
            ok_so_far = False
        print(f"  {lo_:5.0f}-{hi_:<5.0f} {len(b):3d}   {f5:4.0%}   {f10:4.0%}" + ("   past the cutoff" if past else ""))
    if limit is not None:
        print(f"consistent FFT resolution (>= half the pairs at SNR >= 5 down to here): {limit:.0f} pm")


if __name__ == "__main__":
    main()
