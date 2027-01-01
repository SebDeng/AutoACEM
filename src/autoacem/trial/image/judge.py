"""Does a stack pass? Align it, then the columns and the FFT, with no crystal known. Offline.

* ``align`` and ``write_mean``: the lattice correlation chooses among the candidate shifts, so a
  clean field does not alias on (110);
* ``fft_resolution``: the spacing a pair's family backs, and the aperture's cutoff;
* ``judge``: both, and the verdict.

The pass rule: column stretch at most ``stretch_max`` on both columns, and the lattice's first,
diagonal, second and second diagonal orders at 100 % of pairs with SNR at least 5. The spacing
comes from the frame's own FFT, so nothing about the crystal is told.

``finest_pm`` is the finest spacing its family backs, inside the aperture's cutoff when the high
tension and the convergence semi-angle are given. The finest single Friedel pair is kept beside
it as ``finest_single_pm``; a single pair can be noise, and can read finer than the aperture
passes.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from autoacem_optics.aberrations import wavelength_m

from ...png import encode_png_gray8
from .scores import column_shape, peaks_100

# -- align ------------------------------------------------------------------------------------


def _coarse(prev: np.ndarray, frame: np.ndarray, px_nm: float, cut_nm: float = 1.0) -> tuple[int, int]:
    """The shift by what is not the lattice: nothing finer than ``cut_nm``, so a period cannot
    alias it. (dy, dx) px."""
    n0, n1 = prev.shape
    ky = np.fft.fftfreq(n0, d=px_nm)[:, None]
    kx = np.fft.fftfreq(n1, d=px_nm)[None, :]
    keep = np.hypot(kx, ky) < 1.0 / cut_nm
    window = np.outer(np.hanning(n0), np.hanning(n1))
    a = np.fft.fft2(np.fft.ifft2(np.fft.fft2(prev - prev.mean()) * keep).real * window)
    b = np.fft.fft2(np.fft.ifft2(np.fft.fft2(frame - frame.mean()) * keep).real * window)
    c = np.fft.fftshift(np.fft.ifft2(b * np.conj(a)).real)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    return int(iy - n0 // 2), int(ix - n1 // 2)


#: The candidates' window, px either way of the coarse guess: a 0.277 nm (110) step is 7.6 px at
#: 36 pm/px; a square window this wide holds at least one whole-cell translation of the true
#: shift for a cell up to ~11 px.
ALIAS_PX = 8
#: Lattice-correlation peaks within this of the best are the true shift or whole cells from it;
#: aliases read lower.
TIE = 0.95


def _lattice_cc(prev: np.ndarray, frame: np.ndarray, px_nm: float, cut_nm: float = 1.0) -> np.ndarray:
    """The plain (not whitened) cross-correlation of the two frames' detail finer than ``cut_nm``,
    centred like the phase one.

    At the true shift every component adds in phase: the sum is all of the lattice's power. At a
    sublattice alias (a shift that maps the strong columns on the strong ones but swaps the two
    kinds) the weak spots' terms change sign, so it is lower. Phase correlation cannot tell them
    apart: whitening weighs a faint (100) spot as much as a strong (110) one.
    """
    n0, n1 = prev.shape
    ky = np.fft.fftfreq(n0, d=px_nm)[:, None]
    kx = np.fft.fftfreq(n1, d=px_nm)[None, :]
    fine = np.hypot(kx, ky) >= 1.0 / cut_nm
    window = np.outer(np.hanning(n0), np.hanning(n1))
    a = np.fft.fft2((prev - prev.mean()) * window)
    b = np.fft.fft2((frame - frame.mean()) * window)
    return np.fft.fftshift(np.fft.ifft2(b * np.conj(a) * fine).real)


def _local_maxima(win: np.ndarray, keep: float = 0.2) -> list[tuple[int, int]]:
    """(iy, ix) of the window's local maxima (8 neighbours) over ``keep`` of its highest,
    strongest first."""
    p = np.pad(win, 1, constant_values=-np.inf)
    centre = p[1:-1, 1:-1]
    is_max = np.ones(win.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= centre >= p[1 + dy : p.shape[0] - 1 + dy, 1 + dx : p.shape[1] - 1 + dx]
    top = win.max()
    pts = [(int(y), int(x)) for y, x in zip(*np.nonzero(is_max & (win >= keep * top)), strict=True)]
    return sorted(pts, key=lambda q: -win[q])


def align(
    stack: np.ndarray, max_px: int, px_nm: float | None = None
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Each frame to the one before, and the mean.

    With ``px_nm``, first the stack's steady drift by what is not the lattice, then the lattice
    near that: the lattice correlation's peaks within ``ALIAS_PX``, of which the one nearest the
    guess among those within ``TIE`` of the best wins. Without the first step a drift near a
    lattice period aliases, and the mean loses its (100) spots. The first step alone is not
    enough: a clean thin field has almost nothing coarser than 1 nm, so the coarse guess can be a
    few px off, and a narrow window around it can hold a (110) alias.
    """
    acc = stack[0].astype(float).copy()
    total = np.array([0, 0])
    shifts = [(0, 0)]
    # Drift is steady over a stack's 20 s, and one pair's coarse shift can be wrong on a field
    # with little but lattice in it, so the median of the
    # pairs' coarse shifts is every frame's guess.
    if px_nm and len(stack) > 1:
        coarse = np.array(
            [
                _coarse(stack[k].astype(float), stack[k + 1].astype(float), px_nm)
                for k in range(len(stack) - 1)
            ]
        )
        velocity = np.round(np.median(coarse, axis=0)).astype(int)
    else:
        velocity = np.array([0, 0])
    prev = stack[0].astype(float)
    for raw in stack[1:]:
        frame = raw.astype(float)
        guess = velocity
        h, w = frame.shape
        cy, cx = h // 2 + guess[0], w // 2 + guess[1]
        if px_nm:
            # The lattice correlation's own peaks in the window: the true shift and whole-cell
            # translations of it read within a few % of each other (a whole cell overlays like
            # columns: harmless to the mean), an alias reads clearly lower. Of the peaks within
            # TIE of the best, the one nearest the coarse guess.
            half = max(max_px, ALIAS_PX)
            lat = _lattice_cc(prev, frame, px_nm)
            win = lat[cy - half : cy + half + 1, cx - half : cx + half + 1]
            peaks = _local_maxima(win)
            near = [q for q in peaks if win[q] >= TIE * win[peaks[0]]]
            iy, ix = min(near, key=lambda q: (q[0] - half) ** 2 + (q[1] - half) ** 2)
        else:  # the lattice alone
            half = max_px
            a = np.fft.fft2(prev - prev.mean())
            b = np.fft.fft2(frame - frame.mean())
            r = b * np.conj(a)
            r /= np.abs(r) + 1e-9
            c = np.fft.fftshift(np.fft.ifft2(r).real)
            win = c[cy - half : cy + half + 1, cx - half : cx + half + 1]
            iy, ix = np.unravel_index(np.argmax(win), win.shape)
        total = total + guess + np.array([iy - half, ix - half])
        acc += np.roll(np.roll(frame, -total[0], 0), -total[1], 1)
        shifts.append((int(total[1]), int(total[0])))
        prev = frame
    return acc / len(stack), shifts


def _bar_png(mean: np.ndarray, px_nm: float, bar_nm: float = 5.0) -> bytes:
    """The look at the stack: the mean's centre, 0.3-99.7 % stretched, with a white 5 nm bar.

    The bar carries no label; its length is in ``mean.json``.
    """
    m = mean[32:-32, 32:-32]
    lo, hi = np.percentile(m, [0.3, 99.7])
    img = (255 * np.clip((m - lo) / max(hi - lo, 1e-12), 0, 1)).astype(np.uint8)
    bar, height = round(bar_nm / px_nm), m.shape[0]
    img[max(height - 40, 0) : max(height - 29, 0), 20 : 21 + bar] = 255
    return encode_png_gray8(img)


def write_mean(folder: Path) -> dict[str, Any]:
    """Align ``stack.npy`` and write ``mean.npy``, ``mean.json`` and ``mean.png`` beside it."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    px_nm = float(summary["px_nm"])
    stack = np.load(folder / "stack.npy")
    # The lattice refines within 2 px of the coarse shift, about a quarter of a 0.277 nm period.
    mean, shifts = align(stack, 2, px_nm)
    np.save(folder / "mean.npy", mean)
    drift_nm = float(np.hypot(*shifts[-1])) * px_nm
    meta = {
        "px_nm": px_nm,
        "frames": len(stack),
        "shifts": shifts,
        "drift_nm": drift_nm,
        "defocus_nm": summary.get("best_nm"),
        "bar_nm": 5.0,
    }
    (folder / "mean.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (folder / "mean.png").write_bytes(_bar_png(mean, px_nm))
    return meta


# -- fft_resolution ---------------------------------------------------------------------------


def aperture_cutoff_pm(kv: float, alpha_mrad: float) -> float:
    """The finest spacing a round probe-forming aperture passes in an incoherent (HAADF) image:
    lambda / (2 alpha), pm."""
    return wavelength_m(kv * 1e3) * 1e12 / (2e-3 * alpha_mrad)


def family_backed(
    pairs: list[dict[str, Any]], snr: float, cutoff_pm: float | None
) -> dict[str, Any] | None:
    """The finest pair passing ``snr`` with more than half of its {h k} family passing (the pairs
    with the same |h|, |k| in either order: up to eight spots of the square lattice), inside the
    cutoff if given, as ``{"pair", "passing", "family"}``.

    A real image's power spectrum is symmetric, so a Friedel spot is the mirror copy of its mate,
    not a second look; and the brightest of a few pixels of noise passes SNR 5 about one time in
    ten.
    """
    inside = [p for p in pairs if cutoff_pm is None or p["d_pm"] >= cutoff_pm]

    def key(p: dict[str, Any]) -> tuple[int, ...]:
        return tuple(sorted((abs(p["hk"][0]), abs(p["hk"][1]))))

    family: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for p in inside:
        family.setdefault(key(p), []).append(p)
    for p in sorted(inside, key=lambda q: q["d_pm"]):
        if p["snr_min"] < snr:
            continue
        f = family[key(p)]
        passing = sum(q["snr_min"] >= snr for q in f)
        if passing > len(f) / 2:
            return {"pair": p, "passing": passing, "family": len(f)}
    return None


def fft_resolution(
    img: np.ndarray,
    px_nm: float,
    a_nm: float,
    snr: float = 5.0,
    *,
    kv: float | None = None,
    alpha_mrad: float | None = None,
) -> dict[str, Any]:
    """The finest lattice spacing whose spot stands out of the noise.

    The power spectrum (Hann window); the {100} reciprocal vectors from ``peaks_100``, refined by
    a least-squares fit to the strongest spots up to (3,3); then at every (h, k) inside Nyquist
    and outside the scan-line streak, the brightest pixel within 1.5 px of the predicted position
    against an annulus 5-10 px around it: (peak - median) / (1.4826 MAD). A spacing counts when
    both of its Friedel spots pass ``snr``.

    Returns the pairs, finest first; ``bins``, each 4 pm bin as ``(lo, hi, pairs, fraction at
    SNR >= 5, fraction at SNR >= 10)``, coarsest first; ``finest``,
    the finest passing pair; ``backed``, the finest its family backs (``family_backed``); and
    ``consistent_pm``, the finest bin down to which at least half the pairs pass at SNR >= 5,
    every coarser bin too. With ``kv`` and ``alpha_mrad``, ``cutoff_pm`` bounds ``backed`` and
    ``consistent_pm``, and ``past_cutoff`` counts the pairs past it that pass and all of them: no
    lattice passes there, so that is the noise's own rate.
    """
    if (kv is None) != (alpha_mrad is None):
        raise ValueError("kv and alpha_mrad go together")
    cut = None if kv is None or alpha_mrad is None else aperture_cutoff_pm(kv, alpha_mrad)
    img = np.asarray(img).astype(float)
    n = img.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    dk = 1.0 / (n * px_nm)  # nm^-1 per FFT pixel
    c = n // 2
    g = peaks_100(img[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4], px_nm, a_nm)

    def at(gv: np.ndarray) -> tuple[float, float]:
        return c + gv[1] / dk, c + gv[0] / dk  # (row, col)

    def peak(r: float, q: float, rad: float = 1.5) -> tuple[float, float, float]:
        i0, j0 = round(r), round(q)
        best = (-1.0, r, q)
        for i in range(i0 - 2, i0 + 3):
            for j in range(j0 - 2, j0 + 3):
                inside = 0 <= i < n and 0 <= j < n
                if math.hypot(i - r, j - q) <= rad and inside and f[i, j] > best[0]:
                    best = (float(f[i, j]), i, j)
        return best

    # Refine g1, g2 on the strong low orders.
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
    sol, *_ = np.linalg.lstsq(hk, ob, rcond=None)  # ob = hk @ [g1; g2]
    g = sol
    nyq = 0.5 / px_nm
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
                continue  # the scan-line streak along ky
            r, q = at(gv)
            pk, i, j = peak(r, q)
            i0, j0 = round(r), round(q)
            if not (10 <= i0 < n - 10 and 10 <= j0 < n - 10):
                continue
            bg = f[i0 - 10 : i0 + 11, j0 - 10 : j0 + 11][ring]
            med = float(np.median(bg))
            mad = float(np.median(np.abs(bg - med))) * 1.4826
            spots.append(
                {"hk": [h, k], "d_pm": 1e3 / float(np.hypot(*gv)), "snr": (pk - med) / max(mad, 1e-12)}
            )
    by: dict[tuple, list[dict[str, Any]]] = {}
    for s in spots:
        key = tuple(sorted([tuple(s["hk"]), tuple(-x for x in s["hk"])]))
        by.setdefault(key, []).append(s)
    pairs = []
    for key, ss in by.items():
        if len(ss) == 2:
            pairs.append(
                {"hk": list(key[1]), "d_pm": ss[0]["d_pm"], "snr_min": min(s["snr"] for s in ss)}
            )
    pairs.sort(key=lambda p: p["d_pm"])
    if not pairs:
        raise ValueError("no Friedel pair inside Nyquist: the FFT shows no lattice to count")
    passed = [p for p in pairs if p["snr_min"] >= snr]
    # The power spectrum's noise is heavy-tailed: among many weak pairs a few pass by chance.
    # The limit that holds is where the pairs pass consistently: the finest 4 pm bin with at
    # least half its pairs passing, every coarser bin too.
    edges = np.arange(np.floor(pairs[0]["d_pm"] / 4) * 4, pairs[-1]["d_pm"] + 4, 4.0)
    bins = []
    limit = None
    ok_so_far = True
    for hi_ in edges[::-1][:-1]:
        lo_ = hi_ - 4
        b = [p for p in pairs if lo_ <= p["d_pm"] < hi_]
        if not b:
            continue
        f5 = float(np.mean([p["snr_min"] >= 5 for p in b]))
        f10 = float(np.mean([p["snr_min"] >= 10 for p in b]))
        past = cut is not None and lo_ < cut  # a bin reaching past the cutoff cannot set the limit
        if ok_so_far and f5 >= 0.5 and not past:
            limit = lo_
        else:
            ok_so_far = False
        bins.append((float(lo_), float(hi_), len(b), f5, f10))
    beyond = [] if cut is None else [p for p in pairs if p["d_pm"] < cut]
    return {
        "px_nm": px_nm,
        "g": g.tolist(),
        "pairs": pairs,
        "passed": len(passed),
        "finest": passed[0] if passed else None,
        "backed": family_backed(pairs, snr, cut),
        "bins": bins,
        "consistent_pm": None if limit is None else float(limit),
        "cutoff_pm": cut,
        "past_cutoff": (
            None if cut is None else [sum(p["snr_min"] >= snr for p in beyond), len(beyond)]
        ),
    }


# -- judge ------------------------------------------------------------------------------------


def _shown(value: float, spec: str) -> float:
    """A number rounded as the verdict reads it."""
    return float(format(value, spec))


def order_table(fft: dict[str, Any], a_nm: float) -> dict[str, int | None]:
    """The four orders' percent of pairs at SNR >= 5, from the bins.

    The bins are read in whole pm and the percents rounded to whole numbers; each
    order takes the first bin, coarsest first, within 2 pm of it.
    """
    bins = [
        (_shown(lo, ".0f"), _shown(hi, ".0f"), n, int(format(f5, ".0%").rstrip("%")))
        for lo, hi, n, f5, _ in fft["bins"]
    ]
    orders = {"a": a_nm, "a/rt2": a_nm / 2**0.5, "a/2": a_nm / 2, "a/(2rt2)": a_nm / (2 * 2**0.5)}
    table: dict[str, int | None] = {}
    for name, d in orders.items():
        pm = d * 1000
        hit = [b for b in bins if b[0] - 2 <= pm <= b[1] + 2]
        table[name] = hit[0][3] if hit else None
    return table


def judge(
    folder: Path,
    *,
    stretch_max: float = 1.2,
    snr: float = 5.0,
    kv: float | None = None,
    alpha_mrad: float | None = None,
) -> dict[str, Any]:
    """Align the stack in ``folder``, judge it, and write ``judge.json`` beside it.

    ``kv`` and ``alpha_mrad``, together, bound ``finest_pm`` and ``consistent_pm`` by the
    aperture's cutoff; the pass does not depend on them.

    A judge is never overwritten: the first stands as the trial's, and a later one, by changed
    code, is kept beside it as ``judge_again_DATE.json``.
    """
    if (kv is None) != (alpha_mrad is None):
        raise ValueError("kv and alpha_mrad go together")
    meta = write_mean(folder)
    px = float(meta["px_nm"])
    mean = np.load(folder / "mean.npy")
    shape = column_shape(mean, px)
    # The longer of the pair: a (100) and (110) pair is as good a basis as (100) and (010).
    a = float(np.max(shape["d_nm"]))
    fft = fft_resolution(mean, px, _shown(a, ".4f"), snr=snr, kv=kv, alpha_mrad=alpha_mrad)
    table = order_table(fft, a)
    fft_ok = all(v == 100 for v in table.values())
    stretch_ok = max(shape["stretch"]) <= stretch_max
    finest = fft["finest"]
    backed = fft["backed"]
    cut = fft["cutoff_pm"]
    result = {
        "pass": bool(fft_ok and stretch_ok),
        "stretch": [round(v, 3) for v in shape["stretch"]],
        "axis_deg": [round(v, 1) for v in shape["axis_deg"]],
        "lattice_nm": [round(v, 3) for v in shape["d_nm"]],
        "lattice_angle_deg": round(shape["angle_deg"], 1),
        "orders_pct_at_snr5": table,
        "finest_pm": None if backed is None else _shown(backed["pair"]["d_pm"], ".1f"),
        "finest_family": None if backed is None else [backed["passing"], backed["family"]],
        "finest_single_pm": None if finest is None else _shown(finest["d_pm"], ".1f"),
        "pairs": None if finest is None else [fft["passed"], len(fft["pairs"])],
        "consistent_pm": (
            None if fft["consistent_pm"] is None else int(_shown(fft["consistent_pm"], ".0f"))
        ),
        "cutoff_pm": None if cut is None else _shown(cut, ".1f"),
        "past_cutoff_pass": fft["past_cutoff"],
        "frames": meta.get("frames"),
        "drift_nm": round(float(meta.get("drift_nm", 0.0)), 2),
        "defocus_nm": meta.get("defocus_nm"),
    }
    first = folder / "judge.json"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    target = first if not first.exists() else folder / f"judge_again_{stamp}.json"
    result["judged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    target.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


__all__ = [
    "align",
    "aperture_cutoff_pm",
    "family_backed",
    "fft_resolution",
    "judge",
    "order_table",
    "write_mean",
]
