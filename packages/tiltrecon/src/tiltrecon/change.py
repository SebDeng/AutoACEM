"""Two lattice pictures of one particle at one tilt: what differs once the window, the scan's drift
and an in-plane turn are taken out.

Each side is a `detail` picture (a phase, or an image that shows the lattice) and a `shape` picture
(a dark field that shows the outline), in one frame and at one pixel size. Points are (row, column).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .arrays import affine, shrunk, smooth, vertex
from .errors import NoResult
from .prepare import particle_mask

MIN_PEAK = 0.3  # a patch below this correlation is not used in the fit
MIN_PATCHES = 6
TURNS_DEG = np.arange(-8.0, 8.5)  # tried before the patches, which slip at a turn of 2 deg
STARTS = 4  # how many of them are followed to the end


@dataclass(frozen=True)
class Change:
    first: np.ndarray  # the lattice picture of a
    second: np.ndarray  # that of b, brought onto a
    mask: np.ndarray
    local: np.ndarray  # the local correlation of the two
    points_px: np.ndarray  # the patches' centres, from the particle's
    left_px: np.ndarray  # the patch shifts the fit leaves
    used: np.ndarray
    numbers: dict


def lattice(detail: np.ndarray, pixel_a: float, blur_a: float) -> np.ndarray:
    """The picture without its slow part, and with the single-pixel noise blurred by 0.35 A."""
    return smooth(detail - smooth(detail, blur_a / pixel_a), 0.35 / pixel_a)


def _peak(
    a: np.ndarray, b: np.ndarray, centre: np.ndarray, limit_px: float
) -> tuple[np.ndarray, float]:
    """The shift s with b(r + s) like a(r), within limit_px of `centre`, and the correlation."""
    a, b = a - a.mean(), b - b.mean()
    c = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
    c /= np.sqrt((a**2).sum() * (b**2).sum()) + 1e-30
    ny, nx = c.shape
    yy, xx = np.fft.fftfreq(ny, 1 / ny), np.fft.fftfreq(nx, 1 / nx)
    near = (yy[:, None] - centre[0]) ** 2 + (xx[None] - centre[1]) ** 2 <= limit_px**2
    c = np.where(near, c, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    dy = vertex(c[iy - 1, ix], c[iy, ix], c[(iy + 1) % ny, ix])
    dx = vertex(c[iy, ix - 1], c[iy, ix], c[iy, (ix + 1) % nx])
    return np.array([yy[iy] + dy, xx[ix] + dx]), float(c[iy, ix])


def _affine_fit(pts: np.ndarray, sh: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(t, g) of shift(r) = t + g r, weighted."""
    basis = np.column_stack([np.ones(len(pts)), pts]) * w[:, None]
    co = np.linalg.lstsq(basis, sh * w[:, None], rcond=None)[0]
    return co[0], co[1:].T


def _patch_shifts(
    a: np.ndarray, b: np.ndarray, mask: np.ndarray, centre: np.ndarray, n: int, limit_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(points, shifts, weights, peaks) of n px patches, solved outwards from the centre.

    Each patch is searched within limit_px of what its solved neighbours predict, so that with a
    limit of half a lattice period a patch cannot slip by a whole one.
    """
    win = np.outer(np.hanning(n), np.hanning(n))
    cells = []
    for y in range(0, a.shape[0] - n + 1, n // 2):
        for x in range(0, a.shape[1] - n + 1, n // 2):
            share = float(mask[y : y + n, x : x + n].mean())
            if share >= 0.6:
                p = np.array([y + n / 2, x + n / 2]) - centre
                cells.append((math.hypot(*p), y, x, share, p))
    cells.sort(key=lambda c: c[:3])
    pts, sh, wt, pk = (np.zeros((len(cells), 2)), np.zeros((len(cells), 2)),
                       np.zeros(len(cells)), np.zeros(len(cells)))
    for k, (_, y, x, share, p) in enumerate(cells):
        guess = np.zeros(2)
        if k >= MIN_PATCHES:
            near = np.argsort(np.hypot(*(pts[:k] - p).T))[:12]
            t, g = _affine_fit(pts[near], sh[near], wt[near])
            guess = t + g @ p
        elif k:
            guess = np.average(sh[:k], axis=0, weights=wt[:k])
        whole = np.round(guess).astype(int)
        rows = np.clip(np.arange(y, y + n) + whole[0], 0, b.shape[0] - 1)
        cols = np.clip(np.arange(x, x + n) + whole[1], 0, b.shape[1] - 1)
        s, q = _peak(a[y : y + n, x : x + n] * win, b[np.ix_(rows, cols)] * win,
                     guess - whole, limit_px)
        pts[k], sh[k], wt[k], pk[k] = p, whole + s, max(q, 0.0) * share + 1e-3, q
    return pts, sh, wt, pk


def _warped(img: np.ndarray, m: np.ndarray, centre: np.ndarray, by: np.ndarray) -> np.ndarray:
    """img(centre + by + m (r - centre)), cubic between pixels, the edge repeated."""
    return affine(img, m, centre + by - m @ centre, cubic=True)


def _starts(
    la: np.ndarray, lb: np.ndarray, env: np.ndarray, centre: np.ndarray, s0: np.ndarray,
    limit_px: float,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """The best (correlation, turn as a matrix, shift) that lay the whole lattice of b on a's.

    Two grains fix the shift only when the turn is right: at a wrong one the best shift can be off
    by a period of one grain, and the patches then follow it. So several are tried.
    """
    out = []
    for t in np.radians(TURNS_DEG):
        m = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        s, q = _peak(la * env, _warped(lb, m, centre, s0) * env, np.zeros(2), limit_px)
        out.append((q, m, s0 + m @ s))
    return sorted(out, key=lambda c: -c[0])[:STARTS]


def compare(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    pixel_a: float,
    *,
    fast_axis_deg: float | None = None,
    blur_a: float = 4.0,
    patch_a: float = 16.0,
    search_a: float = 1.0,
    window_a: float = 4.0,
) -> Change:
    """b = (detail, shape) against a = (detail, shape).

    `fast_axis_deg` is the fast scan direction in the picture, from x towards y. Drift does not turn
    it, so the angle the fit turns it by is the particle's in-plane turn, positive from x towards y;
    without it no turn is given, because the fit cannot tell a turn from drift.
    """
    def px(length_a: float) -> float:
        return length_a / pixel_a

    h, w = (min(s) for s in zip(a[0].shape, a[1].shape, b[0].shape, b[1].shape, strict=True))
    (da, sa), (db, sb) = ((d[:h, :w], s[:h, :w]) for d, s in (a, b))
    la, lb = lattice(da, pixel_a, blur_a), lattice(db, pixel_a, blur_a)
    mask = shrunk(particle_mask(sa, pixel_a)[0], max(1, round(px(3.0))))
    if not mask.any():
        raise NoResult("no particle in the first shape picture")
    centre = np.argwhere(mask).mean(axis=0)

    s0, q0 = _peak(smooth(sa, px(2.0)), smooth(sb, px(2.0)), np.zeros(2), px(30.0))
    n = round(px(patch_a) / 2) * 2
    a0, corr = la - la[mask].mean(), -np.inf
    for q, m0, by in _starts(la, lb, smooth(mask, px(2.0)), centre, s0, px(4.0)):
        field = _patch_shifts(la, _warped(lb, m0, centre, by), mask, centre, n, px(search_a))
        ok = field[3] >= MIN_PEAK
        fit = (_affine_fit(*(v[ok] for v in field[:3])) if ok.sum() >= MIN_PATCHES
               else (np.zeros(2), np.zeros((2, 2))))
        m_try = m0 @ (np.eye(2) + fit[1])
        warped = _warped(lb, m_try, centre, by + m0 @ fit[0])
        diff = warped - warped[mask].mean()
        found = float((a0[mask] * diff[mask]).sum()
                      / math.sqrt((a0[mask] ** 2).sum() * (diff[mask] ** 2).sum()))
        if found > corr:
            corr, q1, s, m, lbw, b0 = found, q, by, m_try, warped, diff
            (pts, sh, _, pk), used, (t, g) = field, ok, fit
    fitted = bool(used.sum() >= MIN_PATCHES)
    left = sh - (t + pts @ g.T)
    turn = None
    if fitted and fast_axis_deg is not None:
        f = np.array([math.sin(math.radians(fast_axis_deg)), math.cos(math.radians(fast_axis_deg))])
        mf = m @ f
        turn = math.degrees(math.atan2(f[1] * mf[0] - f[0] * mf[1], f @ mf))
    sig = px(window_a)
    local = smooth(a0 * b0, sig) / np.sqrt(smooth(a0**2, sig) * smooth(b0**2, sig) + 1e-30)
    size = np.hypot(*left[used].T) * pixel_a
    numbers = {
        "fitted": fitted,
        "corr_in_particle": corr,
        "low_corr_fraction": float((local[mask] < 0.5).mean()),
        "turn_deg": turn,
        "left_rms_a": float(np.sqrt((size**2).mean())) if fitted else None,
        "left_max_a": float(size.max()) if fitted else None,
        "shift_a": [float(v) for v in s * pixel_a],
        "strain": float(np.abs(np.linalg.svd(m, compute_uv=False) - 1).max()),
        "patches": len(pk),
        "patches_used": int(used.sum()),
        "patch_corr_median": float(np.median(pk)) if len(pk) else None,
        "shape_corr": q0,
        "lattice_corr_rigid": q1,
    }
    return Change(la, lbw, mask, local, pts, left, used, numbers)
