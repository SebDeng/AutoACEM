"""The few picture operations the rest needs, in NumPy. Pictures are indexed (row, column)."""

from __future__ import annotations

import numpy as np


def _blur_matrix(n: int, sigma: float) -> np.ndarray:
    """A Gaussian of `sigma` px as an n x n matrix, the edge pixels mirrored."""
    r = int(4 * sigma + 0.5)
    off = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (off / sigma) ** 2)
    at = (np.arange(n)[:, None] + off) % (2 * n)
    at = np.where(at >= n, 2 * n - 1 - at, at)
    k = np.zeros((n, n))
    np.add.at(k, (np.arange(n)[:, None], at), np.broadcast_to(g / g.sum(), at.shape))
    return k


def smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur of `sigma` px along every axis."""
    a = np.asarray(a, float)
    if sigma <= 0:
        return a
    for ax, n in enumerate(a.shape):
        a = np.moveaxis(np.tensordot(_blur_matrix(n, sigma), a, axes=(1, ax)), 0, ax)
    return a


def binned(img: np.ndarray, b: int) -> np.ndarray:
    """The mean of each b x b block; what is left over at the far edges is dropped."""
    if b <= 1:
        return np.asarray(img, float)
    h, w = (s // b for s in img.shape)
    return img[: h * b, : w * b].reshape(h, b, w, b).mean(axis=(1, 3))


def shifted(a: np.ndarray, shift: np.ndarray | tuple[float, ...]) -> np.ndarray:
    """`a` moved by `shift` px along each axis, linear between pixels, zero where nothing was."""
    a = np.asarray(a, float)
    for ax, (n, s) in enumerate(zip(a.shape, shift, strict=True)):
        p = np.arange(n) - s
        lo = np.floor(p).astype(int)
        t = np.where((p >= 0) & (p <= n - 1), p - lo, 0.0)
        shape = [-1 if i == ax else 1 for i in range(a.ndim)]
        keep = ((p >= 0) & (p <= n - 1)).reshape(shape)
        t = t.reshape(shape)
        a = keep * (
            (1 - t) * a.take(np.clip(lo, 0, n - 1), axis=ax)
            + t * a.take(np.clip(lo + 1, 0, n - 1), axis=ax)
        )
    return a


def _taps(t: np.ndarray, cubic: bool) -> list[tuple[int, np.ndarray]]:
    """(offset, weight) of the samples around a point `t` of the way from pixel 0 to pixel 1."""
    if not cubic:
        return [(0, 1 - t), (1, t)]
    return [  # Keys' cubic convolution, a = -1/2
        (-1, t * (-0.5 + t * (1 - 0.5 * t))),
        (0, 1 + t * t * (-2.5 + 1.5 * t)),
        (1, t * (0.5 + t * (2 - 1.5 * t))),
        (2, t * t * (-0.5 + 0.5 * t)),
    ]


def affine(
    img: np.ndarray,
    matrix: np.ndarray,
    offset: np.ndarray,
    shape: tuple[int, int] | None = None,
    *,
    cubic: bool = False,
    zero_outside: bool = False,
) -> np.ndarray:
    """out[r] = img[matrix @ r + offset] over the last two axes of `img`.

    Outside `img` the nearest edge pixel is taken, or zero with `zero_outside`.
    """
    h, w = img.shape[-2:]
    yy, xx = np.indices(shape or (h, w))
    y = matrix[0][0] * yy + matrix[0][1] * xx + offset[0]
    x = matrix[1][0] * yy + matrix[1][1] * xx + offset[1]
    inside = (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    out = np.zeros(img.shape[:-2] + yy.shape)
    for dy, wy in _taps(y - y0, cubic):
        row = np.clip(y0 + dy, 0, h - 1)
        for dx, wx in _taps(x - x0, cubic):
            out += wy * wx * img[..., row, np.clip(x0 + dx, 0, w - 1)]
    return out * inside if zero_outside else out


def rotated(img: np.ndarray, deg: float) -> np.ndarray:
    """`img` turned about its centre: what lies at angle p (from x towards y) goes to p - deg."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    m = np.array([[c, s], [-s, c]])
    mid = (np.array(img.shape[-2:]) - 1) / 2
    return affine(img, m, mid - m @ mid, zero_outside=True)


def grown(mask: np.ndarray, steps: int) -> np.ndarray:
    """`mask` and everything within `steps` moves along the axes of it."""
    for _ in range(steps):
        out = mask.copy()
        for ax in range(mask.ndim):
            a, b = np.moveaxis(mask, ax, 0), np.moveaxis(out, ax, 0)
            b[1:] |= a[:-1]
            b[:-1] |= a[1:]
        mask = out
    return mask


def shrunk(mask: np.ndarray, steps: int) -> np.ndarray:
    """`mask` without what lies within `steps` moves of its outside; the edge counts as outside."""
    inner = (slice(1, -1),) * mask.ndim
    return ~grown(np.pad(~mask, 1, constant_values=True), steps)[inner]


def components(mask: np.ndarray) -> np.ndarray:
    """Connected pieces of `mask` (neighbours along the axes) as integers; 0 outside the mask."""
    at = np.full(mask.shape, -1)
    at[mask] = np.arange(mask.sum())
    edges = []
    for ax in range(mask.ndim):
        m = np.moveaxis(at, ax, 0)
        both = (m[:-1] >= 0) & (m[1:] >= 0)
        edges.append((m[:-1][both], m[1:][both]))
    a, b = (np.concatenate(e) for e in zip(*edges, strict=True))
    root = np.arange(mask.sum())
    while (apart := root[a] != root[b]).any():
        a, b = a[apart], b[apart]
        ra, rb = root[a], root[b]
        root[np.maximum(ra, rb)] = np.minimum(ra, rb)
        while (root[root] != root).any():
            root = root[root]
    out = np.zeros(mask.shape, int)
    out[mask] = root + 1
    return out


def filled(mask: np.ndarray) -> np.ndarray:
    """`mask` with its holes closed: a hole is outside the mask and not joined to the edge."""
    lab = components(np.pad(~mask, 1, constant_values=True))
    return (lab != lab.flat[0])[(slice(1, -1),) * mask.ndim]


def vertex(lo: float, mid: float, hi: float) -> float:
    """Where a parabola through three neighbours has its top, in steps from the middle one."""
    den = lo - 2 * mid + hi
    if not (np.isfinite(den) and den < 0):
        return 0.0
    return float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))
