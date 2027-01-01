"""How far a frame moved against a reference, and which stage move brings a point to the field's centre.

The frame convention (one, everywhere in this package): **AutoACEM's**. AutoScript hands frames over with the
rows the other way up; AutoACEM's adapter flips them (``scan_flip_y``) and so do zonewalk's
column backend and this package's. Every frame, reference, offset and stage map here is in those axes:

* a pixel is ``(u, v)``: ``u`` along the columns, to the right; ``v`` along the rows, downward;
* the field's centre is ``((w - 1) / 2, (h - 1) / 2)``, as AutoACEM's ``tem centre-on`` takes it;
* an offset is nm from that centre, ``x`` to the right and ``y`` down the picture;
* a stage map is image nm per stage nm: rows image ``x`` and ``y``, columns stage ``x`` and ``y``
  (zonewalk's convention). A stage move ``m`` (um) moves the features by ``M @ m * 1e3`` nm.

On the column of the shipped profile, at scan rotation 0, a +X stage move takes the features to the left and a
+Y move takes them up the picture, in these axes (``tests/test_stemnav_real.py``).

Registration is zonewalk's (``zonewalk/geometry.py``): phase correlation of edge maps, which holds on the
window edges of a lamella at a quality of 40 to 160. What is changed, and why:

* the frames are padded to twice their size, so a shift of half the field is not read as its wrap-around
  (a 3 um move at a 5.56 um field moved the features 0.5 of the field);
* a Tukey window instead of a Hann window, so content near the edge of the field, which is all two frames
  share after a large move, still counts;
* the edge map's scale is set on the specimen, 5 nm (``edge_sigma_px``), which is 1 px of a 5.56 um field. At
  16 to 22 nm the long smooth edges of a saturated Pt cap take over, and a 2.78 um frame reads 1.2 um wrong
  inside a 5.56 um one; at 5 nm the fine dotted edge of the cap places it right;
* the best peak away from the first is read as well (``ambiguity``). A crystal lattice, or the moire a lattice
  makes with the scan, registers equally well at whole periods apart, and a pair across a change of the
  detector's gain fits everywhere about as well: on the test frames the right pairs read 0.30 to 0.52 and the
  one wrong reading 0.99. The caller refuses past a limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: The convention's name, written into every reference and stage map, and checked when one is read.
CONVENTION = "autoacem"
CONVENTION_TEXT = (
    "AutoACEM frames: AutoScript's rows flipped (scan_flip_y); u right, v down; "
    "offsets nm from the field centre ((w-1)/2, (h-1)/2), x right, y down"
)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur through the FFT (so wrapping at the edges). From zonewalk's ``kikuchi.blur``."""
    h, w = image.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    gain = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(image) * gain).real


def tukey(n: int, taper: float = 0.25) -> np.ndarray:
    """A window flat in the middle, with cosine tapers over ``taper / 2`` of each end."""
    if taper <= 0.0:
        return np.ones(n)
    x = np.arange(n) / max(n - 1, 1)
    w = np.ones(n)
    edge = taper / 2.0
    lo, hi = x < edge, x > 1.0 - edge
    w[lo] = 0.5 * (1.0 - np.cos(np.pi * x[lo] / edge))
    w[hi] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - x[hi]) / edge))
    return w


def edge_sigma_px(nm_per_px: float, lowpass_nm: float, floor_px: float = 1.0) -> float:
    """The edge map's scale, px: at least ``floor_px``, and at least ``lowpass_nm`` on the specimen."""
    return max(floor_px, lowpass_nm / nm_per_px)


def edge_map(image: np.ndarray, sigma_px: float = 2.0) -> np.ndarray:
    """Edges at one scale, with what varies slowly taken away, windowed. zonewalk's, at sigma 2 px."""
    gy, gx = np.gradient(blur(np.asarray(image, dtype=float), sigma_px))
    edges = np.hypot(gx, gy)
    edges = edges - blur(edges, 8.0 * sigma_px)
    window = np.outer(tukey(edges.shape[0]), tukey(edges.shape[1]))
    return (edges - (edges * window).sum() / window.sum()) * window


def _vertex(minus: float, centre: float, plus: float) -> float:
    d = minus - 2.0 * centre + plus
    return 0.0 if d == 0.0 else float(np.clip(0.5 * (minus - plus) / d, -0.5, 0.5))


@dataclass(frozen=True)
class Registration:
    """How far a frame's features moved from the reference's, px, and how much to believe it."""

    dx_px: float
    dy_px: float
    #: The peak over the correlation surface's spread. On real frames 40 to 160.
    quality: float
    #: The second-highest peak over the highest, away from it. Near 1: two shifts fit as well (a lattice).
    ambiguity: float

    def shift_nm(self, nm_per_px: float) -> np.ndarray:
        return np.array([self.dx_px, self.dy_px]) * nm_per_px


def register(
    reference: np.ndarray, image: np.ndarray, *, sigma_px: float = 2.0, reach: float = 0.7
) -> Registration:
    """How far ``image``'s features moved from ``reference``'s: px along x (columns) and y (rows).

    Both frames must have the same shape and pixel size. A shift is read up to ``reach`` of the frame each way.
    """
    a, b = np.asarray(reference, dtype=float), np.asarray(image, dtype=float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"two frames of one shape register, not {a.shape} and {b.shape}")
    return correlate(edge_map(a, sigma_px), edge_map(b, sigma_px), sigma_px=sigma_px, reach=reach)


def correlate(
    edges_a: np.ndarray, edges_b: np.ndarray, *, sigma_px: float = 2.0, reach: float = 0.7
) -> Registration:
    """The phase correlation of two edge maps of one shape, padded to twice it: ``register``'s core."""
    h, w = edges_a.shape
    size = (2 * h, 2 * w)
    fa = np.fft.fft2(edges_a, size)
    fb = np.fft.fft2(edges_b, size)
    cross = fb * np.conj(fa)
    surface = np.fft.ifft2(cross / (np.abs(cross) + 1e-3 * np.abs(cross).max())).real
    # Shifts past the reach share too little of the frame to be believed: they are not searched.
    rows = np.fft.fftfreq(size[0]) * size[0]
    cols = np.fft.fftfreq(size[1]) * size[1]
    inside = (np.abs(rows)[:, None] <= reach * h) & (np.abs(cols)[None, :] <= reach * w)
    searched = np.where(inside, surface, -np.inf)
    i, j = np.unravel_index(int(np.argmax(searched)), surface.shape)
    H, W = size
    dy = rows[i] + _vertex(surface[i - 1, j], surface[i, j], surface[(i + 1) % H, j])
    dx = cols[j] + _vertex(surface[i, j - 1], surface[i, j], surface[i, (j + 1) % W])
    spread = float(surface[inside].std())
    peak = float(surface[i, j])
    quality = peak / spread if spread > 0.0 else 0.0
    return Registration(float(dx), float(dy), float(quality), _ambiguity(surface, searched, i, j, peak))


#: How far out the main peak's width is looked for, px. A peak no narrower than this is no peak.
_PEAK_WINDOW = 24


def _ambiguity(surface: np.ndarray, searched: np.ndarray, i: int, j: int, peak: float) -> float:
    """The best peak away from the first, over the first: near 1 when two shifts fit about as well.

    "Away" is past twice the radius where the first falls under half its height, so that its own shoulder,
    which is wide on smooth frames, is not read as a second peak. A first peak that does not fall to half within
    ``_PEAK_WINDOW`` px has no width to speak of: that is 1, as ambiguous as it gets.
    """
    if peak <= 0.0:
        return 1.0
    H, W = surface.shape
    offsets = np.arange(-_PEAK_WINDOW, _PEAK_WINDOW + 1)
    local = surface[np.ix_((i + offsets) % H, (j + offsets) % W)]
    radius = np.hypot(offsets[:, None], offsets[None, :])
    half = None
    for r in range(1, _PEAK_WINDOW):
        ring = (radius >= r) & (radius < r + 1)
        if float(local[ring].max()) < 0.5 * peak:
            half = r
            break
    if half is None:
        return 1.0
    guard = max(3.0, 2.0 * half)
    di = ((np.arange(H) - i + H // 2) % H) - H // 2
    dj = ((np.arange(W) - j + W // 2) % W) - W // 2
    near = np.hypot(di[:, None], dj[None, :]) < guard
    second = float(np.max(np.where(near, -np.inf, searched)))
    return float(min(max(second, 0.0) / peak, 1.0))


def locate(large: np.ndarray, small: np.ndarray, *, sigma_px: float = 1.0) -> Registration:
    """How far a smaller field's features sit from where they were in a larger field, in its pixels.

    ``small`` must already be at ``large``'s pixel size (binned). Its edge map is put in the middle of a canvas
    of ``large``'s size, so that its border is not an edge; with no move between them the answer is 0.
    """
    ea = edge_map(np.asarray(large, dtype=float), sigma_px)
    eb = np.zeros_like(ea)
    h, w = small.shape
    top, left = (ea.shape[0] - h) // 2, (ea.shape[1] - w) // 2
    eb[top : top + h, left : left + w] = edge_map(np.asarray(small, dtype=float), sigma_px)
    return correlate(ea, eb, sigma_px=sigma_px, reach=0.45)


def structure(image: np.ndarray) -> float:
    """How much of a frame's spread is large-scale contrast: about 1 on a specimen, about 0 on noise.

    zonewalk's ``has_structure``: 0.97 on a specimen, 0.06 with the column valves closed.
    """
    a = np.asarray(image, dtype=float)
    return float(blur(a, 8.0).std() / max(float(a.std()), 1e-9))


def rotation(angle_rad: float) -> np.ndarray:
    """A rotation by ``angle_rad`` in this package's axes (x right, y down): positive turns x toward y,
    which on the picture is clockwise."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]])


def stage_move_um(offset_nm: np.ndarray | tuple[float, float], stage_map: np.ndarray) -> np.ndarray:
    """The stage move, um, that brings a point ``offset_nm`` from the field's centre to the centre.

    From zonewalk's ``geometry.stage_move_um``: the features must move by ``-offset``.
    """
    return -np.linalg.solve(np.asarray(stage_map, dtype=float), np.asarray(offset_nm, dtype=float)) / 1e3


def fit_map(moves_um: np.ndarray, shifts_nm: np.ndarray) -> tuple[np.ndarray, float]:
    """The stage map that best explains some moves (um, n x 2) and the shifts they made (nm, n x 2).

    Least squares over every move; returns the map and the rms of what it leaves, nm.
    """
    m = np.asarray(moves_um, dtype=float) * 1e3
    s = np.asarray(shifts_nm, dtype=float)
    if m.shape[0] < 2 or np.linalg.matrix_rank(m) < 2:
        raise ValueError("a map needs moves along two independent directions")
    solved, *_ = np.linalg.lstsq(m, s, rcond=None)
    matrix = solved.T
    left = s - m @ matrix.T
    return matrix, float(np.sqrt(np.mean(np.sum(left**2, axis=1))))


def pixel_to_offset_nm(u: float, v: float, shape: tuple[int, int], nm_per_px: float) -> np.ndarray:
    """A pixel of a frame as nm from the field's centre, in this package's axes."""
    h, w = shape
    return np.array([(u - (w - 1) / 2.0) * nm_per_px, (v - (h - 1) / 2.0) * nm_per_px])


def offset_to_pixel(offset_nm: np.ndarray, shape: tuple[int, int], nm_per_px: float) -> np.ndarray:
    h, w = shape
    return np.array(
        [offset_nm[0] / nm_per_px + (w - 1) / 2.0, offset_nm[1] / nm_per_px + (h - 1) / 2.0]
    )


__all__ = [
    "CONVENTION",
    "CONVENTION_TEXT",
    "Registration",
    "blur",
    "correlate",
    "edge_map",
    "edge_sigma_px",
    "fit_map",
    "locate",
    "offset_to_pixel",
    "pixel_to_offset_nm",
    "register",
    "rotation",
    "stage_move_um",
    "structure",
    "tukey",
]
