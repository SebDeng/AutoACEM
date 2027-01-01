"""Mo sites on a monolayer MoS2 HAADF frame, and a vacancy array proposed on them.

The atomic-engineering loop needs three things from a frame, all here:

1. **The lattice** (:func:`find_lattice`): the two {100} reflections in the
   frame's power spectrum give the real-space vectors in IMAGE coordinates,
   so a linear scan distortion (the shear of a slow drift) is absorbed rather
   than fought. Folding the frame into one unit cell finds the two sublattice
   sites; in HAADF the brighter one is Mo (Z = 42 against two S at 16: about
   2.6x at Z^1.7), so no prior on the orientation is needed.
2. **Every Mo site** (:func:`mo_sites`), refined locally and scored against
   its six Mo neighbours on a background-flattened frame — a score near 1 is
   a whole column, under ~0.5 a vacancy — with the local background compared
   against the frame's so contamination (raised) and holes (lowered) are
   flagged.
3. **An n x n array** (:func:`propose_array`) on Mo sites ``spacing`` lattice
   steps apart, placed as near the requested centre as the clean sites allow.
   Its targets come back in pixels and in the frame fractions ``beam_pattern``
   and the region-scan park speak (``u`` along columns, ``v`` along rows,
   ``(0, 0)`` at the frame centre, ``[-0.5, 0.5]``).

:func:`site_score` is the same score on any frame — a small check scan around
one target between pulses included — with the lattice vectors carried over.

Coordinates are pixels, ``x`` along columns and ``y`` along rows, with pixel
``p`` spanning ``[p, p + 1)`` so its centre is ``p + 0.5``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: In-plane lattice constant of 2H-MoS2.
MOS2_A_M = 0.3160e-9


def _blur(image: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        return image
    fy = np.fft.fftfreq(image.shape[0])[:, None]
    fx = np.fft.fftfreq(image.shape[1])[None, :]
    kernel = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(image) * kernel).real


def _bilinear(image: np.ndarray, x: float, y: float) -> float:
    """Value at continuous pixel coordinates (pixel centres at ``p + 0.5``)."""
    xc, yc = x - 0.5, y - 0.5
    x0, y0 = math.floor(xc), math.floor(yc)
    if x0 < 0 or y0 < 0 or x0 + 1 >= image.shape[1] or y0 + 1 >= image.shape[0]:
        return float("nan")
    fx, fy = xc - x0, yc - y0
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return float(top * (1 - fy) + bottom * fy)


@dataclass(frozen=True)
class Lattice:
    """A triangular Mo sublattice in image pixels."""

    a1: np.ndarray  # (x, y) pixels
    a2: np.ndarray
    #: A Mo site near the frame centre, (x, y) pixels.
    origin: np.ndarray
    #: The S2 site as a fraction of (a1, a2) from a Mo site.
    s_offset: np.ndarray
    pixel_m: float
    #: Mo over S2 cell-averaged intensity above the hollow site; ~2-3 is MoS2.
    contrast: float
    #: Power of the weaker {100} peak over its annulus median.
    peak_strength: float

    @property
    def constant_m(self) -> float:
        return 0.5 * (float(np.hypot(*self.a1)) + float(np.hypot(*self.a2))) * self.pixel_m

    @property
    def angle_deg(self) -> float:
        cos = float(self.a1 @ self.a2) / (float(np.hypot(*self.a1)) * float(np.hypot(*self.a2)))
        return math.degrees(math.acos(max(-1.0, min(1.0, cos))))

    def position(self, i: float, j: float) -> np.ndarray:
        return self.origin + i * self.a1 + j * self.a2

    def indices(self, xy: np.ndarray) -> np.ndarray:
        """Fractional lattice indices of pixel position(s) ``xy``."""
        basis = np.column_stack([self.a1, self.a2])
        return np.linalg.solve(basis, (np.asarray(xy, dtype=float) - self.origin).T).T

    def neighbours(self, i: int, j: int) -> list[tuple[int, int]]:
        return [(i + di, j + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))]

    def shifted(self, dx: float, dy: float) -> Lattice:
        """The same lattice with its origin moved by ``(dx, dy)`` pixels (drift)."""
        return Lattice(
            a1=self.a1,
            a2=self.a2,
            origin=self.origin + np.array([dx, dy]),
            s_offset=self.s_offset,
            pixel_m=self.pixel_m,
            contrast=self.contrast,
            peak_strength=self.peak_strength,
        )

    def scaled(self, factor: float) -> Lattice:
        """The same lattice on a raster ``factor`` times finer (512 -> 1024 px: 2.0)."""
        return Lattice(
            a1=self.a1 * factor,
            a2=self.a2 * factor,
            origin=self.origin * factor,
            s_offset=self.s_offset,
            pixel_m=self.pixel_m / factor,
            contrast=self.contrast,
            peak_strength=self.peak_strength,
        )

    def as_dict(self) -> dict:
        return {
            "a1_px": self.a1.tolist(),
            "a2_px": self.a2.tolist(),
            "origin_px": self.origin.tolist(),
            "s_offset": self.s_offset.tolist(),
            "pixel_m": self.pixel_m,
            "constant_nm": self.constant_m * 1e9,
            "angle_deg": self.angle_deg,
            "contrast": self.contrast,
            "peak_strength": self.peak_strength,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Lattice:
        return cls(
            a1=np.array(d["a1_px"], dtype=float),
            a2=np.array(d["a2_px"], dtype=float),
            origin=np.array(d["origin_px"], dtype=float),
            s_offset=np.array(d["s_offset"], dtype=float),
            pixel_m=float(d["pixel_m"]),
            contrast=float(d["contrast"]),
            peak_strength=float(d["peak_strength"]),
        )


def _spectrum_peak(power: np.ndarray, k: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Weighted centroid of the strongest masked spectral peak, as (kx, ky) cycles/px."""
    masked = np.where(mask, power, -np.inf)
    r, c = np.unravel_index(int(np.argmax(masked)), masked.shape)
    r0, r1 = max(r - 2, 0), min(r + 3, power.shape[0])
    c0, c1 = max(c - 2, 0), min(c + 3, power.shape[1])
    w = power[r0:r1, c0:c1]
    w = w - w.min()
    if w.sum() <= 0:
        return k[:, r, c]
    return np.array([(k[0, r0:r1, c0:c1] * w).sum(), (k[1, r0:r1, c0:c1] * w).sum()]) / w.sum()


def find_lattice(
    frame: np.ndarray, pixel_m: float, *, a_m: float = MOS2_A_M, tolerance: float = 0.15
) -> Lattice:
    """The Mo sublattice of a MoS2 frame, from its spectrum and its unit-cell average.

    ``tolerance`` is how far the {100} ring may sit from where ``a_m`` and
    ``pixel_m`` put it (scan calibration, drift shear). Raises ``ValueError``
    when no lattice is resolved — a featureless or defocused frame.
    """
    img = np.asarray(frame, dtype=np.float64)
    n_rows, n_cols = img.shape
    win = np.outer(np.hanning(n_rows), np.hanning(n_cols))
    power = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(n_rows))
    kx = np.fft.fftshift(np.fft.fftfreq(n_cols))
    kgrid = np.array(np.meshgrid(kx, ky))  # (2, rows, cols): kx, ky in cycles/px
    kmag = np.hypot(kgrid[0], kgrid[1])
    k100 = pixel_m / (a_m * math.sqrt(3.0) / 2.0)
    if k100 > 0.5:
        raise ValueError(
            f"the {a_m * 1e9:.3f} nm lattice is beyond Nyquist at {pixel_m * 1e12:.1f} pm pixels"
        )
    ring = np.abs(kmag - k100) <= tolerance * k100
    upper = ring & ((kgrid[1] > 0) | ((kgrid[1] == 0) & (kgrid[0] > 0)))
    g1 = _spectrum_peak(power, kgrid, upper)
    ang = np.arctan2(kgrid[1], kgrid[0]) - math.atan2(g1[1], g1[0])
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    near60 = ring & (np.abs(np.abs(ang) - np.pi / 3) < math.radians(15))
    g2 = _spectrum_peak(power, kgrid, near60)
    median = float(np.median(power[ring]))

    def strength(g: np.ndarray) -> float:
        r = int(np.argmin(np.abs(ky - g[1])))
        c = int(np.argmin(np.abs(kx - g[0])))
        return float(power[r, c] / median) if median > 0 else 0.0

    # A hexagonal lattice shows all three {100} pairs; fringes of one set (a
    # defocused or tilted frame) show one, and must not pass for a lattice.
    g3 = g1 - g2
    peak_strength = min(strength(g1), strength(g2), strength(g3))
    if peak_strength < 8.0:
        raise ValueError(
            f"no lattice resolved: the weakest of the three {{100}} pairs is "
            f"{peak_strength:.1f}x its ring's median (need >= 8) — defocused, tilted, "
            "damaged, or not MoS2 at this field"
        )
    basis = np.linalg.inv(np.vstack([g1, g2]))  # columns a1, a2 with a_i . g_j = delta_ij
    a1, a2 = basis[:, 0], basis[:, 1]
    ratio = float(np.hypot(*a1) / np.hypot(*a2))
    angle = math.degrees(math.acos(float(a1 @ a2) / float(np.hypot(*a1) * np.hypot(*a2))))
    if not (0.92 <= ratio <= 1.08 and (abs(angle - 120.0) <= 8.0 or abs(angle - 60.0) <= 8.0)):
        raise ValueError(
            f"not a hexagonal lattice: |a1|/|a2| = {ratio:.3f}, angle {angle:.1f} deg "
            "(a strongly sheared scan, or two grains)"
        )

    # Fold into one unit cell to find the two sublattice sites.
    nn_px = a_m / math.sqrt(3.0) / pixel_m
    smooth = _blur(img, max(1.0, 0.18 * nn_px))
    ys, xs = np.mgrid[0:n_rows, 0:n_cols]
    pts = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5])
    frac = np.linalg.solve(basis, pts) % 1.0
    bins = 30
    bi = np.minimum((frac * bins).astype(int), bins - 1)
    total = np.zeros((bins, bins))
    count = np.zeros((bins, bins))
    np.add.at(total, (bi[0], bi[1]), smooth.ravel())
    np.add.at(count, (bi[0], bi[1]), 1)
    cell = _blur(total / np.maximum(count, 1), 1.0)  # periodic blur on the folded cell
    first = np.array(np.unravel_index(int(np.argmax(cell)), cell.shape), dtype=float)
    fi, fj = np.meshgrid(np.arange(bins), np.arange(bins), indexing="ij")
    di = (fi - first[0] + bins / 2) % bins - bins / 2
    dj = (fj - first[1] + bins / 2) % bins - bins / 2
    dist = np.hypot(*(basis @ np.stack([di.ravel(), dj.ravel()]) / bins)).reshape(bins, bins)
    second_mask = dist > 0.6 * nn_px
    second = np.array(
        np.unravel_index(int(np.argmax(np.where(second_mask, cell, -np.inf))), cell.shape),
        dtype=float,
    )
    hollow = float(cell.min())
    mo_level, s_level = float(cell.max()) - hollow, float(cell[tuple(second.astype(int))]) - hollow
    contrast = mo_level / s_level if s_level > 0 else float("inf")
    f_mo = (first + 0.5) / bins
    f_s = (second + 0.5) / bins
    measured = (f_s - f_mo + 0.5) % 1.0 - 0.5
    # Snap to the honeycomb: the two non-Mo sites of the cell sit a/sqrt(3) from
    # Mo, at (1/3, 2/3) and (2/3, 1/3) for a 120 deg basis, (1/3, 1/3) and
    # (2/3, 2/3) for 60 deg. The brighter is S2; the other is the hollow.
    ideal = [np.array(c) for c in ((1, 2), (2, 1), (1, 1), (2, 2))]
    ideal = [((c / 3.0) + 0.5) % 1.0 - 0.5 for c in ideal]
    ideal = [c for c in ideal if abs(float(np.hypot(*(basis @ c))) - nn_px) < 0.15 * nn_px]
    s_offset = min(
        ideal, key=lambda c: float(np.hypot(*(basis @ ((c - measured + 0.5) % 1.0 - 0.5))))
    )

    centre = np.array([n_cols / 2.0, n_rows / 2.0])
    origin0 = basis @ f_mo
    shift = np.round(np.linalg.solve(basis, centre - origin0))
    origin = origin0 + basis @ shift
    lattice = Lattice(a1, a2, origin, s_offset, pixel_m, contrast, peak_strength)
    # Refine the origin on the sites near the centre (the cell fold is binned).
    offsets = []
    for i in range(-3, 4):
        for j in range(-3, 4):
            p = lattice.position(i, j)
            q = _refine(smooth, p, 0.35 * nn_px)
            if q is not None:
                offsets.append(q - p)
    if offsets:
        lattice = lattice.shifted(*np.median(np.array(offsets), axis=0))
    return lattice


def _disc_mean(image: np.ndarray, p: np.ndarray, radius: float) -> float:
    """Mean of ``image`` within ``radius`` pixels of ``p`` — a column's integrated signal."""
    r = max(1, math.ceil(radius))
    cx, cy = math.floor(p[0]), math.floor(p[1])
    if cx - r < 0 or cy - r < 0 or cx + r + 1 > image.shape[1] or cy + r + 1 > image.shape[0]:
        return float("nan")
    patch = image[cy - r : cy + r + 1, cx - r : cx + r + 1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    inside = np.hypot(xx + cx + 0.5 - p[0], yy + cy + 0.5 - p[1]) <= radius
    return float(patch[inside].mean())


def _refine(smooth: np.ndarray, p: np.ndarray, radius: float) -> np.ndarray | None:
    """Weighted centroid of the column under ``p`` within ``radius`` pixels."""
    r = max(2, math.ceil(radius))
    cx, cy = math.floor(p[0]), math.floor(p[1])
    if cx - r < 0 or cy - r < 0 or cx + r + 1 > smooth.shape[1] or cy + r + 1 > smooth.shape[0]:
        return None
    patch = smooth[cy - r : cy + r + 1, cx - r : cx + r + 1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    xx = xx + cx + 0.5
    yy = yy + cy + 0.5
    inside = np.hypot(xx - p[0], yy - p[1]) <= radius
    w = np.where(inside, patch - patch[inside].min(), 0.0)
    if w.sum() <= 0:
        return None
    q = np.array([(xx * w).sum(), (yy * w).sum()]) / w.sum()
    return q if np.hypot(*(q - p)) <= radius else None


@dataclass
class Site:
    i: int
    j: int
    x: float  # refined, pixels
    y: float
    intensity: float  # background-flattened
    #: Above the local hollow-site level, over its six Mo neighbours' median above
    #: it: ~1 a whole column, ~0 an empty site, < ~0.5 flagged a vacancy.
    score: float
    #: Local background over the frame's median background (contamination > 1, hole < 1).
    background: float
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "i": self.i,
            "j": self.j,
            "x_px": self.x,
            "y_px": self.y,
            "intensity": self.intensity,
            "score": self.score,
            "background": self.background,
            "flags": list(self.flags),
        }


def _flattened(frame: np.ndarray, lattice: Lattice) -> tuple[np.ndarray, np.ndarray]:
    """(column-scale smoothed frame minus its ~1 nm background, that background)."""
    img = np.asarray(frame, dtype=np.float64)
    nn_px = lattice.constant_m / math.sqrt(3.0) / lattice.pixel_m
    smooth = _blur(img, max(1.0, 0.18 * nn_px))
    background = _blur(img, 0.6e-9 / lattice.pixel_m)
    return smooth - background, background


def mo_sites(
    frame: np.ndarray,
    lattice: Lattice,
    *,
    vacancy_score: float = 0.5,
    background_sigma: float = 4.0,
    background_fraction: float = 0.15,
) -> list[Site]:
    """Every Mo site inside the frame, refined, scored and flagged."""
    flat, background = _flattened(frame, lattice)
    n_rows, n_cols = flat.shape
    nn_px = lattice.constant_m / math.sqrt(3.0) / lattice.pixel_m
    margin = 0.8 * nn_px
    corners = np.array([[0, 0], [n_cols, 0], [0, n_rows], [n_cols, n_rows]], dtype=float)
    idx = lattice.indices(corners)
    i_range = range(int(np.floor(idx[:, 0].min())) - 1, int(np.ceil(idx[:, 0].max())) + 2)
    j_range = range(int(np.floor(idx[:, 1].min())) - 1, int(np.ceil(idx[:, 1].max())) + 2)
    raw: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}
    for i in i_range:
        for j in j_range:
            p = lattice.position(i, j)
            if not (margin <= p[0] <= n_cols - margin and margin <= p[1] <= n_rows - margin):
                continue
            q = _refine(flat, p, 0.3 * nn_px)
            pos = q if q is not None else p
            raw[(i, j)] = (pos, _disc_mean(flat, pos, 0.3 * nn_px), _bilinear(background, *pos))
    if not raw:
        return []
    s_shift = lattice.s_offset[0] * lattice.a1 + lattice.s_offset[1] * lattice.a2
    hollow = {ij: _disc_mean(flat, lattice.position(*ij) - s_shift, 0.3 * nn_px) for ij in raw}
    bgs = np.array([v[2] for v in raw.values()])
    bg_med = float(np.median(bgs))
    bg_mad = float(np.median(np.abs(bgs - bg_med))) * 1.4826 or 1.0
    sites: list[Site] = []
    for (i, j), (pos, value, bg) in raw.items():
        nbs = [n for n in lattice.neighbours(i, j) if n in raw]
        around = [raw[n][1] for n in nbs]
        floor = float(np.nanmedian([hollow[n] for n in [*nbs, (i, j)]]))
        ref = float(np.median(around)) - floor if len(around) >= 3 else float("nan")
        score = (value - floor) / ref if np.isfinite(ref) and ref > 0 else float("nan")
        site = Site(
            i, j, float(pos[0]), float(pos[1]), value, score, bg / bg_med if bg_med else 1.0
        )
        if np.isfinite(score) and score < vacancy_score:
            site.flags.append("vacancy")
        # Off by several robust spreads AND by a real fraction of the level: on a
        # uniform lattice the spread is tiny and a faint gradient would pass the
        # first test alone (the twin's clean MoS2 flagged 240 of 1279 sites).
        if bg > max(bg_med + background_sigma * bg_mad, bg_med * (1 + background_fraction)):
            site.flags.append("contamination")
        elif bg < min(bg_med - background_sigma * bg_mad, bg_med * (1 - background_fraction)):
            site.flags.append("hole")
        if len(around) < 6:
            site.flags.append("edge")
        sites.append(site)
    return sites


def to_fraction(x_px: float, y_px: float, shape: tuple[int, int]) -> tuple[float, float]:
    """Pixel position -> frame fraction ``(u, v)`` with ``(0, 0)`` at the frame centre."""
    n_rows, n_cols = shape
    return x_px / n_cols - 0.5, y_px / n_rows - 0.5


@dataclass
class ArrayProposal:
    targets: list[Site]
    spacing: int
    n: int
    centre_site: tuple[int, int]
    #: The worst score among the targets and their neighbours.
    cleanliness: float

    def as_dict(self, shape: tuple[int, int], fov_m: float) -> dict:
        rows = []
        for k, t in enumerate(self.targets, start=1):
            u, v = to_fraction(t.x, t.y, shape)
            rows.append(
                {
                    "k": k,
                    **t.as_dict(),
                    "u": u,
                    "v": v,
                    "x_nm": u * fov_m * 1e9,
                    "y_nm": v * fov_m * 1e9,
                }
            )
        return {
            "n": self.n,
            "spacing": self.spacing,
            "centre_site": list(self.centre_site),
            "cleanliness": self.cleanliness,
            "targets": rows,
        }


def propose_array(
    sites: list[Site],
    lattice: Lattice,
    *,
    n: int = 3,
    spacing: int = 4,
    centre_px: tuple[float, float] | None = None,
    search_radius_px: float | None = None,
    min_score: float = 0.75,
    neighbour_min_score: float = 0.5,
    exclude: set[tuple[int, int]] | None = None,
    grid: str = "lattice",
    max_bad_neighbours: int = 0,
) -> ArrayProposal:
    """The cleanest ``n x n`` array of Mo sites ``spacing`` steps apart, nearest the centre.

    Every target must be a whole, unflagged column (score >= ``min_score``)
    and every one of its six neighbours unflagged and no vacancy (score >=
    ``neighbour_min_score``), so a drilled vacancy starts from clean lattice. Rows run along ``a1``, columns along ``a2``; targets are ordered
    row by row, serpentine. Raises ``ValueError`` when no placement qualifies.

    ``grid="lattice"`` steps ``spacing`` along ``a1`` and along ``a2``: at 120
    deg that is a long parallelogram (spacing 8 is 8.8 nm corner to corner).
    ``grid="square"`` steps ``spacing`` along ``a1`` within a row and, between
    rows, ``round(spacing / sqrt(3))`` steps along the lattice direction
    perpendicular to ``a1`` (``a1 + 2 a2`` at 120 deg, ``-a1 + 2 a2`` at 60),
    whose repeat is ``sqrt(3) a``: a near-square array. ``max_bad_neighbours``
    lets each target have that many neighbours that fail the neighbour test
    (at low dose a few percent of columns flag on noise).
    """
    by_ij = {(s.i, s.j): s for s in sites}
    exclude = exclude or set()
    if centre_px is None:
        xs = [s.x for s in sites]
        ys = [s.y for s in sites]
        centre = np.array([0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))])
    else:
        centre = np.array(centre_px, dtype=float)
    reach = search_radius_px or 3.0 * spacing * float(np.hypot(*lattice.a1))
    offsets = [o - (n - 1) / 2.0 for o in range(n)]
    if n % 2 == 0:
        raise ValueError("n must be odd so the array has a centre site")
    offsets_i = [int(o) for o in offsets]
    if grid == "square":
        perp = (1, 2) if lattice.angle_deg > 90 else (-1, 2)
        m = max(1, round(spacing / math.sqrt(3)))

        def step(di: int, dj: int) -> tuple[int, int]:
            return (dj * spacing + di * m * perp[0], di * m * perp[1])
    elif grid == "lattice":

        def step(di: int, dj: int) -> tuple[int, int]:
            return (di * spacing, dj * spacing)
    else:
        raise ValueError(f"grid must be 'lattice' or 'square', not {grid!r}")

    def good(ij: tuple[int, int]) -> float | None:
        s = by_ij.get(ij)
        if s is None or s.flags or not np.isfinite(s.score) or ij in exclude:
            return None
        return s.score

    best: tuple[float, float, tuple[int, int], list[Site]] | None = None
    for (i0, j0), s0 in by_ij.items():
        d = float(np.hypot(s0.x - centre[0], s0.y - centre[1]))
        if d > reach:
            continue
        targets: list[Site] = []
        worst = float("inf")
        ok = True
        for row, di in enumerate(offsets_i):
            cols = offsets_i if row % 2 == 0 else list(reversed(offsets_i))
            for dj in cols:
                oi, oj = step(di, dj)
                ij = (i0 + oi, j0 + oj)
                score = good(ij)
                if score is None or score < min_score:
                    ok = False
                    break
                worst = min(worst, score)
                bad = 0
                for nb in lattice.neighbours(*ij):
                    nscore = good(nb)
                    if nscore is None or nscore < neighbour_min_score:
                        bad += 1
                        if bad > max_bad_neighbours:
                            ok = False
                            break
                        continue
                    worst = min(worst, nscore)
                if not ok:
                    break
                targets.append(by_ij[ij])
            if not ok:
                break
        if not ok:
            continue
        key = (round(worst, 2), -d)
        if best is None or key > (best[0], best[1]):
            best = (key[0], key[1], (i0, j0), targets)
    if best is None:
        raise ValueError(
            f"no clean {n}x{n} placement at spacing {spacing} within "
            f"{reach * lattice.pixel_m * 1e9:.1f} nm of the centre (min score {min_score})"
        )
    return ArrayProposal(
        targets=best[3], spacing=spacing, n=n, centre_site=best[2], cleanliness=best[0]
    )


def site_score(
    frame: np.ndarray, lattice: Lattice, xy: tuple[float, float]
) -> tuple[float, np.ndarray]:
    """Score of the Mo site nearest ``xy`` on ``frame`` (any size, the lattice's pixel).

    The lattice is re-phased on this frame first (a check scan has drifted by
    an unknown fraction of a cell): the origin is moved to the sublattice
    position that the frame's own Mo columns sit on, keeping ``a1``/``a2``.
    Returns ``(score, site_xy)`` from :func:`site_report`.
    """
    report = site_report(frame, lattice, xy)
    return report["score"], report["centre"]


def site_report(frame: np.ndarray, lattice: Lattice, xy: tuple[float, float]) -> dict:
    """The Mo column nearest ``xy`` measured against lattice that drilling leaves alone.

    A score against the six nearest neighbours is blind to a hole wider than
    one site — everything around is equally dark and the ratio reads ~1. So
    the reference here is the OUTER ring, the Mo sites 1.5–2.1 lattice
    constants out (the second and third shells, 0.55–0.63 nm), and the floor
    is the hollow sites beside that ring:

    * ``score``: the target column above the floor over the outer ring above
      it — ~1 whole, ~0 empty;
    * ``near``: the same for the median of the six nearest neighbours — ~1
      intact, falling as the hole spreads past one site.

    The lattice is re-phased on the outer ring first (a check scan drifts by
    an unknown fraction of a cell) and on whichever of the cell's three sites
    is brightest there, which is Mo in HAADF. Needs about a lattice constant
    of frame around the outer ring (a check box of >= 2 nm).
    """
    img = np.asarray(frame, dtype=np.float64)
    nn_px = lattice.constant_m / math.sqrt(3.0) / lattice.pixel_m
    a_px = lattice.constant_m / lattice.pixel_m
    smooth = _blur(img, max(1.0, 0.18 * nn_px))
    target = np.asarray(xy, dtype=float)
    ij = np.round(lattice.indices(target)).astype(int)
    shells = []
    for di in range(-3, 4):
        for dj in range(-3, 4):
            d = float(np.hypot(*(di * lattice.a1 + dj * lattice.a2)))
            if 1.5 * a_px <= d <= 2.1 * a_px:
                shells.append((di, dj))
    s_shift = lattice.s_offset[0] * lattice.a1 + lattice.s_offset[1] * lattice.a2

    def rephased(base: Lattice) -> tuple[Lattice, float]:
        offsets, values = [], []
        for di, dj in shells:
            p = base.position(ij[0] + di, ij[1] + dj)
            q = _refine(smooth, p, 0.35 * nn_px)
            if q is not None:
                offsets.append(q - p)
                values.append(_disc_mean(smooth, q, 0.3 * nn_px))
        if len(offsets) < 3:
            return base, float("nan")
        return base.shifted(*np.median(np.array(offsets), axis=0)), float(np.nanmedian(values))

    candidates = [rephased(lattice.shifted(*(k * s_shift))) for k in (0, -1, 1)]
    candidates = [c for c in candidates if np.isfinite(c[1])] or [(lattice, float("nan"))]
    local = max(candidates, key=lambda c: c[1])[0]
    centre = local.position(*ij)
    outer, floors = [], []
    for di, dj in shells:
        p = local.position(ij[0] + di, ij[1] + dj)
        q = _refine(smooth, p, 0.3 * nn_px)
        outer.append(_disc_mean(smooth, q if q is not None else p, 0.3 * nn_px))
        floors.append(_disc_mean(smooth, p - s_shift, 0.3 * nn_px))
    near = [_disc_mean(smooth, local.position(*n), 0.3 * nn_px) for n in local.neighbours(*ij)]
    floor = float(np.nanmedian(floors)) if floors else float("nan")
    level = float(np.nanmedian(outer)) - floor if outer else float("nan")
    value = _disc_mean(smooth, centre, 0.3 * nn_px)

    def rel(x: float) -> float:
        return (x - floor) / level if np.isfinite(level) and level > 0 else float("nan")

    return {
        "score": rel(value),
        "near": rel(float(np.nanmedian(near))) if near else float("nan"),
        "centre": centre,
        "outer_sites": int(np.isfinite(outer).sum()),
    }


def frame_levels(
    frame: np.ndarray,
    lattice: Lattice,
    *,
    exclude: list[tuple[float, float]] = (),
    exclude_radius_m: float = 2e-9,
) -> tuple[float, float]:
    """(Mo column level, hollow-site level) of the frame's intact lattice.

    Medians over every Mo site — and the hollow beside it — inside the frame
    and farther than ``exclude_radius_m`` from each ``exclude`` point (the
    targets), on the column-scale smoothed frame. What :func:`column_score`
    measures against when the targets' own surroundings may be damaged.
    """
    img = np.asarray(frame, dtype=np.float64)
    nn_px = lattice.constant_m / math.sqrt(3.0) / lattice.pixel_m
    smooth = _blur(img, max(1.0, 0.18 * nn_px))
    n_rows, n_cols = img.shape
    corners = np.array([[0, 0], [n_cols, 0], [0, n_rows], [n_cols, n_rows]], dtype=float)
    idx = lattice.indices(corners)
    s_shift = lattice.s_offset[0] * lattice.a1 + lattice.s_offset[1] * lattice.a2
    keep_out = exclude_radius_m / lattice.pixel_m
    pts = np.array(exclude, dtype=float).reshape(-1, 2)
    cols, hollows = [], []
    for i in range(int(np.floor(idx[:, 0].min())), int(np.ceil(idx[:, 0].max())) + 1):
        for j in range(int(np.floor(idx[:, 1].min())), int(np.ceil(idx[:, 1].max())) + 1):
            p = lattice.position(i, j)
            if len(pts) and np.min(np.hypot(*(pts - p).T)) < keep_out:
                continue
            # Refined on the frame: a lattice extrapolated thirty cells from where
            # it was fitted walks off its columns (a 0.5 % error is a sixth of a cell).
            q = _refine(smooth, p, 0.35 * nn_px)
            if q is None:
                continue
            c = _disc_mean(smooth, q, 0.3 * nn_px)
            h = _disc_mean(smooth, q - s_shift, 0.3 * nn_px)
            if np.isfinite(c) and np.isfinite(h):
                cols.append(c)
                hollows.append(h)
    if len(cols) < 10:
        return float("nan"), float("nan")
    return float(np.median(cols)), float(np.median(hollows))


def column_score(
    frame: np.ndarray, lattice: Lattice, xy: tuple[float, float], levels: tuple[float, float]
) -> float:
    """The column at ``xy`` above the frame's hollow level, over an intact column's."""
    nn_px = lattice.constant_m / math.sqrt(3.0) / lattice.pixel_m
    smooth = _blur(np.asarray(frame, dtype=np.float64), max(1.0, 0.18 * nn_px))
    level, floor = levels
    value = _disc_mean(smooth, np.asarray(xy, dtype=float), 0.3 * nn_px)
    return (value - floor) / (level - floor) if level > floor else float("nan")


__all__ = [
    "MOS2_A_M",
    "ArrayProposal",
    "Lattice",
    "Site",
    "column_score",
    "find_lattice",
    "frame_levels",
    "mo_sites",
    "propose_array",
    "site_report",
    "site_score",
    "to_fraction",
]
