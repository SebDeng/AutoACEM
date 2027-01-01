"""Reading a raw FluCam look: where the Kikuchi bands meet, against the bright-field disc.

The camera is the FluCam, read raw through AutoScript (1024 x 1024, the disc saturated), with the HAADF detector
retracted: its 42.6 mrad hole shadows the screen, and with it in only the disc and a smooth halo show. With it out,
a crystal near a zone shows a star of bright bands that run three to five disc radii. The pole is where they meet.

The method, all NumPy:

1. **The disc** is the largest circle inside the saturated region. A bright band or the pole beside the disc
   saturates too and bulges the region, which moves its centroid by up to 10 px; the inscribed circle does not
   move. Its radius is not the 30 mrad of the profile: the screen blooms. It is a scale for masks, not a ruler.
2. **The bands, high-passed.** A log stretch, the disc and the frame's edge masked, minus a 25 px box mean: what
   is left is the bands, without the smooth halo that biases a symmetry metric.
3. **Straight lines** by a Radon transform: for each direction, the noise-weighted sum along every line, as a
   z-score. Bands are bright, so only positive lines count.
4. **The pole** is the point the most band strength runs through: each direction votes with the strongest
   line through the point (a back-projection of the transform), searched coarse to fine. One direction votes
   once, so a band's two edges cannot outvote two bands.
5. **The bands through it**, from the transform's peaks, give the confidence: how many distinct directions pass
   within a few pixels, their residual, and the share of each direction's strongest band that does.
6. **A four-fold score** about the disc centre, on the high-passed bands: high when the star sits on the disc.

It reads the frame it is given at about 512 px (a 1024 frame is binned by 2), and reports in the frame's own
pixels. ``tests/test_zw_real_pole.py`` holds it to real looks. What it cannot know is in TOOL-CARD.md.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .errors import NoPattern

#: The size the reader works at: a frame is binned by 2 until it is no larger. Every length below is in pixels
#: of that working image, tuned on 512 px images of the 1024 px FluCam preset at 140 mm, where a band is 6 to 9 px
#: wide and the disc about 42 px across.
WORK_PX = 640
EDGE_PX = 4
HIGH_PASS_PX = 12
NOISE_PX = 8
STRIP_PX = 5
GRID_PX = 8.0
#: The weight of a pixel rises from nothing at the mask's edge over this many disc radii: what is left of the
#: rim there drew the pole onto the mask's edge on a look thinned to 0.25 s.
FEATHER_RADII = 0.3
#: How far the disc is masked, in its radii, tried in turn until one finds a pole. Near a zone the star's bands crowd the
#: disc and only the narrow mask sees them. Further off, on a thin crystal, a dense net of sharp HOLZ lines around the disc
#: can outvote the wide bands: one look 11.7 deg off read no pole until 3 radii. The net ends about
#: there, and the bands run on past it. Vacuum and a look with HAADF in read no pole at any of these.
INNER_RADII = (1.4, 2.0, 2.5, 3.0, 3.5)


@dataclass(frozen=True)
class Band:
    """A straight band: its normal's direction (degrees, frame axes, x right and y down) and its signed distance
    from the disc centre along that normal, in the frame's pixels. ``strength`` is its z-score."""

    normal_deg: float
    offset_px: float
    strength: float
    #: Distance of the line from the pole, frame px; ``None`` when no pole was found.
    from_pole_px: float | None = None


@dataclass(frozen=True)
class PoleReading:
    """What one look says. ``pole_px`` is from the disc centre (x right, y down), frame px, or ``None``."""

    disc_px: tuple[float, float]
    disc_r_px: float
    pole_px: tuple[float, float] | None
    #: Distinct band directions that pass within ``tol`` of the pole.
    bands: int
    #: Their weighted RMS distance from the pole, frame px.
    residual_px: float | None
    #: Of the strongest band in each direction, the share that runs through the pole: about 0.4 to 0.7 on a star.
    support: float
    #: Correlation of the high-passed bands with themselves turned 90 degrees about the disc centre: high only
    #: when the star sits within a band's width of it. About the pole: whether the pattern is four-fold at all.
    fourfold: float
    fourfold_at_pole: float
    #: The pole's vote, and the vote at the disc centre: for the record.
    vote: float
    vote_at_disc: float
    lines: tuple[Band, ...] = field(default=())
    why: str = ""
    seconds: float = 0.0
    binning: int = 1
    #: The mask that read it, in disc radii.
    inner_radii: float = 1.4

    @property
    def found(self) -> bool:
        return self.pole_px is not None

    def off_px(self) -> float | None:
        return None if self.pole_px is None else float(math.hypot(*self.pole_px))

    def off_radii(self) -> float | None:
        off = self.off_px()
        return None if off is None else off / self.disc_r_px

    def to_dict(self, px_per_deg: float | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "disc_px": [round(v, 2) for v in self.disc_px],
            "disc_r_px": round(self.disc_r_px, 2),
            "pole_px": None if self.pole_px is None else [round(v, 2) for v in self.pole_px],
            "bands": self.bands,
            "residual_px": None if self.residual_px is None else round(self.residual_px, 2),
            "support": round(self.support, 3),
            "fourfold": round(self.fourfold, 3),
            "fourfold_at_pole": round(self.fourfold_at_pole, 3),
            "vote": round(self.vote, 1),
            "vote_at_disc": round(self.vote_at_disc, 1),
            "seconds": round(self.seconds, 3),
            "inner_radii": self.inner_radii,
        }
        if self.pole_px is not None:
            out["off_px"] = round(self.off_px() or 0.0, 2)
            out["off_radii"] = round(self.off_radii() or 0.0, 3)
            if px_per_deg:
                out["off_deg"] = round((self.off_px() or 0.0) / px_per_deg, 3)
        if self.why:
            out["why"] = self.why
        return out


# -- small tools ------------------------------------------------------------------------------------


def _bin(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    h, w = a.shape
    return a[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def box(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)-pixel square, edges replicated. Summed-area table, so any r costs the same."""
    n = 2 * r + 1
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)


def _masked_mean(a: np.ndarray, mask: np.ndarray, r: int) -> np.ndarray:
    return box(a * mask, r) / np.maximum(box(mask, r), 1e-9)


# -- the disc ---------------------------------------------------------------------------------------


def find_disc(image: np.ndarray) -> tuple[float, float, float]:
    """The bright-field disc: centre x, y and radius, in this image's pixels. The largest circle inside the
    bright region, so that a band or the pole saturating beside the disc does not pull it.

    Raises ``NoPattern`` for a frame with no disc: the beam blanked, the screen out, or the camera not live.
    """
    a = np.asarray(image, dtype=float)
    top = float(np.percentile(a, 99.95))
    floor = float(np.median(a))
    if not top > 8.0 * (abs(floor) + 1e-9) or top <= 0.0:
        raise NoPattern(
            "the camera shows no bright disc: the beam blanked, the screen out, or the camera not live"
        )
    bright = a >= 0.9 * top
    if bright.mean() > 0.25:
        raise NoPattern("a quarter of the camera is saturated: the exposure is too long, or no disc")
    pad = np.pad(bright, 1)
    inside = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    ys, xs = np.nonzero(bright)
    by, bx = np.nonzero(bright & ~inside)
    h, w = a.shape
    # The frame's edge bounds a disc too.
    best = np.minimum.reduce([xs + 1.0, ys + 1.0, w - xs * 1.0, h - ys * 1.0])
    for k in range(0, len(bx), 512):
        d = np.hypot(xs[:, None] - bx[None, k : k + 512], ys[:, None] - by[None, k : k + 512])
        best = np.minimum(best, d.min(axis=1))
    r = float(best.max())
    if r < 4.0:
        raise NoPattern("no bright disc on the camera: specks only, or the beam off the specimen")
    plateau = best >= r - 1.0
    cx, cy = float(xs[plateau].mean()), float(ys[plateau].mean())
    if not (r <= cx < w - r and r <= cy < h - r):
        raise NoPattern("the disc is at the camera's edge")
    return cx, cy, r + 0.5


# -- the transform ----------------------------------------------------------------------------------


@dataclass
class _Sinogram:
    thetas: np.ndarray
    pmax: int
    #: z-scores above the floor, by direction and offset: what votes.
    votes: np.ndarray
    #: z-scores, robustly normalised.
    z: np.ndarray

    def vote(self, points: np.ndarray) -> np.ndarray:
        """Each point's vote: per direction, the strength of the line through it, summed."""
        out = np.zeros(len(points))
        c, s = np.cos(self.thetas), np.sin(self.thetas)
        last = self.votes.shape[1] - 2
        for k in range(len(self.thetas)):
            p = points[:, 0] * c[k] + points[:, 1] * s[k] + self.pmax
            i = np.clip(np.floor(p).astype(int), 0, last)
            f = np.clip(p - i, 0.0, 1.0)
            row = self.votes[k]
            out += row[i] * (1.0 - f) + row[i + 1] * f
        return out


def _sinogram(hp: np.ndarray, weight: np.ndarray, centre: tuple[float, float], *, step_deg: float,
              width: int, floor: float) -> _Sinogram:
    h, w = hp.shape
    m = weight > 0
    yy, xx = np.nonzero(m)
    xs = (xx - centre[0]).astype(np.float32)
    ys = (yy - centre[1]).astype(np.float32)
    v = (hp * weight)[m]
    # The weights only normalise, and vary slowly along a line: summed over 2 x 2 blocks they cost a quarter.
    coarse = weight[: h - h % 2, : w - w % 2].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))
    cm = coarse > 0
    cyy, cxx = np.nonzero(cm)
    cxs = (2.0 * cxx + 0.5 - centre[0]).astype(np.float32)
    cys = (2.0 * cyy + 0.5 - centre[1]).astype(np.float32)
    cw = coarse[cm]
    pmax = math.ceil(math.hypot(h, w)) + 2
    size = 2 * pmax + 1
    thetas = np.radians(np.arange(0.0, 180.0, step_deg))
    num = np.zeros((len(thetas), size))
    den = np.zeros((len(thetas), size))
    shift = np.float32(pmax + 0.5)
    # In place, in float32, with native-width indices: four times faster than the plain expression.
    fine_p, fine_q, fine_i = np.empty_like(xs), np.empty_like(xs), np.empty(xs.shape, np.intp)
    coarse_p, coarse_q, coarse_i = np.empty_like(cxs), np.empty_like(cxs), np.empty(cxs.shape, np.intp)
    for k, th in enumerate(thetas):
        c, s = np.float32(math.cos(th)), np.float32(math.sin(th))
        for x, y, p, q, i in ((xs, ys, fine_p, fine_q, fine_i), (cxs, cys, coarse_p, coarse_q, coarse_i)):
            np.multiply(x, c, out=p)
            np.multiply(y, s, out=q)
            np.add(p, q, out=p)
            p += shift
            i[:] = p
        num[k] = np.bincount(fine_i, v, minlength=size)
        den[k] = np.bincount(coarse_i, cw, minlength=size)
    # A strip ``width`` wide: about a band's width.
    kernel = np.ones(width)
    num = np.apply_along_axis(np.convolve, 1, num, kernel, "same")
    den = np.apply_along_axis(np.convolve, 1, den, kernel, "same")
    z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
    seen = den > 0
    med = float(np.median(z[seen]))
    spread = float(np.median(np.abs(z[seen] - med))) * 1.4826 or 1.0
    z = (z - med) / spread
    return _Sinogram(thetas, pmax, np.clip(z - floor, 0.0, None), z)


def _peaks(sino: _Sinogram, *, z_min: float, n: int, half_deg: int, half_px: int) -> list[Band]:
    """The strongest lines, each with its neighbours suppressed. Offsets in working pixels."""
    z = sino.z.copy()
    rows, size = z.shape
    out: list[Band] = []
    for _ in range(n):
        k, j = np.unravel_index(int(np.argmax(z)), z.shape)
        if z[k, j] < z_min:
            break
        # Sub-pixel by a parabola along the offset.
        a, b, c = (sino.z[k, j - 1], sino.z[k, j], sino.z[k, (j + 1) % size])
        d = a - 2.0 * b + c
        frac = 0.0 if d >= 0.0 else 0.5 * (a - c) / d
        out.append(Band(math.degrees(sino.thetas[k]), j - sino.pmax + frac, float(z[k, j])))
        for dk in range(-half_deg, half_deg + 1):
            kk, jj = k + dk, j
            if not 0 <= kk < rows:  # past 180 degrees the same line has the opposite offset
                kk, jj = kk % rows, size - 1 - j
            z[kk, max(jj - half_px, 0) : jj + half_px + 1] = -np.inf
    return out


def _directions(angles: list[float], *, apart_deg: float) -> int:
    """How many distinct directions, modulo 180 degrees."""
    if not angles:
        return 0
    a = sorted(x % 180.0 for x in angles)
    gaps = [b - c for b, c in zip(a[1:], a[:-1], strict=False)] + [a[0] + 180.0 - a[-1]]
    groups = sum(1 for g in gaps if g >= apart_deg)
    return max(groups, 1)


def _turned(hp: np.ndarray, valid: np.ndarray, centre: tuple[float, float], ring: tuple[float, float]) -> float:
    """Correlation of the bands with themselves turned 90 degrees about ``centre``, inside the ring."""
    h, w = hp.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = xx - centre[0], yy - centre[1]
    rr = np.hypot(dx, dy)
    tx = np.rint(centre[0] - dy).astype(int)
    ty = np.rint(centre[1] + dx).astype(int)
    ok = (rr > ring[0]) & (rr < ring[1]) & (valid > 0) & (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
    ok[ok] &= valid[ty[ok], tx[ok]] > 0
    if ok.sum() < 100:
        return 0.0
    u, v = hp[ok], hp[ty[ok], tx[ok]]
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / max(math.sqrt(float((u * u).sum() * (v * v).sum())), 1e-12))


# -- one look ---------------------------------------------------------------------------------------


def read_look(
    frame: np.ndarray,
    *,
    min_bands: int = 3,
    min_support: float = 0.25,
    tol_px: float = 3.0,
    inner: float | None = None,
) -> PoleReading:
    """Read one raw look. A pole is reported only when ``min_bands`` distinct band directions pass within
    ``tol_px`` (working px) of it and they carry ``min_support`` of the band strength; otherwise ``pole_px`` is
    ``None`` and ``why`` says what was missing. ``inner`` masks the disc to that many of its radii; by default each
    of ``INNER_RADII`` is tried until one finds a pole, and with none the narrowest's reading is returned.

    A look whose median is zero is not read for a pole: the camera clips low counts to nothing, so what is left is a
    halo's edge and noise (a 0.25 s look read a pole with four bands on vacuum, and missed the star on crystal).

    Raises ``NoPattern`` when there is no disc to read against.
    """
    started = time.perf_counter()
    dim = float(np.median(np.asarray(frame, dtype=float))) <= 0.0
    first: PoleReading | None = None
    for radii in INNER_RADII if inner is None else (inner,):
        reading = _read_at(frame, min_bands=min_bands, min_support=min_support, tol_px=tol_px, inner=radii)
        if dim:
            reading = replace(
                reading, pole_px=None, why="no pole: the look is too dim, its median is zero. A longer exposure"
            )
        first = first or reading
        if reading.found or dim:
            break
    assert first is not None
    chosen = reading if reading.found else first
    return replace(chosen, seconds=time.perf_counter() - started)


def _read_at(frame: np.ndarray, *, min_bands: int, min_support: float, tol_px: float, inner: float) -> PoleReading:
    """One reading with the disc masked to ``inner`` of its radii."""
    started = time.perf_counter()
    raw = np.asarray(frame, dtype=float)
    if raw.ndim != 2:
        raise NoPattern(f"a look is one grey frame, not an array of shape {raw.shape}")
    f = 1
    while max(raw.shape) / f > WORK_PX:
        f *= 2
    a = _bin(raw, f)
    cx, cy, r = find_disc(a)
    h, w = a.shape

    # The bands: log-stretched, disc and edges out, the smooth part removed.
    b = np.clip(a - np.percentile(a, 1), 0.0, None)
    scale = max(float(np.median(b)), 1e-9 * float(b.max()) + 1e-30) / 50.0
    stretched = np.log1p(b / scale)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = EDGE_PX
    valid = (np.hypot(xx - cx, yy - cy) > inner * r) & (a < 0.9 * np.percentile(a, 99.95))
    valid[:edge] = valid[-edge:] = False
    valid[:, :edge] = valid[:, -edge:] = False
    vf = valid.astype(float)
    rr = np.hypot(xx - cx, yy - cy)
    # What depends only on the distance from the disc goes first: the steep fall-off beside it, which a box mean
    # alone turns into a bright rim along the mask's edge.
    ring = np.rint(rr).astype(int)
    counts = np.bincount(ring[valid], minlength=ring.max() + 1)
    means = np.bincount(ring[valid], stretched[valid], minlength=ring.max() + 1) / np.maximum(counts, 1)
    stretched = stretched - means[ring]
    hp = (stretched - _masked_mean(stretched, vf, HIGH_PASS_PX)) * vf
    # Pixel noise from what a 3 px mean removes; its floor keeps the bright rim from outvoting the rest.
    fine = hp - box(hp, 1)
    noise = _masked_mean(fine * fine, vf, NOISE_PX) * 9.0 / 8.0
    noise = np.maximum(noise, float(np.median(noise[valid])) if valid.any() else 1.0)
    vf = vf * np.clip((rr / r - inner) / FEATHER_RADII, 0.0, 1.0)
    weight = vf / noise

    sino = _sinogram(hp, weight, (cx, cy), step_deg=1.0, width=STRIP_PX, floor=4.0)

    # The pole: coarse to fine over a square of three frames' width about the disc.
    span = 1.5 * max(h, w)
    grid = np.arange(-span, span + 1e-9, GRID_PX)
    points = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    votes = sino.vote(points)
    best = points[int(np.argmax(votes))]
    for half, step in ((12.0, 2.0), (2.0, 0.25)):
        offs = np.arange(-half, half + 1e-9, step)
        points = best + np.stack(np.meshgrid(offs, offs), -1).reshape(-1, 2)
        votes = sino.vote(points)
        best = points[int(np.argmax(votes))]
    vote = float(votes.max())
    at_disc = float(sino.vote(np.zeros((1, 2)))[0])

    # The bands through it.
    lines = _peaks(sino, z_min=8.0, n=40, half_deg=3, half_px=STRIP_PX)
    tol = tol_px
    near = []
    for band in lines:
        th = math.radians(band.normal_deg)
        distance = abs(best[0] * math.cos(th) + best[1] * math.sin(th) - band.offset_px)
        near.append(distance)
    through = [(band, d) for band, d in zip(lines, near, strict=True) if d <= tol]
    n_dirs = _directions([band.normal_deg for band, _ in through], apart_deg=6.0)
    residual = None
    if through:
        wts = np.array([band.strength for band, _ in through])
        residual = float(np.sqrt((wts * np.array([d for _, d in through]) ** 2).sum() / wts.sum())) * f

    # Of the strongest line in each direction, the share through the pole.
    c, s = np.cos(sino.thetas), np.sin(sino.thetas)
    idx = np.clip(np.rint(best[0] * c + best[1] * s + sino.pmax).astype(int), 0, sino.votes.shape[1] - 1)
    strongest = sino.votes.max(axis=1)
    support = float(sino.votes[np.arange(len(c)), idx].sum() / max(strongest.sum(), 1e-12))

    bands_only = box(hp * np.sqrt(weight), 1)
    ring = (inner * r, min(4.0 * r, 0.5 * min(h, w)))
    fourfold = _turned(bands_only, vf, (cx, cy), ring)
    fourfold_at_pole = _turned(bands_only, vf, (cx + best[0], cy + best[1]), ring)

    why = ""
    if n_dirs < min_bands:
        why = (
            f"no pole: {n_dirs} band directions meet, under {min_bands}. No Kikuchi bands: the HAADF detector in "
            "(its hole shadows the screen), vacuum or amorphous material under the probe, a thick or bent "
            "crystal, or a pole far off the screen"
        )
    elif support < min_support:
        why = f"no pole: the bands that meet carry {support:.2f} of the band strength, under {min_support}"
    out_lines = tuple(
        Band(band.normal_deg, band.offset_px * f, band.strength, d * f) for band, d in zip(lines, near, strict=True)
    )
    return PoleReading(
        disc_px=((cx + 0.5) * f - 0.5, (cy + 0.5) * f - 0.5),
        disc_r_px=r * f,
        pole_px=None if why else (float(best[0]) * f, float(best[1]) * f),
        bands=n_dirs,
        residual_px=residual,
        support=support,
        fourfold=fourfold,
        fourfold_at_pole=fourfold_at_pole,
        vote=vote,
        vote_at_disc=at_disc,
        lines=out_lines,
        why=why,
        seconds=time.perf_counter() - started,
        binning=f,
        inner_radii=inner,
    )


__all__ = ["INNER_RADII", "WORK_PX", "Band", "PoleReading", "box", "find_disc", "read_look"]
