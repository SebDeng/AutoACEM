"""C10, C12 and the scan's rotation from the parallax of one scan's virtual bright-field images.

A block of detector pixels at ``q`` from the disc's centre gives one image of the scanned field. Out
of focus that image is the specimen shifted by ``D theta q``, D the probe's defocus matrix
(``geometry``). The shifts of all blocks against their own mean image, in scan steps, are fitted by
one linear map ``d = G q``, and ``D = S G / theta`` with the scan matrix S. The fit is made with
blocks of 4 and of 8 pixels, and is only believed when both say the same. Each frame is divided by
its counts first: a beam that flickers puts the same unshifted pattern in every image, which reads
as a probe in perfect focus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import DISC_FRAMES, Disc, find_disc, lit_frames, mean_pattern
from .errors import NoAnswer
from .geometry import Defocus, Scan
from .numeric import peak_offset

#: The detector blocks' sides, pixels: the answer is the first one's, the second checks it.
BLOCKS = (4, 8)
#: The rule to accept an answer: the fit's rms residual in scan steps, the share of blocks kept.
MOST_RESIDUAL, LEAST_KEPT = 0.25, 0.85
#: The two block sizes agree within this many nm, or this share of C10, whichever is more.
AGREE_NM, AGREE_SHARE = 5.0, 0.05
#: The largest |C10| x convergence angle over the scan's shorter side that was seen to work.
MOST_SPAN = 0.3
#: Fewest blocks for a linear map and a check of it.
LEAST_BLOCKS = 9


@dataclass(frozen=True)
class BlockFit:
    """The linear map found with one block size."""

    block_px: int
    defocus: Defocus
    #: The rms distance of the kept blocks' shifts from the map, scan steps along one axis.
    residual_steps: float
    blocks: int
    kept: float


@dataclass(frozen=True)
class Parallax:
    fits: tuple[BlockFit, BlockFit]
    #: The scan's rotation that makes the defocus matrix symmetric, as empadtune takes it.
    rotation_deg: float
    #: |C10| x convergence angle over the scan's shorter side.
    span: float

    @property
    def defocus(self) -> Defocus:
        return self.fits[0].defocus

    @property
    def apart_nm(self) -> float:
        """How far the two block sizes' answers lie apart, C10 or C12, whichever is more."""
        a, b = (f.defocus for f in self.fits)
        twice = [d.c12_nm * np.exp(2j * np.radians(d.azimuth_deg)) for d in (a, b)]
        return float(max(abs(a.c10_nm - b.c10_nm), abs(twice[0] - twice[1])))

    @property
    def doubts(self) -> tuple[str, ...]:
        """Why the answer is not trusted; empty when it is."""
        worst = max(f.residual_steps for f in self.fits)
        kept = min(f.kept for f in self.fits)
        room = max(AGREE_NM, AGREE_SHARE * abs(self.defocus.c10_nm))
        rules = (
            (worst < MOST_RESIDUAL, f"the shifts miss a linear map by {worst:.2f} steps"),
            (kept > LEAST_KEPT, f"only {kept:.0%} of the blocks fit the map"),
            (self.apart_nm < room, f"the two block sizes are {self.apart_nm:.0f} nm apart"),
            (self.span < MOST_SPAN, f"the images shift by {self.span:.2f} of the scan's field"),
            (self.defocus.plausible, "C12 exceeds C10: a line focus, or a scan taken as mirrored"),
        )
        return tuple(why for holds, why in rules if not holds)

    @property
    def trusted(self) -> bool:
        return not self.doubts


def parallax_geometry(data: np.ndarray, scan: Scan, *, mrad_per_px: float) -> Parallax:
    """The probe and the scan's rotation; ``scan`` gives the steps and a rotation to start from."""
    disc = find_disc(mean_pattern(data, DISC_FRAMES))
    fine, lit = _binned(data, BLOCKS[0])
    fits = tuple(_fit(fine, lit, disc, side, scan, mrad_per_px) for side in BLOCKS)
    found = fits[0].defocus
    steps = np.array(data.shape[:2]) * np.hypot(*scan.matrix())
    angle = disc.radius * mrad_per_px * 1e-3
    return Parallax(fits, scan.rotation_deg + found.turn_deg,
                    float(abs(found.c10_nm) * angle / steps.min()))


def _binned(data: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """The scan with its detector summed in blocks, over each frame's counts; which were lit."""
    slow, fast, rows, cols = data.shape
    ny, nx = rows // side, cols // side
    out = np.empty((slow, fast, ny, nx))
    for i, line in enumerate(data):
        whole = np.asarray(line, dtype=np.float32)[:, : ny * side, : nx * side]
        out[i] = whole.reshape(fast, ny, side, nx, side).sum((2, 4))
    total = out.sum((2, 3))
    lit = lit_frames(total)
    return out / np.where(lit, total, 1.0)[:, :, None, None], lit


def _fit(
    fine: np.ndarray, lit: np.ndarray, disc: Disc, side: int, scan: Scan, mrad_per_px: float
) -> BlockFit:
    """The linear map from blocks of ``side`` pixels, made from the finer ones."""
    images, q = _block_images(fine, lit, disc, side)
    shifts, peaks = _align(_prepare(images))
    g, residual, kept = _linear_map(q, shifts, peaks)
    d = Defocus.of(scan.matrix() @ g / (mrad_per_px * 1e-3))
    return BlockFit(side, d, residual, len(q), kept)


def _block_images(
    fine: np.ndarray, lit: np.ndarray, disc: Disc, side: int
) -> tuple[np.ndarray, np.ndarray]:
    """One image a block inside 0.9 of the disc, as contrast, and each block's (y, x) from centre."""
    n = side // BLOCKS[0]
    slow, fast, rows, cols = fine.shape
    ny, nx = rows // n, cols // n
    summed = fine[:, :, : ny * n, : nx * n].reshape(slow, fast, ny, n, nx, n).sum((3, 5))
    i, j = np.indices((ny, nx))
    q = np.stack([(i + 0.5) * side - 0.5 - disc.y, (j + 0.5) * side - 0.5 - disc.x], -1)
    inside = np.hypot(q[..., 0], q[..., 1]) <= 0.9 * disc.radius
    if inside.sum() < LEAST_BLOCKS:
        raise NoAnswer(f"the disc holds {inside.sum()} blocks of {side} px: too few")
    images = np.moveaxis(summed[:, :, inside], -1, 0)
    level = images[:, lit].mean(1)[:, None, None]
    return np.where(lit, images / level - 1.0, 0.0), q[inside]


def _frequencies(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    return np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]


def _prepare(images: np.ndarray) -> np.ndarray:
    """Spectra of the images without their slow gradients (3 cycles a field), under a window."""
    shape = images.shape[1:]
    fy, fx = _frequencies(shape)
    high = 1 - np.exp(-(fy**2 + fx**2) / (2 * (3.0 / max(shape)) ** 2))
    flat = np.fft.ifft2(np.fft.fft2(images) * high).real
    return np.fft.fft2(flat * np.outer(np.hanning(shape[0]), np.hanning(shape[1])))


def _align(spectra: np.ndarray, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Each image's (slow, fast) shift against the mean of all, and its correlation there."""
    fy, fx = _frequencies(spectra.shape[1:])
    size = np.sqrt((np.abs(spectra) ** 2).mean((1, 2)))
    shifts, mean = np.zeros((len(spectra), 2)), spectra.mean(0)
    for _ in range(rounds):
        found = [_shift(np.fft.ifft2(one * np.conj(mean)).real) for one in spectra]
        shifts, peaks = np.array([f[:2] for f in found]), np.array([f[2] for f in found])
        peaks = peaks / (size * np.sqrt((np.abs(mean) ** 2).mean()) + 1e-30)
        shifts -= shifts.mean(0)
        back = np.exp(2j * np.pi * (fy * shifts[:, 0, None, None] + fx * shifts[:, 1, None, None]))
        mean = (spectra * back).mean(0)
    return shifts, peaks.clip(0)


def _shift(c: np.ndarray) -> tuple[float, float, float]:
    """The place of a cyclic correlation's maximum, and its height."""
    half = np.array(c.shape) // 2
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)
    near = np.roll(c, (1 - i, 1 - j), (0, 1))[:3, :3]
    di, dj = peak_offset(near, 1, 1)
    at = (np.array([i, j]) + half) % c.shape - half
    return float(at[0] + di), float(at[1] + dj), float(c[i, j])


def _linear_map(
    q: np.ndarray, shifts: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """G of ``shifts = G q + offset``, the rms residual, and the share of blocks it was made from.

    A block whose correlation locked onto noise lies far off the map: beyond three times the median
    residual it is dropped and the map made again.
    """
    known = np.column_stack([q, np.ones(len(q))])
    keep = np.ones(len(q), bool)
    for _ in range(3):
        w = (weights * keep)[:, None]
        line, *_ = np.linalg.lstsq(known * w, shifts * w, rcond=None)
        off = shifts - known @ line
        far = np.hypot(*off.T)
        keep = far <= 3 * np.median(far[keep]) + 1e-9
    return line[:2].T, float(np.sqrt((off[keep] ** 2).mean())), float(keep.mean())
