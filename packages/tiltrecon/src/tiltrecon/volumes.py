"""Two coarse volumes of one particle on one axis and voxel: did its outer shape change?"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .arrays import components, shifted, smooth, vertex
from .errors import NoResult

FWHM = 2.355  # of a Gaussian, in its sigmas
MIN_FILL = 0.015  # of the box: below it the 99.5th percentile lies on the particle's slope


@dataclass(frozen=True)
class Shape:
    volume_nm3: float  # inside the half-maximum surface
    diameter_nm: float  # of the ball of that volume
    widths_nm: list[float]  # the axes of the ellipsoid with the mask's second moments, longest first
    axes: list[list[float]]  # their directions, in the volume's axes
    centre_vox: list[float]
    mean_density: float
    touches_box: bool  # then the box cuts a width


def measured(vol: np.ndarray, voxel_nm: float) -> tuple[np.ndarray, Shape]:
    """(the mask, its shape): the largest piece above half of the 99.5th percentile."""
    small = NoResult("the particle fills less than about 1.5 % of the box: crop the volume to it")
    top = float(np.percentile(vol, 99.5))
    if top <= 0 or top < 0.25 * vol.max():
        raise small
    lab = components(vol > 0.5 * top)
    mask = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    if mask.mean() < MIN_FILL:
        raise small
    at = np.argwhere(mask).astype(float)
    w, vec = np.linalg.eigh(np.cov(at.T))
    size = float(mask.sum()) * voxel_nm**3
    edge = any(np.take(mask, i, axis=ax).any() for ax in range(3) for i in (0, -1))
    return mask, Shape(
        volume_nm3=size, diameter_nm=float((6 * size / np.pi) ** (1 / 3)),
        widths_nm=(2 * np.sqrt(5 * w) * voxel_nm)[::-1].tolist(), axes=vec[:, ::-1].T.tolist(),
        centre_vox=at.mean(axis=0).tolist(), mean_density=float(vol[mask].mean()),
        touches_box=bool(edge),
    )


def _offset(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shift in voxels that puts b on a: the peak of their cross-correlation."""
    f = np.fft.rfftn(a - a.mean()) * np.conj(np.fft.rfftn(b - b.mean()))
    c = np.fft.irfftn(f, s=a.shape, axes=(0, 1, 2))
    peak = np.unravel_index(int(np.argmax(c)), c.shape)
    out = []
    for ax, n in enumerate(c.shape):
        line = c[tuple(slice(None) if k == ax else peak[k] for k in range(3))]
        s = peak[ax] + vertex(*line[[(peak[ax] + d) % n for d in (-1, 0, 1)]])
        out.append(s - n if s > n / 2 else s)
    return np.array(out)


def compare(a: np.ndarray, b: np.ndarray, voxel_nm: float, lowpass_nm: float = 1.2) -> dict:
    """b against a, both blurred to `lowpass_nm` (FWHM), b shifted onto a; the common central box."""
    box = np.minimum(a.shape, b.shape)
    a, b = (
        smooth(
            v[tuple(slice((s - m) // 2, (s - m) // 2 + m) for s, m in zip(v.shape, box, strict=True))],
            lowpass_nm / FWHM / voxel_nm,
        )
        for v in (a, b)
    )
    by = _offset(a, b)
    b = shifted(b, by)
    (ma, sa), (mb, sb) = measured(a, voxel_nm), measured(b, voxel_nm)
    either = ma | mb
    da, db = a[either] / sa.mean_density, b[either] / sb.mean_density
    return {
        "dice": 2 * float((ma & mb).sum()) / float(ma.sum() + mb.sum()),
        "corr": float(np.corrcoef(da, db)[0, 1]),
        "rms_diff": float(np.sqrt(((da - db) ** 2).mean())),
        "shift_nm": (by * voxel_nm).tolist(),
        "voxel_nm": voxel_nm,
        "lowpass_nm": lowpass_nm,
        "a": asdict(sa),
        "b": asdict(sb),
    }
