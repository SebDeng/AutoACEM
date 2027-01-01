"""A tilt series from raw pictures to a volume and its record."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .arrays import binned
from .errors import NoResult
from .prepare import Channel, joined, prepare
from .sirt import reconstruct

SHIFT_LIMIT_A = 15.0  # how far one round may move a picture


def tomogram(
    shapes: Sequence[np.ndarray],
    details: Sequence[np.ndarray | None],
    tilts_deg: Sequence[float],
    pixel_a: float,
    *,
    axis_deg: float | None = None,
    channel: Channel = "hybrid",
    bin_px: int = 1,
    blur_a: float = 8.0,
    iters: int = 80,
    rounds: int = 2,
    mass_norm: bool = True,
    scale: float | None = None,
) -> tuple[np.ndarray, dict]:
    """(the volume, its record). A tilt without a particle is left out and named in the record."""
    voxel = pixel_a * bin_px
    small = [(binned(s, bin_px), None if d is None else binned(d, bin_px))
             for s, d in zip(shapes, details, strict=True)]
    n = int(2 * round(max(max(s.shape) for s, _ in small) * 1.05 / 2))
    tilts, angles, left_out = [], [], []
    for (s, d), deg in zip(small, tilts_deg, strict=True):
        if d is not None and d.shape != s.shape:
            raise NoResult(f"at {deg:+.1f} deg the shape is {s.shape} px and the detail {d.shape}")
        try:
            tilts.append(prepare(s, d, voxel, n, blur_a))
            angles.append(float(deg))
        except NoResult as why:
            left_out.append({"deg": float(deg), "why": str(why)})
    if len(tilts) < 3:
        raise NoResult(f"{len(tilts)} usable tilts of {len(small)}: nothing to reconstruct")
    pictures, scale = joined(tilts, channel, mass_norm=mass_norm, scale=scale)
    vol = reconstruct(pictures, angles, axis_deg, iters=iters, rounds=rounds,
                      positive=channel != "detail", limit_px=SHIFT_LIMIT_A / voxel)
    mass = np.array([t.mass for t in tilts])
    span = max(angles) - min(angles)
    diameter = 2 * float(np.median([t.radius_px for t in tilts])) * voxel
    record = {
        "voxel_a": voxel,
        "axes": ["along the tilt axis", "along the beam at tilt 0", "across the axis"],
        "axis_deg": vol.axis_deg,
        "axis_from": "given" if axis_deg is not None else "scan, known only modulo 180",
        "axis_curve": vol.curve,
        "mismatch": vol.mismatch,
        "mass_spread": float(mass.std() / np.median(mass)),
        "diameter_a": diameter,
        "missing_wedge_deg": 180.0 - span,
        "resolution_across_a": diameter * np.radians(span) / max(len(set(angles)) - 1, 1),
        "channel": channel,
        "scale": scale,
        "blur_a": blur_a,
        "iters": iters,
        "rounds": rounds,
        "mass_norm": mass_norm,
        "left_out": left_out,
        "tilts": [
            {
                "deg": deg,
                "mismatch": miss,
                "mass": t.mass,
                "moved_a": [float(v) for v in by * voxel],
                "contrast": t.contrast,
                "background": t.background,
                "slow_parts_corr": None if t.fast is None else t.corr,
                "touches_edge": t.touches_edge,
            }
            for t, deg, miss, by in zip(
                tilts, angles, vol.mismatch_per_tilt, vol.moved_px, strict=True)
        ],
    }
    return vol.data, record
