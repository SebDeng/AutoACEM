"""A Kikuchi pattern about a zone axis, computed once and looked up after.

Electrons scattered thermally inside a crystal leave it in all directions, and on the way out
the lattice channels them: more leave along some directions than others, and the pattern of
bands that makes is fixed to the crystal. By reciprocity the chance of leaving along ``k`` is
the electron density that a plane wave entering along ``-k`` would put on the atoms
(``bloch.channelling``), so one Bloch-wave solution per direction gives the whole pattern.

The pattern does not depend on the microscope, only on the crystal, the beam energy and the
thickness, so it is computed once over a patch of directions about the zone, for a few
thicknesses, and kept (the "master pattern" of the EBSD literature). A camera frame is then a
lookup: each pixel's direction in the crystal's axes, read off the table.

**Coordinates.** Gnomonic about the zone: a direction ``(x, y, 1)`` in the slab's frame (the
zone along ``z``, ``bloch.zone_frame``) has coordinates ``(x, y)``, the tangents of its angles
from the zone. Straight bands are straight lines there. The table covers a square of
half-width ``extent``; it computes one point of each set of directions the zone's symmetry
relates (``symmetry.zone_symmetry``: all eight of the square's operations down a cubic
``<001>``, four down silicon's ``[110]``) and copies the rest.

**The level.** ``channelling`` falls with thickness because a channelled electron is scattered
again. That electron is not lost to the camera: it arrives somewhere nearby, and its direction
is spread over many band widths. So what a table hands back is the pattern about one:
``P - mean(P) + 1``, the bands riding on what the rescattered electrons fill in.

**What it is not.** The diffuse envelope (how the intensity falls away from the incident beam)
is not here: the camera's own halo carries it. Electrons scattered thermally twice, or that
lost energy to a plasmon first, make bands a little softer than these; that is not modelled.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import bloch, symmetry
from .lobato import scattering_factor
from .units import wavelength_a

#: The table the twin's SrTiO3 lamella uses.
SRTIO3_001 = "kikuchi-srtio3-001-300kv.npz"
_CHUNK = 400
_STATE: dict[str, object] = {}


@dataclass(frozen=True)
class Master:
    """A zone's pattern on a gnomonic square, for a ladder of thicknesses.

    ``pattern[t, iy, ix]`` is at ``((ix - half) * step, (iy - half) * step)``; ``mean[t]`` is
    its average over the patch, which :meth:`sample` takes out.
    """

    step: float
    thickness_a: np.ndarray
    pattern: np.ndarray
    mean: np.ndarray
    about: dict

    @property
    def half(self) -> int:
        return (self.pattern.shape[-1] - 1) // 2

    @property
    def extent(self) -> float:
        return self.step * self.half

    def sample(
        self, x: np.ndarray, y: np.ndarray, thickness_a: float, *, relative: bool = False
    ) -> np.ndarray:
        """The pattern about one at gnomonic ``(x, y)`` for a crystal ``thickness_a`` thick.

        Past the patch it is one: no bands are known there. Thinner than the first table the
        bands fade to nothing with the thickness; thicker than the last they stay as it has them.
        ``relative`` gives ``P / mean(P)`` instead: the density on the atoms against its
        average over directions, which is how much more a beam along there scatters.
        """
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        n = self.pattern.shape[-1]
        fx, fy = x / self.step + self.half, y / self.step + self.half
        inside = (fx >= 0.0) & (fy >= 0.0) & (fx <= n - 1) & (fy <= n - 1)
        ix = np.clip(fx.astype(np.int64), 0, n - 2)
        iy = np.clip(fy.astype(np.int64), 0, n - 2)
        tx, ty = np.clip(fx - ix, 0.0, 1.0), np.clip(fy - iy, 0.0, 1.0)
        ladder = self.thickness_a
        t = float(np.clip(thickness_a, 0.0, ladder[-1]))
        if t <= ladder[0] or len(ladder) == 1:
            lo, hi, share, fade = 0, 0, 0.0, min(t / ladder[0], 1.0)
        else:
            hi = int(np.clip(np.searchsorted(ladder, t), 1, len(ladder) - 1))
            lo, fade = hi - 1, 1.0
            share = (t - ladder[lo]) / (ladder[hi] - ladder[lo])
        out = np.zeros(x.shape)
        for level, weight in ((lo, 1.0 - share), (hi, share)):
            if weight == 0.0:
                continue
            p = self.pattern[level]
            value = (
                p[iy, ix] * (1 - tx) * (1 - ty)
                + p[iy, ix + 1] * tx * (1 - ty)
                + p[iy + 1, ix] * (1 - tx) * ty
                + p[iy + 1, ix + 1] * tx * ty
            )
            value = value.astype(np.float64)
            out += weight * (value / self.mean[level] - 1.0 if relative else value - self.mean[level])
        return np.where(inside, 1.0 + fade * out, 1.0)


def cell_of(master: Master) -> bloch.Cell:
    """The crystal a table was computed for, in its zone's frame."""
    return bloch.cell_of(master.about)


def unfold(values: np.ndarray, half: int, names: tuple[str, ...]) -> np.ndarray:
    """A square ``(..., 2 half + 1, 2 half + 1)`` from its values at the points
    :func:`symmetry.representatives` picks, ``(..., K)``."""
    _, index = symmetry.representatives(half, tuple(names))
    return values[..., index]


def diffuse_per_a(
    scatterers: list[tuple[int, float, float | None]],
    ht_v: float,
    theta_rad: np.ndarray,
    cone_rad: float,
) -> np.ndarray:
    """What a thin film scatters diffusely to each angle from a cone of illumination.

    Per ångström of thickness and per steradian, as a share of the beam: so times a thickness
    and a pixel's solid angle it is the share of the beam that lands on the pixel.
    ``scatterers`` are ``(Z, atoms per Å^3, B)``. An atom of a crystal scatters diffusely only
    as far as it vibrates, ``gamma^2 f^2 (1 - exp(-B q^2 / 2))`` (the Einstein model again);
    with ``B`` ``None`` it is an atom of a glass and all of ``gamma^2 f^2`` is diffuse. The
    beam is a filled cone of half-angle ``cone_rad``, and the answer is the mean over it.
    Single scattering only.
    """
    lam, rel = wavelength_a(ht_v), bloch.relativistic_gamma(ht_v)
    theta = np.asarray(theta_rad, dtype=float)
    rings = (np.arange(6) + 0.5) / 6.0
    out = np.zeros(theta.shape)
    for ring in rings:
        for phi in np.arange(16) * (2.0 * math.pi / 16):
            x, y = ring * cone_rad * math.cos(phi), ring * cone_rad * math.sin(phi)
            q2 = ((theta - x) ** 2 + y * y) / (lam * lam)
            for z, density, b in scatterers:
                f2 = scattering_factor(z, q2) ** 2
                moving = 1.0 if b is None else 1.0 - np.exp(-b * q2 / 2.0)
                out += ring * density * f2 * moving
    return rel * rel * out / (rings.sum() * 16)


def _start(cell: bloch.Cell, ht_v: float, g_max: float) -> None:
    _STATE["pot"] = bloch.potential(cell, ht_v, g_max)


def _chunk(job: tuple[np.ndarray, np.ndarray, int]) -> np.ndarray:
    directions, thickness_a, n_beams = job
    pot = _STATE["pot"]
    assert isinstance(pot, bloch.Potential)
    return bloch.channelling(pot, bloch.solve(pot, directions, n_beams), thickness_a)


def directions_of(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gnomonic coordinates as directions in the crystal's axes."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return np.stack([x, y, np.ones(x.shape)], axis=-1).reshape(-1, 3)


def compute(
    cell: bloch.Cell,
    ht_v: float,
    *,
    thickness_a: np.ndarray,
    extent: float = 0.5,
    step: float = math.tan(math.radians(0.05)),
    n_beams: int = 96,
    g_max: float = 1.8,
    oversample: int = 2,
    workers: int = 4,
    progress: bool = False,
    symmetry_ops: tuple[str, ...] | None = None,
) -> Master:
    """Compute a zone's table for ``cell`` in its zone's frame (``bloch.zone_frame``). Each
    point is the mean of ``oversample`` squared directions across its own cell of the grid,
    since a band's edge is sharper than the grid is fine. ``symmetry_ops`` are what may be
    copied; by default they are found (``symmetry.zone_symmetry``)."""
    names = symmetry.zone_symmetry(cell, ht_v) if symmetry_ops is None else tuple(symmetry_ops)
    half = round(extent / step)
    points, _ = symmetry.representatives(half, names)
    ix, iy = points[:, 0], points[:, 1]
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    thickness_a = np.asarray(thickness_a, dtype=float)
    jobs = []
    for oy in offsets:
        for ox in offsets:
            d = directions_of((ix + ox) * step, (iy + oy) * step)
            jobs += [(d[i : i + _CHUNK], thickness_a, n_beams) for i in range(0, len(d), _CHUNK)]
    started = time.time()
    parts: list[np.ndarray] = []
    if workers <= 1:
        _start(cell, ht_v, g_max)
        for i, job in enumerate(jobs):
            parts.append(_chunk(job))
            if progress and i % 50 == 0:
                print(f"{i}/{len(jobs)} chunks, {time.time() - started:.0f} s", flush=True)
    else:
        with get_context("spawn").Pool(workers, _start, (cell, ht_v, g_max)) as pool:
            for i, part in enumerate(pool.imap(_chunk, jobs, chunksize=4)):
                parts.append(part)
                if progress and i % 200 == 0:
                    print(f"{i}/{len(jobs)} chunks, {time.time() - started:.0f} s", flush=True)
    values = np.concatenate(parts).reshape(oversample**2, len(ix), len(thickness_a)).mean(axis=0)
    pattern = unfold(values.T.astype(np.float32), half, names)
    about = {
        **bloch.describe(cell),
        "ht_v": ht_v,
        "n_beams": n_beams,
        "g_max": g_max,
        "oversample": oversample,
        "symmetry": list(names),
    }
    mean = pattern.reshape(len(thickness_a), -1).mean(axis=1).astype(np.float64)
    return Master(step=step, thickness_a=thickness_a, pattern=pattern, mean=mean, about=about)


def save(master: Master, path: Path) -> None:
    """Write a table: one point of each set the symmetry relates, half precision."""
    names = tuple(master.about.get("symmetry", symmetry.CUBIC_001))
    points, _ = symmetry.representatives(master.half, names)
    h = master.half
    np.savez_compressed(
        path,
        points=master.pattern[:, points[:, 1] + h, points[:, 0] + h].astype(np.float16),
        half=h,
        step=master.step,
        thickness_a=master.thickness_a,
        mean=master.mean,
        about=json.dumps({**master.about, "symmetry": list(names)}),
    )


def quadrant_to_square(octant: np.ndarray, n: int) -> np.ndarray:
    """A table of the first format (2026-11-10): the octant ``ix >= iy`` of a quadrant ``n``
    on a side, a cubic ``<001>``'s, unfolded to the square ``2 n - 1`` on a side."""
    iy, ix = np.triu_indices(n)
    quadrant = np.empty((*octant.shape[:-1], n, n), dtype=np.float32)
    quadrant[..., iy, ix] = octant
    quadrant[..., ix, iy] = octant
    j, i = np.mgrid[-(n - 1) : n, -(n - 1) : n]
    return quadrant[..., np.abs(j), np.abs(i)]


def _read(stored) -> Master:
    about = json.loads(str(stored["about"]))
    if "octant" in stored:
        pattern = quadrant_to_square(stored["octant"].astype(np.float32), int(stored["n"]))
        about.setdefault("symmetry", list(symmetry.CUBIC_001))
    else:
        pattern = unfold(stored["points"].astype(np.float32), int(stored["half"]), tuple(about["symmetry"]))
    return Master(
        step=float(stored["step"]),
        thickness_a=np.asarray(stored["thickness_a"], dtype=float),
        pattern=pattern,
        mean=np.asarray(stored["mean"], dtype=float),
        about=about,
    )


def read(path: Path) -> Master:
    with np.load(path) as stored:
        return _read(stored)


@lru_cache(maxsize=4)
def load(name: str = SRTIO3_001) -> Master:
    """A table shipped with the package."""
    with resources.as_file(resources.files(__package__).joinpath("data", name)) as path:
        return read(path)


def main(argv: list[str] | None = None) -> int:
    """Recompute the shipped SrTiO3 [001] table (a few CPU minutes)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ht-v", type=float, default=300e3)
    parser.add_argument("--extent", type=float, default=0.5)
    parser.add_argument("--step-deg", type=float, default=0.05)
    parser.add_argument("--beams", type=int, default=96)
    parser.add_argument("--oversample", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--thickness-nm", type=float, nargs="+", default=[30, 60, 100, 150, 220])
    args = parser.parse_args(argv)
    master = compute(
        bloch.srtio3(),
        args.ht_v,
        thickness_a=np.asarray(args.thickness_nm) * 10.0,
        extent=args.extent,
        step=math.tan(math.radians(args.step_deg)),
        n_beams=args.beams,
        oversample=args.oversample,
        workers=args.workers,
        progress=True,
    )
    save(master, args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, mean {master.mean.round(3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SRTIO3_001",
    "Master",
    "cell_of",
    "compute",
    "diffuse_per_a",
    "directions_of",
    "load",
    "main",
    "quadrant_to_square",
    "read",
    "save",
    "unfold",
]
