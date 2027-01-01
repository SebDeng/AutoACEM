"""How much of a beam a crystal lets through an aperture, by its orientation: bend contours.

A crystal in a TEM image is not as dark as its mass alone makes it. Where it is turned so that
a set of planes diffracts, the diffracted beams leave the direct beam, and an aperture that
stops them leaves the place dark; a bent crystal turns from place to place, so the image shows
dark lines where each set of planes is at its Bragg angle. Those are bend contours, and about a
zone axis they draw the zone's star on the specimen itself.

What passes is read off the Bloch waves (``bloch.beams``): the direct beam and every diffracted
beam whose angle from it is inside the aperture, summed as intensities (the lattice fringes
their interference would make are far below a low-magnification pixel). Thermal scattering is
taken as lost to the aperture, which is the absorption already in the waves.

Like a Kikuchi pattern this depends only on the crystal, the energy and the thickness, so it is
a table over the same gnomonic patch about the zone (``kikuchi``'s coordinates, and its use of
the zone's symmetry), for a ladder of thicknesses and of apertures. It swings with thickness over an extinction distance, so the
thickness ladder is finer than a Kikuchi table's.

A lookup gives the transmission against its average over directions: the average level is the
mass-thickness model's to say, and this is the part that turns with the crystal.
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
from .kikuchi import directions_of, quadrant_to_square, unfold
from .units import wavelength_a

#: The table the twin's SrTiO3 lamella uses.
SRTIO3_001 = "rocking-srtio3-001-300kv.npz"
_CHUNK = 400
_STATE: dict[str, object] = {}


@dataclass(frozen=True)
class Rocking:
    """``table[a, t, iy, ix]``: the share of the beam inside aperture ``a`` below thickness
    ``t``, at gnomonic ``((ix - half) * step, (iy - half) * step)`` about the zone. The last
    aperture is open."""

    step: float
    thickness_a: np.ndarray
    aperture_rad: np.ndarray
    table: np.ndarray
    mean: np.ndarray
    about: dict

    @property
    def half(self) -> int:
        return (self.table.shape[-1] - 1) // 2

    def channel(self, aperture_rad: float) -> int:
        """The widest tabulated aperture no wider than ``aperture_rad``: beams come in at
        their own angles, so between two of them nothing changes."""
        inside = np.flatnonzero(self.aperture_rad <= aperture_rad * (1.0 + 1e-9))
        return int(inside[-1]) if len(inside) else 0

    def sample(
        self, x: np.ndarray, y: np.ndarray, thickness_a: np.ndarray, aperture_rad: float
    ) -> np.ndarray:
        """Transmission against its average over directions, at gnomonic ``(x, y)`` and a
        thickness for each point. One where there is no crystal, and past the patch."""
        x, y, t = np.broadcast_arrays(
            np.asarray(x, float), np.asarray(y, float), np.asarray(thickness_a, float)
        )
        a = self.channel(aperture_rad)
        n = self.table.shape[-1]
        fx, fy = x / self.step + self.half, y / self.step + self.half
        inside = (fx >= 0.0) & (fy >= 0.0) & (fx <= n - 1) & (fy <= n - 1) & (t > 0.0)
        ix = np.clip(fx.astype(np.int64), 0, n - 2)
        iy = np.clip(fy.astype(np.int64), 0, n - 2)
        tx, ty = np.clip(fx - ix, 0.0, 1.0), np.clip(fy - iy, 0.0, 1.0)
        ladder = self.thickness_a
        # Below the first thickness the crystal fades to none: transmission one at zero.
        ft = np.interp(t, ladder, np.arange(len(ladder)))
        it = np.clip(ft.astype(np.int64), 0, len(ladder) - 2)
        tt = np.clip(ft - it, 0.0, 1.0)
        out = np.zeros(x.shape)
        for level, weight in ((it, 1.0 - tt), (it + 1, tt)):
            p = self.table[a]
            value = (
                p[level, iy, ix] * (1 - tx) * (1 - ty)
                + p[level, iy, ix + 1] * tx * (1 - ty)
                + p[level, iy + 1, ix] * (1 - tx) * ty
                + p[level, iy + 1, ix + 1] * tx * ty
            )
            out += weight * (value / self.mean[a, level] - 1.0)
        fade = np.clip(t / ladder[0], 0.0, 1.0)
        return np.where(inside, 1.0 + fade * out, 1.0)


def _start(cell: bloch.Cell, ht_v: float, g_max: float) -> None:
    _STATE["pot"] = bloch.potential(cell, ht_v, g_max)


def _chunk(job: tuple[np.ndarray, np.ndarray, np.ndarray, int]) -> np.ndarray:
    directions, thickness_a, aperture_rad, n_beams = job
    pot = _STATE["pot"]
    assert isinstance(pot, bloch.Potential)
    waves = bloch.solve(pot, directions, n_beams)
    angle = np.linalg.norm(pot.cell.g(waves.hkl), axis=-1) * wavelength_a(pot.ht_v)
    out = np.empty((len(aperture_rad), len(thickness_a), len(directions)))
    for i, t in enumerate(thickness_a):
        intensity = np.abs(bloch.beams(waves, float(t))) ** 2
        for j, a in enumerate(aperture_rad):
            out[j, i] = (intensity * (angle < a)).sum(axis=1)
    return out


def compute(
    cell: bloch.Cell,
    ht_v: float,
    *,
    thickness_a: np.ndarray,
    aperture_rad: np.ndarray,
    extent: float = 0.45,
    step: float = math.tan(math.radians(0.1)),
    n_beams: int = 64,
    g_max: float = 1.8,
    oversample: int = 2,
    workers: int = 4,
    progress: bool = False,
    symmetry_ops: tuple[str, ...] | None = None,
) -> Rocking:
    """Compute a zone's table for ``cell`` in its zone's frame; each point is the mean over its
    own cell of the grid. ``symmetry_ops`` as for ``kikuchi.compute``."""
    names = symmetry.zone_symmetry(cell, ht_v) if symmetry_ops is None else tuple(symmetry_ops)
    half = round(extent / step)
    points, _ = symmetry.representatives(half, names)
    ix, iy = points[:, 0], points[:, 1]
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    thickness_a = np.asarray(thickness_a, dtype=float)
    aperture_rad = np.asarray(aperture_rad, dtype=float)
    jobs = []
    for oy in offsets:
        for ox in offsets:
            d = directions_of((ix + ox) * step, (iy + oy) * step)
            jobs += [
                (d[i : i + _CHUNK], thickness_a, aperture_rad, n_beams) for i in range(0, len(d), _CHUNK)
            ]
    started = time.time()
    parts: list[np.ndarray] = []
    if workers <= 1:
        _start(cell, ht_v, g_max)
        parts = [_chunk(job) for job in jobs]
    else:
        with get_context("spawn").Pool(workers, _start, (cell, ht_v, g_max)) as pool:
            for i, part in enumerate(pool.imap(_chunk, jobs, chunksize=4)):
                parts.append(part)
                if progress and i % 100 == 0:
                    print(f"{i}/{len(jobs)} chunks, {time.time() - started:.0f} s", flush=True)
    values = np.concatenate(parts, axis=-1)
    values = values.reshape(len(aperture_rad), len(thickness_a), oversample**2, len(ix)).mean(axis=2)
    table = unfold(values.astype(np.float32), half, names)
    about = {
        **bloch.describe(cell),
        "ht_v": ht_v,
        "n_beams": n_beams,
        "g_max": g_max,
        "oversample": oversample,
        "symmetry": list(names),
    }
    mean = table.reshape(len(aperture_rad), len(thickness_a), -1).mean(axis=-1).astype(np.float64)
    return Rocking(step, thickness_a, aperture_rad, table, mean, about)


def save(rocking: Rocking, path: Path) -> None:
    """Write a table: one point of each set the symmetry relates, one byte a value (a share of
    the beam is 0 to 1)."""
    names = tuple(rocking.about.get("symmetry", symmetry.CUBIC_001))
    h = rocking.half
    points, _ = symmetry.representatives(h, names)
    kept = rocking.table[:, :, points[:, 1] + h, points[:, 0] + h]
    np.savez_compressed(
        path,
        points=np.round(np.clip(kept, 0.0, 1.0) * 255.0).astype(np.uint8),
        half=h,
        step=rocking.step,
        thickness_a=rocking.thickness_a,
        aperture_rad=rocking.aperture_rad,
        mean=rocking.mean,
        about=json.dumps({**rocking.about, "symmetry": list(names)}),
    )


def read(path: Path) -> Rocking:
    with np.load(path) as stored:
        about = json.loads(str(stored["about"]))
        if "octant" in stored:
            octant = stored["octant"].astype(np.float32) / 255.0
            table = quadrant_to_square(octant, int(stored["n"]))
            about.setdefault("symmetry", list(symmetry.CUBIC_001))
        else:
            values = stored["points"].astype(np.float32) / 255.0
            table = unfold(values, int(stored["half"]), tuple(about["symmetry"]))
        return Rocking(
            step=float(stored["step"]),
            thickness_a=np.asarray(stored["thickness_a"], dtype=float),
            aperture_rad=np.asarray(stored["aperture_rad"], dtype=float),
            table=table,
            mean=np.asarray(stored["mean"], dtype=float),
            about=about,
        )


@lru_cache(maxsize=4)
def load(name: str = SRTIO3_001) -> Rocking:
    """A table shipped with the package."""
    with resources.as_file(resources.files(__package__).joinpath("data", name)) as path:
        return read(path)


def main(argv: list[str] | None = None) -> int:
    """Recompute the shipped SrTiO3 [001] table (a few CPU minutes)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ht-v", type=float, default=300e3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    rocking = compute(
        bloch.srtio3(),
        args.ht_v,
        thickness_a=np.arange(20.0, 201.0, 20.0) * 10.0,
        # The direct beam alone; with 100 and 110; out to 220; everything.
        aperture_rad=np.array([3e-3, 8e-3, 16e-3, np.inf]),
        workers=args.workers,
        progress=True,
    )
    save(rocking, args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, mean {rocking.mean.round(2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["SRTIO3_001", "Rocking", "compute", "load", "main", "read", "save"]
