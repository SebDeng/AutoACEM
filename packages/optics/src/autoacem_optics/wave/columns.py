"""Atomic columns as a focused probe sees them: the HAADF object of a crystal near a zone.

A probe focused on a crystal down a zone axis is drawn onto the atomic columns and runs along
them (channelling), and the electrons it scatters thermally to high angle, which is the HAADF
signal, come from where it is. That is why a crystal 100 nm thick shows atoms at all, when the
probe's depth of focus is 2 nm; and why the image goes when the crystal is tilted, in the
direction of the tilt first.

The probe is a sum of plane waves over the aperture. Split by the lattice, ``kappa = q + h``
with ``q`` in the first Brillouin zone, the waves of one ``q`` share one set of Bloch waves and
the waves of different ``q`` never interfere at the atoms. So for each ``q`` on a grid::

    I(R) = sum_q  a(R)^+  K(q)  a(R),        a_h(R) = A(q + h) exp(-2 pi i (q + h).R)
    K(q) = C [ (C^+ T C) o E(t) ] C^+,       E_jl = int_0^t exp((conj(l_j) + l_l) z) dz

with ``C`` and ``l_j = 2 pi i gamma_j - 2 pi q_j`` the Bloch waves and their rates
(``bloch``), ``T`` the kernel that says where the atoms are (``Z^2``, each as wide as it
vibrates), and ``A`` the aperture. The image's Fourier coefficient at ``G`` is the sum of
``K[h - G, h]`` over the pairs of beams that are both inside the aperture.

**What is kept.** Not the image but the object: each coefficient divided by the number of
pairs, which is the transfer function of an aberration-free probe. For a crystal too thin to
channel this is the atoms themselves, ``t T_G``. The twin then images that object with the
probe it has, aberrations and all, as it images everything else: incoherently. That is exact
for a thin crystal and for a perfect probe, and an approximation between (the aberrations
change how the probe couples into the columns, which is not followed).

**A tilt** moves the aperture off the zone in the crystal's axes: ``|kappa - K tau| < K alpha``.
The table is over tilts along the slab frame's ``x`` and ``y`` and over thickness.

**Any zone.** The beams are the zero-order Laue zone's, ``m G1 + n G2`` on the basis
``symmetry.plane_basis`` gives (for a cubic ``<001>``, ``G1 = a*`` and ``G2 = b*``), and the
object's coefficients are indexed ``[m, n]`` on it. The table puts the origin where the
projection keeps the most of the square's symmetry (``symmetry.plane_origin``: silicon down
``[110]`` between the two atoms of a dumbbell) and computes one tilt of each set that symmetry
relates.

Zero-order Laue zone only, the absorption of ``bloch``. Lengths in ångström.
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

#: The table the twin's SrTiO3 lamella uses: [001], 300 kV, a 30 mrad probe.
SRTIO3_001 = "columns-srtio3-001-300kv-30mrad.npz"
#: Past a table's last tilt, the further angle from its plane over which a fringe falls by e.
_FADE_RAD = 10e-3
_STATE: dict[str, object] = {}


def object_function(
    pot: bloch.Potential,
    *,
    aperture_rad: float,
    tilt_rad: tuple[float, float],
    thickness_a: np.ndarray,
    reach: int = 6,
    cells: int = 6,
    margin: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """The object's Fourier coefficients ``O[t, m + reach, n + reach]`` for one tilt, at
    ``m G1 + n G2`` (``symmetry.plane_basis``), and how many pairs of beams each rests on (the
    perfect probe's transfer, unnormalised).

    ``O[0, 0]`` is the mean signal: the density on the atoms summed through the thickness.
    ``cells`` is how finely the aperture is sampled: the probe repeats every ``cells`` cells.
    """
    b1, b2, plane = symmetry.plane_basis(pot.cell)
    dual = np.linalg.inv(plane).T  # A1, A2: the projected cell, A_i.G_j = delta_ij
    k0 = pot.k0
    radius = k0 * aperture_rad
    centre = k0 * np.asarray(tilt_rad, dtype=float)
    longest = float(np.linalg.norm(dual, axis=1).max())
    span = math.ceil((radius + margin + float(np.linalg.norm(centre))) * longest) + 1
    axis = np.arange(-span, span + 1)
    mn = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    mn = mn[np.linalg.norm(mn @ plane - centre, axis=1) < radius + margin]
    n = len(mn)
    diff = mn[:, None, :] - mn[None, :, :]  # [g, g'] -> g - g'
    hkl = diff[..., :1] * b1 + diff[..., 1:] * b2
    r = pot.reach
    if np.abs(hkl).max() > r:
        raise ValueError("the potential's table is too small for this aperture; raise g_max")
    u = pot.u[hkl[..., 0] + r, hkl[..., 1] + r, hkl[..., 2] + r]
    u_abs = pot.u_abs[hkl[..., 0] + r, hkl[..., 1] + r, hkl[..., 2] + r]
    kernel = pot.site[-hkl[..., 0] + r, -hkl[..., 1] + r, -hkl[..., 2] + r]  # T[g', g] = site[g - g']
    steps = (np.arange(cells) + 0.5) / cells - 0.5
    q = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2) @ plane
    kappa = q[:, None, :] + (mn @ plane)[None, :, :]  # (Q, N, 2)
    inside = np.linalg.norm(kappa - centre, axis=-1) < radius
    matrix = np.broadcast_to(u, (len(q), n, n)).copy()
    index = np.arange(n)
    matrix[:, index, index] = -(kappa**2).sum(axis=-1)
    eigenvalues, c = np.linalg.eigh(matrix)
    damping = np.einsum("qgj,qgj->qj", np.conj(c), u_abs @ c).real / (2.0 * k0)
    rate = 2j * math.pi * eigenvalues / (2.0 * k0) - 2.0 * math.pi * damping  # (Q, N)
    overlap = np.conj(np.transpose(c, (0, 2, 1))) @ kernel @ c  # C^+ T C
    pair = np.conj(rate)[:, :, None] + rate[:, None, :]
    keep = (np.abs(diff) <= reach).all(axis=-1)  # [h', h] -> h' - h; the coefficient at G = h - h'
    both = inside[:, :, None] & inside[:, None, :] & keep[None, :, :]
    size = 2 * reach + 1
    flat = ((-diff[..., 0] + reach) * size + (-diff[..., 1] + reach))[keep]
    out = np.zeros((len(thickness_a), size * size), dtype=np.complex128)
    count = np.zeros(size * size)
    np.add.at(count, flat, both[:, keep].sum(axis=0))
    for i, t in enumerate(np.asarray(thickness_a, dtype=float)):
        x = pair * t
        small = np.abs(x) < 1e-9
        depth = t * np.where(small, 1.0, np.expm1(np.where(small, 1.0, x)) / np.where(small, 1.0, x))
        through = c @ (overlap * depth) @ np.conj(np.transpose(c, (0, 2, 1)))  # K[h', h]
        np.add.at(out[i], flat, (through * both)[:, keep].sum(axis=0))
    seen = count > 0
    out[:, seen] /= count[seen]
    return out.reshape(len(thickness_a), size, size), count.reshape(size, size)


@dataclass(frozen=True)
class Columns:
    """A zone's object over tilt and thickness.

    ``table[ix, iy, t, m + reach, n + reach]`` is at tilt ``(tilts[ix], tilts[iy])``: where
    the beam points off the zone, radians along the slab frame's ``x`` and ``y``. ``tilts`` is
    symmetric about zero and need not be evenly spaced. ``[m, n]`` is the reflection
    ``m G1 + n G2`` (:attr:`plane_g`).
    """

    tilts: np.ndarray
    thickness_a: np.ndarray
    table: np.ndarray
    about: dict

    @property
    def reach(self) -> int:
        return (self.table.shape[-1] - 1) // 2

    @property
    def plane_g(self) -> np.ndarray:
        """``G1`` and ``G2`` as rows, 1/Å, in the slab frame's ``xy``: a cubic ``<001>``'s
        ``a*`` and ``b*`` for a table from before any zone was possible."""
        if "plane_g" in self.about:
            return np.asarray(self.about["plane_g"], dtype=float)
        a, b, _ = self.about["abc_a"]
        return np.diag([1.0 / a, 1.0 / b])

    @property
    def plane_cell_a(self) -> np.ndarray:
        """The projected cell ``A1``, ``A2`` as rows, Å: where the pattern repeats."""
        return np.linalg.inv(self.plane_g).T

    def object_at(self, tilt_rad: tuple[float, float], thickness_a: float) -> np.ndarray:
        """The object's coefficients ``O[h + reach, k + reach]`` at a tilt and a thickness,
        between the table's. Past its last tilt the columns are taken as gone: only the mean
        is left. Past its last thickness it is the last."""
        tilts, ladder = self.tilts, self.thickness_a
        edge = float(tilts[-1])
        beyond = max(abs(tilt_rad[0]), abs(tilt_rad[1])) / edge
        fx = np.interp(np.clip(tilt_rad[0], -edge, edge), tilts, np.arange(len(tilts)))
        fy = np.interp(np.clip(tilt_rad[1], -edge, edge), tilts, np.arange(len(tilts)))
        ft = np.interp(thickness_a, ladder, np.arange(len(ladder)))
        ix, iy, it = (min(int(f), m - 2) for f, m in ((fx, len(tilts)), (fy, len(tilts)), (ft, len(ladder))))
        tx, ty, tt = fx - ix, fy - iy, ft - it
        out = np.zeros(self.table.shape[-2:], dtype=np.complex128)
        for dx, wx in ((0, 1 - tx), (1, tx)):
            for dy, wy in ((0, 1 - ty), (1, ty)):
                for dt, wt in ((0, 1 - tt), (1, tt)):
                    if wx * wy * wt > 0.0:
                        out += wx * wy * wt * self.table[ix + dx, iy + dy, it + dt]
        if thickness_a < ladder[0]:
            out *= thickness_a / ladder[0]  # a thinner crystal is simply less of it
        if beyond > 1.0:
            # Past the table the beam is far off the zone. A plane's fringes hang on how far
            # the beam is from that plane, not from the zone: so each coefficient is the
            # table's edge value, less by how much further from its own plane the beam now
            # is. A tilt along a plane leaves that plane's fringes as they were.
            r = self.reach
            index = np.arange(-r, r + 1)
            h, k = np.meshgrid(index, index, indexing="ij")
            g = h[..., None] * self.plane_g[0] + k[..., None] * self.plane_g[1]
            size = np.maximum(np.linalg.norm(g, axis=-1), 1e-12)
            held = (float(np.clip(tilt_rad[0], -edge, edge)), float(np.clip(tilt_rad[1], -edge, edge)))
            now = np.abs(g[..., 0] * tilt_rad[0] + g[..., 1] * tilt_rad[1]) / size
            then = np.abs(g[..., 0] * held[0] + g[..., 1] * held[1]) / size
            out *= np.exp(-np.clip(now - then, 0.0, None) / _FADE_RAD)
        return out

    def terms(
        self, tilt_rad: tuple[float, float], thickness_a: float, floor: float = 2e-3
    ) -> list[tuple[int, int, complex]]:
        """The columns as a pattern about one, ``1 + sum c_mn exp(2 pi i (m G1 + n G2).r)``:
        the terms ``(m, n, c_mn)`` over a half plane (the rest are their conjugates), those
        above ``floor``."""
        o = self.object_at(tilt_rad, thickness_a)
        r = self.reach
        mean = o[r, r].real
        out = []
        for h in range(r + 1):
            for k in range(-r, r + 1):
                if h == 0 and k <= 0:
                    continue
                c = complex(o[r - h, r - k] / mean)  # O at -G rides on exp(+2 pi i G.r)
                if abs(c) >= floor:
                    out.append((h, k, c))
        return out


def _start(cell: bloch.Cell, ht_v: float, g_max: float) -> None:
    _STATE["pot"] = bloch.potential(cell, ht_v, g_max)


def _one(job: tuple[tuple[float, float], float, np.ndarray, int, int]) -> np.ndarray:
    tilt, aperture_rad, thickness_a, reach, cells = job
    pot = _STATE["pot"]
    assert isinstance(pot, bloch.Potential)
    return object_function(
        pot, aperture_rad=aperture_rad, tilt_rad=tilt, thickness_a=thickness_a, reach=reach, cells=cells
    )[0]


def _both_ways(ladder: tuple[float, ...] | list[float]) -> np.ndarray:
    up = np.asarray(ladder, dtype=float)
    return np.concatenate([-up[:0:-1], up])


def _unfold(octant: dict[tuple[int, int], np.ndarray], m: int) -> np.ndarray:
    """Every tilt of a grid ``-m..m`` squared from the octant ``i >= j >= 0``, by the square
    lattice's symmetry: mirrors flip an index, the diagonal mirror swaps the two. The first
    format's (2026-11-10), a cubic ``<001>``'s."""
    sample = next(iter(octant.values()))
    full = np.empty((2 * m + 1, 2 * m + 1, *sample.shape), dtype=np.complex64)
    for ix in range(-m, m + 1):
        for iy in range(-m, m + 1):
            i, j = abs(ix), abs(iy)
            o = octant[(i, j)] if i >= j else np.swapaxes(octant[(j, i)], -1, -2)
            if ix < 0:
                o = o[..., ::-1, :]
            if iy < 0:
                o = o[..., :, ::-1]
            full[ix + m, iy + m] = o
    return full


def _moves(names: tuple[str, ...], plane: np.ndarray, reach: int) -> tuple[list, np.ndarray]:
    """For each operation, where it sends each coefficient ``[m, n]`` (flat indices, from and
    to), and which coefficients the table keeps: all of the square window when every
    operation is a signed permutation of ``m`` and ``n``, otherwise the disc inside it, so
    that no operation carries a kept one out."""
    size = 2 * reach + 1
    index = np.arange(-reach, reach + 1)
    mm, nn = (v.ravel() for v in np.meshgrid(index, index, indexing="ij"))
    ops = [symmetry.in_plane_basis(symmetry.SQUARE_OPS[name], plane) for name in names]
    if any(op is None for op in ops):
        raise ValueError(f"{names} do not all map the plane's lattice onto itself")
    keep = np.ones(size * size, dtype=bool)
    if not all(np.array_equal(np.abs(op), np.abs(op).T) and np.abs(op).sum() == 2 for op in ops):
        wide = np.arange(-3 * reach, 3 * reach + 1)
        wm, wn = (v.ravel() for v in np.meshgrid(wide, wide, indexing="ij"))
        ring = np.maximum(np.abs(wm), np.abs(wn)) > reach
        cut = float(np.linalg.norm(np.column_stack([wm, wn])[ring] @ plane, axis=1).min())
        keep = np.linalg.norm(np.column_stack([mm, nn]) @ plane, axis=1) < cut - 1e-9
    moves = []
    for op in ops:
        m2, n2 = op @ np.stack([mm, nn])
        ok = keep & (np.abs(m2) <= reach) & (np.abs(n2) <= reach)
        moves.append((np.flatnonzero(ok), ((m2 + reach) * size + (n2 + reach))[ok]))
    return moves, keep


def _unfold_by(
    points: np.ndarray, values: np.ndarray, m: int, names: tuple[str, ...], plane: np.ndarray
) -> np.ndarray:
    """Every tilt of a grid ``-m..m`` squared from the tilts :func:`symmetry.representatives`
    picks, each operation turning the tilt and carrying the coefficients with it."""
    shape = values.shape[1:]  # (T, size, size)
    reach = (shape[-1] - 1) // 2
    moves, _ = _moves(names, plane, reach)
    full = np.zeros((2 * m + 1, 2 * m + 1, *shape), dtype=np.complex64)
    for (i, j), value in zip(points, values, strict=True):
        flat = value.reshape(shape[0], -1)
        for name, (src, dst) in zip(names, moves, strict=True):
            op = symmetry.SQUARE_OPS[name]
            i2, j2 = op @ np.array([i, j])
            moved = np.zeros_like(flat)
            moved[:, dst] = flat[:, src]
            full[i2 + m, j2 + m] = moved.reshape(shape)
    return full


def compute(
    cell: bloch.Cell,
    ht_v: float,
    *,
    aperture_rad: float,
    thickness_a: np.ndarray,
    tilt_ladder_rad: tuple[float, ...] = (0.0, 3e-3, 6e-3, 9e-3, 12e-3, 16e-3, 21e-3, 28e-3, 38e-3, 50e-3),
    reach: int = 6,
    cells: int = 6,
    workers: int = 4,
    progress: bool = False,
    symmetry_ops: tuple[str, ...] | None = None,
) -> Columns:
    """Compute a zone's table for ``cell`` in its zone's frame: one tilt of each set the
    projection's symmetry relates, the rest copied. Unless ``symmetry_ops`` is given, the
    origin is first moved where the projection keeps the most (``symmetry.plane_origin``)."""
    thickness_a = np.asarray(thickness_a, dtype=float)
    if tilt_ladder_rad[0] != 0.0 or list(tilt_ladder_rad) != sorted(set(tilt_ladder_rad)):
        raise ValueError("the tilts start at zero and rise")
    g_max = 2.0 * (aperture_rad / bloch.wavelength_a(ht_v) + 0.7) + 0.3
    origin = np.zeros(3)
    if symmetry_ops is None:
        origin, names = symmetry.plane_origin(bloch.potential(cell, ht_v, g_max))
        if np.any(origin):
            cell = bloch.Cell(
                abc_a=cell.abc_a,
                sites=tuple(
                    bloch.Site(s.z, tuple(float(v) for v in (np.asarray(s.xyz) - origin) % 1.0), s.b_a2, s.occ)  # type: ignore[arg-type]
                    for s in cell.sites
                ),
                lattice_a=cell.lattice_a,
                zone=cell.zone,
            )
    else:
        names = tuple(symmetry_ops)
    b1, b2, plane = symmetry.plane_basis(cell)
    steps = len(tilt_ladder_rad) - 1
    points, _ = symmetry.representatives(steps, names)
    ladder = _both_ways(tilt_ladder_rad)
    jobs = [
        ((ladder[i + steps], ladder[j + steps]), aperture_rad, thickness_a, reach, cells)
        for i, j in points
    ]
    started = time.time()
    parts: list[np.ndarray] = []
    if workers <= 1:
        _start(cell, ht_v, g_max)
        parts = [_one(job) for job in jobs]
    else:
        with get_context("spawn").Pool(workers, _start, (cell, ht_v, g_max)) as pool:
            for n, part in enumerate(pool.imap(_one, jobs)):
                parts.append(part)
                if progress and n % 5 == 0:
                    print(f"{n}/{len(jobs)} tilts, {time.time() - started:.0f} s", flush=True)
    values = np.stack(parts)
    _, keep = _moves(names, plane, reach)
    values.reshape(*values.shape[:2], -1)[:, :, ~keep] = 0.0
    about = {
        **bloch.describe(cell),
        "ht_v": ht_v,
        "aperture_rad": aperture_rad,
        "tilts_rad": list(tilt_ladder_rad),
        "cells": cells,
        "symmetry": list(names),
        "plane_hkl": [b1.tolist(), b2.tolist()],
        "plane_g": plane.tolist(),
        "origin": origin.tolist(),
    }
    return Columns(ladder, thickness_a, _unfold_by(points, values, steps, names, plane), about)


def save(columns: Columns, path: Path) -> None:
    """Write a table: one tilt of each set the symmetry relates."""
    m = (len(columns.tilts) - 1) // 2
    names = tuple(columns.about.get("symmetry", symmetry.CUBIC_001))
    points, _ = symmetry.representatives(m, names)
    kept = np.stack([columns.table[i + m, j + m] for i, j in points]).astype(np.complex64)
    about = {**columns.about, "symmetry": list(names)}
    about.setdefault("plane_g", columns.plane_g.tolist())
    np.savez_compressed(
        path, points=kept, steps=m, thickness_a=columns.thickness_a, about=json.dumps(about)
    )


def read(path: Path) -> Columns:
    with np.load(path) as stored:
        m = int(stored["steps"])
        about = json.loads(str(stored["about"]))
        tilts = _both_ways(about["tilts_rad"])
        thickness = np.asarray(stored["thickness_a"], dtype=float)
        if "octant" in stored:
            places = [(i, j) for i in range(m + 1) for j in range(i + 1)]
            octant = dict(zip(places, stored["octant"], strict=True))
            about.setdefault("symmetry", list(symmetry.CUBIC_001))
            return Columns(tilts, thickness, _unfold(octant, m), about)
        names = tuple(about["symmetry"])
        points, _ = symmetry.representatives(m, names)
        plane = np.asarray(about["plane_g"], dtype=float)
        return Columns(tilts, thickness, _unfold_by(points, stored["points"], m, names, plane), about)


@lru_cache(maxsize=4)
def load(name: str = SRTIO3_001) -> Columns:
    """A table shipped with the package."""
    with resources.as_file(resources.files(__package__).joinpath("data", name)) as path:
        return read(path)


def main(argv: list[str] | None = None) -> int:
    """Recompute the shipped SrTiO3 [001] table (a few CPU minutes)."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ht-v", type=float, default=300e3)
    parser.add_argument("--aperture-mrad", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    columns = compute(
        bloch.srtio3(),
        args.ht_v,
        aperture_rad=args.aperture_mrad * 1e-3,
        thickness_a=np.array([50.0, 100.0, 200.0, 400.0, 600.0, 900.0, 1300.0, 2000.0]),
        workers=args.workers,
        progress=True,
    )
    save(columns, args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["SRTIO3_001", "Columns", "compute", "load", "main", "object_function", "read", "save"]
