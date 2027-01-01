"""The beam's damage to a MoS2 monolayer on the wave path, as atoms (DESIGN §3.38).

``twin_vacancies`` decides which bottom sulfur the dose knocks out, where the vacancy lines move
and where pores open, on the grain's infinite lattice; the analytic world
(``twin_samples.MoS2Sample``) draws the result. This puts the same state into the crystal the
wave kernel images, so every detector of the wave path sees it from one model: HAADF, the
Panther's sixteen segments (and the iDPC the ``idpc`` recipe forms from them), a diffraction
exposure, and a 4D scan on the EMPAD.

The supercell is a window. The kernel images one periodic supercell (the config's
``supercell``); the specimen is one infinite grain. Each acquisition places the window on the
lattice around the field's centre, in whole cells, and fills it with the damage of the sites it
covers. So damage stays where the dose fell: a stage move brings fresh lattice into the window,
and coming back brings the old damage back, which is what low-dose work (focus beside the area,
then image a fresh one) needs. A field larger than the supercell repeats the window, as the wave
path always has.

By atoms:

- a knocked-out site loses its exit chalcogen, the one at the largest z: the kernel's slices run
  from the smallest z, so that is the surface the beam leaves by, where knock-on sputters;
- a pore's cell loses its metal and both chalcogens;
- the metal a pore piles on a cell at its edge comes back as metal atoms stacked above that
  cell's metal on the entrance side, a Mo-Mo distance apart, at most ``EDGE_METAL_ATOMS`` of
  them (the model's own, as ``twin_vacancies``' rates are);
- a contamination film's carbon is never touched.

Which dose: the twin hands this the dose that damages its wave path
(``TwinMicroscope._damaging_dose_e_a2``). A park or an exposure always counts; imaging (a scan, a
look, a 4D scan, a TEM exposure) counts only with ``dose_from_imaging``, which keeps every wave
frame taken without it unchanged. That is the one rule every damage model of the twin reads
(``twin_dose.damages``; DESIGN §3.38, "One switch for imaging damage").

Cost: a new structure is a new S-matrix, built when the next frame asks for it: 2.8 s on the
shipped 8 x 5 cell at 80 kV and f = 4, 110 s on 16 x 10 (on a laptop). The window is
rebuilt only when its atoms changed, and the spent structure is evicted from the cache. A 4D scan
and a diffraction exposure use no S-matrix, only the new potential.

What it is not: only MoS2 has fitted thresholds (``twin_damage.KNOCK_ON``), so WS2, MoSe2 and
WSe2 take no damage on either path; graphene and the perovskite take none on the wave path yet.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..physics.wave.structure import TMD, Crystal
from . import twin_damage
from .twin_samples import METRE_TO_ANGSTROM, AtomicSample
from .twin_vacancies import SulfurVacancies

#: The wave twin's dichalcogenides that take damage, and the knock-on phase each one is.
DAMAGED: dict[str, str] = {"mos2": "MoS2"}
#: The most metal atoms a pore piles on one cell at its edge, and how far apart they stack:
#: the nearest-neighbour distance of bcc molybdenum, A.
EDGE_METAL_ATOMS = 2
METAL_METAL_A = 2.73
#: How far from its layer's height an atom may sit and still be that layer's, A; the rounding a
#: column's position is keyed with, A.
_LAYER_TOL_A = 0.3
_KEY_A = 1e-3

Site = tuple[int, int]


class WaveDamage:
    """The knocked-out sulfur, the pores and the piled metal of one MoS2 grain, put into the
    atoms of the window the wave kernel images.

    The lattice's sites are ``twin_vacancies``' (the chalcogen columns, a1 = a (1, 0),
    a2 = a (-1/2, sqrt(3)/2)); a cell is a column and the metal ``a / sqrt(3)`` below it in y,
    as in the analytic world.
    """

    def __init__(self, sample: AtomicSample) -> None:
        spec = sample.spec
        tmd = TMD[spec.kind]
        self._phase = DAMAGED[spec.kind]
        self._metal_z, self._chalcogen_z = tmd.metal_z, tmd.chalcogen_z
        self._h = tmd.chalcogen_height_a
        self._a = tmd.a_a
        self._b = tmd.a_a * math.sqrt(3.0)
        self._rotation = sample.rotation_rad
        lx, ly = sample.base_crystal.cell_a
        self._cell = np.array([lx, ly])
        nx, ny = round(lx / self._a), round(ly / self._b)
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        first = np.stack([i.ravel() * self._a, j.ravel() * self._b + self._b / 3.0], axis=-1)
        #: Every chalcogen column of the perfect supercell, folded into it.
        self._columns = np.concatenate([first, first + [self._a / 2.0, self._b / 2.0]])
        self._column_of = {k: n for n, k in enumerate(self._keys(self._columns))}
        base = sample.base_crystal
        held = set(self._keys(base.positions_a[base.numbers == self._chalcogen_z, :2]))
        #: The columns the grown-in vacancies took (``with_vacancies``): absent from the base.
        self._grown = {k for k in self._column_of if k not in held}
        #: The sites the beam has damaged, on the infinite lattice.
        self.vacancies = SulfurVacancies(spec.seed, grown=self._grown_in)
        #: Where the window sits (crystal frame, A), and the site each column stands for there.
        self.origin_a: tuple[float, float] | None = None
        self._sites: list[Site] = []

    def _keys(self, xy: np.ndarray) -> list[tuple[int, int]]:
        folded = np.mod(np.asarray(xy, dtype=np.float64), self._cell)
        keys = np.rint(folded / _KEY_A).astype(np.int64)
        # a column on the cell's far edge is the one on its near edge
        span = np.rint(self._cell / _KEY_A).astype(np.int64)
        return [tuple(k) for k in np.mod(keys, span).tolist()]

    def column_xy_a(self, sites: list[Site]) -> np.ndarray:
        """Where the chalcogen columns of ``sites`` sit in the crystal frame, A, unfolded."""
        ij = np.array(sites, dtype=np.float64).reshape(-1, 2)
        x = ij[:, 0] * self._a - ij[:, 1] * self._a / 2.0
        y = self._b / 3.0 + ij[:, 1] * self._b / 2.0
        return np.stack([x, y], axis=-1)

    def sites_at(self, xy_a: np.ndarray) -> list[Site]:
        """The sites whose columns sit at ``xy_a`` (crystal frame, A, unfolded)."""
        xy = np.asarray(xy_a, dtype=np.float64).reshape(-1, 2)
        j = np.rint((xy[:, 1] - self._b / 3.0) / (self._b / 2.0))
        i = np.rint((xy[:, 0] + j * self._a / 2.0) / self._a)
        return list(zip(i.astype(int).tolist(), j.astype(int).tolist(), strict=True))

    def _grown_in(self, site: Site) -> bool:
        return self._keys(self.column_xy_a([site]))[0] in self._grown

    def _to_crystal_a(self, x_m: float, y_m: float) -> np.ndarray:
        c, s = math.cos(self._rotation), math.sin(self._rotation)
        x, y = x_m * METRE_TO_ANGSTROM, y_m * METRE_TO_ANGSTROM
        return np.array([c * x + s * y, -s * x + c * y])

    def _to_specimen_m(self, xy_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(self._rotation), math.sin(self._rotation)
        x, y = xy_a[:, 0], xy_a[:, 1]
        return (c * x - s * y) / METRE_TO_ANGSTROM, (s * x + c * y) / METRE_TO_ANGSTROM

    def bring_up(
        self,
        centre_m: tuple[float, float],
        dose_at: Callable[[np.ndarray, np.ndarray], np.ndarray],
        ht_v: float,
    ) -> None:
        """Place the window around ``centre_m`` (specimen frame, metres) and bring its sites up
        to the dose the account has put on each (``dose_at``, e/A^2), at ``ht_v``."""
        centre = self._to_crystal_a(*centre_m)
        step = np.array([self._a, self._b])
        origin = np.floor((centre - self._cell / 2.0) / step) * step
        self.origin_a = (float(origin[0]), float(origin[1]))
        # each column stands for the one site of its periodic images that lies in the window
        offset = np.mod(self._columns - origin, self._cell)
        offset[np.isclose(offset, self._cell, rtol=0.0, atol=_KEY_A)] = 0.0
        unfolded = origin + offset
        self._sites = self.sites_at(unfolded)
        x_m, y_m = self._to_specimen_m(unfolded)
        sigma_a2 = twin_damage.KNOCK_ON[self._phase].cross_section_m2(ht_v) * 1e20
        self.vacancies.advance(self._sites, dose_at(x_m, y_m), sigma_a2)

    def crystal(self, crystal: Crystal) -> Crystal:
        """``crystal`` (the window's atoms as loaded, any film included) with the window's damage:
        exit chalcogens knocked out, pores' cells emptied, piled metal added."""
        vac = self.vacancies
        knocked = np.array([s in vac.vacant for s in self._sites], dtype=bool)
        pore = np.array([s in vac.pores for s in self._sites], dtype=bool)
        piled = np.array(
            [0 if s in vac.pores else min(vac.edge_mo.get(s, 0), EDGE_METAL_ATOMS) for s in self._sites],
            dtype=np.int64,
        )
        if not (knocked.any() or pore.any() or piled.any()):
            return crystal
        z = crystal.positions_a[:, 2]
        chalcogen = (crystal.numbers == self._chalcogen_z) & (np.abs(np.abs(z) - self._h) < _LAYER_TOL_A)
        metal = (crystal.numbers == self._metal_z) & (np.abs(z) < _LAYER_TOL_A)
        anchor = crystal.positions_a[:, :2] + np.where(metal[:, None], [0.0, self._b / 3.0], 0.0)
        column = np.array(
            [self._column_of.get(k, -1) if lattice else -1
             for k, lattice in zip(self._keys(anchor), chalcogen | metal, strict=True)],
            dtype=np.int64,
        )  # fmt: skip
        ours = column >= 0
        drop = np.zeros(len(column), dtype=bool)
        drop[ours] = (chalcogen[ours] & (z[ours] > 0.0) & knocked[column[ours]]) | pore[column[ours]]
        numbers = [crystal.numbers[~drop]]
        positions = [crystal.positions_a[~drop]]
        for c in np.flatnonzero(piled):
            x, y = self._columns[c] - [0.0, self._b / 3.0]
            stack = np.arange(1, piled[c] + 1) * -METAL_METAL_A
            numbers.append(np.full(stack.size, self._metal_z))
            positions.append(np.column_stack([np.full(stack.size, x), np.full(stack.size, y), stack]))
        return Crystal(np.concatenate(numbers), np.concatenate(positions), crystal.cell_a, crystal.metadata)

    def state(self) -> dict[str, object]:
        """The window's damage and the grain's: what a truth reader or a test asks."""
        vac = self.vacancies
        here = set(self._sites)
        piled = [min(vac.edge_mo.get(s, 0), EDGE_METAL_ATOMS) for s in here if s not in vac.pores]
        return {
            "window_origin_a": self.origin_a,
            "knocked_out": sum(s in vac.vacant for s in here),
            "pore_cells": sum(s in vac.pores for s in here),
            "edge_metal": sum(piled),
            "knocked_out_total": len(vac.vacant),
            "pore_cells_total": len(vac.pores),
            "line_moves": vac.moves,
        }


__all__ = ["DAMAGED", "EDGE_METAL_ATOMS", "METAL_METAL_A", "WaveDamage"]
