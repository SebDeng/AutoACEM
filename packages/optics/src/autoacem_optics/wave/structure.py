"""Atomic structures: an in-plane periodic slab and the built-in worlds.

A :class:`Crystal` is atoms in a rectangular cell that repeats in x and y;
z is the beam direction and is not periodic. Built-in builders produce the
orthogonal (rectangular) setting of the hexagonal 2-D materials so the cell
is a box: for a hexagonal lattice constant ``a`` the box is ``a × a√3`` with
two lattice points per box.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..hashing import lattice_hash

_COLUMN_TOL_A = 1e-6
#: How close to a cell edge a folded atom must be before it counts as sitting
#: on the opposite edge. The lattice patch reaches ~100 Å, so double precision
#: leaves ~1e-14 Å of drift; 1e-4 Å is four orders above that and ten thousand
#: times below any bond.
_FOLD_TOL_A = 1e-4


@dataclass(frozen=True, eq=False)
class Crystal:
    numbers: np.ndarray
    positions_a: np.ndarray
    cell_a: tuple[float, float]
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        # Copy, never alias: a frozen Crystal that shared the caller's buffer
        # could be mutated behind a structure_hash that is already a cache key.
        numbers = np.array(self.numbers, dtype=np.int64)
        positions = np.asarray(self.positions_a, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions_a must be (N, 3), got {positions.shape}")
        if numbers.shape != (positions.shape[0],):
            raise ValueError("numbers and positions_a disagree on the number of atoms")
        if numbers.size and (numbers.min() < 1 or numbers.max() > 103):
            raise ValueError("atomic numbers must be within 1..103")
        lx, ly = (float(self.cell_a[0]), float(self.cell_a[1]))
        if lx <= 0.0 or ly <= 0.0:
            raise ValueError(f"cell_a must be positive, got {self.cell_a}")
        # Fold x, y into the cell; z is not periodic.
        positions = positions.copy()
        positions[:, 0] %= lx
        positions[:, 1] %= ly
        # Frozen means frozen: the exposed arrays refuse in-place writes too.
        numbers.flags.writeable = False
        positions.flags.writeable = False
        object.__setattr__(self, "numbers", numbers)
        object.__setattr__(self, "positions_a", positions)
        object.__setattr__(self, "cell_a", (lx, ly))
        # Descriptive, never structural: a twist angle, a strain, how many
        # contamination atoms landed. It is deliberately outside structure_hash
        # and __eq__ — the wave that goes through the atoms cannot depend on a
        # note written beside them, and an S-matrix keyed on one must be
        # reusable by a caller who wrote a different one. Frozen like the
        # arrays, for the same reason — shallowly: the proxy blocks rebinding
        # a key, not mutation inside a value a caller kept a handle on.
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Crystal):
            return NotImplemented
        return (
            self.cell_a == other.cell_a
            and np.array_equal(self.numbers, other.numbers)
            and np.array_equal(self.positions_a, other.positions_a)
        )

    __hash__ = None  # type: ignore[assignment]

    @property
    def area_a2(self) -> float:
        return self.cell_a[0] * self.cell_a[1]

    @property
    def z_min_a(self) -> float:
        return float(self.positions_a[:, 2].min()) if len(self.numbers) else 0.0

    @property
    def z_max_a(self) -> float:
        return float(self.positions_a[:, 2].max()) if len(self.numbers) else 0.0

    @property
    def thickness_a(self) -> float:
        return self.z_max_a - self.z_min_a

    def translated(self, dz_a: float) -> Crystal:
        positions = self.positions_a.copy()
        positions[:, 2] += float(dz_a)
        return Crystal(self.numbers, positions, self.cell_a, self.metadata)


def _tile(
    numbers: np.ndarray,
    basis: np.ndarray,
    cell: tuple[float, float],
    repeats: tuple[int, int],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Crystal:
    nx, ny = int(repeats[0]), int(repeats[1])
    if nx < 1 or ny < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    shifts = np.array([(i * cell[0], j * cell[1], 0.0) for i in range(nx) for j in range(ny)])
    positions = (basis[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    return Crystal(
        np.tile(numbers, nx * ny), positions, (nx * cell[0], ny * cell[1]), metadata or {}
    )


@dataclass(frozen=True)
class TMDMaterial:
    """One 2H transition-metal dichalcogenide, as the orthogonal-cell builder needs it."""

    a_a: float
    chalcogen_z: int
    chalcogen_height_a: float
    metal_z: int


#: The four 2H dichalcogenides this twin builds, by their config name.
#:
#: ``a_a`` is the hexagonal lattice constant and ``chalcogen_height_a`` half the
#: chalcogen-chalcogen separation across the layer. The single-crystal
#: refinements, row by row: Bronsema, De Boer & Jellinek, Z. Anorg. Allg. Chem.
#: 540, 15 (1986) for the two Mo rows, and Schutte, De Boer & Jellinek, J. Solid
#: State Chem. 70, 207 (1987) for the two W rows -- the 1987 paper covers WS2
#: and WSe2 only, so it is not the source for MoS2 or MoSe2. Wilson & Yoffe,
#: Adv. Phys. 18, 193 (1969) tabulates all four in its survey of the layered
#: dichalcogenides and is the convenient one place to check them against.
#:
#: The heights are not tabulated in angstrom in any of those: they are derived
#: from the refined fractional z-parameter of the chalcogen site and the cell's
#: c, as ``(z_chalcogen - z_metal) * c`` -- for MoS2, 0.129 * 12.294 A = 1.59.
#: All of it is bulk 2H at room temperature; a real monolayer relaxes by a few
#: tenths of a percent, far below anything this twin measures. Not site
#: constants: nothing here describes an instrument.
TMD: dict[str, TMDMaterial] = {
    "mos2": TMDMaterial(a_a=3.160, chalcogen_z=16, chalcogen_height_a=1.59, metal_z=42),
    "ws2": TMDMaterial(a_a=3.153, chalcogen_z=16, chalcogen_height_a=1.57, metal_z=74),
    "mose2": TMDMaterial(a_a=3.290, chalcogen_z=34, chalcogen_height_a=1.67, metal_z=42),
    "wse2": TMDMaterial(a_a=3.282, chalcogen_z=34, chalcogen_height_a=1.67, metal_z=74),
}


def tmd_monolayer(
    material: str,
    repeats: tuple[int, int] = (1, 1),
    *,
    a_a: float | None = None,
    chalcogen_height_a: float | None = None,
) -> Crystal:
    """A 2H dichalcogenide monolayer down [001], orthogonal cell a × a√3.

    Metal at ``z = 0`` on one honeycomb sublattice; the chalcogen columns one
    bond length ``a/√3`` away on the other, each carrying an atom above and
    below at ``±chalcogen_height_a``. Two formula units per box, which is what
    makes the box rectangular and therefore something the periodic kernel can
    tile.

    ``a_a`` and ``chalcogen_height_a`` override the table for a strained or
    relaxed layer — the same straining :func:`twisted_bilayer` applies to the
    top layer of a heterostructure to bring it into commensurability, there on
    its own coincidence lattice. Host (numpy) code: it runs once, before
    anything reaches a device.
    """
    try:
        tmd = TMD[material]
    except KeyError:
        raise ValueError(
            f"{material!r} is not in the TMD table; known materials: {sorted(TMD)}"
        ) from None
    a = float(tmd.a_a if a_a is None else a_a)
    h = float(tmd.chalcogen_height_a if chalcogen_height_a is None else chalcogen_height_a)
    b = a * math.sqrt(3.0)
    metal = np.array([(0.0, 0.0, 0.0), (a / 2.0, b / 2.0, 0.0)])
    chalcogen_xy = np.array([(0.0, b / 3.0), (a / 2.0, b / 2.0 + b / 3.0)])
    chalcogen = np.concatenate(
        [
            np.column_stack([chalcogen_xy, np.full(2, +h)]),
            np.column_stack([chalcogen_xy, np.full(2, -h)]),
        ]
    )
    numbers = np.array([tmd.metal_z, tmd.metal_z] + [tmd.chalcogen_z] * 4)
    basis = np.concatenate([metal, chalcogen])
    return _tile(numbers, basis, (a, b), repeats)


#: The interlayer metal-to-metal spacing of a 2H dichalcogenide bilayer, in
#: angstrom -- c/2 of the bulk 2H-MoS2 cell, c = 12.294 A, from Bronsema, De
#: Boer & Jellinek (1986), the same refinement the two Mo rows of the table
#: above come from. Not Schutte et al. 1987, which is WS2 and WSe2 only. Not a
#: site constant.
_INTERLAYER_A = 6.15


def commensurate_angles(
    max_n: int = 12, *, a_a: float = 3.16
) -> list[tuple[int, int, float, float]]:
    """Every commensurate twist of two hexagonal layers, as (m, n, theta_rad, period_a).

    For coprime integers ``max_n >= m > n >= 1`` the superlattice vectors
    ``V1 = m a1 + n a2`` and ``V2 = -n a1 + (m + n) a2`` both have length
    ``a*sqrt(N)`` with ``N = m^2 + mn + n^2`` and sit at 60 degrees, so the
    coincidence lattice is hexagonal with constant ``period_a = a*sqrt(N)`` and
    holds ``N`` unit cells of each layer. The twist that brings the two layers
    onto it is ``cos theta = (m^2 + 4mn + n^2) / (2N)``, reported here over the
    full ``(0, 60)`` degrees and never folded.

    Folding it would be wrong. The metal lattice is six-fold, but the 2H basis
    is only three-fold — the chalcogen columns occupy one of the two hollow
    sites — so ``theta`` and ``60 - theta`` are two DIFFERENT bilayers: the
    R-type (parallel, near 0 degrees) and H-type (antiparallel, near 60)
    families, which is the first distinction the twisted-dichalcogenide
    literature draws. They differ in interlayer registry, not in what a HAADF
    frame shows, because only the *metal-sublattice* moire period depends on
    ``min(theta, 60 - theta)``. (5, 1) is H-type at 42.10 degrees; its R-type
    partner at 17.90 is (7, 4), a different cell with ``N = 93`` rather than 31.

    Sorted by angle, nearest first, so a caller asking for "about 6 degrees"
    reads the R rows near 6 — or the H rows near 54, if it is the antiparallel
    stack that is wanted — rather than solving anything. **An arbitrary angle is
    not available**: the twin tiles a periodic cell, so a request is served by
    the nearest row, and how far that is from the ask is the caller's to record.

    ``period_a`` is the coincidence cell, which is not in general the period a
    frame shows. EVERY twisted bilayer carries the metal-sublattice beat
    ``a / (2 sin(phi/2))``, ``phi = min(theta, 60 - theta)`` — that is the moire
    an operator sees — but the beat equals ``period_a`` only for the
    ``n = m - 1`` family, and only then does an FFT carry a satellite at the
    coincidence lattice's own {100}, ``2/(period_a*sqrt(3))``. A (5, 1) frame
    beats at 10.16 A inside a 17.59 A cell: its strongest long-period
    reflection sits at ``sqrt(3)`` times the satellite's radius, carrying 1.0 %
    of the DC amplitude, and there is nothing at the satellite itself. Ask for
    an ``n = m - 1`` cell whenever the moire period is the point. Costs at 80 kV
    with a 240 mrad band, MoS2 on MoS2: (2, 1) is 84 atoms in 8.4 x 14.5 A on
    a 160 x 256 grid, (3, 2) 228 in 13.8 x 23.9 on 240 x 432, (5, 1) 372 in
    17.6 x 30.5 on 320 x 540, (6, 5) 1092 in 30.1 x 52.2 on 540 x 960. The cell
    grows as ``1/phi^2`` towards either end of the range, and the two ends do
    NOT cost the same: the two rows of a folded pair (``theta`` and
    ``60 - theta``, one ``phi``) always differ by exactly a factor of three in
    ``N``, and near the ends the cheap one is the R row — (6, 5) at 6.01 has
    ``N = 91``, its H partner (16, 1) at 53.99 has 273. Cheapest cell within
    half a degree, measured: 6 degrees is (6, 5), 1092 atoms; 54 is (15, 1),
    2892; 3 is (10, 9), 3252; 57 is (28, 1), 9756 on a 1600 x 2700 grid, which
    is HPC work. ``period_a`` in this table is how a caller sees that cost
    coming.

    Host (numpy) code: a table, computed once.
    """
    if float(a_a) <= 0.0:
        raise ValueError(f"a_a must be positive, got {a_a}")
    rows: list[tuple[int, int, float, float]] = []
    for m in range(2, int(max_n) + 1):
        for n in range(1, m):
            if math.gcd(m, n) != 1:
                continue
            cells = m * m + m * n + n * n
            cosine = (m * m + 4 * m * n + n * n) / (2.0 * cells)
            theta = math.acos(max(-1.0, min(1.0, cosine)))
            rows.append((m, n, theta, float(a_a) * math.sqrt(cells)))
    rows.sort(key=lambda row: row[2])
    return rows


def twisted_bilayer(
    bottom: str,
    top: str,
    m: int,
    n: int,
    *,
    interlayer_a: float = _INTERLAYER_A,
    stacking: str = "AA",
    interlayer_shift_a: tuple[float, float] = (0.0, 0.0),
) -> Crystal:
    """Two dichalcogenide layers on their (m, n) coincidence cell, as one Crystal.

    ``(1, 0)`` is the untwisted bilayer on the monolayer's own ``a x a*sqrt(3)``
    cell — with ``interlayer_shift_a`` a rigid translation of the top layer,
    it is the resolution ruler: every column of the top layer sits exactly that
    vector from a column of the bottom, so a reconstruction is asked one
    question at one separation.

    The cell is the ``L x L*sqrt(3)`` rectangle holding two coincidence cells,
    exactly as :func:`tmd_monolayer`'s ``a x a*sqrt(3)`` holds two unit cells —
    the kernel tiles rectangles, and this is the rectangular setting of the
    hexagonal superlattice :func:`commensurate_angles` describes. The bottom
    layer's metal plane is ``z = 0`` and the top layer's ``z = interlayer_a``;
    each layer keeps its own chalcogen height and its own atomic numbers.

    A heterostructure is built on the **bottom** layer's lattice constant with
    the top layer strained into commensurability, and the strain lands in
    ``metadata["strain"]``: +0.22 % for MoS2/WS2, which is a real pair, and
    -3.9 % for MoS2/MoSe2, which is not — at four percent the top layer is a
    qualitative stand-in for a heterostructure, not a model of one, and no
    number read off it transfers. Poisson relaxation of the strained layer's
    chalcogen height is not modelled either.

    ``stacking`` shifts the top layer by one bond length ``a/sqrt(3)`` for
    ``"AB"`` (metal over chalcogen at the shared origin) and by nothing for
    ``"AA"`` (metal over metal). It is a rigid translation of the whole top
    layer, not the 2H polytype: the top chalcogen lands on the third,
    unoccupied hollow site rather than over the bottom metal, so ``"AB"`` here
    names a registry and not a stacking sequence anyone would index a
    diffraction pattern against. Either way the top layer is still periodic on
    the coincidence cell, which the atom count assertion below checks rather
    than assumes.

    ``metadata["twist_rad"]`` is the full ``(0, 60)`` degree angle and
    ``metadata["family"]`` is ``"R"`` below 30 degrees and ``"H"`` above; see
    :func:`commensurate_angles` for why those are not the same bilayer.

    Host (numpy) code, run once per sample.
    """
    if bottom not in TMD or top not in TMD:
        raise ValueError(
            f"twisted_bilayer needs two materials from the TMD table {sorted(TMD)}; "
            f"got {bottom!r} and {top!r}"
        )
    if stacking not in ("AA", "AB"):
        raise ValueError(f"stacking must be 'AA' or 'AB', got {stacking!r}")
    if float(interlayer_a) <= 0.0:
        raise ValueError(f"interlayer_a must be positive, got {interlayer_a}")
    m, n = int(m), int(n)
    if not m > n >= 0:
        raise ValueError(f"a commensurate twist needs m > n >= 0, got ({m}, {n})")
    shift = (float(interlayer_shift_a[0]), float(interlayer_shift_a[1]))
    if not all(math.isfinite(v) for v in shift):
        raise ValueError(f"interlayer_shift_a must be finite, got {interlayer_shift_a}")
    if math.gcd(m, n) != 1:
        raise ValueError(
            f"({m}, {n}) is not coprime, so it names the same lattice as "
            f"({m // math.gcd(m, n)}, {n // math.gcd(m, n)}) with a larger cell"
        )
    a = TMD[bottom].a_a
    strain = (a - TMD[top].a_a) / TMD[top].a_a
    cells = m * m + m * n + n * n
    period = a * math.sqrt(cells)
    cell = (period, period * math.sqrt(3.0))
    cosine = (m * m + 4 * m * n + n * n) / (2.0 * cells)
    # (1, 0) is the untwisted bilayer: the formula's 60 degrees is the same
    # lattice, but the top layer's atoms must not be turned onto the H stacking.
    theta = 0.0 if n == 0 else math.acos(max(-1.0, min(1.0, cosine)))

    a1 = np.array([a, 0.0])
    a2 = np.array([a / 2.0, a * math.sqrt(3.0) / 2.0])
    # Turn the whole picture so V1 lies along +x, which is what makes the
    # rectangle above the cell of both layers rather than of neither.
    v1 = m * a1 + n * a2
    origin_rad = -math.atan2(float(v1[1]), float(v1[0]))
    # A patch of the bottom lattice large enough that every coset of the
    # coincidence lattice appears at least once; the fold below removes the rest.
    reach = 2 * (m + n) + 3
    i, j = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1), indexing="ij")
    lattice = i.ravel()[:, None] * a1[None, :] + j.ravel()[:, None] * a2[None, :]

    def rotation(angle: float) -> np.ndarray:
        cos_t, sin_t = math.cos(angle), math.sin(angle)
        return np.array([[cos_t, -sin_t], [sin_t, cos_t]])

    bond = np.array([0.0, a / math.sqrt(3.0)])
    numbers: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    # The top layer is turned by -theta, which is what maps its own
    # (n, m) superlattice vector onto the (m, n) one the rectangle is built on.
    for material, angle, z0, shifted in (
        (bottom, origin_rad, 0.0, False),
        (top, origin_rad - theta, float(interlayer_a), stacking == "AB"),
    ):
        turn = rotation(angle)
        sites = lattice @ turn.T
        if shifted:
            sites = sites + (turn @ bond)[None, :]
        if z0 != 0.0 and shift != (0.0, 0.0):
            sites = sites + np.array(shift)[None, :]
        height = TMD[material].chalcogen_height_a
        for offset, z_levels, element in (
            (np.zeros(2), (0.0,), TMD[material].metal_z),
            (bond, (+height, -height), TMD[material].chalcogen_z),
        ):
            points = sites + (turn @ offset)[None, :]
            x = points[:, 0] % cell[0]
            y = points[:, 1] % cell[1]
            # An atom that folded to within a rounding of the far edge belongs
            # at zero, or the de-duplication below would keep it twice.
            x = np.where(x > cell[0] - _FOLD_TOL_A, 0.0, x)
            y = np.where(y > cell[1] - _FOLD_TOL_A, 0.0, y)
            _, unique = np.unique(
                np.stack([np.round(x, 4), np.round(y, 4)], axis=-1), axis=0, return_index=True
            )
            if len(unique) != 2 * cells:
                raise ValueError(
                    f"the ({m}, {n}) cell did not close: {len(unique)} distinct sites where "
                    f"{2 * cells} were expected — the twist and the rectangle disagree"
                )
            x, y = x[unique], y[unique]
            for z in z_levels:
                numbers.append(np.full(len(x), element, dtype=np.int64))
                positions.append(np.column_stack([x, y, np.full(len(x), z0 + z)]))
    return Crystal(
        np.concatenate(numbers),
        np.concatenate(positions),
        cell,
        {
            "twist_index": (m, n),
            "twist_rad": theta,
            "family": "R" if theta < math.pi / 6.0 else "H",
            "moire_cells": cells,
            "period_a": period,
            "layers": (bottom, top),
            "stacking": stacking,
            "strain": strain,
            "interlayer_a": float(interlayer_a),
            "interlayer_shift_a": shift,
        },
    )


def periodic_lattice_distortion(
    crystal: Crystal,
    *,
    amplitude_a: float,
    polarisation: str = "torsional",
    phase_rad: float = 0.0,
) -> Crystal:
    """A moiré-periodic displacement field on a commensurate bilayer's atoms.

    Photoexcitation amplifies the TORSIONAL periodic lattice distortion of a twisted TMD
    bilayer (Duncan et al., Nature 647, 619 (2025)); this is that distortion, as a knob.
    Each atom of the top layer moves by ``u(r)`` and each of the bottom layer by
    ``-u(r)``, with

        u(r) = A * sum_{i=1..3} e_i sin(2 pi q_i . r + phi)

    over the three independent first-order wavevectors of the moiré lattice —
    the hexagonal lattice of constant ``period_a`` the cell's metadata carries,
    aligned with the cell's x axis — and ``e_i`` the unit vector along ``q_i``
    (longitudinal, a breathing field) or perpendicular to it (torsional, a
    local rotation). Because a commensurate cell's moiré wavevectors ARE its
    reciprocal vectors the field is periodic with the cell, so the tiled
    specimen stays periodic and ``structure_hash`` changes because the
    coordinates did. This is a hypothesis field with a known amplitude, not a
    relaxation: nothing here minimises an energy.
    """
    if polarisation not in ("torsional", "longitudinal"):
        raise ValueError(f"polarisation is 'torsional' or 'longitudinal', got {polarisation!r}")
    amplitude = float(amplitude_a)
    if amplitude < 0.0:
        raise ValueError(f"amplitude_a must be >= 0, got {amplitude}")
    period = crystal.metadata.get("period_a")
    if period is None or crystal.metadata.get("interlayer_a") is None:
        raise ValueError(
            "a periodic lattice distortion needs a commensurate bilayer (twisted_bilayer's "
            "metadata carries period_a and interlayer_a); this crystal has neither"
        )
    if amplitude == 0.0:
        return crystal
    length = float(period)
    root3 = math.sqrt(3.0)
    wavevectors = np.array(
        [[1.0 / length, -1.0 / (length * root3)], [0.0, 2.0 / (length * root3)], [1.0 / length, 1.0 / (length * root3)]]
    )
    xy = crystal.positions_a[:, :2]
    z = crystal.positions_a[:, 2]
    displacement = np.zeros_like(xy)
    for q in wavevectors:
        unit = q / np.linalg.norm(q)
        direction = np.array([-unit[1], unit[0]]) if polarisation == "torsional" else unit
        displacement += np.sin(2.0 * math.pi * (xy @ q) + float(phase_rad))[:, None] * direction[None, :]
    displacement *= amplitude
    # Each layer is symmetric about its metal plane, so the midpoint of the
    # cell's z range is the midpoint between the two metal planes: 3 A from
    # either chalcogen plane, whatever the interlayer spacing was set to.
    top = z > 0.5 * (crystal.z_min_a + crystal.z_max_a)
    sign = np.where(top, 1.0, -1.0)[:, None]
    positions = crystal.positions_a.copy()
    positions[:, :2] += sign * displacement
    metadata = dict(crystal.metadata)
    metadata["displacement"] = {
        "amplitude_a": amplitude,
        "polarisation": polarisation,
        "phase_rad": float(phase_rad),
        "wavevectors_inv_a": wavevectors.tolist(),
    }
    return Crystal(crystal.numbers, positions, crystal.cell_a, metadata)


def mos2_monolayer(
    repeats: tuple[int, int] = (1, 1), *, a_a: float = 3.16, sulfur_height_a: float = 1.59
) -> Crystal:
    """2H-MoS2 monolayer down [001], orthogonal cell a × a√3, Mo at z = 0.

    The name the twin has used since the kernel existed, kept as one row of
    :data:`TMD`: same atoms, same order, bit for bit (tests/test_tmd_samples.py),
    because every S-matrix on disk is keyed by ``structure_hash`` and every
    analytic frame the golden hashes pin came out of these coordinates in this
    sequence.
    """
    return tmd_monolayer("mos2", repeats, a_a=a_a, chalcogen_height_a=sulfur_height_a)


def graphene(repeats: tuple[int, int] = (1, 1), *, a_a: float = 2.46) -> Crystal:
    """Graphene down [001], orthogonal cell a × a√3, four carbons, z = 0."""
    a = float(a_a)
    b = a * math.sqrt(3.0)
    basis = np.array(
        [
            (0.0, 0.0, 0.0),
            (a / 2.0, b / 2.0, 0.0),
            (0.0, b / 3.0, 0.0),
            (a / 2.0, b / 2.0 + b / 3.0, 0.0),
        ]
    )
    return _tile(np.array([6, 6, 6, 6]), basis, (a, b), repeats)


@dataclass(frozen=True)
class Perovskite:
    """One tetragonal I4/mcm halide perovskite, as the [001] slab builder needs it."""

    a_a: float
    c_a: float
    #: The equatorial halide's 8h parameter ``x`` in ``(x, x + 1/2, 0)``.
    halide_x: float
    b_z: int
    x_z: int


#: MAPbI3 in its room-temperature tetragonal phase, space group I4/mcm (No. 140),
#: which it holds between about 160 and 330 K (Whitfield et al., Sci. Rep. 6,
#: 35685 (2016)). The cell and the equatorial iodine parameter are the
#: single-crystal refinement of Stoumpos, Malliakas & Kanatzidis, Inorg. Chem.
#: 52, 9019 (2013) at 293 K: a = 8.849, c = 12.642 A, I(2) on 8h with x =
#: 0.2117. Two checkable consequences, both asserted in the tests rather than
#: assumed: every Pb-I bond is 3.16-3.17 A (apical c/4 = 3.16, equatorial
#: a*sqrt(x^2 + (1/2 - x)^2) = 3.165), and the octahedra are turned about
#: [001] by atan((1/4 - x) * sqrt(2) * a / (a / (2 sqrt 2))) = 8.7 degrees, the
#: tilt that makes the phase tetragonal rather than cubic. Nothing the
#: imaging study reads depends on the third decimal of any of them. Not a
#: site constant: it describes the specimen, not an instrument.
MAPBI3 = Perovskite(a_a=8.849, c_a=12.642, halide_x=0.2117, b_z=82, x_z=53)

#: Methylammonium as the slab builder places it: C-N 1.49 A (Weller et al.,
#: Chem. Commun. 51, 4180 (2015), the neutron refinement of the molecule in
#: MAPbI3), C-H 1.09 and N-H 1.03 A at the tetrahedral 109.5 degrees, the two
#: ends staggered. Bond lengths only; the orientation is the builder's argument.
_MA_CN_A = 1.49
_MA_CH_A = 1.09
_MA_NH_A = 1.03
_TETRAHEDRAL_RAD = math.radians(109.47)
#: The four [001] column sites of the projected I4/mcm cell, in fractions of
#: ``a``: where an operator's image shows a Pb-I column (Pb plus the apical I
#: over it), an MA column (the A-site cavity, two molecules per c) and an I
#: site (the equatorial iodine, which the octahedral tilt splits into a pair
#: ``(1/4 - x) * a * sqrt(2)`` either side of the cubic position along the
#: cell diagonal -- 0.96 A for MAPbI3 -- so one "I site" is two sub-columns).
#: The Pb-I to I distance is ``a / (2 sqrt 2)`` = 3.13 A and Pb-I to MA
#: ``a / 2`` = 4.42, the 3.1 and 4.4 A spacings Yuan et al. (Nature 647, 364
#: (2025)) read off their images.
MAPBI3_SITES_FRAC: dict[str, tuple[tuple[float, float], ...]] = {
    "PbI": ((0.0, 0.0), (0.5, 0.5)),
    "MA": ((0.5, 0.0), (0.0, 0.5)),
    "I": ((0.25, 0.25), (0.75, 0.75), (0.25, 0.75), (0.75, 0.25)),
}


def _methylammonium(
    centre: np.ndarray, axis: np.ndarray, *, hydrogens: bool
) -> tuple[list[int], list[np.ndarray]]:
    """C, N and (optionally) six H of one CH3NH3+ centred on ``centre`` along the unit ``axis``."""
    axis = axis / np.linalg.norm(axis)
    # Two perpendicular unit vectors to put the hydrogens' azimuths on.
    trial = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(axis, trial)
    v /= np.linalg.norm(v)
    w = np.cross(axis, v)
    carbon = centre - 0.5 * _MA_CN_A * axis
    nitrogen = centre + 0.5 * _MA_CN_A * axis
    numbers = [6, 7]
    positions = [carbon, nitrogen]
    if hydrogens:
        # Seen from its own atom an H sits 109.47 degrees from the C-N bond, so
        # its component away from the other end is cos(180 - 109.47) = 0.334 of
        # the bond length and its radial part sqrt(1 - 0.334^2); the two ends'
        # azimuths are offset by 60 degrees (staggered).
        away = -math.cos(_TETRAHEDRAL_RAD)
        for atom, bond, sign, azimuth0 in (
            (carbon, _MA_CH_A, -1.0, 0.0),
            (nitrogen, _MA_NH_A, +1.0, math.pi / 3.0),
        ):
            axial = bond * away
            radial = bond * math.sqrt(1.0 - away * away)
            for k in range(3):
                azimuth = azimuth0 + k * 2.0 * math.pi / 3.0
                numbers.append(1)
                positions.append(
                    atom
                    + sign * axial * axis
                    + radial * (math.cos(azimuth) * v + math.sin(azimuth) * w)
                )
    return numbers, positions


#: The one atom (or molecule) a named point defect removes from the slab, in
#: fractions of the cell: ``"I"`` one equatorial iodine of the pair at the
#: (1/4, 1/4) site, the z = 0 one; ``"Pb"`` the lead at z = 0 of the (0, 0)
#: column; ``"MA"`` the molecule at z = 1/4 of the (1/2, 0) cavity. Each is
#: one atom out of a column of 2 x thickness_uc (the I pair's own sub-column
#: holds one per cell), the smallest occupancy step Yuan et al. try to read —
#: an I site of six with five.
_DEFECT_SITES: dict[str, tuple[float, float, float]] = {
    "I": (0.2883, 0.2117, 0.0),
    "Pb": (0.0, 0.0, 0.0),
    "MA": (0.5, 0.0, 0.25),
}


def mapbi3_slab(
    repeats: tuple[int, int] = (1, 1),
    thickness_uc: int = 3,
    *,
    ma_orientation: str = "cross",
    hydrogens: bool = True,
    material: Perovskite = MAPBI3,
    defects: tuple[tuple[str, int, int], ...] = (),
) -> Crystal:
    """Tetragonal MAPbI3 down [001], ``thickness_uc`` unit cells thick, on an ``a x a`` cell.

    The I4/mcm cell with Pb at the origin: Pb on 4c ``(0, 0, 0)`` and
    ``(0, 0, 1/2)``, the apical iodine on 4a ``(0, 0, 1/4)``, the equatorial
    iodine on 8h ``(x, x + 1/2, 0)`` and its three 4/m images, everything
    repeated by the body centring ``(1/2, 1/2, 1/2)``; the methylammonium sits
    in the A-site cavities ``(1/2, 0, 1/4)`` and ``(0, 1/2, 1/4)`` and their
    centred partners. Four formula units per cell, so a 3-cell slab has the
    ``six I atoms`` per equatorial I site and the twelve-plus-twelve Pb and
    apical I per Pb-I column that Yuan et al.'s 3.8 nm model has.

    ``ma_orientation`` is the knob those authors found decides the MA
    column's contrast (their SI Figs. 31 and 37): ``"cross"`` lays each
    molecule's C-N axis in the plane, along ``a`` at ``z = 1/4`` and along
    ``b`` at ``z = 3/4`` -- the back-and-forth 90-degree alternation inside
    one column that their simulations used and that gives the LOWER MA
    contrast -- and ``"axial"`` stands every molecule along the beam, the
    upper bound. Real MAPbI3 at room temperature has the molecule tumbling
    among eight orientations (Whitfield 2016), which no still slab models;
    the two settings bracket it. ``hydrogens`` places the six H of each
    molecule, which together scatter about as much as one more carbon.

    The slab starts at a Pb plane (``z = 0``) and ends at the MA / apical-I
    plane ``c/4`` below the next Pb plane; it is ``thickness_uc * c`` thick in
    the sense that matters to a multislice, the last atom sitting at
    ``(thickness_uc - 1/4) c``. ``repeats`` tiles the ``a x a`` cell in the
    plane. ``defects`` removes one atom per entry ``(species, i, j)`` from
    cell ``(i, j)`` of the tiled slab (:data:`_DEFECT_SITES`): the smallest
    occupancy change a column can have, which is what a single-defect
    visibility is measured against. The supercell is periodic, so a defect
    repeats with it; the scan field that reads it should hold about one
    period. Host (numpy) code, run once per sample.
    """
    if ma_orientation not in ("cross", "axial"):
        raise ValueError(f"ma_orientation is 'cross' or 'axial', got {ma_orientation!r}")
    n_uc = int(thickness_uc)
    if n_uc < 1:
        raise ValueError(f"thickness_uc must be >= 1 unit cell, got {thickness_uc}")
    a, c, x = float(material.a_a), float(material.c_a), float(material.halide_x)
    if not 0.0 < x < 0.5:
        raise ValueError(f"the halide 8h parameter must be within (0, 1/2), got {x}")
    numbers: list[int] = []
    positions: list[np.ndarray] = []

    def put(z: int, fx: float, fy: float, fz: float) -> None:
        numbers.append(z)
        positions.append(np.array([(fx % 1.0) * a, (fy % 1.0) * a, fz * c]))

    equatorial = ((x, x + 0.5), (-x, -x + 0.5), (-x + 0.5, x), (x + 0.5, -x))
    for k in range(n_uc):
        # The two Pb-I columns of the cell hold the same atoms at the same
        # heights -- 4c is (0, 0, 0) and (0, 0, 1/2), and the body centring
        # puts (1/2, 1/2, 1/2) and (1/2, 1/2, 0) beside them; likewise 4a.
        for cx, cy in ((0.0, 0.0), (0.5, 0.5)):
            put(material.b_z, cx, cy, k)
            put(material.b_z, cx, cy, k + 0.5)
            put(material.x_z, cx, cy, k + 0.25)
            put(material.x_z, cx, cy, k + 0.75)
        # The equatorial iodine: the 8h quartet in the z = 0 plane and its
        # body-centred image, shifted by (1/2, 1/2), in the z = 1/2 plane.
        for cx, cy, cz in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
            for ex, ey in equatorial:
                put(material.x_z, cx + ex, cy + ey, k + cz)
        # The A-site cavities: (1/2, 0, 1/4) and (0, 1/2, 1/4) plus their
        # centred partners (0, 1/2, 3/4) and (1/2, 0, 3/4).
        for fx, fy, fz, along_a in (
            (0.5, 0.0, 0.25, True),
            (0.0, 0.5, 0.25, False),
            (0.0, 0.5, 0.75, True),
            (0.5, 0.0, 0.75, False),
        ):
            centre = np.array([fx * a, fy * a, (k + fz) * c])
            if ma_orientation == "axial":
                axis = np.array([0.0, 0.0, 1.0])
            else:
                axis = np.array([1.0, 0.0, 0.0]) if along_a else np.array([0.0, 1.0, 0.0])
            ma_numbers, ma_positions = _methylammonium(centre, axis, hydrogens=hydrogens)
            numbers.extend(ma_numbers)
            positions.extend(ma_positions)
    basis = np.vstack(positions)
    crystal = _tile(np.array(numbers, dtype=np.int64), basis, (a, a), repeats)
    removed: list[dict[str, Any]] = []
    if defects:
        keep = np.ones(len(crystal.numbers), dtype=bool)
        for species, i, j in defects:
            if species not in _DEFECT_SITES:
                raise ValueError(
                    f"a point defect is one of {sorted(_DEFECT_SITES)}, got {species!r}"
                )
            i, j = int(i), int(j)
            if not (0 <= i < int(repeats[0]) and 0 <= j < int(repeats[1])):
                raise ValueError(f"defect cell ({i}, {j}) is outside the {repeats} tiling")
            fx, fy, fz = _DEFECT_SITES[species]
            target = np.array([(fx + i) * a, (fy + j) * a, fz * c])
            # Minimum-image distance in the plane: the tiling folded every atom
            # into the supercell, so a molecule on a cell edge has atoms on both sides.
            delta = crystal.positions_a - target
            for axis, length in enumerate(crystal.cell_a):
                delta[:, axis] = (delta[:, axis] + length / 2.0) % length - length / 2.0
            distance = np.linalg.norm(delta, axis=1)
            if species == "MA":
                # The whole molecule: every atom within a bond of the cavity's C-N midpoint.
                hit = np.flatnonzero((distance < 1.6) & np.isin(crystal.numbers, (1, 6, 7)))
            else:
                hit = np.flatnonzero(distance < 1e-6)
            if hit.size == 0 or (species != "MA" and hit.size != 1):
                raise ValueError(f"no atom at the {species} defect site of cell ({i}, {j})")
            keep[hit] = False
            removed.append(
                {"species": species, "cell": (i, j), "position_a": target.tolist(), "atoms": int(hit.size)}
            )
        crystal = Crystal(crystal.numbers[keep], crystal.positions_a[keep], crystal.cell_a)
    metadata = {
        "material": "mapbi3",
        "phase": "tetragonal I4/mcm",
        "a_a": a,
        "c_a": c,
        "halide_x": x,
        "thickness_uc": n_uc,
        "ma_orientation": ma_orientation,
        "hydrogens": bool(hydrogens),
        "sites_frac": {name: [list(p) for p in points] for name, points in MAPBI3_SITES_FRAC.items()},
        "repeats": (int(repeats[0]), int(repeats[1])),
        "defects": removed,
    }
    return Crystal(crystal.numbers, crystal.positions_a, crystal.cell_a, metadata)


def with_vacancies(
    crystal: Crystal, fraction: float, seed: int, *, element: int = 16, hash_octave: int = 7
) -> Crystal:
    """Remove whole columns of ``element`` with probability ``fraction``.

    Deterministic in the column's integer position (x, y in units of 1e-3 Å)
    and the seed, through the same lattice hash — and, by default, the same
    octave 7 — the analytic MoS2 world draws its sulphur vacancies with, so
    a seed names one fixed vacancy pattern here as it does there. The two
    worlds do not share a lattice indexing (the analytic one hashes cell
    indices of its own rotated grain), so they are not column-for-column
    identical; what they share is the draw, not the pattern.
    """
    fraction = float(fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be within [0, 1], got {fraction}")
    if fraction == 0.0 or not len(crystal.numbers):
        return crystal
    is_target = crystal.numbers == int(element)
    xy = np.round(crystal.positions_a[:, :2] / _COLUMN_TOL_A).astype(np.int64)
    # One hash per distinct column: integer keys from the rounded coordinates.
    ix = np.rint(crystal.positions_a[:, 0] * 1e3).astype(np.int64)
    iy = np.rint(crystal.positions_a[:, 1] * 1e3).astype(np.int64)
    draw = lattice_hash(ix, iy, hash_octave, float(seed))
    remove = is_target & (draw < fraction)
    # Whole columns: every target atom sharing a column with a removed one goes.
    removed_columns = {tuple(k) for k in xy[remove].tolist()}
    keep = np.array(
        [
            not (t and tuple(k) in removed_columns)
            for t, k in zip(is_target, xy.tolist(), strict=True)
        ]
    )
    return Crystal(
        crystal.numbers[keep], crystal.positions_a[keep], crystal.cell_a, crystal.metadata
    )


#: The coarsest the contamination field is ever sampled, in angstrom. The
#: nominal pitch is ``patch_a / 4``, but a 20 A
#: patch would then be four pixels across, and the atoms are placed by pixel;
#: 2 A keeps a patch ten pixels wide and a 25 A cell under 200 pixels.
_FIELD_PITCH_MAX_A = 2.0
#: Candidates drawn per atom actually wanted, in one pass. A candidate is kept
#: with a probability equal to its pixel's thickness over the field's peak, so
#: a film whose peak is ten times its mean spends nine tenths of the pool
#: before the exclusion test sees anything: the usable pool is
#: ``_POISSON_OVERSAMPLE * mean / peak`` candidates per atom, not
#: ``_POISSON_OVERSAMPLE``. The variable that strains it is therefore COVERAGE,
#: which sets the peak-to-mean, and not thickness. Over 27 fixtures (coverage
#: 0.25/0.6/1.0 x 4/8/12 A mean x the 3 x 2, 6 x 4 and 8 x 5 cells, 10 A patch,
#: seed 11) 16 fills 22 and 32 fills all 27, and it is
#: the cheaper of the two — 55 ms against 69 ms for the sweep, because the loop
#: stops at the target and a pool that reaches it is never walked to the end.
#: All five shortfalls at 16 are 25 % coverage rows and none is a 60 % or a
#: full one: 39/42 and 119/126 on 6 x 4, 69/70, 126/140 and 208/210 on 8 x 5.
#: Asking for more carbon than the exclusion can hold is a different matter,
#: which no pool size fixes (:func:`_poisson_disc_slab`), so the count placed
#: and the count wanted both come back either way.
_POISSON_OVERSAMPLE = 32
#: How the bottom face's seed is derived from the top's, so the two films of a
#: ``side="both"`` sample are independent rather than mirror images.
_BOTTOM_SEED_OFFSET = 1_000_003


def _face_seed(seed: int, face: str) -> int:
    return int(seed) if face == "top" else int(seed) + _BOTTOM_SEED_OFFSET


def _face_stream(seed: int, index: int) -> np.random.Generator:
    """One of a face's two independent generators: 0 the field, 1 the sampler.

    ``SeedSequence.spawn`` rather than one stream feeding both, and rather than
    two ``default_rng(seed)`` built from the same integer — that second form is
    the trap, because it hands the field and the sampler the *same* numbers and
    a shift in one consumer's draw count silently re-correlates them. Spawned
    children are independent by construction, so a change to how many values
    the sampler draws cannot move the film's shape.
    """
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(2)[index])


def contamination_field(
    cell_a: tuple[float, float],
    *,
    thickness_a: float,
    coverage: float,
    patch_a: float,
    seed: int,
) -> np.ndarray:
    """Local a-C thickness in angstrom over one cell: (ny, nx), zero where bare.

    White noise filtered to a correlation length ``patch_a`` **in the FFT**, so
    the field is exactly periodic and a tiled cell has no seam; standardised;
    then thresholded at the quantile that leaves ``coverage`` of the area
    covered. Within the mask the thickness follows the field, so edges are thin
    and centres thick and ``thickness_a`` is the **mask's mean**, not its peak.
    The peak runs 2-3 times the mean, and the multislice slices the peak — a
    1 nm mean is about thirty 1 A slices, not ten.

    Host (numpy) code; deterministic in ``seed`` and the cell.
    """
    lx, ly = float(cell_a[0]), float(cell_a[1])
    coverage = float(coverage)
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"coverage must be within [0, 1], got {coverage}")
    if float(patch_a) <= 0.0:
        raise ValueError(f"patch_a must be positive, got {patch_a}")
    pitch = min(float(patch_a) / 4.0, _FIELD_PITCH_MAX_A)
    nx = max(4, round(lx / pitch))
    ny = max(4, round(ly / pitch))
    if coverage == 0.0 or float(thickness_a) <= 0.0:
        return np.zeros((ny, nx), dtype=np.float64)
    rng = _face_stream(seed, 0)
    white = rng.standard_normal((ny, nx))
    kx = np.fft.fftfreq(nx, d=lx / nx)
    ky = np.fft.fftfreq(ny, d=ly / ny)
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    sigma = float(patch_a) / 2.0
    field = np.fft.ifft2(np.fft.fft2(white) * np.exp(-2.0 * np.pi**2 * sigma**2 * k2)).real
    spread = float(field.std())
    field = (field - field.mean()) / (spread if spread > 0.0 else 1.0)
    if coverage >= 1.0:
        # Full coverage covers the thinnest pixel too. Thresholding at the
        # quantile would put it exactly at the field's minimum, leaving that
        # one pixel at zero thickness and a caller reading ``field > 0`` a
        # coverage of (N - 1) / N. The threshold drops one empirical step
        # below the minimum instead, so the thinnest pixel is as thick as the
        # gap to its neighbour in the sorted field and nothing is bare.
        ordered = np.sort(field, axis=None)
        threshold = ordered[0] - (ordered[1] - ordered[0])
    else:
        threshold = np.quantile(field, 1.0 - coverage)
    excess = np.clip(field - threshold, 0.0, None)
    covered = excess > 0.0
    if not covered.any():
        return np.zeros((ny, nx), dtype=np.float64)
    return excess * (float(thickness_a) / float(excess[covered].mean()))


def contamination_fields(
    cell_a: tuple[float, float],
    *,
    thickness_a: float,
    coverage: float,
    patch_a: float,
    seed: int,
    side: str = "top",
) -> dict[str, np.ndarray]:
    """One :func:`contamination_field` per contaminated face, keyed "top"/"bottom"."""
    if side not in ("top", "bottom", "both"):
        raise ValueError(f"side must be 'top', 'bottom' or 'both', got {side!r}")
    faces = ("top", "bottom") if side == "both" else (side,)
    return {
        face: contamination_field(
            cell_a,
            thickness_a=thickness_a,
            coverage=coverage,
            patch_a=patch_a,
            seed=_face_seed(seed, face),
        )
        for face in faces
    }


def _poisson_disc_slab(
    thickness_field_a: np.ndarray,
    cell_a: tuple[float, float],
    *,
    z0_a: float,
    sign: float,
    density_per_a3: float,
    min_distance_a: float,
    seed: int,
    previous_field_a: np.ndarray | None = None,
    existing_a: np.ndarray | None = None,
    rebuild_index: int = 0,
) -> tuple[np.ndarray, int]:
    """(K, 3) NEW atom positions in the slab, and the K the whole film wants.

    A seeded rejection sampler on the field's own grid, one pass: a fixed pool
    of ``_POISSON_OVERSAMPLE`` candidates per wanted atom, each drawn in a
    pixel with probability proportional to that pixel's thickness (so the
    areal density follows the film) and at a uniform height within it (so the
    volumetric density is uniform), then accepted if it clears every accepted
    atom by ``min_distance_a``. Neighbours come from a dictionary of
    ``min_distance_a``-sized bins, so each test looks at 27 of them, and x and
    y use the minimum image because the cell is periodic — the film has to
    tile as cleanly as the lattice under it.

    Placing what fits is the contract: one pass over a finite pool, and both
    the count placed and the count asked for come back so a caller can record
    a shortfall rather than be surprised by it. A shortfall is one of two
    things, and they are not the same fault. Either the pool ran out, which
    ``_POISSON_OVERSAMPLE`` fixes; or the film is genuinely saturated, which no
    pool size fixes. The saturating density is the RANDOM SEQUENTIAL ADSORPTION
    limit and not close packing — one pass, no relaxation, an atom never moves
    once placed — so for a 1.4 A exclusion it is bulk 3-D RSA's volume fraction
    of about 0.384, i.e. 0.267 per A^3, and NOT the 0.45 per A^3 of random
    close packing. Measured on a 12 A fully covered slab: asking 0.45 per A^3 places 0.2325 at the
    shipped pool and climbs to 0.2713 at a pool twelve times larger, converging on the RSA
    number from below. The 0.10 per A^3 default is 37 % of that limit, so
    nothing built by :func:`contaminate` at its defaults is ever
    packing-limited.

    **Growth.** With ``previous_field_a`` and ``existing_a``
    the slab is not re-drawn, it is THICKENED: the atoms already there are
    kept exactly where they are, and candidates are drawn only in the delta
    volume between the previous per-pixel thickness and the new one, at a
    uniform height inside it. That matters because the amorphous speckle IS
    the landmark a drift measurement or a Ronchigram-based aberration fit
    registers on. Re-drawing moves every atom — the pool is
    ``_POISSON_OVERSAMPLE * target`` candidates, so a larger target shifts the
    whole stream, and 1 of 346 carbons survived within 0.1 A across one 0.5 A
    rebuild step — which would put a fresh random
    speckle under a recipe that had just measured the old one. The exclusion
    test sees the kept atoms as well as the new, so the film stays a valid
    packing. The delta draw is seeded from
    ``SeedSequence([seed, rebuild_index])``, so a burn sequence is
    deterministic and each step is independent of the last. The field never
    decreases under dose, so a kept atom is always still inside its slab;
    ``previous_field_a`` is clipped to the new field in case a caller hands
    down a thinner one.

    Without those two arguments this is exactly the sampler it always was,
    down to the order it draws in — a first build is bit-for-bit unchanged.
    """
    lx, ly = float(cell_a[0]), float(cell_a[1])
    ny, nx = thickness_field_a.shape
    pixel_x, pixel_y = lx / nx, ly / ny
    volume = float(thickness_field_a.sum()) * pixel_x * pixel_y
    wanted = round(float(density_per_a3) * volume)
    if previous_field_a is None:
        # A first build: the whole slab is the delta, and the sampler's own
        # stream draws it, in the order it always drew in.
        floor = None
        grown = thickness_field_a
        target = wanted
        rng = _face_stream(seed, 1)
    else:
        floor = np.minimum(np.asarray(previous_field_a, dtype=np.float64), thickness_field_a)
        grown = thickness_field_a - floor
        target = round(float(density_per_a3) * (float(grown.sum()) * pixel_x * pixel_y))
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(rebuild_index)]))
    if target <= 0:
        return np.zeros((0, 3), dtype=np.float64), wanted
    drawn = _POISSON_OVERSAMPLE * target
    ix = rng.integers(0, nx, drawn)
    iy = rng.integers(0, ny, drawn)
    peak = float(grown.max())
    keep = rng.random(drawn) * peak < grown[iy, ix]
    ix, iy = ix[keep], iy[keep]
    heights = grown[iy, ix]
    count = len(ix)
    xs = (ix + rng.random(count)) * pixel_x
    ys = (iy + rng.random(count)) * pixel_y
    if floor is None:
        zs = float(z0_a) + float(sign) * rng.random(count) * heights
    else:
        zs = float(z0_a) + float(sign) * (floor[iy, ix] + rng.random(count) * heights)

    step = float(min_distance_a)
    bins_x, bins_y = max(1, int(lx // step)), max(1, int(ly // step))
    bin_lx, bin_ly = lx / bins_x, ly / bins_y
    bins: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    accepted: list[tuple[float, float, float]] = []
    limit = step * step
    if existing_a is not None:
        # The kept atoms are not candidates, they are neighbours: they seed the
        # bins so the delta draw cannot land on top of them, and they are
        # re-attached by the caller rather than returned here.
        for old_x, old_y, old_z in np.asarray(existing_a, dtype=np.float64).reshape(-1, 3):
            held = (float(old_x) % lx, float(old_y) % ly, float(old_z))
            key = (
                int(held[0] // bin_lx) % bins_x,
                int(held[1] // bin_ly) % bins_y,
                int(held[2] // step),
            )
            bins.setdefault(key, []).append(held)
    for x, y, z in zip(xs, ys, zs, strict=True):
        bx, by, bz = int(x // bin_lx) % bins_x, int(y // bin_ly) % bins_y, int(z // step)
        clear = True
        for dbx in (-1, 0, 1):
            for dby in (-1, 0, 1):
                for dbz in (-1, 0, 1):
                    key = ((bx + dbx) % bins_x, (by + dby) % bins_y, bz + dbz)
                    for ox, oy, oz in bins.get(key, ()):
                        dx = abs(x - ox)
                        dx = min(dx, lx - dx)
                        dy = abs(y - oy)
                        dy = min(dy, ly - dy)
                        dz = z - oz
                        if dx * dx + dy * dy + dz * dz < limit:
                            clear = False
                            break
                    if not clear:
                        break
                if not clear:
                    break
            if not clear:
                break
        if clear:
            accepted.append((float(x), float(y), float(z)))
            bins.setdefault((bx, by, bz), []).append((float(x), float(y), float(z)))
            if len(accepted) >= target:
                break
    return np.array(accepted, dtype=np.float64).reshape(-1, 3), wanted


def place_contamination(
    crystal: Crystal,
    fields_a: Mapping[str, np.ndarray],
    *,
    seed: int,
    density_per_a3: float = 0.10,
    gap_a: float = 3.3,
    min_distance_a: float = 1.4,
    existing_a: np.ndarray | None = None,
    previous_fields_a: Mapping[str, np.ndarray] | None = None,
    rebuild_index: int = 0,
) -> Crystal:
    """Carbon into the slabs the per-face thickness fields describe.

    The slab on the top face runs from ``z_max + gap_a`` upward by the local
    thickness, and the bottom face's mirrors it downward — with the gap floored
    at ``min_distance_a``, so a carbon can never approach a lattice atom closer
    than two carbons are allowed to approach each other. Separated from
    :func:`contaminate` because the growth path re-reads a map
    that has moved under the beam into atoms through exactly this function, so
    a rebuilt sample and a freshly built one come out of the same code.

    ``existing_a`` is the film that is already there — an (N, 3) array of
    carbon positions from the previous build — and ``previous_fields_a`` the
    thickness fields it was placed for. Given both, the film THICKENS: every
    one of those atoms comes back at exactly the coordinates it had, and only
    the delta volume is sampled (:func:`_poisson_disc_slab`). They are a pair,
    because keeping atoms without knowing which volume they already fill would
    double-count it, and one without the other is refused. Which face an
    existing atom belongs to is read off its z: above the lattice is the top
    film, below it the bottom one. Neither argument is what a first build
    passes, and without them nothing here changes.
    """
    if (existing_a is None) != (previous_fields_a is None):
        raise ValueError(
            "existing_a and previous_fields_a are a pair: the atoms already placed "
            "and the thickness they were placed for. Pass both, or neither."
        )
    numbers = [np.asarray(crystal.numbers, dtype=np.int64)]
    positions = [np.asarray(crystal.positions_a, dtype=np.float64)]
    placed = wanted = 0
    thicknesses: list[float] = []
    held = (
        np.zeros((0, 3), dtype=np.float64)
        if existing_a is None
        else np.asarray(existing_a, dtype=np.float64).reshape(-1, 3)
    )
    for face in sorted(fields_a):
        if face not in ("top", "bottom"):
            raise ValueError(f"a contaminated face is 'top' or 'bottom', got {face!r}")
        field = np.asarray(fields_a[face], dtype=np.float64)
        sign = 1.0 if face == "top" else -1.0
        surface = crystal.z_max_a if face == "top" else crystal.z_min_a
        # The film keeps its distance from the lattice as strictly as its own
        # atoms keep it from each other: a gap below ``min_distance_a`` would
        # let a carbon sit closer to a surface chalcogen than any two carbons
        # ever sit, which no exclusion in this sampler would catch — it only
        # sees the atoms it places.
        gap = max(float(gap_a), float(min_distance_a))
        kept = None
        previous = None
        if previous_fields_a is not None:
            on_this_face = (
                held[:, 2] > crystal.z_max_a if face == "top" else held[:, 2] < crystal.z_min_a
            )
            kept = held[on_this_face]
            previous = np.asarray(
                previous_fields_a.get(face, np.zeros_like(field)), dtype=np.float64
            )
        atoms, target = _poisson_disc_slab(
            field,
            crystal.cell_a,
            z0_a=surface + sign * gap,
            sign=sign,
            density_per_a3=density_per_a3,
            min_distance_a=min_distance_a,
            seed=_face_seed(seed, face),
            previous_field_a=previous,
            existing_a=kept,
            rebuild_index=rebuild_index,
        )
        wanted += target
        covered = field > 0.0
        thicknesses.append(float(field[covered].mean()) if covered.any() else 0.0)
        # Kept atoms first, then the new ones, so a face's film only ever grows
        # at its tail and a caller can compare this build against the last one
        # row by row.
        for block in (kept, atoms):
            if block is not None and len(block):
                placed += len(block)
                numbers.append(np.full(len(block), 6, dtype=np.int64))
                positions.append(block)
    metadata = dict(crystal.metadata)
    metadata["contamination"] = {
        "atoms": int(placed),
        "target": int(wanted),
        "faces": tuple(sorted(fields_a)),
        "mean_thickness_a": float(np.mean(thicknesses)) if thicknesses else 0.0,
    }
    return Crystal(np.concatenate(numbers), np.concatenate(positions), crystal.cell_a, metadata)


def contaminate(
    crystal: Crystal,
    *,
    thickness_a: float,
    coverage: float,
    patch_a: float,
    seed: int,
    side: str = "top",
    density_per_a3: float = 0.10,
    gap_a: float = 3.3,
    min_distance_a: float = 1.4,
) -> Crystal:
    """Amorphous carbon on a sample's faces — atoms, not a brightness field.

    Contamination is on every real grid, and it has to be atoms so that every
    signal sees it through the same multislice: a haze in HAADF, strong in the
    bright-field rings, and the amorphous speckle a Ronchigram-based
    aberration measurement is built on.

    ``coverage`` is the fraction of the cell the film covers and
    ``thickness_a`` its mean thickness **where it covers**;
    ``density_per_a3`` defaults to 0.10 per cubic angstrom, which is 2 g/cm^3
    carbon — 1 nm of it is 100 atoms per square nanometre, 2.6 graphene layers'
    worth. The film starts ``gap_a`` above the surface (a van der Waals gap,
    not a bond) and no two atoms come closer than ``min_distance_a``. That
    minimum distance is the whole structural model: this is not a realistic
    amorphous carbon network and no radial distribution function read off it
    means anything. A ``gap_a`` below
    ``min_distance_a`` is raised to it, because the exclusion test only sees
    the carbons it places and would not notice one landing on a chalcogen.

    ``coverage = 0`` returns the crystal itself, so every sample built before
    this existed is untouched down to its cache key. Host (numpy) code.
    """
    if float(coverage) <= 0.0 or float(thickness_a) <= 0.0:
        return crystal
    return place_contamination(
        crystal,
        contamination_fields(
            crystal.cell_a,
            thickness_a=thickness_a,
            coverage=coverage,
            patch_a=patch_a,
            seed=seed,
            side=side,
        ),
        seed=seed,
        density_per_a3=density_per_a3,
        gap_a=gap_a,
        min_distance_a=min_distance_a,
    )


def structure_hash(crystal: Crystal) -> str:
    """A stable 16-hex-digit identity for cache keys.

    Atoms, positions and cell only. ``Crystal.metadata`` is deliberately absent:
    it describes the structure rather than being it, and an S-matrix built for
    these atoms is valid whatever note was written beside them.
    """
    h = hashlib.sha256()
    h.update(np.asarray(crystal.numbers, dtype=np.int64).tobytes())
    h.update(np.round(crystal.positions_a, 6).astype(np.float64).tobytes())
    h.update(np.array(crystal.cell_a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


__all__ = [
    "MAPBI3",
    "MAPBI3_SITES_FRAC",
    "TMD",
    "Crystal",
    "Perovskite",
    "TMDMaterial",
    "commensurate_angles",
    "contaminate",
    "contamination_field",
    "contamination_fields",
    "graphene",
    "mapbi3_slab",
    "mos2_monolayer",
    "periodic_lattice_distortion",
    "place_contamination",
    "structure_hash",
    "tmd_monolayer",
    "twisted_bilayer",
    "with_vacancies",
]
