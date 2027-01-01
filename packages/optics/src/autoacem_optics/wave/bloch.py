"""Bloch waves in a perfect crystal: what a fast electron does along any direction.

A plane wave entering a crystal along ``k`` becomes a sum of Bloch waves, each a set of
diffracted beams ``g`` travelling together with its own wave vector along the surface normal::

    psi(r, z) = sum_j alpha_j exp(2 pi i gamma_j z - 2 pi q_j z) sum_g C_gj exp(2 pi i (k + g).r)

    2 K s_g C_g + sum_h U_(g-h) C_h = 2 k_n gamma C_g        (the dynamical matrix, Hermitian)
    2 K s_g = -(2 k.g + g^2),    alpha_j = conj(C_0j),    q_j = <j| U' |j> / (2 k_n)

``U_g = gamma_rel F_g / (pi Omega)`` is the crystal potential's Fourier coefficient (1/Å^2) with
the Debye-Waller factor of each atom, ``U'`` the absorptive potential of thermal diffuse
scattering, taken to first order (it damps each Bloch wave and does not mix them), and ``k_n``
the wave vector's part along the surface normal.

Three things are read off the same solution:

* **the beams' amplitudes** below a slab, ``phi_g(t)``: the bright-field rocking curve and so a
  bend contour (:func:`beams`);
* **the electron density on the atoms**, averaged through the depth (:func:`channelling`). By
  reciprocity this is also how likely an electron scattered thermally at an atom is to leave
  the crystal along ``-k``, which is a Kikuchi pattern (``wave/kikuchi.py``);
* the Bloch waves themselves (:func:`solve`).

**Beams.** For every direction the ``n_beams`` reflections that matter most are taken from all
``hkl`` out to ``g_max``, in three dimensions, by ``|2 K s_g| / |U_g|``: near Bragg and strong
first. So reflections of higher Laue zones and of other zones come in where the direction asks
for them, and nothing is tied to one zone axis. A reflection whose potential is zero is left
out, unless ``solve`` is given a ``floor``: then every point of the crystal's own lattice is a
candidate (``Cell.on_lattice``: silicon's 002 is one, its 100 is not), so a reflection absent
only by its structure factor fills by double diffraction, as in a selected-area pattern.
Exactly on a zone, or in a mirror of it, equivalent reflections rank alike, and a cut at
``n_beams`` can keep some of a shell and drop the rest, which breaks the zone's symmetry
(SrTiO3 [001] at 64 beams with a floor: one {200} spot 2.8 times another at 150 nm). With
``whole_shells`` the cut never splits a shell: each direction keeps every reflection that ranks
with its last one, and a batch whose directions keep different numbers carries the extra slots
as free waves nothing feeds. The tables keep the plain cut, so the kept tables stay what they
were computed as.

**Absorption.** ``U'`` is the Einstein model's (Hall & Hirsch 1965; Bird & King 1990): atoms
vibrate independently with their Debye-Waller ``B``, and ::

    f'(g) = (lambda gamma_rel / 2) int f(|q|) f(|q - g|) [exp(-B g^2 / 4) - exp(-B (q^2 + |q - g|^2) / 4)] d^2 q

with ``f`` the Born scattering factor (Lobato & Van Dyck). Checked on silicon at 100 kV, whose
mean absorption length this gives as a few hundred nanometres, as measured.

**Any cell, down any zone.** A cell is written in the frame the slab is solved in, ``z`` the
surface normal: orthogonal axes along ``x``, ``y``, ``z`` (SrTiO3 and silicon down ``[001]``,
as before 2026-11-16), or any three vectors (:func:`cell_from_lattice`), which is what a CIF
gives (``wave/cif.py``). :func:`zone_frame` turns a cell so a zone ``[uvw]`` lies along ``z``;
a reflection ``hkl`` is then at ``hkl @ reciprocal`` and everything else follows unchanged. A
crystal written on two different cells gives the same waves: silicon down ``[110]`` turned, and
the same crystal on orthogonal axes along ``[001]``, ``[1-10]`` and ``[110]``, agree to one
part in 1e9 (``tests/test_wave_crystals.py``).

**What it is not.** Inelastic scattering other than thermal (plasmons, core losses) is not here,
nor multiple thermal scattering: an electron that is "absorbed" leaves this calculation.
The slab's surface is normal to ``z``, and the term ``g_n / k_n`` is dropped (the high-energy
approximation: a few parts in a thousand at 300 kV).

Lengths are ångström, as everywhere in ``wave``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .lobato import scattering_factor
from .units import wavelength_a

_REST_ENERGY_EV = 510998.95
#: The absorptive factor is integrated at every this many 1/Å and read between: at the same
#: ``|g|`` for any cell, so one crystal written on two cells absorbs the same.
_LADDER_STEP = 1.0 / 16.0
#: Two reflections whose ranks for choosing beams differ by less than this share are one shell
#: (``solve``'s ``whole_shells``): exactly on a zone, equivalent reflections differ only by
#: rounding, parts in 1e15.
_TIE = 1e-9


@dataclass(frozen=True)
class Site:
    """One atom of the cell: its number, its place in fractions of the cell, its ``B`` (Å^2),
    and how often the site is filled (a mixed or part-filled site scatters that much less)."""

    z: int
    xyz: tuple[float, float, float]
    b_a2: float
    occ: float = 1.0


@dataclass(frozen=True)
class Cell:
    """A cell (Å) and the atoms in it, set in the frame the slab is solved in: ``z`` the
    surface normal, along which the beam enters.

    With ``lattice_a`` ``None`` the axes are orthogonal, ``a``, ``b``, ``c`` along ``x``, ``y``,
    ``z``, and ``abc_a`` their lengths. Otherwise ``lattice_a`` holds the three cell vectors as
    rows in that frame, any lengths and angles, and ``abc_a`` their lengths
    (:func:`cell_from_lattice`, :func:`zone_frame`). ``zone`` is the lattice direction
    ``[uvw]`` that lies along ``z``.
    """

    abc_a: tuple[float, float, float]
    sites: tuple[Site, ...]
    lattice_a: tuple[tuple[float, float, float], ...] | None = None
    zone: tuple[int, int, int] = (0, 0, 1)

    @property
    def lattice(self) -> np.ndarray:
        """The cell vectors ``a``, ``b``, ``c`` as rows, Å."""
        if self.lattice_a is None:
            return np.diag(np.asarray(self.abc_a, dtype=float))
        return np.asarray(self.lattice_a, dtype=float)

    @property
    def reciprocal(self) -> np.ndarray:
        """The reciprocal vectors ``a*``, ``b*``, ``c*`` as rows, 1/Å, with ``a.a* = 1`` (no
        ``2 pi``): a reflection ``hkl`` is at ``hkl @ reciprocal``."""
        return np.linalg.inv(self.lattice).T

    def g(self, hkl: np.ndarray) -> np.ndarray:
        """Where reflections ``hkl`` (``(..., 3)``) are, 1/Å, in the slab's frame."""
        return np.asarray(hkl, dtype=float) @ self.reciprocal

    @property
    def volume_a3(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    @cached_property
    def translations(self) -> np.ndarray:
        """The pure translations of the whole structure, fractions of the cell, ``000`` first:
        the centring of a centred cell (silicon's four of fcc), only ``000`` for a primitive one.
        A reflection is a point of the crystal's own lattice only where every one of them leaves
        its phase alone (:meth:`on_lattice`)."""
        sites = self.sites
        if not sites:
            return np.zeros((1, 3))
        xyz = np.asarray([s.xyz for s in sites], dtype=float) % 1.0
        kind = [(s.z, s.b_a2, s.occ) for s in sites]
        found = [np.zeros(3)]
        for j in range(1, len(sites)):
            if kind[j] != kind[0]:
                continue
            t = (xyz[j] - xyz[0]) % 1.0
            moved = (xyz + t) % 1.0
            ok = True
            for i in range(len(sites)):
                d = (xyz - moved[i] + 0.5) % 1.0 - 0.5
                close = np.flatnonzero(np.abs(d).max(axis=1) < 1e-6)
                if not any(kind[c] == kind[i] for c in close):
                    ok = False
                    break
            if ok and not any(np.abs((t - f + 0.5) % 1.0 - 0.5).max() < 1e-6 for f in found):
                found.append(t)
        return np.asarray(found)

    def on_lattice(self, hkl: np.ndarray) -> np.ndarray:
        """Whether each reflection ``hkl`` (``(..., 3)``) is a point of the crystal's own
        lattice. One absent by the cell's centring (silicon's 100 or 110) is not, and nothing
        can fill it; one absent only by its structure factor (silicon's 002, wurtzite's 0001)
        is, and double diffraction can."""
        phase = np.exp(2j * math.pi * (np.asarray(hkl, dtype=float) @ self.translations.T))
        return np.abs(phase.sum(axis=-1)) > 0.5 * len(self.translations)


def srtio3(a_a: float = 3.905) -> Cell:
    """Cubic SrTiO3 at room temperature. ``B`` from Abramov et al., Acta Cryst. B51, 942 (1995):
    Sr 0.62, Ti 0.44, O 0.73 Å^2 (the oxygens' taken as isotropic)."""
    o = 0.73
    return Cell(
        abc_a=(a_a, a_a, a_a),
        sites=(
            Site(38, (0.0, 0.0, 0.0), 0.62),
            Site(22, (0.5, 0.5, 0.5), 0.44),
            Site(8, (0.5, 0.5, 0.0), o),
            Site(8, (0.5, 0.0, 0.5), o),
            Site(8, (0.0, 0.5, 0.5), o),
        ),
    )


def silicon(a_a: float = 5.431) -> Cell:
    """Silicon, for checks against the literature. ``B`` 0.46 Å^2 at room temperature."""
    base = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
    sites = []
    for x, y, z in base:
        sites.append(Site(14, (x, y, z), 0.46))
        sites.append(Site(14, (x + 0.25, y + 0.25, z + 0.25), 0.46))
    return Cell(abc_a=(a_a, a_a, a_a), sites=tuple(sites))


def lattice_from_parameters(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """The cell vectors as rows in the crystallographers' standard setting: ``a`` along ``x``,
    ``b`` in the ``xy`` plane, ``c`` completing a right-handed set."""
    al, be, ga = (math.radians(v) for v in (alpha_deg, beta_deg, gamma_deg))
    cx = math.cos(be)
    cy = (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(1.0 - cx * cx - cy * cy, 0.0))
    return np.array(
        [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0], [c * cx, c * cy, c * cz]]
    )


def cell_from_lattice(
    lattice: np.ndarray, sites: tuple[Site, ...], zone: tuple[int, int, int] = (0, 0, 1)
) -> Cell:
    """A cell of any shape from its vectors (rows, Å)."""
    lattice = np.asarray(lattice, dtype=float)
    if np.linalg.det(lattice) <= 0.0:
        raise ValueError("the cell vectors must make a right-handed set")
    lengths = np.linalg.norm(lattice, axis=1)
    return Cell(
        abc_a=tuple(float(v) for v in lengths),  # type: ignore[arg-type]
        sites=tuple(sites),
        lattice_a=tuple(tuple(float(v) for v in row) for row in lattice),  # type: ignore[arg-type]
        zone=tuple(int(v) for v in zone),  # type: ignore[arg-type]
    )


def _primitive(uvw: tuple[int, int, int]) -> np.ndarray:
    v = np.asarray(uvw, dtype=np.int64)
    if not np.any(v):
        raise ValueError("a zone axis needs a direction: [000] is none")
    return v // math.gcd(*(int(abs(x)) for x in v))


def _in_zone(cell: Cell, uvw: np.ndarray, reach: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Every ``hkl`` within ``reach`` with ``hkl.uvw = 0`` but ``000``, shortest ``g`` first,
    and between equals the one with the larger ``h``, then ``k``, then ``l``: so ``100``
    before ``010`` before their negatives."""
    axis = np.arange(-reach, reach + 1)
    hkl = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    hkl = hkl[(hkl @ uvw == 0) & np.any(hkl != 0, axis=1)]
    size = np.round(np.linalg.norm(cell.g(hkl), axis=1), 9)
    order = np.lexsort((-hkl[:, 2], -hkl[:, 1], -hkl[:, 0], size))
    return hkl[order], size[order]


def zone_frame(
    cell: Cell, zone: tuple[int, int, int], first: tuple[int, int, int] | None = None
) -> Cell:
    """``cell`` turned so the lattice direction ``zone`` lies along ``z``, the slab's normal,
    and the reflection ``first`` (a plane of that zone) points along ``x``.

    ``first`` defaults to the zone's shortest reflection, ``100`` before ``010`` among equals:
    so a cubic cell down ``[001]`` is left as it was. The atoms keep their fractions; only the
    frame the lattice is written in turns.
    """
    uvw = _primitive(zone)
    if first is None:
        hkl, _ = _in_zone(cell, uvw)
        first_v = hkl[0]
    else:
        first_v = np.asarray(first, dtype=np.int64)
        if int(first_v @ uvw) != 0 or not np.any(first_v):
            raise ValueError(f"{tuple(first_v)} is not a plane of the zone {tuple(uvw)}")
    lattice = cell.lattice
    z = uvw @ lattice
    z = z / np.linalg.norm(z)
    x = cell.g(first_v)
    x = x / np.linalg.norm(x)  # normal to z: g.r = hkl.uvw = 0
    y = np.cross(z, x)
    turn = np.stack([x, y, z])
    return cell_from_lattice(lattice @ turn.T, cell.sites, tuple(int(v) for v in uvw))  # type: ignore[arg-type]


def zolz_basis(cell: Cell) -> tuple[np.ndarray, np.ndarray]:
    """Two reflections ``b1``, ``b2`` (integer ``hkl``) that span the zero-order Laue zone of
    the cell's zone: every reflection normal to the beam is ``m b1 + n b2`` for whole ``m``,
    ``n``. ``b1`` is the shortest and ``b2`` the shortest that completes it with
    ``b1 x b2 = [uvw]``, so ``b2``'s ``g`` turns anticlockwise from ``b1``'s seen down ``z``."""
    uvw = _primitive(cell.zone)
    hkl, _ = _in_zone(cell, uvw)
    b1 = hkl[0]
    for b2 in hkl[1:]:
        if np.array_equal(np.cross(b1, b2), uvw):
            return b1, b2
    raise ValueError(f"no basis found for the zone {tuple(uvw)}; raise the search's reach")


def describe(cell: Cell) -> dict:
    """What a table records of the cell it was computed for (JSON): the atoms as ``[Z, x, y, z,
    B]`` (and the occupancy, where a site is part filled), the axes' lengths, and for a cell of
    any shape its vectors in the slab's frame and the zone along ``z``."""
    out: dict = {
        "sites": [[s.z, *s.xyz, s.b_a2] + ([s.occ] if s.occ != 1.0 else []) for s in cell.sites],
        "abc_a": list(cell.abc_a),
    }
    if cell.lattice_a is not None:
        out["lattice_a"] = [list(row) for row in cell.lattice_a]
        out["zone"] = list(cell.zone)
    return out


def cell_of(about: dict) -> Cell:
    """The cell a table's record (:func:`describe`) was computed for."""
    sites = tuple(
        Site(int(row[0]), (float(row[1]), float(row[2]), float(row[3])), float(row[4]),
             float(row[5]) if len(row) > 5 else 1.0)
        for row in about["sites"]
    )  # fmt: skip
    if "lattice_a" in about:
        return cell_from_lattice(np.asarray(about["lattice_a"]), sites, tuple(about["zone"]))
    return Cell(abc_a=tuple(float(v) for v in about["abc_a"]), sites=sites)  # type: ignore[arg-type]


def relativistic_gamma(ht_v: float) -> float:
    return 1.0 + float(ht_v) / _REST_ENERGY_EV


def absorptive_factor(
    z: int, b_a2: float, g_a: np.ndarray, ht_v: float, *, q_max: float = 14.0, dq: float = 0.035
) -> np.ndarray:
    """``f'(g)``, Å, of one vibrating atom at each ``|g|`` (1/Å): the module docstring's integral,
    summed on a square grid centred between ``0`` and ``g``, where the integrand is symmetric."""
    lam, rel = wavelength_a(ht_v), relativistic_gamma(ht_v)
    p = np.arange(dq / 2.0, q_max, dq)
    px = np.concatenate([-p[::-1], p])[None, :]
    py2 = (p**2)[:, None]  # the upper half plane; the lower is its mirror
    out = np.empty(len(g_a))
    for i, g in enumerate(np.asarray(g_a, dtype=float)):
        qa2 = (px + g / 2.0) ** 2 + py2
        qb2 = (px - g / 2.0) ** 2 + py2
        bracket = math.exp(-b_a2 * g * g / 4.0) - np.exp(-b_a2 * (qa2 + qb2) / 4.0)
        integrand = scattering_factor(z, qa2) * scattering_factor(z, qb2) * bracket
        out[i] = lam * rel * float(integrand.sum()) * dq * dq  # (lam rel / 2) x two halves
    return out


@dataclass(frozen=True)
class Potential:
    """A crystal's potential as the Bloch-wave equations use it, on a table of ``hkl``.

    ``u``, ``u_abs`` and ``site`` are indexed ``[h + reach, k + reach, l + reach]``: the elastic
    and absorptive coefficients (1/Å^2) and the kernel that says where the atoms are, weighted
    by ``Z^2`` (how strongly each scatters thermally to high angle) and normalised to one at
    ``hkl = 0``.
    """

    cell: Cell
    ht_v: float
    g_max: float
    reach: int
    u: np.ndarray
    u_abs: np.ndarray
    site: np.ndarray

    @property
    def k0(self) -> float:
        """The wave number in vacuum, 1/Å."""
        return 1.0 / wavelength_a(self.ht_v)

    @cached_property
    def candidates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every reflection out to ``g_max`` but ``000``: ``hkl``, ``g`` (1/Å), ``|U_g|``."""
        half = self.reach // 2
        axis = np.arange(-half, half + 1)
        hkl = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        g = self.cell.g(hkl)
        size = np.linalg.norm(g, axis=1)
        strength = np.abs(self.u[hkl[:, 0] + self.reach, hkl[:, 1] + self.reach, hkl[:, 2] + self.reach])
        keep = (size > 0.0) & (size <= self.g_max) & (strength > 1e-9)
        return hkl[keep], g[keep], strength[keep]

    def lattice_candidates(self, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As :attr:`candidates`, with every point of the crystal's own lattice
        (``Cell.on_lattice``) out to ``g_max``, its strength for choosing beams at least
        ``floor`` (1/Å^2). So a reflection absent only by its structure factor can be a beam
        and fill by double diffraction; one absent by the centring still cannot."""
        half = self.reach // 2
        axis = np.arange(-half, half + 1)
        hkl = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        g = self.cell.g(hkl)
        size = np.linalg.norm(g, axis=1)
        strength = np.abs(self.u[hkl[:, 0] + self.reach, hkl[:, 1] + self.reach, hkl[:, 2] + self.reach])
        keep = (size > 0.0) & (size <= self.g_max) & self.cell.on_lattice(hkl)
        return hkl[keep], g[keep], np.maximum(strength[keep], float(floor))

    def mean_absorption_length_a(self) -> float:
        """The depth over which a wave far from any reflection falls to 1/e in intensity."""
        r = self.reach
        return self.k0 / (2.0 * math.pi * float(self.u_abs[r, r, r].real))

    def extinction_distance_a(self, hkl: tuple[int, int, int]) -> float:
        r = self.reach
        return self.k0 / abs(self.u[hkl[0] + r, hkl[1] + r, hkl[2] + r])


def potential(cell: Cell, ht_v: float, g_max: float = 1.8) -> Potential:
    """The tables for ``cell`` at ``ht_v``, wide enough for any two reflections within ``g_max``.

    A reflection's ``h`` is ``g.a``, so none within ``g_max`` has ``|h|`` past ``g_max |a|``."""
    abc = np.asarray(cell.abc_a, dtype=float)
    half = math.floor(g_max * float(abc.max()) + 1e-9)
    reach = 2 * half
    axis = np.arange(-reach, reach + 1)
    hkl = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    g2 = (cell.g(hkl) ** 2).sum(axis=-1)
    size = np.sqrt(g2)
    ladder = np.arange(0.0, float(size.max()) + 2.0 * _LADDER_STEP, _LADDER_STEP)
    scale = relativistic_gamma(ht_v) / (math.pi * cell.volume_a3)
    u = np.zeros(g2.shape, dtype=np.complex128)
    u_abs = np.zeros(g2.shape, dtype=np.complex128)
    site = np.zeros(g2.shape, dtype=np.complex128)
    tables: dict[tuple[int, float], np.ndarray] = {}
    for atom in cell.sites:
        phase = atom.occ * np.exp(-2j * math.pi * (hkl * np.asarray(atom.xyz)).sum(axis=-1))
        wobble = np.exp(-atom.b_a2 * g2 / 4.0)
        u += scattering_factor(atom.z, g2) * wobble * phase
        key = (atom.z, atom.b_a2)
        if key not in tables:
            tables[key] = absorptive_factor(atom.z, atom.b_a2, ladder, ht_v)
        u_abs += np.interp(size, ladder, tables[key]) * phase
        site += atom.z**2 * wobble * np.conj(phase)
    total = sum(atom.occ * atom.z**2 for atom in cell.sites)
    return Potential(
        cell=cell, ht_v=float(ht_v), g_max=float(g_max), reach=reach,
        u=u * scale, u_abs=u_abs * scale, site=site / total,
    )  # fmt: skip


@dataclass(frozen=True)
class Waves:
    """The Bloch waves for a batch of ``D`` directions, ``N`` beams each.

    ``hkl[d, 0]`` is always ``000``. ``c[d, g, j]`` is beam ``g``'s share of wave ``j``;
    ``gamma`` and ``q`` (1/Å) are each wave's shift and damping along the normal.
    """

    hkl: np.ndarray
    c: np.ndarray
    gamma: np.ndarray
    q: np.ndarray

    @property
    def excitation(self) -> np.ndarray:
        """``alpha_j``: how much of each wave a plane wave starts."""
        return np.conj(self.c[:, 0, :])


def _table(pot: Potential, table: np.ndarray, hkl: np.ndarray) -> np.ndarray:
    """``table[g - h]`` for every pair of a batch's beams: ``(D, N, N)``."""
    d = hkl[:, :, None, :] - hkl[:, None, :, :] + pot.reach
    return table[d[..., 0], d[..., 1], d[..., 2]]


def solve(
    pot: Potential,
    directions: np.ndarray,
    n_beams: int = 64,
    *,
    floor: float | None = None,
    whole_shells: bool = False,
) -> Waves:
    """The Bloch waves along each of ``directions`` (``(D, 3)``, the crystal's axes, any length).

    The surface normal is the crystal's ``z``, so a direction needs a part along it. The beams
    are chosen among reflections whose potential is not zero; with ``floor`` (1/Å^2), among
    every point of the crystal's lattice, none weaker than ``floor`` for the choosing
    (:meth:`Potential.lattice_candidates`), which is what a reflection absent only by its
    structure factor needs to fill by double diffraction. With ``whole_shells`` a direction
    keeps at least ``n_beams`` and never part of a shell of reflections that rank alike (the
    module's docstring); the batch then has as many slots as its direction that keeps most, and
    a direction's slots past its own shells are free waves, coupled to nothing, which carry no
    intensity. The tables use the defaults.
    """
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    unit = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(unit[:, 2] < 0.2):
        raise ValueError("a direction must point through the slab: within about 78 deg of z")
    hkl, g, strength = pot.candidates if floor is None else pot.lattice_candidates(floor)
    if n_beams - 1 > len(hkl):
        raise ValueError(f"only {len(hkl)} reflections within g_max; asked for {n_beams} beams")
    k = pot.k0 * unit
    two_k_s = -(2.0 * k @ g.T + (g * g).sum(axis=1))  # (D, G)
    rank = np.abs(two_k_s) / strength
    pick = n_beams - 1
    if whole_shells:
        last = np.partition(rank, pick - 1, axis=1)[:, pick - 1]
        within = rank <= (last * (1.0 + _TIE) + 1e-12)[:, None]
        pick = int(within.sum(axis=1).max())
    order = np.argpartition(rank, pick - 1, axis=1)[:, :pick]
    order.sort(axis=1)
    count = len(unit)
    slots = pick + 1
    chosen = np.zeros((count, slots, 3), dtype=np.int64)
    chosen[:, 1:] = hkl[order]
    diagonal = np.zeros((count, slots))
    diagonal[:, 1:] = np.take_along_axis(two_k_s, order, axis=1)
    matrix = _table(pot, pot.u, chosen)
    absorptive = _table(pot, pot.u_abs, chosen)
    if whole_shells:
        live = np.ones((count, slots), dtype=bool)
        live[:, 1:] = np.take_along_axis(within, order, axis=1)
        coupled = live[:, :, None] & live[:, None, :]
        matrix = np.where(coupled, matrix, 0.0)
        absorptive = np.where(coupled | np.eye(slots, dtype=bool), absorptive, 0.0)
    index = np.arange(slots)
    matrix[:, index, index] = diagonal
    eigenvalues, c = np.linalg.eigh(matrix)
    k_n = (pot.k0 * unit[:, 2])[:, None]
    damping = np.einsum("dgj,dgj->dj", np.conj(c), absorptive @ c).real
    return Waves(hkl=chosen, c=c, gamma=eigenvalues / (2.0 * k_n), q=damping / (2.0 * k_n))


def beams(waves: Waves, thickness_a: float) -> np.ndarray:
    """Each beam's amplitude below a slab ``thickness_a`` thick: ``(D, N)``, beam 0 the direct."""
    depth = np.exp((2j * math.pi * waves.gamma - 2.0 * math.pi * waves.q) * thickness_a)
    return np.einsum("dgj,dj->dg", waves.c, waves.excitation * depth)


def _depth_mean(rate: np.ndarray, thickness_a: float) -> np.ndarray:
    """``(1/t) int_0^t exp(rate z) dz``."""
    x = rate * thickness_a
    small = np.abs(x) < 1e-6
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + x / 2.0, np.expm1(safe) / safe)


def channelling(pot: Potential, waves: Waves, thicknesses_a: np.ndarray) -> np.ndarray:
    """The electron density on the atoms, averaged through each thickness: ``(D, T)``.

    One means a plane wave in vacuum. The atoms are weighted by ``Z^2`` and each is as wide as
    it vibrates. Read backwards it is the chance that an electron scattered thermally at an atom
    somewhere in the slab leaves along that direction.
    """
    kernel = _table(pot, pot.site, waves.hkl)
    overlap = np.transpose(waves.c, (0, 2, 1)) @ kernel @ np.conj(waves.c)  # (D, j, l)
    alpha = waves.excitation
    weight = alpha[:, :, None] * np.conj(alpha[:, None, :]) * overlap
    rate = 2j * math.pi * (waves.gamma[:, :, None] - waves.gamma[:, None, :])
    rate = rate - 2.0 * math.pi * (waves.q[:, :, None] + waves.q[:, None, :])
    out = np.empty((len(alpha), len(thicknesses_a)))
    for i, t in enumerate(np.asarray(thicknesses_a, dtype=float)):
        out[:, i] = (weight * _depth_mean(rate, t)).sum(axis=(1, 2)).real
    return out


__all__ = [
    "Cell",
    "Potential",
    "Site",
    "Waves",
    "absorptive_factor",
    "beams",
    "cell_from_lattice",
    "cell_of",
    "channelling",
    "describe",
    "lattice_from_parameters",
    "potential",
    "relativistic_gamma",
    "silicon",
    "solve",
    "srtio3",
    "zolz_basis",
    "zone_frame",
]
