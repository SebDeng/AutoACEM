"""Crystal structures, electron structure factors and extinction distances.

Diffraction contrast (:mod:`.diffraction`) needs, per reflection g, three numbers:
where g points (its reciprocal-lattice vector), how strongly it scatters (the
extinction distance xi_g), and at what angle it leaves (2 theta_B). This module
computes them from a unit cell and the Lobato & Van Dyck (2014) scattering
factors the rest of the package uses, so a crystal is described by its cell and
its atoms, never by a table of contrast numbers.

Lengths are in angstrom here, as crystallography is written; reciprocal
quantities in 1/angstrom; angles in degrees for the cell and radians for
scattering angles.

Conventions, and why:

- Cartesian crystal frame: a along +x, b in the x-y plane, c completing a
  right-handed set (the International Tables' standard orthogonalisation).
- Reciprocal basis WITHOUT 2 pi: a_i . b_j = delta_ij, so |g| = 1/d and
  g = h b1 + k b2 + l b3. This is the convention of the Lobato factors (their
  argument is g = 2 sin(theta)/lambda = 1/d) and of the electron-microscopy
  texts (Williams & Carter; De Graef 2003).
- Structure factor (relativistic), angstrom:
      F_g = gamma * sum_j f_j(|g|) * exp(-B |g|^2 / 4) * exp(2 pi i g . r_j),
  with f_j the Lobato factor (the rest-mass Born factor), gamma = 1 + eV/(m c^2)
  and B the isotropic Debye-Waller factor in the crystallographic form
  exp(-B s^2), s = sin(theta)/lambda = |g|/2. The factor gamma carries the
  relativistic mass of the fast electron: the interaction constant grows with
  m, so U_g = F_g / (pi V) with gamma inside F_g (De Graef, Introduction to
  Conventional TEM, 2003, ch. 2; Kirkland, Advanced Computing in EM, 2010,
  ch. 5). Callers who want the rest-mass factor divide by ``gamma(ht_v)``.
- Extinction distance: xi_g = 1 / (lambda |U_g|) = pi V / (lambda |F_g|), the
  two-beam Pendelloesung period at s = 0. Hirsch et al. (1977) write
  pi V cos(theta_B) / (lambda F_g); cos(theta_B) differs from 1 by < 1e-4 at
  these angles and is dropped. A kinematically forbidden reflection has
  xi = inf.

Validation (tests): the classic two-beam table at 100 kV, as reproduced in Liao,
*Practical Electron Microscopy and Database* (globalsino.com/EM, table 4148,
read 2026-10-14): Si 111 / 220 / 400 = 60.2 / 75.7 / 126.8 nm, Cu 111 / 200 / 220
= 28.6 / 32.6 / 47.3 nm, Au 111 / 200 / 220 = 18.3 / 20.2 / 27.8 nm. This module
gives 62.4 / 78.7 / 132.1, 30.0 / 33.7 / 47.4 and 18.3 / 20.4 / 28.3 nm with the
Debye-Waller factors below (61.7 / 76.2 / 124.1, 29.1 / 32.4 / 43.7 and
17.8 / 19.6 / 26.4 nm without), all within 5% (the tests allow 10%). At 300 kV
the same reflections are 1.42x longer (Si 111: 88.4 nm). Not used as anchors: a Cu 111
value of ~24 nm (it matches neither that table nor this calculation), and that
table's Pt 111 = 14.7 nm and Mo 110 = 12 nm, which disagree with its own Au row
scaled by cell volume and scattering factor (this module: 16.6 and 23.3 nm).

API:

- :class:`Crystal` (frozen): ``name``, cell ``a``, ``b``, ``c`` (angstrom),
  ``alpha_deg``, ``beta_deg``, ``gamma_deg``, ``atoms`` as (Z, x, y, z)
  fractional tuples, ``b_iso_a2`` (isotropic Debye-Waller B, angstrom^2),
  ``source``.
- :data:`CRYSTALS`: Si, SrTiO3, Au, Cu, Pt, Mo; :func:`crystal` looks one up.
- For self-supporting thinned discs (a world that is not in this package), appended in a
  block marked ``thinned_disc``: Al, Ni, Fe (bcc), SS316L (fcc austenite, one mean atom),
  Ni3Al (L1_2); its Al2O3 is the layered-lamellae block's corundum. Their Debye-Waller B
  are assumed room-temperature values (each entry's ``source`` says so), which move xi by
  a few %.
- ``direct_basis``, ``reciprocal_basis`` -> (3, 3), rows are the basis vectors;
  ``cell_volume_a3``; ``g_vectors(crystal, hkl)``; ``d_spacing(crystal, hkl)``.
- ``structure_factor_a(crystal, hkl, ht_v)`` -> complex (relativistic, angstrom).
- ``extinction_distance_a(crystal, hkl, ht_v)``; ``bragg_two_theta_rad``.
- :class:`Reflections` and ``low_order_reflections(crystal, ht_v, g_max_inv_a,
  min_relative_f=0.05, max_count=64)``: the allowed reflections up to |g|_max,
  Friedel pairs included, whole symmetry shells only.

Integration notes: :mod:`.materials` describes the same substances as compositions for
the scattering tables; a crystalline phase that should show diffraction contrast is
linked to its :class:`Crystal` by ``materials.CRYSTAL_KEY``, and ``contours`` draws it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from autoacem_optics.wave.lobato import scattering_factor

from .scattering import gamma, wavelength_a

#: One atom of the cell: (atomic number, fractional x, y, z).
Site = tuple[int, float, float, float]

#: |F_g| below this fraction of F(000) is treated as exactly zero (a forbidden
#: reflection whose sum cancelled to rounding).
_FORBIDDEN_REL = 1e-6


@dataclass(frozen=True)
class Crystal:
    """A crystal: its cell (angstrom, degrees), its atoms and its thermal smearing.

    ``atoms`` lists every atom of the cell given (the conventional cell for the
    cubic crystals here), as (Z, x, y, z) with x, y, z fractional. ``b_iso_a2``
    is one isotropic Debye-Waller B for every atom (angstrom^2, form
    exp(-B s^2), s = sin(theta)/lambda): a per-site spread of 0.3 A^2 changes a
    reflection at |g| = 0.6 1/A by exp(-0.3 * 0.36 / 4), under 3%, which the
    low-order reflections that make bend contours do not notice.
    """

    name: str
    a: float
    b: float
    c: float
    alpha_deg: float
    beta_deg: float
    gamma_deg: float
    atoms: tuple[Site, ...]
    b_iso_a2: float = 0.5
    source: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        for label, v in (("a", self.a), ("b", self.b), ("c", self.c)):
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError(f"{self.name}: lattice parameter {label} must be positive")
        for label, v in (
            ("alpha", self.alpha_deg),
            ("beta", self.beta_deg),
            ("gamma", self.gamma_deg),
        ):
            if not 0.0 < v < 180.0:
                raise ValueError(f"{self.name}: angle {label} must lie in (0, 180) degrees")
        # A tuple of tuples whatever was passed: the crystal is hashable (callers cache on it).
        object.__setattr__(self, "atoms", tuple(tuple(site) for site in self.atoms))
        if not self.atoms:
            raise ValueError(f"{self.name}: a crystal needs at least one atom")
        for site in self.atoms:
            if len(site) != 4 or not 1 <= int(site[0]) <= 103:
                raise ValueError(f"{self.name}: bad site {site!r}; expected (Z, x, y, z)")
        if not (self.b_iso_a2 >= 0.0 and math.isfinite(self.b_iso_a2)):
            raise ValueError(f"{self.name}: b_iso_a2 must be finite and >= 0")
        if _volume(self) <= 0.0:
            raise ValueError(f"{self.name}: the cell angles do not make a cell")


def _volume(cr: Crystal) -> float:
    ca, cb, cg = (math.cos(math.radians(x)) for x in (cr.alpha_deg, cr.beta_deg, cr.gamma_deg))
    q = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    return cr.a * cr.b * cr.c * math.sqrt(q) if q > 1e-9 else 0.0


def cubic(name: str, a: float, sites: tuple[Site, ...], b_iso_a2: float, source: str) -> Crystal:
    """A cubic crystal from its lattice parameter (angstrom) and its conventional-cell sites."""
    return Crystal(name, a, a, a, 90.0, 90.0, 90.0, sites, b_iso_a2, source)


def _translate(z: int, base: tuple[tuple[float, float, float], ...]) -> tuple[Site, ...]:
    return tuple((z, x, y, w) for x, y, w in base)


_FCC = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
_BCC = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
_DIAMOND = _FCC + tuple((x + 0.25, y + 0.25, w + 0.25) for x, y, w in _FCC)

# Lattice parameters: room-temperature values as quoted to four digits in the
# standard tables (Wyckoff, Crystal Structures vol. 1, 1963; Si as NIST SRM 640,
# 5.4310 A); the fifth digit differs between sources and moves xi by < 0.1%.
# Debye-Waller B: Peng, Ren, Dudarev & Whelan, Acta Cryst. A52, 456-470 (1996),
# table 1, the 280 K row (the warmest the printed table gives; B grows ~0.7% per
# 10 K there). SrTiO3 has no elemental entry: its B is an assumption.
CRYSTALS: dict[str, Crystal] = {
    "Si": cubic(
        "Si",
        5.431,
        _translate(14, _DIAMOND),
        0.4634,
        "diamond Fd-3m, a = 5.431 A (NIST SRM 640); B: Peng et al. 1996, 280 K",
    ),
    "SrTiO3": cubic(
        "SrTiO3",
        3.905,
        ((38, 0.0, 0.0, 0.0), (22, 0.5, 0.5, 0.5))
        + _translate(8, ((0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))),
        0.5,
        "cubic perovskite Pm-3m, a = 3.905 A at room temperature; "
        "B = 0.5 A^2 assumed (one value for Sr, Ti and O, whose room-temperature "
        "site values lie roughly between 0.3 and 0.7 A^2)",
    ),
    "Au": cubic(
        "Au", 4.078, _translate(79, _FCC), 0.5925, "fcc, a = 4.078 A; B: Peng et al. 1996, 280 K"
    ),
    "Cu": cubic(
        "Cu", 3.615, _translate(29, _FCC), 0.5261, "fcc, a = 3.615 A; B: Peng et al. 1996, 280 K"
    ),
    "Pt": cubic(
        "Pt", 3.924, _translate(78, _FCC), 0.3557, "fcc, a = 3.924 A; B: Peng et al. 1996, 280 K"
    ),
    "Mo": cubic(
        "Mo", 3.147, _translate(42, _BCC), 0.2059, "bcc, a = 3.147 A; B: Peng et al. 1996, 280 K"
    ),
}


# --- thinned_disc: the matrices of thinned 3 mm discs ----------------------
# Lattice parameters: the en.wikipedia.org infoboxes (Al, Ni, Fe at 20 C; Ni3Al after Talas
# 2018; Al2O3), read 2026-10-15; 316L austenite a = 3.595 A (3.58-3.61 across studies),
# from search summaries only. Debye-Waller B: assumed typical room-temperature values (not
# read from Peng et al. 1996 here); a 0.1 A^2 error moves the low-order xi by under 1%.
# Al2O3 is the layered-lamellae block's corundum below (a = 4.7589,
# c = 12.991 A, Al z = 0.3521, O x = 0.3065 from Finger & Hazen 1978, B 0.4); this block had
# a = 4.758 A and the textbook coordinates z = 0.35216, x = 0.30624 (B 0.3), unsourced.


CRYSTALS.update(
    {
        "Al": cubic(
            "Al", 4.0493, _translate(13, _FCC), 0.85,
            "fcc, a = 4.0493 A (20 C, en.wikipedia.org/wiki/Aluminium); B = 0.85 A^2 assumed",
        ),
        "Ni": cubic(
            "Ni", 3.5241, _translate(28, _FCC), 0.37,
            "fcc, a = 3.5241 A (20 C, en.wikipedia.org/wiki/Nickel); B = 0.37 A^2 assumed",
        ),
        "Fe": cubic(
            "Fe", 2.8665, _translate(26, _BCC), 0.35,
            "bcc alpha-iron, a = 2.8665 A (20 C, en.wikipedia.org/wiki/Iron); "
            "B = 0.35 A^2 assumed",
        ),
        "SS316L": cubic(
            "SS316L", 3.595, _translate(26, _FCC), 0.5,
            "fcc austenite of 316L, a = 3.595 A (3.58-3.61 across studies; search summaries); "
            "one mean atom Z = 26 on every site (Cr 24, Ni 28 about Fe: an assumption for the "
            "fundamental reflections); B = 0.5 A^2 assumed",
        ),
        "Ni3Al": cubic(
            "Ni3Al", 3.57,
            ((13, 0.0, 0.0, 0.0), (28, 0.0, 0.5, 0.5), (28, 0.5, 0.0, 0.5), (28, 0.5, 0.5, 0.0)),
            0.4,
            "L1_2 gamma prime, a = 3.57 A (en.wikipedia.org/wiki/Nickel_aluminide, after "
            "Talas 2018); B = 0.4 A^2 assumed",
        ),
    }
)  # fmt: skip
# --- end thinned_disc ---


def crystal(name: str) -> Crystal:
    """The crystal called ``name`` in :data:`CRYSTALS`; KeyError lists the known names."""
    try:
        return CRYSTALS[name]
    except KeyError:
        raise KeyError(f"unknown crystal {name!r}; known: {sorted(CRYSTALS)}") from None


def cell_volume_a3(cr: Crystal) -> float:
    """The cell volume, angstrom^3."""
    return _volume(cr)


def direct_basis(cr: Crystal) -> np.ndarray:
    """(3, 3) float64, rows a1, a2, a3 in the Cartesian crystal frame, angstrom.

    a along +x, b in the x-y plane, c completing the right-handed set.
    """
    al, be, ga = (math.radians(x) for x in (cr.alpha_deg, cr.beta_deg, cr.gamma_deg))
    a1 = np.array([cr.a, 0.0, 0.0])
    a2 = np.array([cr.b * math.cos(ga), cr.b * math.sin(ga), 0.0])
    cx = cr.c * math.cos(be)
    cy = cr.c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(cr.c * cr.c - cx * cx - cy * cy, 0.0))
    return np.stack([a1, a2, np.array([cx, cy, cz])])


def reciprocal_basis(cr: Crystal) -> np.ndarray:
    """(3, 3) float64, rows b1, b2, b3 with a_i . b_j = delta_ij (no 2 pi), 1/angstrom."""
    return np.ascontiguousarray(np.linalg.inv(direct_basis(cr)).T)


def _hkl_array(hkl: Any) -> np.ndarray:
    arr = np.asarray(hkl)
    if arr.shape[-1:] != (3,):
        raise ValueError(f"hkl must have a last axis of length 3, got shape {arr.shape}")
    return arr


def g_vectors(cr: Crystal, hkl: Any) -> np.ndarray:
    """The reciprocal-lattice vectors of ``hkl`` ((3,) or (n, 3)) in the crystal frame, 1/A."""
    return _hkl_array(hkl).astype(np.float64) @ reciprocal_basis(cr)


def d_spacing(cr: Crystal, hkl: Any) -> np.ndarray | float:
    """The lattice-plane spacing 1 / |g_hkl|, angstrom (inf for 000)."""
    g = np.linalg.norm(g_vectors(cr, hkl), axis=-1)
    with np.errstate(divide="ignore"):
        d = 1.0 / g
    return float(d) if np.ndim(d) == 0 else d


def bragg_two_theta_rad(cr: Crystal, hkl: Any, ht_v: float) -> np.ndarray | float:
    """The full scattering angle 2 theta_B = 2 arcsin(lambda / 2d) of ``hkl``, rad."""
    g = np.linalg.norm(g_vectors(cr, hkl), axis=-1)
    tt = 2.0 * np.arcsin(np.clip(0.5 * wavelength_a(ht_v) * g, 0.0, 1.0))
    return float(tt) if np.ndim(tt) == 0 else tt


def _structure_factors(cr: Crystal, hkl: np.ndarray, ht_v: float) -> np.ndarray:
    """Relativistic F_g (complex128, angstrom) for an (n, 3) integer array."""
    g = hkl.astype(np.float64) @ reciprocal_basis(cr)
    g2 = np.einsum("ij,ij->i", g, g)
    dw = np.exp(-cr.b_iso_a2 * g2 / 4.0)
    out = np.zeros(len(hkl), dtype=np.complex128)
    by_z: dict[int, list[tuple[float, float, float]]] = {}
    for z, x, y, w in cr.atoms:
        by_z.setdefault(int(z), []).append((float(x), float(y), float(w)))
    for z, positions in by_z.items():
        f = np.asarray(scattering_factor(z, g2), dtype=np.float64)
        phase = np.exp(2j * np.pi * (hkl.astype(np.float64) @ np.asarray(positions).T))
        out += f * phase.sum(axis=1)
    return gamma(ht_v) * dw * out


def structure_factor_a(cr: Crystal, hkl: Any, ht_v: float) -> np.ndarray | complex:
    """The relativistic electron structure factor F_g of ``hkl`` at ``ht_v`` volts, angstrom.

    F_g = gamma sum_j f_j(|g|) exp(-B |g|^2 / 4) exp(2 pi i g . r_j): see the
    module docstring for the convention. ``hkl`` is (3,) (returns a complex) or
    (n, 3) (returns complex128 (n,)). F(000) is the sum of the forward factors.
    """
    arr = _hkl_array(hkl)
    flat = arr.reshape(-1, 3).astype(np.int64)
    out = _structure_factors(cr, flat, ht_v)
    return complex(out[0]) if arr.ndim == 1 else out.reshape(arr.shape[:-1])


def extinction_distance_a(cr: Crystal, hkl: Any, ht_v: float) -> np.ndarray | float:
    """xi_g = pi V / (lambda |F_g|), angstrom; inf for a forbidden reflection.

    The two-beam Pendelloesung period at s = 0, with F_g relativistic (gamma
    included), i.e. xi_g = 1 / (lambda |U_g|).
    """
    arr = _hkl_array(hkl)
    flat = arr.reshape(-1, 3).astype(np.int64)
    xi = _xi_from_f(cr, np.abs(_structure_factors(cr, flat, ht_v)), ht_v)
    return float(xi[0]) if arr.ndim == 1 else xi.reshape(arr.shape[:-1])


def _xi_from_f(cr: Crystal, f_abs: np.ndarray, ht_v: float) -> np.ndarray:
    """pi V / (lambda |F|), with |F| below _FORBIDDEN_REL x F(000) treated as forbidden (inf)."""
    allowed = f_abs > _FORBIDDEN_REL * _f000(cr, ht_v)
    safe = np.where(allowed, f_abs, 1.0)
    return np.where(allowed, math.pi * cell_volume_a3(cr) / (wavelength_a(ht_v) * safe), np.inf)


def _f000(cr: Crystal, ht_v: float) -> float:
    return float(np.abs(_structure_factors(cr, np.zeros((1, 3), dtype=np.int64), ht_v))[0])


_REFLECTION_FIELDS = (
    ("hkl", np.int64),
    ("g", np.float64),
    ("xi_a", np.float64),
    ("d_a", np.float64),
    ("two_theta_rad", np.float64),
    ("f_abs_a", np.float64),
)


@dataclass(frozen=True, eq=False)
class Reflections:
    """A set of reflections of one crystal at one high tension, as diffraction contrast needs.

    Arrays are aligned, one row per reflection: ``hkl`` (n, 3) int64; ``g`` (n, 3)
    the reciprocal-lattice vector in the CRYSTAL frame, 1/angstrom; ``xi_a``
    extinction distance, angstrom; ``d_a`` plane spacing, angstrom;
    ``two_theta_rad`` the Bragg scattering angle 2 theta_B; ``f_abs_a`` |F_g|
    (relativistic), angstrom. ``ht_v`` and ``crystal_name`` record what they
    were computed for (xi and 2 theta depend on the high tension). Compared and
    hashed by identity (field-wise ``==`` on arrays has no single truth value).
    """

    hkl: np.ndarray
    g: np.ndarray
    xi_a: np.ndarray
    d_a: np.ndarray
    two_theta_rad: np.ndarray
    f_abs_a: np.ndarray
    ht_v: float
    crystal_name: str

    def __post_init__(self) -> None:
        # Private read-only copies: the arrays describe physics other code caches on.
        for name, dtype in _REFLECTION_FIELDS:
            arr = np.array(getattr(self, name), dtype=dtype, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        n = len(self.hkl)
        if self.hkl.shape != (n, 3) or self.g.shape != (n, 3):
            raise ValueError("Reflections.hkl and .g must be (n, 3)")
        for name, _ in _REFLECTION_FIELDS[2:]:
            if getattr(self, name).shape != (n,):
                raise ValueError(f"Reflections.{name} must have shape ({n},)")

    def __len__(self) -> int:
        return len(self.hkl)

    @property
    def keys(self) -> list[tuple[int, int, int]]:
        """The reflections as (h, k, l) tuples, in row order (the keys of a DF dict)."""
        return [(int(h), int(k), int(l)) for h, k, l in self.hkl]

    def subset(self, index: Any) -> Reflections:
        """The reflections selected by an index array or boolean mask, order kept."""
        idx = np.asarray(index)
        return Reflections(
            hkl=self.hkl[idx],
            g=self.g[idx],
            xi_a=self.xi_a[idx],
            d_a=self.d_a[idx],
            two_theta_rad=self.two_theta_rad[idx],
            f_abs_a=self.f_abs_a[idx],
            ht_v=self.ht_v,
            crystal_name=self.crystal_name,
        )


def reflections_for(cr: Crystal, hkl: Any, ht_v: float) -> Reflections:
    """:class:`Reflections` for an explicit list of ``hkl`` ((n, 3) integers), order kept.

    A forbidden reflection is kept with xi = inf (it then never diffracts);
    000 is an error.
    """
    arr = np.atleast_2d(_hkl_array(hkl)).astype(np.int64)
    if np.any(np.all(arr == 0, axis=1)):
        raise ValueError("000 is the transmitted beam, not a reflection")
    g = arr.astype(np.float64) @ reciprocal_basis(cr)
    gn = np.linalg.norm(g, axis=1)
    f_abs = np.abs(_structure_factors(cr, arr, ht_v))
    xi = _xi_from_f(cr, f_abs, ht_v)
    return Reflections(
        hkl=arr,
        g=g,
        xi_a=xi,
        d_a=1.0 / gn,
        two_theta_rad=2.0 * np.arcsin(np.clip(0.5 * wavelength_a(ht_v) * gn, 0.0, 1.0)),
        f_abs_a=f_abs,
        ht_v=float(ht_v),
        crystal_name=cr.name,
    )


def low_order_reflections(
    cr: Crystal,
    ht_v: float,
    g_max_inv_a: float,
    min_relative_f: float = 0.05,
    max_count: int | None = 64,
) -> Reflections:
    """The allowed reflections with 0 < |g| <= ``g_max_inv_a`` (1/A), strongest shells first.

    Every hkl in range is enumerated; a reflection is kept when |F_g| is at
    least ``min_relative_f`` times the largest |F_g| in range (forbidden
    reflections, whose sum cancels, are always dropped). Rows are sorted by |g|,
    then by decreasing |F|, then by hkl (descending), so the order is
    deterministic. Both members of every Friedel pair are kept: on a bent
    crystal +g and -g make the two contours of a pair at opposite tilts.

    ``max_count`` keeps whole SHELLS (equal |g| and |F|) while the total stays
    within it, so a truncated set keeps the crystal's symmetry; the first shell
    is kept even if it alone is larger. ``None`` keeps everything in range.
    """
    if not g_max_inv_a > 0.0:
        raise ValueError("g_max_inv_a must be positive")
    if not 0.0 <= min_relative_f < 1.0:
        raise ValueError("min_relative_f must lie in [0, 1)")
    basis = direct_basis(cr)
    lim = [math.floor(g_max_inv_a * float(np.linalg.norm(basis[i])) + 1e-9) for i in range(3)]
    axes = [np.arange(-m, m + 1) for m in lim]
    hkl = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.int64)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    g = hkl.astype(np.float64) @ reciprocal_basis(cr)
    gn = np.linalg.norm(g, axis=1)
    keep = gn <= g_max_inv_a * (1.0 + 1e-12)
    hkl, g, gn = hkl[keep], g[keep], gn[keep]
    if len(hkl) == 0:
        raise ValueError(f"no reflection of {cr.name} has |g| <= {g_max_inv_a} 1/A")
    f_abs = np.abs(_structure_factors(cr, hkl, ht_v))
    f_max = float(f_abs.max())
    allowed = f_abs > max(_FORBIDDEN_REL * _f000(cr, ht_v), min_relative_f * f_max)
    hkl, g, gn, f_abs = hkl[allowed], g[allowed], gn[allowed], f_abs[allowed]
    # Sort: |g| ascending, |F| descending, then hkl descending (lexsort: last key first).
    g_key = np.round(gn, 9)
    f_key = -np.round(f_abs / f_max, 9)
    order = np.lexsort((-hkl[:, 2], -hkl[:, 1], -hkl[:, 0], f_key, g_key))
    hkl, gn, f_abs = hkl[order], gn[order], f_abs[order]
    if max_count is not None:
        if max_count < 1:
            raise ValueError("max_count must be at least 1 (or None)")
        shell_id = np.concatenate(
            [[0], np.cumsum((np.diff(g_key[order]) != 0) | (np.diff(f_key[order]) != 0))]
        )
        sizes = np.bincount(shell_id)
        total = np.cumsum(sizes)
        n_shells = max(1, int(np.searchsorted(total, max_count, side="right")))
        hkl = hkl[: int(total[n_shells - 1])]
    return reflections_for(cr, hkl, ht_v)


# ---------------------------------------------------------------------------------------------
# BEGIN feature "layered lamellae" (worlds/layer_stacks.py): the substrates and
# epitaxial films of layered lamellae that bend with them. Appended; no entry above changes.
# Debye-Waller B is assumed (0.3-0.5 A^2): the contour model barely depends on it (Crystal's
# docstring). Pseudocubic stand-ins drop the octahedral-tilt superlattice reflections (weak)
# and put the majority cation on a mixed site (LSMO: La on the A site).
# ---------------------------------------------------------------------------------------------


def _hexagonal(
    name: str, a: float, c: float, sites: tuple[Site, ...], b_iso_a2: float, source: str
) -> Crystal:
    return Crystal(name, a, a, c, 90.0, 90.0, 120.0, sites, b_iso_a2, source)


def _wurtzite(cation: int, u: float) -> tuple[Site, ...]:
    """Wurtzite (P6_3mc) sites: cations at (1/3, 2/3, 0), (2/3, 1/3, 1/2), anions u above."""
    return (
        (cation, 1 / 3, 2 / 3, 0.0), (cation, 2 / 3, 1 / 3, 0.5),
        (7, 1 / 3, 2 / 3, u), (7, 2 / 3, 1 / 3, 0.5 + u),
    )  # fmt: skip


def _perovskite(a_site: int, b_site: int) -> tuple[Site, ...]:
    """Ideal cubic perovskite ABO3: A at the corner, B at the body centre, O on the faces."""
    return ((a_site, 0.0, 0.0, 0.0), (b_site, 0.5, 0.5, 0.5)) + _translate(
        8, ((0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
    )


def _corundum(z_al: float, x_o: float) -> tuple[Site, ...]:
    """Corundum (R-3c, hexagonal axes, 30 atoms): Al on 12c (0, 0, z), O on 18e (x, 0, 1/4),
    each with the R-centring translations (0, 0, 0), (2/3, 1/3, 1/3), (1/3, 2/3, 2/3)."""
    al = ((0.0, 0.0, z_al), (0.0, 0.0, 0.5 - z_al), (0.0, 0.0, -z_al), (0.0, 0.0, 0.5 + z_al))
    o = ((x_o, 0.0, 0.25), (0.0, x_o, 0.25), (-x_o, -x_o, 0.25),
         (-x_o, 0.0, 0.75), (0.0, -x_o, 0.75), (x_o, x_o, 0.75))  # fmt: skip
    out: list[Site] = []
    for tx, ty, tz in ((0.0, 0.0, 0.0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)):
        out += [(13, (x + tx) % 1.0, (y + ty) % 1.0, (w + tz) % 1.0) for x, y, w in al]
        out += [(8, (x + tx) % 1.0, (y + ty) % 1.0, (w + tz) % 1.0) for x, y, w in o]
    return tuple(out)


def _layered_update(table: dict, new: dict, name: str) -> None:
    """Add this feature's entries to a shared table; an entry another block already holds
    with another value is an error (two features' blocks merged must be reconciled, not
    silently overwritten)."""
    clash = sorted(str(k) for k in new if k in table and table[k] != new[k])
    if clash:
        raise RuntimeError(f'feature "layered lamellae": {name} already holds {clash} with '
                           "other values; reconcile the two blocks")
    table.update(new)


_layered_update(
    CRYSTALS,
    {
        "GaN": _hexagonal(
            "GaN", 3.189, 5.186, _wurtzite(31, 0.377), 0.5,
            "wurtzite P6_3mc, a = 3.189, c = 5.186 A (https://en.wikipedia.org/wiki/"
            "Gallium_nitride), u = 0.377 (https://www.arxiv.org/abs/1410.0984); B assumed",
        ),
        "AlN": _hexagonal(
            "AlN", 3.1117, 4.9788, _wurtzite(13, 0.382), 0.5,
            "wurtzite P6_3mc, a = 3.1117, c = 4.9788 A (https://en.wikipedia.org/wiki/"
            "Aluminium_nitride); u = 0.382 and B assumed",
        ),
        "SiC": _hexagonal(
            "SiC", 3.073, 10.053,
            ((14, 0.0, 0.0, 0.0), (14, 0.0, 0.0, 0.5), (14, 1 / 3, 2 / 3, 0.25),
             (14, 2 / 3, 1 / 3, 0.75), (6, 0.0, 0.0, 3 / 16), (6, 0.0, 0.0, 11 / 16),
             (6, 1 / 3, 2 / 3, 7 / 16), (6, 2 / 3, 1 / 3, 15 / 16)),
            0.3,
            "4H-SiC P6_3mc, a = 3.073, c = 10.053 A (https://en.wikipedia.org/wiki/"
            "Silicon_carbide); ideal tetrahedral positions (Si 2a/2b at z 0, 1/4, C 3/16 above); "
            "B assumed",
        ),
        "Al2O3": _hexagonal(
            "Al2O3", 4.7589, 12.991, _corundum(0.3521, 0.3065), 0.4,
            "corundum R-3c (hexagonal axes), a = 4.7589, c = 12.991 A, Al z = 0.3521, "
            "O x = 0.3065 (Finger & Hazen, J. Appl. Phys. 49, 5823 (1978), doi:10.1063/1.324598; "
            "https://aflow.org/p/A2B3_hR10_167_c_e-001); B assumed",
        ),
        "MgO": cubic(
            "MgO", 4.212, _translate(12, _FCC) + _translate(
                8, tuple(((x + 0.5) % 1.0, y, w) for x, y, w in _FCC)
            ), 0.4,
            "rock salt Fm-3m, a = 4.212 A (https://www.crystec.de/mgo-e.html); B assumed",
        ),
        "LaAlO3": cubic(
            "LaAlO3", 3.79, _perovskite(57, 13), 0.5,
            "pseudocubic stand-in a = 3.79 A of rhombohedral R-3c LaAlO3 (Howard, Kennedy & "
            "Chakoumakos; https://en.wikipedia.org/wiki/Lanthanum_aluminate): the 5 deg "
            "octahedral-tilt reflections dropped; B assumed",
        ),
        "DyScO3": cubic(
            "DyScO3", 3.97, _perovskite(66, 21), 0.5,
            "pseudocubic stand-in a = 3.97 A (d) of orthorhombic DyScO3 a 5.54, b 5.71, "
            "c 7.89 A (https://www.crystec.de/dysco3-e.html); B assumed",
        ),
        "SrRuO3": cubic(
            "SrRuO3", 3.93, _perovskite(38, 44), 0.5,
            "pseudocubic stand-in a = 3.93 A of Pbnm SrRuO3 (https://arxiv.org/pdf/2303.05114); "
            "B assumed",
        ),
        "BaTiO3": cubic(
            "BaTiO3", 4.0, _perovskite(56, 22), 0.5,
            "cubic stand-in a = 4.0 A of tetragonal BaTiO3 (a 3.99, c 4.04 A at room "
            "temperature; https://en.wikipedia.org/wiki/Barium_titanate); B assumed",
        ),
        "LSMO": cubic(
            "LSMO", 3.876, _perovskite(57, 25), 0.5,
            "pseudocubic La0.7Sr0.3MnO3, a = 3.876 A (https://arxiv.org/pdf/1210.5989), La on "
            "the mixed A site; B assumed",
        ),
        "YBCO": Crystal(
            "YBCO", 3.81921, 3.88594, 11.6841, 90.0, 90.0, 90.0,
            ((39, 0.5, 0.5, 0.5), (56, 0.5, 0.5, 0.18327), (56, 0.5, 0.5, 0.81673),
             (29, 0.0, 0.0, 0.0), (29, 0.0, 0.0, 0.35499), (29, 0.0, 0.0, 0.64501),
             (8, 0.0, 0.5, 0.0), (8, 0.5, 0.0, 0.37847), (8, 0.5, 0.0, 0.62153),
             (8, 0.0, 0.5, 0.37829), (8, 0.0, 0.5, 0.62171), (8, 0.0, 0.0, 0.15907),
             (8, 0.0, 0.0, 0.84093)),
            0.5,
            "YBa2Cu3O7 Pmmm at 295 K (Sharma, Rotella, Jorgensen & Rehn, Physica C 174, 409 "
            "(1991); https://srdata.nist.gov/CeramicDataPortal/Hts/U40010), the chain O1 "
            "(occupancy 0.91) taken as full; B assumed",
        ),
    },
    "CRYSTALS",
)  # fmt: skip
# END feature "layered lamellae"
# ---------------------------------------------------------------------------------------------


__all__ = [
    "CRYSTALS",
    "Crystal",
    "Reflections",
    "Site",
    "bragg_two_theta_rad",
    "cell_volume_a3",
    "crystal",
    "cubic",
    "d_spacing",
    "direct_basis",
    "extinction_distance_a",
    "g_vectors",
    "low_order_reflections",
    "reciprocal_basis",
    "reflections_for",
    "structure_factor_a",
]
