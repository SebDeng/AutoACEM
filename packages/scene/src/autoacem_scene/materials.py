"""What specimens are made of: phases, their composition, and their unit.

A :class:`Phase` is a material with a composition expressed as atoms per square
angstrom PER UNIT AMOUNT, in the phase's own unit:

- ``"nm"``: one nanometre of thickness (amorphous films, bulk, residue, ice);
- ``"layer"``: one layer of a 2D crystal (graphene, hBN, MoS2, WSe2).

Scattering only needs the composition, so crystalline phases are described by
the same numbers; ``kind`` is kept for the cheap texture terms (grain contrast)
and for labels.

API:

- ``ATOMIC_WEIGHT``: standard atomic weights, g/mol, for at least
  H, B, C, N, O, Si, S, Cu, Se, Mo, I, W, Au, Pb.
- ``composition_per_nm(density_g_cm3, formula)`` -> Composition per nm, the same
  arithmetic as ``autoacem.adapters.tem_optics.composition_per_nm``
  (this package depends only on numpy).
- ``layer_composition(cell_area_a2, formula_per_cell)`` -> Composition per layer.
- ``PHASES``: dict key -> Phase, with at least these keys and values:
  ``a-C`` (2.0 g/cm3, C), ``hydrocarbon`` (1.0 g/cm3, CH2: adsorbate, bubbles,
  contamination), ``PMMA`` (1.18 g/cm3, C5O2H8), ``SiNx`` (3.1 g/cm3, Si3N4,
  insulator), ``Si`` (2.329), ``Cu`` (8.96), ``Au`` (19.3), ``ice`` (0.93, H2O),
  ``MAPbI3`` (4.16, CH3NH3PbI3), for the lift-out half grid ``Pt`` (21.45), ``Mo``
  (10.28), ``Ga`` (5.91) and ``SrTiO3`` (5.12, insulator), and the layers
  ``graphene`` (a = 2.46 A, 2 C per cell -> 0.3816 C/A^2), ``hBN`` (a = 2.504 A,
  1 B + 1 N), ``MoS2`` (a = 3.16 A, 1 Mo + 2 S), ``WSe2`` (a = 3.28 A, 1 W + 2 Se).
  A FIB Pt/C deposit is not a phase: a world gives it as amounts of ``Pt``,
  ``a-C`` and ``Ga`` (``atoms_per_nm`` scales a deposit's composition to them), so
  its composition and density stay tunable without a scattering table per value.
- ``LATTICE_D_NM``: crystalline thickness phase -> the lattice spacing (nm) of its
  strongest low-index reflection (textbook values: Si (111) 0.3135, Cu (111)
  0.2087, Au (111) 0.2355, Pt (111) 0.2265, Mo (110) 0.2225, SrTiO3 (110) 0.2761,
  MAPbI3 0.316): the Bragg angle lambda / d of a bent crystal's contours (the
  procedural stand-in, the half grid's ``bend_model="procedural"``).
- ``CRYSTAL_KEY``: crystalline thickness phase -> its ``crystals.CRYSTALS`` key (Si,
  SrTiO3, Au, Cu, Pt, Mo), the link computed bend contours need (``contours``);
  amorphous phases and MAPbI3 have none.
- ``phase(key)`` -> Phase, raising KeyError with the list of known keys.
- For self-supporting thinned discs (a world that is not in this package), appended in
  blocks marked ``thinned_disc``: the atomic weights of Al, Cr, Mn, Fe, Ni, Zn, Y, Zr and
  Nb (IUPAC abridged standard values), the matrices ``Fe`` (alpha, 7.874) and ``SS316L``
  (austenitic 316L, 7.99) (its ``Al``, ``Ni`` and ``Al2O3`` are the layered-lamellae
  block's: 2.70, 8.90 and 3.986), and
  the second phases ``Ni3Al`` (gamma prime, 7.50), ``Al2Cu`` (theta, 4.35), ``Cr23C6``
  (M23C6, 6.97) and ``NbC`` (7.82), with their lattice spacings and ``CRYSTAL_KEY`` links
  (the matrices and Ni3Al: their grains show computed diffraction contrast).
- particles_on_film presets (at the end): calibration,
  beam-sensitive, catalyst and battery phases (MgO, polystyrene, PbI2, ZIF8, UiO66,
  HKUST1, ZSM5, W, WO3, ZrO2, NMC811, LiCoO2, LiFePO4, graphite, AuPd, Ge);
  ``LARGE_CELL_PHASES`` (the frameworks, whose tabulated spacing lies beyond 0.4 nm);
  ``CRITICAL_DOSE_E_A2`` (beam-sensitive phase -> critical dose, e/A^2),
  ``CRITICAL_DOSE_TEM_E_A2`` (a lower plane-wave tolerance where sourced) and
  ``beam_sensitive_attrs(key)`` (what an instance of the phase records of it).

A formula is either a mapping atomic number -> count, as ``tem_optics`` takes
it, or a plain chemical formula string such as ``"CH3NH3PbI3"`` (element
symbols with optional counts, no brackets), so the table below reads like the
chemistry it encodes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

#: (Z, atoms per square angstrom per unit amount), sorted by Z.
Composition = tuple[tuple[int, float], ...]
Unit = Literal["nm", "layer"]
Kind = Literal["amorphous", "crystalline", "layered"]
Formula = Mapping[int, float] | str

_AVOGADRO = 6.02214076e23

#: Standard atomic weights, g/mol (IUPAC abridged values; the same numbers as the
#: twin's ``tem_optics``, plus the few elements specimens here add).
ATOMIC_WEIGHT: dict[int, float] = {
    1: 1.008,
    5: 10.81,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    14: 28.085,
    16: 32.06,
    22: 47.867,
    29: 63.546,
    31: 69.723,
    34: 78.971,
    38: 87.62,
    42: 95.95,
    53: 126.904,
    74: 183.84,
    78: 195.084,
    79: 196.967,
    82: 207.2,
    # --- thinned_disc: the elements of thinned-disc metals and ceramics; IUPAC
    # abridged standard atomic weights (CIAAW, https://www.ciaaw.org/abridged-atomic-weights.htm)
    13: 26.982,
    24: 51.996,
    25: 54.938,
    26: 55.845,
    28: 58.693,
    30: 65.38,
    39: 88.906,
    40: 91.224,
    41: 92.906,
    # --- end thinned_disc ---
}

#: Element symbol -> atomic number, for the elements :data:`ATOMIC_WEIGHT` knows.
SYMBOL_Z: dict[str, int] = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "Si": 14,
    "S": 16,
    "Ti": 22,
    "Cu": 29,
    "Ga": 31,
    "Se": 34,
    "Sr": 38,
    "Mo": 42,
    "I": 53,
    "W": 74,
    "Pt": 78,
    "Au": 79,
    "Pb": 82,
    # --- thinned_disc ---
    "Al": 13,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Ni": 28,
    "Zn": 30,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    # --- end thinned_disc ---
}

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


@dataclass(frozen=True)
class Phase:
    key: str
    unit: Unit
    composition: Composition
    kind: Kind
    insulator: bool = False
    note: str = ""


def parse_formula(formula: Formula) -> dict[int, float]:
    """Atomic number -> count for a mapping or a formula string; repeated elements add.

    ``"CH3NH3PbI3"`` -> {1: 6, 6: 1, 7: 1, 53: 3, 82: 1}. Unknown symbols, empty
    formulas and non-positive counts are errors: a silently dropped element
    would change every cross section built on the phase.
    """
    counts: dict[int, float] = {}
    if isinstance(formula, str):
        text = formula.replace(" ", "")
        pos = 0
        for m in _TOKEN.finditer(text):
            if m.start() != pos:
                raise ValueError(f"cannot parse formula {formula!r} at {text[pos:]!r}")
            pos = m.end()
            sym, num = m.group(1), m.group(2)
            if sym not in SYMBOL_Z:
                raise ValueError(f"unknown element {sym!r} in formula {formula!r}")
            z = SYMBOL_Z[sym]
            counts[z] = counts.get(z, 0.0) + (float(num) if num else 1.0)
        if pos != len(text):
            raise ValueError(f"cannot parse formula {formula!r} at {text[pos:]!r}")
    else:
        for z, n in formula.items():
            counts[int(z)] = counts.get(int(z), 0.0) + float(n)
    if not counts:
        raise ValueError("a formula needs at least one element")
    for z, n in counts.items():
        if not (n > 0.0 and math.isfinite(n)):
            raise ValueError(f"element {z} has a non-positive count {n}")
        if z not in ATOMIC_WEIGHT:
            raise ValueError(f"no atomic weight for Z = {z}")
    return counts


def composition_per_nm(density_g_cm3: float, formula: Formula) -> Composition:
    """Atoms per A^2 in one nanometre of a material of this density and formula.

    Formula units per A^3 = rho N_A / M * 1e-24; one nm is 10 A of them.
    """
    if not (density_g_cm3 > 0.0 and math.isfinite(density_g_cm3)):
        raise ValueError("density must be positive and finite")
    counts = parse_formula(formula)
    mass = sum(ATOMIC_WEIGHT[z] * n for z, n in counts.items())
    units_per_a3 = float(density_g_cm3) * _AVOGADRO / mass * 1e-24
    return tuple((z, units_per_a3 * n * 10.0) for z, n in sorted(counts.items()))


def hexagonal_cell_area_a2(a_a: float) -> float:
    """Area of a 2D hexagonal cell of lattice parameter ``a_a`` (A): sqrt(3)/2 a^2."""
    return math.sqrt(3.0) / 2.0 * float(a_a) ** 2


def layer_composition(cell_area_a2: float, formula_per_cell: Formula) -> Composition:
    """Atoms per A^2 in one layer of a 2D crystal: atoms per cell / cell area."""
    if not (cell_area_a2 > 0.0 and math.isfinite(cell_area_a2)):
        raise ValueError("cell area must be positive and finite")
    counts = parse_formula(formula_per_cell)
    return tuple((z, n / float(cell_area_a2)) for z, n in sorted(counts.items()))


def _nm(
    key: str, density: float, formula: str, kind: Kind, note: str, *, insulator: bool = False
) -> Phase:
    return Phase(key, "nm", composition_per_nm(density, formula), kind, insulator, note)


def _layer(key: str, a_a: float, formula: str, note: str, *, insulator: bool = False) -> Phase:
    comp = layer_composition(hexagonal_cell_area_a2(a_a), formula)
    return Phase(key, "layer", comp, "layered", insulator, note)


# Textbook densities and lattice parameters; the insulator flag marks material that
# charges under the beam in bulk (a hook for nuisance terms; scattering ignores it).
PHASES: dict[str, Phase] = {
    p.key: p
    for p in (
        _nm("a-C", 2.0, "C", "amorphous", "amorphous carbon support film, 2.0 g/cm3"),
        _nm(
            "hydrocarbon",
            1.0,
            "CH2",
            "amorphous",
            "hydrocarbon adsorbate, bubbles and contamination, 1.0 g/cm3",
        ),
        _nm(
            "PMMA", 1.18, "C5O2H8", "amorphous", "PMMA transfer residue, 1.18 g/cm3", insulator=True
        ),
        _nm(
            "SiNx", 3.1, "Si3N4", "amorphous", "silicon nitride membrane, 3.1 g/cm3", insulator=True
        ),
        _nm("Si", 2.329, "Si", "crystalline", "silicon (lamellae, chip frames), 2.329 g/cm3"),
        _nm("Cu", 8.96, "Cu", "crystalline", "copper (grid bars), 8.96 g/cm3"),
        _nm("Au", 19.3, "Au", "crystalline", "gold (particles, films), 19.3 g/cm3"),
        _nm("Pt", 21.45, "Pt", "crystalline", "platinum (with a-C and Ga: FIB deposits), 21.45 g/cm3"),
        _nm("Mo", 10.28, "Mo", "crystalline", "molybdenum (lift-out grids), 10.28 g/cm3"),
        _nm("Ga", 5.91, "Ga", "amorphous", "gallium (FIB implantation and deposits), 5.91 g/cm3"),
        _nm(
            "SrTiO3", 5.12, "SrTiO3", "crystalline", "strontium titanate, 5.12 g/cm3", insulator=True
        ),
        _nm("ice", 0.93, "H2O", "amorphous", "amorphous ice, 0.93 g/cm3", insulator=True),
        _nm(
            "MAPbI3",
            4.16,
            "CH3NH3PbI3",
            "crystalline",
            "methylammonium lead iodide perovskite, 4.16 g/cm3",
        ),
        _layer("graphene", 2.46, "C2", "graphene, a = 2.46 A, 2 C per cell"),
        _layer(
            "hBN",
            2.504,
            "BN",
            "hexagonal boron nitride, a = 2.504 A, 1 B + 1 N per cell",
            insulator=True,
        ),
        _layer("MoS2", 3.16, "MoS2", "MoS2 (2H), a = 3.16 A, 1 Mo + 2 S per cell"),
        _layer("WSe2", 3.28, "WSe2", "WSe2 (2H), a = 3.28 A, 1 W + 2 Se per cell"),
        # --- thinned_disc: matrices and second phases of thinned 3 mm discs;
        # densities from the en.wikipedia.org infoboxes of the element or compound (read
        # 2026-10-15) unless noted. Al, Ni and Al2O3 are the
        # layered-lamellae block's (2.70, 8.90 and 3.986 g/cm3, sourced there) ---
        _nm("Fe", 7.874, "Fe", "crystalline", "alpha-iron, ferrite (bcc), 7.874 g/cm3"),
        _nm(
            "SS316L",
            7.99,
            "Fe0.6774Cr0.1832Ni0.1146Mo0.0146Mn0.0102",
            "crystalline",
            "austenitic stainless steel 316L (fcc), 7.99 g/cm3 (316L datasheets 7.99-8.03); "
            "atomic composition from the middle of the usual 316L limits (Cr 17, Ni 12, Mo 2.5, "
            "Mn 1, Fe bal. wt%; Si and C left out): assumed",
        ),
        _nm("Ni3Al", 7.50, "Ni3Al", "crystalline", "gamma prime Ni3Al (L1_2), 7.50 g/cm3"),
        _nm(
            "Al2Cu",
            4.35,
            "Al2Cu",
            "crystalline",
            "theta Al2Cu (I4/mcm, a = 6.067, c = 4.877 A, Z = 4: 4.35 g/cm3 computed)",
        ),
        _nm(
            "Cr23C6",
            6.97,
            "Cr23C6",
            "crystalline",
            "M23C6 carbide as Cr23C6 (Fm-3m, a = 10.65 A, 92 Cr + 24 C: 6.97 g/cm3 computed)",
        ),
        _nm("NbC", 7.82, "NbC", "crystalline", "niobium carbide (rock salt), 7.82 g/cm3"),
        # --- end thinned_disc ---
        # The support-film products' phases (worlds/_supports.py) are defined once, by other
        # blocks: SiO2 and TiO2 by the layered lamellae's (2.196
        # g/cm3; anatase, 3.78, both cited), Pd by the particles block's (12.02), AuPd by the
        # particles presets' (17.2, (111) 0.2318 nm) and GO by the nanosheets block's (the same
        # C2O0.8H0.4 per graphene cell, cited).
    )
}


#: Lattice spacing (nm) of the strongest low-index reflection of each crystalline thickness
#: phase (textbook lattice parameters): what decides whether a bent crystal's contours
#: leave a TEM contrast aperture (lambda / d against the acceptance).
LATTICE_D_NM: dict[str, float] = {
    "Si": 0.3135,  # (111), a = 5.431 A
    "Cu": 0.2087,  # (111), a = 3.615 A
    "Au": 0.2355,  # (111), a = 4.078 A
    "Pt": 0.2265,  # (111), a = 3.924 A
    "Mo": 0.2225,  # (110), a = 3.147 A (bcc)
    "SrTiO3": 0.2761,  # (110), a = 3.905 A
    "MAPbI3": 0.316,  # (004)/(220) of the tetragonal cell
    # --- thinned_disc: a strong low-index spacing, from the lattice. Ni and
    # Al2O3 are the layered-lamellae block's (0.2034, (111); 0.2551, (104)) ---
    "Al": 0.2338,  # (111), a = 4.0493 A
    "Fe": 0.2027,  # (110), a = 2.8665 A (bcc)
    "SS316L": 0.2076,  # (111), a = 3.595 A
    "Ni3Al": 0.2061,  # (111), a = 3.57 A
    "Al2Cu": 0.2371,  # (211), a = 6.067, c = 4.877 A
    "Cr23C6": 0.2050,  # (511)/(333), a = 10.65 A
    "NbC": 0.2581,  # (111), a = 4.470 A
    # --- end thinned_disc ---
}


#: Crystalline thickness phase -> its structure in ``crystals.CRYSTALS`` (the diffraction
#: contrast of bend contours, ``contours``). Amorphous phases have none; a crystalline phase
#: without an entry (MAPbI3: its tetragonal cell is not tabulated) shows no bend contours.
CRYSTAL_KEY: dict[str, str] = {
    "Si": "Si",
    "SrTiO3": "SrTiO3",
    "Au": "Au",
    "Cu": "Cu",
    "Pt": "Pt",
    "Mo": "Mo",
    # --- thinned_disc: the disc matrices and gamma prime ---
    "Al": "Al",
    "Fe": "Fe",
    "SS316L": "SS316L",
    "Ni": "Ni",
    "Ni3Al": "Ni3Al",
    "Al2O3": "Al2O3",
    # --- end thinned_disc ---
}


# --- microtome_sections (their world is not in this package) ----------------------------------
# Embedding resins, polymers, stains and battery or catalyst particles for ultramicrotomed
# sections. A resin's cured density is not published (only its liquids'),
# so the Spurr value is an assumption inside the 1.10-1.25 g/cm3 prior there; a world scales any
# phase's amount to another density.
# Epoxy, PVDF, SiO2 and Al2O3 are the layered-lamellae block's and
# LiFePO4 the particles-presets block's (below), one definition per key: epoxy C21H24O4
# (DGEBA as the proxy formula) at a cited 1.15 g/cm3, where this block had the cured EMbed
# 812 mix C1000H1516N3O340 at an assumed 1.20 (the presets draw the matrix density from
# 1.10-1.25 in any case); PVDF 1.78 (Cernak 2020; this block 1.79, PNNL-15870); SiO2 2.196
# (this block 2.20); Al2O3 sapphire 3.986 with its (104) spacing 0.2551 nm (this block 3.95
# and (113) 0.2085 nm); LiFePO4 3.60 with (111) 0.3480 nm (this block (311) 0.2520 nm).
ATOMIC_WEIGHT.update(
    {3: 6.94, 9: 18.998, 13: 26.982, 15: 30.974, 25: 54.938, 26: 55.845, 27: 58.933,
     28: 58.693, 44: 101.07, 76: 190.23}
)  # fmt: skip
SYMBOL_Z.update(
    {"Li": 3, "F": 9, "Al": 13, "P": 15, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Ru": 44,
     "Os": 76}
)  # fmt: skip
PHASES.update(
    {
        p.key: p
        for p in (
            _nm("formvar", 1.23, "C5H8O2", "amorphous",
                "Formvar (polyvinyl formal) support film, 1.23 g/cm3",
                insulator=True),
            _nm("spurr", 1.20, "C1000H1578N1O270", "amorphous",
                "cured Spurr resin (firm); composition from the formulation; "
                "1.20 g/cm3 assumed", insulator=True),
            _nm("PS", 1.06, "C8H8", "amorphous", "polystyrene, 1.06 g/cm3 (PNNL-15870)",
                insulator=True),
            _nm("PB", 0.91, "C4H6", "amorphous",
                "polybutadiene rubber, 0.91 g/cm3 (textbook, assumed)", insulator=True),
            _nm("PI", 0.92, "C5H8", "amorphous", "polyisoprene, 0.92 g/cm3 (PNNL-15870)",
                insulator=True),
            _nm("PC", 1.20, "C16H14O3", "amorphous", "polycarbonate, 1.20 g/cm3 (PNNL-15870)",
                insulator=True),
            _nm("nylon6", 1.14, "C6H11NO", "amorphous", "nylon 6, 1.14 g/cm3 (PNNL-15870)",
                insulator=True),
            _nm("OsO2", 11.37, "OsO2", "amorphous",
                "osmium stain as deposited (OsO4 reduced on C=C), 11.37 g/cm3 (textbook OsO2)"),
            _nm("RuO2", 6.97, "RuO2", "amorphous",
                "ruthenium stain as deposited (RuO4 reduced), 6.97 g/cm3 (textbook RuO2)"),
            _nm("NMC111", 4.77, "Li3Ni1Mn1Co1O6", "crystalline",
                "LiNi1/3Mn1/3Co1/3O2 cathode, 4.77 g/cm3 from a = 2.86 A, c = 14.2 A, Z = 3 "
                "(lattice assumed)"),
        )
    }
)  # fmt: skip
LATTICE_D_NM.update(
    {
        "NMC111": 0.2035,  # (104), a = 2.86 A, c = 14.2 A ((003) at 0.473 nm is the strongest)
    }
)
#: Which phases a heavy-metal stain reacts with, and the carbon atoms of each per stained site
#: (one stain unit per site at full uptake): OsO4 adds to C=C double bonds (one per C4H6 of
#: polybutadiene, per C5H8 of polyisoprene) and not to saturated or aromatic phases; RuO4
#: oxidises aromatic rings (one per C8H8 of polystyrene, two per C16H14O3 of polycarbonate)
#: and C=C bonds as well.
STAIN_CARBONS_PER_SITE: dict[str, dict[str, float]] = {
    "OsO4": {"PB": 4.0, "PI": 5.0},
    "RuO4": {"PS": 8.0, "PC": 8.0, "PB": 4.0, "PI": 5.0},
}
# --- end microtome_sections -------------------------------------------------------------------


def atoms_per_nm(phase_key: str) -> float:
    """Atoms per A^2 in one unit amount of a phase (one nm, or one layer): the number
    density that turns a deposit's composition into amounts of pure phases."""
    return float(sum(n for _, n in phase(phase_key).composition))


def phase(key: str) -> Phase:
    """The phase called ``key``; KeyError lists the known keys."""
    try:
        return PHASES[key]
    except KeyError:
        raise KeyError(f"unknown phase {key!r}; known: {', '.join(sorted(PHASES))}") from None


# --- MEMS-chip world (not in this package) ----------------------------------------------------
# SiO2: a window grid's SiO2 underlayer and an in-situ chip's heater cap; W: a MEMS heater's
# metal. SiO2 is the layered-lamellae block's below (2.196 g/cm3, sourced) and W the
# particles-presets block's at the end (19.25 g/cm3, as here).
LATTICE_D_NM["W"] = 0.2238  # (110), a = 3.165 A (bcc)
# --- end of the MEMS-chip block ---------------------------------------------------------------

# --- window layouts of MEMS chips (not in this package) ----------------------------------------
# a-Si: the amorphous "pure Si" membranes of 5-15 nm,
# about 2 % less dense than the crystal (2.29 g/cm3). SiO2 and single-crystal Si membranes
# use the phases above, and SiC the layered lamellae's below.
# SiC is defined once, by the layered-lamellae block (3.21 g/cm3,
# cited; 4H, with its crystal structure and (10-11) spacing 0.2573 nm). Single-crystal 3C membranes
# have the (111) spacing 0.2517 nm (a = 4.3596 A): a spec sets it with ``layout_bend_d_nm`` where
# its windows' bend contours should read it.
PHASES["a-Si"] = _nm("a-Si", 2.29, "Si", "amorphous", "amorphous silicon membranes, 2.29 g/cm3")
# --- end of the window-layouts block -----------------------------------------------------------


# ---------------------------------------------------------------------------------------------
# BEGIN feature "layered lamellae" (worlds/layer_stacks.py): the phases of device,
# oxide-film, III-nitride, battery and solar-cell stacks. Appended to the tables above; no
# entry above changes. Densities are room-temperature bulk values with their source in the
# note ("(d)": derived from the cell named there); a film's lower density is a stack
# parameter (a vacuum share of the layer), not a phase.
# ---------------------------------------------------------------------------------------------

def _layered_update(table: dict, new: dict, name: str) -> None:
    """Add this feature's entries to a shared table; an entry another block already holds
    with another value is an error (two features' blocks merged must be reconciled, not
    silently overwritten)."""
    clash = sorted(str(k) for k in new if k in table and table[k] != new[k])
    if clash:
        raise RuntimeError(f'feature "layered lamellae": {name} already holds {clash} with '
                           "other values; reconcile the two blocks")
    table.update(new)


#: CIAAW abridged standard atomic weights (https://www.ciaaw.org/abridged-atomic-weights.htm).
_layered_update(
    ATOMIC_WEIGHT,
    {3: 6.94, 9: 18.998, 11: 22.990, 12: 24.305, 13: 26.982, 20: 40.078, 21: 44.956,
     25: 54.938, 27: 58.933, 28: 58.693, 39: 88.906, 44: 101.07, 50: 118.71, 56: 137.33,
     57: 138.91, 58: 140.12, 66: 162.50, 72: 178.49, 73: 180.95},
    "ATOMIC_WEIGHT",
)  # fmt: skip
_layered_update(
    SYMBOL_Z,
    {"Li": 3, "F": 9, "Na": 11, "Mg": 12, "Al": 13, "Ca": 20, "Sc": 21, "Mn": 25, "Co": 27,
     "Ni": 28, "Y": 39, "Ru": 44, "Sn": 50, "Ba": 56, "La": 57, "Ce": 58, "Dy": 66, "Hf": 72,
     "Ta": 73},
    "SYMBOL_Z",
)  # fmt: skip

_WP = "https://en.wikipedia.org/wiki/"
_DENS = _WP + "Densities_of_the_elements_(data_page)"
_layered_update(
    PHASES,
    {
        p.key: p
        for p in (
            _nm("SiO2", 2.196, "SiO2", "amorphous",
                f"amorphous silica (ILD, STI, under-layers), 2.196 g/cm3 ({_WP}Silicon_dioxide)",
                insulator=True),
            _nm("SiCOH", 1.4, "Si15C20O25H40", "amorphous",
                "dense low-k SiCOH, at.% the midpoint of IBM's ranges (US patent 7030468); "
                "1.4 g/cm3 assumed (no public table; porous SiCOH is this phase with a "
                "vacuum share)", insulator=True),
            _nm("HfO2", 9.68, "HfO2", "crystalline",
                f"hafnia (high-k), 9.68 g/cm3 ({_WP}Hafnium(IV)_oxide)", insulator=True),
            _nm("TiN", 5.21, "TiN", "crystalline",
                f"titanium nitride (liners, gates), 5.21 g/cm3 ({_WP}Titanium_nitride)"),
            _nm("TaN", 14.3, "TaN", "crystalline",
                f"tantalum nitride (Cu barrier), 14.3 g/cm3 ({_WP}Tantalum_nitride)"),
            # W: the particles-presets block's (19.25 g/cm3, the element's article and the
            # X-ray density of the a = 3.165 A cell below)
            _nm("Co", 8.86, "Co", "crystalline", f"cobalt (local lines), 8.86 g/cm3 ({_DENS})"),
            _nm("Al", 2.70, "Al", "crystalline", f"aluminium (lines, foils), 2.70 g/cm3 ({_DENS})"),
            _nm("Ni", 8.90, "Ni", "crystalline", f"nickel (gates, ohmics), 8.90 g/cm3 ({_DENS})"),
            _nm("Ti", 4.506, "Ti", "crystalline",
                f"titanium (ohmics), 4.506 g/cm3 ({_WP}Titanium)"),
            _nm("YBCO", 6.38, "YBa2Cu3O7", "crystalline",
                "YBa2Cu3O7, 6.38 g/cm3 (d) from the 295 K cell a 3.8192, b 3.8859, c 11.684 A "
                "(Sharma et al., Physica C 174, 409 (1991); "
                "https://srdata.nist.gov/CeramicDataPortal/Hts/U40010)"),
            _nm("LaAlO3", 6.52, "LaAlO3", "crystalline",
                f"lanthanum aluminate, 6.52 g/cm3 ({_WP}Lanthanum_aluminate)", insulator=True),
            _nm("DyScO3", 6.9, "DyScO3", "crystalline",
                "dysprosium scandate, 6.9 g/cm3 (https://www.crystec.de/dysco3-e.html)",
                insulator=True),
            _nm("MgO", 3.58, "MgO", "crystalline",
                f"magnesia, 3.58 g/cm3 ({_WP}Magnesium_oxide)", insulator=True),
            _nm("LSMO", 6.46, "La0.7Sr0.3MnO3", "crystalline",
                "La0.7Sr0.3MnO3, 6.46 g/cm3 (d) from a pseudocubic 3.876 A "
                "(https://arxiv.org/pdf/1210.5989)"),
            _nm("BaTiO3", 6.02, "BaTiO3", "crystalline",
                f"barium titanate, 6.02 g/cm3 ({_WP}Barium_titanate)", insulator=True),
            _nm("SrRuO3", 6.51, "SrRuO3", "crystalline",
                "strontium ruthenate, 6.51 g/cm3 (d) from Pbnm a 5.5670, b 5.5304, c 7.8446 A "
                "(https://arxiv.org/pdf/2303.05114)"),
            _nm("CeO2", 7.22, "CeO2", "crystalline",
                f"ceria (buffer layers), 7.22 g/cm3 ({_WP}Cerium(IV)_oxide)", insulator=True),
            _nm("Al2O3", 3.986, "Al2O3", "crystalline",
                f"sapphire, 3.986 g/cm3 ({_WP}Aluminium_oxide)", insulator=True),
            _nm("GaN", 6.1, "GaN", "crystalline",
                f"gallium nitride (wurtzite), 6.1 g/cm3 ({_WP}Gallium_nitride)"),
            _nm("AlN", 3.255, "AlN", "crystalline",
                f"aluminium nitride (wurtzite), 3.255 g/cm3 ({_WP}Aluminium_nitride)",
                insulator=True),
            _nm("SiC", 3.21, "SiC", "crystalline",
                f"silicon carbide (4H), 3.21 g/cm3 ({_WP}Silicon_carbide)"),
            _nm("NMC811", 4.72, "LiNi0.8Mn0.1Co0.1O2", "crystalline",
                "NMC811 cathode, 4.72 g/cm3 (d) from R-3m a 2.8856, c 14.2471 A "
                "(https://pubs.rsc.org/en/content/articlepdf/2022/ya/d2ya00211f)"),
            _nm("LiCoO2", 5.05, "LiCoO2", "crystalline",
                "lithium cobalt oxide, 5.05 g/cm3 (d) from R-3m a 2.8155, c 14.052 A "
                f"({_WP}Lithium_cobalt_oxide)"),
            _nm("epoxy", 1.15, "C21H24O4", "amorphous",
                "epoxy infiltrating pores (DGEBA as the proxy formula), 1.15 g/cm3, 1.1-1.3 "
                "by resin (https://arxiv.org/pdf/2507.11453)", insulator=True),
            _nm("PVDF", 1.78, "C2H2F2", "amorphous",
                "PVDF binder, 1.78 g/cm3 (Cernak et al., Energy Technol. 2020, "
                "doi:10.1002/ente.202000676)", insulator=True),
            _nm("FTO", 6.85, "SnO2", "crystalline",
                f"fluorine-doped tin oxide (F ignored), 6.85 g/cm3 ({_WP}Tin(IV)_oxide)"),
            _nm("TiO2", 3.78, "TiO2", "crystalline",
                f"titania (anatase), 3.78 g/cm3 ({_WP}Titanium_dioxide)",
                insulator=True),  # undoped anatase charges in bulk
            _nm("spiro_OMeTAD", 1.35, "C81H68N4O8", "amorphous",
                "spiro-OMeTAD hole conductor, 1.35 g/cm3 (a predicted value, "
                "https://chemicalbook.com/CAS_207739-72-8.htm)", insulator=True),
            _nm("soda_lime_glass", 2.53, "Si12.24Na4.55Ca1.616Mg1O29.37", "amorphous",
                "soda-lime glass, 73 SiO2 / 14 Na2O / 9 CaO / 4 MgO wt% as atoms, 2.53 g/cm3 "
                f"({_WP}Soda%E2%80%93lime_glass)", insulator=True),
        )
    },
    "PHASES",
)  # fmt: skip

_layered_update(
    LATTICE_D_NM,
    {
        "HfO2": 0.3157,  # (-111), monoclinic
        "TiN": 0.2120,  # (200), a = 4.241 A
        "TaN": 0.2505,  # (111) of fcc delta-TaN, a = 4.34 A
        "W": 0.2238,  # (110), a = 3.165 A (bcc)
        "Co": 0.2023,  # (002), hcp
        "Al": 0.2338,  # (111), a = 4.050 A
        "Ni": 0.2034,  # (111), a = 3.524 A
        "Ti": 0.2243,  # (10-11), hcp
        "YBCO": 0.2727,  # (103), crystals.CRYSTALS["YBCO"]
        "LaAlO3": 0.2680,  # (110), pseudocubic a = 3.79 A
        "DyScO3": 0.2807,  # (110), pseudocubic a = 3.97 A
        "MgO": 0.2106,  # (200), a = 4.212 A
        "LSMO": 0.2741,  # (110), pseudocubic a = 3.876 A
        "BaTiO3": 0.2828,  # (110), a = 4.0 A
        "SrRuO3": 0.2779,  # (110), pseudocubic a = 3.93 A
        "CeO2": 0.3124,  # (111), a = 5.411 A
        "Al2O3": 0.2551,  # (104), hexagonal axes a = 4.7589, c = 12.991 A
        "GaN": 0.2438,  # (10-11), a = 3.189, c = 5.186 A
        "AlN": 0.2370,  # (10-11), a = 3.1117, c = 4.9788 A
        "SiC": 0.2573,  # (10-11) of 4H, a = 3.073, c = 10.053 A
        "NMC811": 0.2046,  # (104); (003) at 0.475 nm is the strongest
        "LiCoO2": 0.2003,  # (104); (003) at 0.468 nm is the strongest
        "FTO": 0.3350,  # (110) of SnO2, a = 4.737 A
        "TiO2": 0.3517,  # (101) of anatase
    },
    "LATTICE_D_NM",
)

_layered_update(
    CRYSTAL_KEY,
    {
        name: name
        for name in ("GaN", "AlN", "SiC", "Al2O3", "MgO", "LaAlO3", "DyScO3", "YBCO", "SrRuO3",
                     "BaTiO3", "LSMO")
    },
    "CRYSTAL_KEY",
)  # fmt: skip
# END feature "layered lamellae"
# ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------
# BEGIN feature "liftout-grids" (worlds/_liftout.py): beryllium, the carrier of the
# Be half-ring lift-out grid. Appended; no entry above changes.
# ---------------------------------------------------------------------------------------------


def _liftout_update(table: dict, new: dict, name: str) -> None:
    """Add this feature's entries to a shared table; an entry another block holds with another
    value is an error (two blocks must be reconciled)."""
    clash = sorted(str(k) for k in new if k in table and table[k] != new[k])
    if clash:
        raise RuntimeError(f'feature "liftout-grids": {name} already holds {clash} with other '
                           "values; reconcile the two blocks")
    table.update(new)


#: CIAAW abridged standard atomic weight (https://www.ciaaw.org/abridged-atomic-weights.htm).
_liftout_update(ATOMIC_WEIGHT, {4: 9.0122}, "ATOMIC_WEIGHT")
_liftout_update(SYMBOL_Z, {"Be": 4}, "SYMBOL_Z")
_liftout_update(
    PHASES,
    {"Be": _nm("Be", 1.848, "Be", "crystalline",
               f"beryllium (lift-out half rings), 1.848 g/cm3 ({_DENS})")},
    "PHASES",
)  # fmt: skip
#: Be (10-11), hcp a = 2.2858, c = 3.5843 A: d = 0.17328 nm.
_liftout_update(LATTICE_D_NM, {"Be": 0.1733}, "LATTICE_D_NM")
# END feature "liftout-grids"
# ---------------------------------------------------------------------------------------------


# --- films on chips and TMD morphologies (worlds/films_on_grid.py, worlds/_tmd.py), appended
# 2026-10-15 ------------------------------------------------------------------------------------
# WS2 and MoSe2 layers for TMD films and heterostacks:
# 2H-WS2 a = 3.1599 A (synchrotron XRD at 300 K, arXiv 1906.06769), 2H-MoSe2 a = 3.299 A
# (arXiv cond-mat/0107541, Table I); one metal and two chalcogens per cell.
PHASES.update(
    {
        p.key: p
        for p in (
            _layer("WS2", 3.1599, "WS2", "WS2 (2H), a = 3.1599 A, 1 W + 2 S per cell"),
            _layer("MoSe2", 3.299, "MoSe2", "MoSe2 (2H), a = 3.299 A, 1 Mo + 2 Se per cell"),
            # dry-stamp residue: polydimethylsiloxane,
            # (C2H6OSi)n; assumed: the textbook 0.97 g/cm3 of PDMS (cured stamps ~1.03)
            _nm(
                "PDMS",
                0.97,
                "C2H6OSi",
                "amorphous",
                "PDMS stamp residue, 0.97 g/cm3",
                insulator=True,
            ),
        )
    }
)
# --- end of the films-on-chips block --------------------------------------------------------------


__all__ = [
    "ATOMIC_WEIGHT",
    "CRYSTAL_KEY",
    "LATTICE_D_NM",
    "PHASES",
    "SYMBOL_Z",
    "Composition",
    "Formula",
    "Kind",
    "Phase",
    "Unit",
    "atoms_per_nm",
    "composition_per_nm",
    "hexagonal_cell_area_a2",
    "layer_composition",
    "parse_formula",
    "phase",
]


# ---------------------------------------------------------------------------------------------
# particles_on_film world: the elements and phases of
# nanoparticles, catalysts and their supports, salt left by buffers, and dust. Standard atomic
# weights (IUPAC abridged), textbook densities and the spacing of each crystal's strongest
# low-index reflection (powder-diffraction values: fcc metals (111), CeO2 (111), anatase
# (101), wurtzite ZnO (101), magnetite (311), gamma alumina (400), rock salt (200)).
# Ni, CeO2, TiO2 and SiO2 are the layered-lamellae block's, whose
# densities carry a source (Ni 8.90, CeO2 7.22, TiO2 3.78 anatase, SiO2 2.196 g/cm3; this
# block had 8.908, 7.22, 3.89 and 2.2); gamma alumina is ``gamma_Al2O3``, since that block's
# ``Al2O3`` is corundum (3.986 g/cm3, with a crystal structure).
# ---------------------------------------------------------------------------------------------

ATOMIC_WEIGHT.update(
    {11: 22.990, 13: 26.982, 17: 35.45, 26: 55.845, 28: 58.693, 30: 65.38, 46: 106.42,
     47: 107.868}
)  # fmt: skip
# Ce (58) is the layered-lamellae block's CIAAW abridged 140.12;
# this block had 140.116.
SYMBOL_Z.update(
    {"Na": 11, "Al": 13, "Cl": 17, "Fe": 26, "Ni": 28, "Zn": 30, "Pd": 46, "Ag": 47, "Ce": 58}
)
PHASES.update(
    {
        p.key: p
        for p in (
            _nm("Pd", 12.02, "Pd", "crystalline", "palladium (particles), 12.02 g/cm3"),
            _nm("Ag", 10.49, "Ag", "crystalline", "silver (particles), 10.49 g/cm3"),
            _nm("ZnO", 5.61, "ZnO", "crystalline", "zinc oxide (wurtzite), 5.61 g/cm3",
                insulator=True),
            _nm("Fe3O4", 5.17, "Fe3O4", "crystalline", "magnetite (spinel), 5.17 g/cm3"),
            _nm("gamma_Al2O3", 3.65, "Al2O3", "crystalline", "gamma alumina (catalyst "
                "support), 3.65 g/cm3", insulator=True),
            _nm("carbon_black", 1.8, "C", "amorphous", "carbon black (turbostratic, catalyst "
                "support), 1.8 g/cm3"),
            _nm("NaCl", 2.165, "NaCl", "crystalline", "rock salt (dried buffer), 2.165 g/cm3",
                insulator=True),
            _nm("cellulose", 1.5, "C6H10O5", "amorphous", "cellulose (paper and cloth fibres), "
                "1.5 g/cm3", insulator=True),
        )
    }
)  # fmt: skip
LATTICE_D_NM.update(
    {
        "Pd": 0.2246,  # (111), a = 3.891 A
        "Ag": 0.2359,  # (111), a = 4.086 A
        "ZnO": 0.2476,  # wurtzite (101)
        "Fe3O4": 0.2532,  # (311), a = 8.396 A
        "gamma_Al2O3": 0.1977,  # gamma (400), a = 7.91 A
        "NaCl": 0.2820,  # (200), a = 5.640 A
    }
)


# ---------------------------------------------------------------------------------------------
# particles_on_film presets: calibration standards, beam-
# sensitive crystals, catalysts and battery powders. Standard atomic weights (IUPAC abridged);
# densities from the cited unit cell or framework density (computed: Z M / (N_A V)) or the
# cited handbook value.
# ``CRITICAL_DOSE_E_A2`` marks the beam-sensitive phases: the dose (e/A^2, room temperature,
# 200-300 kV, the lowest documented criterion) at which their crystal is lost; a particle of
# such a phase carries ``beam_sensitive`` and ``critical_dose_e_a2`` in its labels. A dose
# ledger per region of a world (what earlier views spent) is not modelled.
# ---------------------------------------------------------------------------------------------

ATOMIC_WEIGHT.update(
    {3: 6.94, 12: 24.305, 15: 30.974, 25: 54.938, 27: 58.933, 32: 72.630, 40: 91.224}
)
SYMBOL_Z.update({"Li": 3, "Mg": 12, "P": 15, "Mn": 25, "Co": 27, "Ge": 32, "Zr": 40})


def _append_phases(new: tuple[Phase, ...]) -> None:
    """Add phases, refusing a key another block already holds (a sibling branch's phase of
    the same name would otherwise be overwritten without a word after a merge)."""
    clash = sorted(p.key for p in new if p.key in PHASES and PHASES[p.key] != p)
    if clash:
        raise RuntimeError(f"phase keys defined twice: {clash}")
    PHASES.update({p.key: p for p in new})


# MgO, NMC811 and LiCoO2 are the layered-lamellae block's (3.58,
# 4.72 and 5.05 g/cm3; its NMC811 is computed from a refined cell, this block's 4.78 from a
# typical one), and so are their spacings: NMC811 and LiCoO2 keep (104), 0.2046 and 0.2003 nm,
# the reflection whose Bragg angle leaves an objective aperture (the layered grains' contrast),
# where this block had their strongest, (003) at 0.4733 and 0.4683 nm.
_append_phases(
        (
            _nm("polystyrene", 1.05, "C8H8", "amorphous", "polystyrene latex spheres, 1.05 "
                "g/cm3 (Agar Scientific calibration standards); shrink ~2 % within seconds "
                "and ~14 % after 15 min in the beam (PMC4167718)", insulator=True),
            _nm("PbI2", 6.16, "PbI2", "crystalline", "lead iodide plates (hexagonal, a = 4.557, "
                "c = 6.979 A; 6.16 g/cm3, en.wikipedia.org/wiki/Lead(II)_iodide), the product "
                "of MAPbI3 under the beam: above ~65 e/A^2 in a 3.8 nm nanosheet at 200 kV "
                "(Yuan et al., Nature 647, 364 (2025)), ~450-520 e/A^2 in thicker crystals "
                "(Li et al., Joule 3, 2854 (2019), doi 10.1016/j.joule.2019.08.016); itself "
                "reduced to Pb under further irradiation (arXiv 2009.04086; summary): critical "
                "dose not measured, assumed 300 e/A^2 (Pb particles form in a lead halide "
                "nanosheet after ~1e3 e/A^2 at 200 kV, doi 10.1021/acsnano.6b08324; summary)",
                insulator=True),
            _nm("ZIF8", 0.92, "C8H10N4Zn", "crystalline", "ZIF-8 (Zn(mIm)2, I-43m, a = 17.0116 A, "
                "Z = 12: 0.92 g/cm3 computed); critical dose 35.6 +- 8.4 e/A^2 for {110} and "
                "11.4 +- 3.0 for {431} (37 % Bragg loss; chemrxiv 6634cfcb21291e5d1d56a493)",
                insulator=True),
            _nm("UiO66", 1.24, "C48H28O32Zr6", "crystalline", "UiO-66 (Zr6O4(OH)4(BDC)6, Fm-3m, "
                "a = 20.7551 A, Z = 4: 1.24 g/cm3 computed); critical dose ~17 e/A^2, where "
                "UiO-66(Zr)'s high-order reflections start to fade (review: Nanoscale Horiz. "
                "9, 900 (2024), pubs.rsc.org/nh/article/9/6/900; summary); UiO-66(Hf) "
                "30.3 e/A^2 at 1 e/A^2/s (Nat. Commun. (2025), doi 10.1038/s41467-024-55632-w; "
                "summary)", insulator=True),
            _nm("HKUST1", 0.88, "C18H6Cu3O12", "crystalline", "HKUST-1 (Cu3(BTC)2, Fm-3m, "
                "a = 26.343 A, Z = 16: 0.88 g/cm3 computed; Chui et al., Science 283, 1148 "
                "(1999)); critical dose not measured in any source found, assumed 5 e/A^2: "
                "named among the most beam-sensitive MOFs, below ZIF-8's 11.4 and UiO-66's ~17",
                insulator=True),
            _nm("ZSM5", 1.79, "SiO2", "crystalline", "ZSM-5 (MFI, framework density 17.9 T / "
                "1000 A^3, siliceous: 1.79 g/cm3 computed; IZA structure atlas); critical dose "
                "~300 e/A^2 (review: Electron beam damages in zeolites, Microporous Mesoporous "
                "Mater. (2023), sciencedirect pii S1387181123004110; summary)", insulator=True),
            _nm("W", 19.25, "W", "crystalline", "tungsten (bcc, particles), 19.25 g/cm3 "
                "(en.wikipedia.org/wiki/Tungsten)"),
            _nm("WO3", 7.16, "WO3", "crystalline", "tungsten trioxide (W particles' oxide skin), "
                "7.16 g/cm3 (en.wikipedia.org/wiki/Tungsten_trioxide)", insulator=True),
            _nm("ZrO2", 5.68, "ZrO2", "crystalline", "zirconia (catalyst support), 5.68 g/cm3 "
                "(en.wikipedia.org/wiki/Zirconium_dioxide)", insulator=True),
            _nm("LiFePO4", 3.60, "LiFePO4", "crystalline", "lithium iron phosphate cathode "
                "(olivine, 3.60 g/cm3 computed; en.wikipedia.org/wiki/Lithium_iron_phosphate)",
                insulator=True),
            _nm("graphite", 2.20, "C", "crystalline", "graphite anode powder, 2.20 g/cm3 "
                "(2.09-2.23, en.wikipedia.org/wiki/Graphite; assumed mid-range)"),
            _nm("AuPd", 17.2, "Au0.684Pd0.316", "crystalline", "Au/Pd 80/20 wt sputter and "
                "shadowing alloy, 17.2 g/cm3 (ideal mixing of 19.3 and 12.02; assumed)"),
            _nm("Ge", 5.323, "Ge", "amorphous", "germanium shadowing (evaporated, amorphous), "
                "5.323 g/cm3 (en.wikipedia.org/wiki/Germanium)"),
        )
)  # fmt: skip
LATTICE_D_NM.update(
    {
        "MgO": 0.2106,  # (200), a = 4.212 A
        "PbI2": 0.3435,  # (101), a = 4.557, c = 6.979 A (its (001) lies at 0.698 nm)
        "ZIF8": 1.203,  # (011), a = 17.0116 A
        "UiO66": 1.198,  # (111), a = 20.7551 A
        "HKUST1": 1.521,  # (111), a = 26.343 A
        "ZSM5": 0.385,  # the strong (501)/(051) group near 23 deg 2theta (Cu K-alpha)
        "W": 0.2238,  # (110), a = 3.165 A (bcc)
        "WO3": 0.3840,  # (002) of monoclinic WO3, c = 7.68 A
        "ZrO2": 0.2960,  # tetragonal (101)
        "LiFePO4": 0.3480,  # (111) of the olivine cell (a = 10.33, b = 6.01, c = 4.69 A)
        "graphite": 0.3350,  # (002)
        "AuPd": 0.2318,  # (111), Vegard between Au and Pd
    }
)
#: Porous frameworks whose tabulated spacing (``LATTICE_D_NM``) lies beyond 0.4 nm (a MOF's
#: (011) or (111) near 1.2-1.5 nm). The layered cathodes NMC811 and LiCoO2 were here with
#: their (003) near 0.47 nm until the integration gave them (104), 0.20 nm (above).
LARGE_CELL_PHASES: frozenset[str] = frozenset({"ZIF8", "UiO66", "HKUST1"})
#: Beam-sensitive phases: critical dose (e/A^2), the lowest documented criterion at room
#: temperature, 200-300 kV, scanned or parallel beam as the source measured it (sources in
#: each phase's note; a world spec's
#: ``critical_dose_e_a2`` overrides its main material's).
CRITICAL_DOSE_E_A2: dict[str, float] = {
    # (001) face at 300 kV, Dt 30-41 e/A^2 ((100): 210-500; 13-16 at 80 kV): Chen et al.,
    # arXiv 2004.12262 (2020); tetragonal to orthorhombic after ~32 e/A^2 in 4D-STEM at
    # 200 kV: Yuan et al., Nature 647, 364 (2025)
    "MAPbI3": 30.0,
    "ZIF8": 11.4,  # {431}, chemrxiv 6634cfcb21291e5d1d56a493
    "UiO66": 17.0,  # high-order reflections fade (summary; see its note)
    "HKUST1": 5.0,  # assumed (see its note)
    "ZSM5": 300.0,  # review value (summary; see its note)
    "PbI2": 300.0,  # assumed (see its note)
}
#: Where a source gives a lower tolerance for plane-wave (TEM) imaging than the dose above:
#: MAPbI3, 6 e/A^2, "five to ten times" below what 4D-STEM tolerates (Yuan et al., Nature
#: 647, 364 (2025)).
CRITICAL_DOSE_TEM_E_A2: dict[str, float] = {"MAPbI3": 6.0}


def beam_sensitive_attrs(key: str) -> dict[str, float | int]:
    """What an instance of phase ``key`` records of its beam sensitivity: ``beam_sensitive``
    1 and ``critical_dose_e_a2`` for a phase in ``CRITICAL_DOSE_E_A2`` (and
    ``critical_dose_tem_e_a2`` where ``CRITICAL_DOSE_TEM_E_A2`` gives one), nothing
    otherwise (particles_on_film presets, 2026-10-15)."""
    dose = CRITICAL_DOSE_E_A2.get(key)
    if dose is None:
        return {}
    out: dict[str, float | int] = {"beam_sensitive": 1, "critical_dose_e_a2": float(dose)}
    if key in CRITICAL_DOSE_TEM_E_A2:
        out["critical_dose_tem_e_a2"] = float(CRITICAL_DOSE_TEM_E_A2[key])
    return out


# ---------------------------------------------------------------------------------------------
# nanosheets: the layers of drop-cast nanosheets (MXene,
# graphene oxide and reduced GO, layered double hydroxides, g-C3N4, WS2) and the LiF an MXene
# etch leaves. A layer phase is one crystallographic layer of its hexagonal (or stated) cell;
# ``LAYER_NM`` is the thickness of that unit layer (the interlayer spacing, never an AFM
# height, which reads 2-3 times high), and ``layer_density_g_cm3`` the density it implies.
# Sources are in the notes.
# ---------------------------------------------------------------------------------------------

ATOMIC_WEIGHT.update({9: 18.998})
SYMBOL_Z.update({"F": 9})
# WS2 is the films-on-chips block's layer (a = 3.1599 A, synchrotron
# XRD, arXiv 1906.06769), not this block's assumed a = 3.153 A; its unit layer (LAYER_NM) is
# that block's measured c / 2, 0.6178 nm (the films world's ``_INTERLAYER_NM``), not the
# 0.62 nm this block assumed.


def _layer_cell(key: str, cell_area_a2: float, formula: str, note: str, *,
                insulator: bool = False) -> Phase:  # fmt: skip
    """A layer phase of a cell that is not a hexagonal a x a cell (g-C3N4's heptazine cell)."""
    comp = layer_composition(cell_area_a2, formula)
    return Phase(key, "layer", comp, "layered", insulator, note)


_append_phases(
    (
        _layer("Ti3C2Tx", 3.05, "Ti3C2O0.9H0.06F0.25", "Ti3C2Tx MXene (LiF-HCl etch): "
               "Ti3C2(OH)0.06F0.25O0.84 per cell by NMR (Hope et al., PCCP 18, 5099 (2016)); "
               "a = 3.05 A assumed (a common value, not verified); unit layer 0.98 nm"),
        _layer("GO", 2.46, "C2O0.8H0.4", "graphene oxide: C:O 2.5 on the graphene cell "
               "(C:O 2.1-2.9, en.wikipedia.org/wiki/Graphite_oxide), H/C 0.2 assumed; dry "
               "unit layer 0.7 nm", insulator=True),
        _layer("rGO", 2.46, "C2O0.2H0.1", "reduced graphene oxide: C:O 10 and H/C 0.05 "
               "assumed (C/O ~4.5 after 200 C, summary); unit layer 0.37 nm assumed"),
        _layer("NiFe_LDH", 3.08, "Ni0.75Fe0.25C0.125O2.875H3", "NiFe layered double "
               "hydroxide, Ni0.75Fe0.25(OH)2(CO3)0.125 0.5H2O per metal (3:1 and the water "
               "assumed), a = 3.08 A, d = 7.8 A (arXiv 1709.06459)",
               insulator=True),
        _layer("MgAl_LDH", 3.06, "Mg0.75Al0.25C0.125O2.875H3", "MgAl layered double "
               "hydroxide (hydrotalcite Mg6Al2(CO3)(OH)16 4H2O per metal), a = 3.06 A, "
               "d = 7.7 A (Handbook of Mineralogy, hydrotalcite)",
               insulator=True),
        _layer_cell("gC3N4", 48.0, "C6N8", "graphitic carbon nitride (heptazine), C6N8 per "
                    "48 A^2 (computed from the 0.676 nm in-plane period, 44-53 A^2), unit "
                    "layer 0.326 nm (arXiv 2506.20140)",
                    insulator=True),
        _nm("LiF", 2.635, "LiF", "crystalline", "lithium fluoride left by an MXene LiF-HCl "
            "etch (rock salt, a = 4.0351 A, 2.635 g/cm3; en.wikipedia.org/wiki/"
            "Lithium_fluoride)", insulator=True),
    )
)  # fmt: skip
LATTICE_D_NM.update({"LiF": 0.2018})  # (200), a = 4.0351 A

#: Thickness (nm) of one crystallographic layer of each layer phase: what a sheet of N layers
#: is N of (graphene, hBN, MoS2, WSe2 and WS2 as the films
#: world counts them, ``worlds._common._INTERLAYER_NM``).
LAYER_NM: dict[str, float] = {
    "graphene": 0.335,
    "hBN": 0.333,
    "MoS2": 0.615,
    "WSe2": 0.649,
    "WS2": 0.6178,  # c/2 of 2H-WS2, c = 12.3554 A (synchrotron XRD, arXiv 1906.06769)
    "Ti3C2Tx": 0.98,  # d(002) of dried Ti3C2Tx (Lipatov 2018; Hope 2016)
    "GO": 0.70,  # dry spacing 0.6-0.7 nm (en.wikipedia.org/wiki/Graphite_oxide)
    "rGO": 0.37,  # assumed: between graphite's 0.335 and GO's
    "NiFe_LDH": 0.78,  # d = 7.8 A (arXiv 1709.06459)
    "MgAl_LDH": 0.77,  # c/3 of hydrotalcite, 22.8-23.2 A
    "gC3N4": 0.326,  # 0.325-0.327 nm interlayer (arXiv 2506.20140)
}


def layer_density_g_cm3(key: str) -> float:
    """The density (g/cm^3) a layer phase's composition and unit layer (``LAYER_NM``) imply;
    a thickness phase's own density."""
    p = phase(key)
    grams_a2 = sum(n * ATOMIC_WEIGHT[z] for z, n in p.composition) / _AVOGADRO
    nm = LAYER_NM[key] if p.unit == "layer" else 1.0
    return grams_a2 / (nm * 1e-23)  # per A^2 x nm: 1e-16 cm^2 x 1e-7 cm


def areal_ug_cm2(key: str) -> float:
    """Mass thickness (ug/cm^2) of one unit amount of a phase (one nm, or one layer)."""
    p = phase(key)
    return sum(n * ATOMIC_WEIGHT[z] for z, n in p.composition) / _AVOGADRO * 1e16 * 1e6
