"""Crystals from CIF files: the cell a Bloch-wave table is computed for.

A CIF (Crystallographic Information File) gives a crystal as a cell, the atoms of its
asymmetric unit, and the space group's operations. :func:`read` expands the atoms by the
operations into the whole cell and hands back a :class:`bloch.Cell` in the standard setting
(``a`` along ``x``, ``b`` in the ``xy`` plane); ``bloch.zone_frame`` then turns it so a zone
lies along the beam.

What is read: ``_cell_length_*`` and ``_cell_angle_*``; the operations from
``_space_group_symop_operation_xyz`` or ``_symmetry_equiv_pos_as_xyz`` (none means P1); per atom
``_atom_site_type_symbol`` (or the element at the head of ``_atom_site_label``),
``_atom_site_fract_x/y/z``, ``_atom_site_occupancy``, and the thermal motion as
``_atom_site_B_iso_or_equiv``, ``_atom_site_U_iso_or_equiv`` or, failing both, the mean of the
anisotropic ``U_11``, ``U_22``, ``U_33`` (exact for orthogonal axes, close otherwise). An atom
with no thermal motion given gets ``default_b_a2``, and the cell's record says which.

What is not: magnetic and modulated structures, more than one data block (the first is read),
and anything a Bloch-wave table does not need. It is a reader for the files the twin's
crystals come from, not a validator.

The crystals the twin ships are in ``data/crystals`` (:func:`shipped`), each with the source
of its numbers in its own comments.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

from . import bloch

ELEMENTS = (  # noqa: SIM905 - 103 symbols read better as one string
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
    "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb "
    "Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm "
    "Bk Cf Es Fm Md No Lr"
).split()
_Z = {symbol.lower(): z for z, symbol in enumerate(ELEMENTS, start=1)}
_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'|"(?:[^"]|"(?=\S))*"|\S+""")
#: Two atoms closer than this (Å) after an operation are one.
_SAME_A = 0.01
#: A coordinate this close to a fraction with a denominator up to 24 is that fraction: a file's
#: 0.333333 for a third would otherwise break a six-fold axis by a few parts in 1e7, which the
#: high orders of a Bloch-wave table see.
_SNAP = 5e-5


def _snapped(f: np.ndarray) -> np.ndarray:
    out = np.array(f, dtype=float)
    for i, v in enumerate(out):
        for q in (2, 3, 4, 6, 8, 12, 24):
            near = round(v * q) / q
            if abs(v - near) < _SNAP:
                out[i] = near
                break
    return out


def element_number(symbol: str) -> int:
    """The atomic number of a CIF type symbol or label: ``Sr2+``, ``O1-``, ``Ga``, ``O1``."""
    match = re.match(r"[A-Za-z]+", symbol.strip())
    if match is None:
        raise ValueError(f"no element in {symbol!r}")
    letters = match.group(0)
    for size in (2, 1):
        z = _Z.get(letters[:size].lower())
        if z is not None and (size == 1 or len(letters) >= 2):
            return z
    raise ValueError(f"no element in {symbol!r}")


def _number(text: str) -> float | None:
    """A CIF number, its uncertainty dropped: ``5.431(2)`` is 5.431; ``?`` and ``.`` are none."""
    text = text.strip()
    if text in ("?", "."):
        return None
    return float(re.sub(r"\(\d+\)$", "", text))


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    return token


def parse(text: str) -> tuple[dict[str, str], list[dict[str, list[str]]]]:
    """The first data block's single items and its loops, as text."""
    items: dict[str, str] = {}
    loops: list[dict[str, list[str]]] = []
    tokens: list[str] = []
    lines = text.splitlines()
    i, blocks = 0, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):  # a text field runs to the next line that starts with one
            field = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                field.append(lines[i])
                i += 1
            tokens.append("\n".join(field).strip())
            i += 1
            continue
        for token in _TOKEN.findall(line):
            if token.startswith("#"):
                break
            if token.lower().startswith("data_"):
                blocks += 1
                if blocks > 1:
                    lines = lines[:i]
                    break
                continue
            tokens.append(token)
        i += 1
    k = 0
    while k < len(tokens):
        token = tokens[k]
        if token.lower() == "loop_":
            tags = []
            k += 1
            while k < len(tokens) and tokens[k].startswith("_"):
                tags.append(tokens[k].lower())
                k += 1
            values = []
            while k < len(tokens) and not tokens[k].startswith("_") and tokens[k].lower() != "loop_":
                values.append(_unquote(tokens[k]))
                k += 1
            if tags:
                loops.append({tag: values[j :: len(tags)] for j, tag in enumerate(tags)})
        elif token.startswith("_") and k + 1 < len(tokens):
            items[token.lower()] = _unquote(tokens[k + 1])
            k += 2
        else:
            k += 1
    return items, loops


def operation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """A symmetry operation ``x,y,z``-style as a matrix and a shift on fractions."""
    parts = text.replace(" ", "").lower().split(",")
    if len(parts) != 3:
        raise ValueError(f"not an operation: {text!r}")
    matrix, shift = np.zeros((3, 3)), np.zeros(3)
    for row, part in enumerate(parts):
        for sign, body in re.findall(r"([+-]?)([^+-]+)", part):
            value = -1.0 if sign == "-" else 1.0
            if body in ("x", "y", "z"):
                matrix[row, "xyz".index(body)] += value
            elif body[-1] in "xyz" and body[:-1]:  # 2x, 1/2x: rare, but legal
                matrix[row, "xyz".index(body[-1])] += value * float(Fraction(body[:-1].rstrip("*")))
            else:
                shift[row] += value * float(Fraction(body))
    return matrix, shift


def _loop_with(loops: list[dict[str, list[str]]], tag: str) -> dict[str, list[str]] | None:
    return next((loop for loop in loops if tag in loop), None)


def read(source: str | Path, *, default_b_a2: float = 0.5) -> tuple[bloch.Cell, dict]:
    """A crystal from a CIF file (a path) or its text: the whole cell in the standard setting,
    and a record of what was read (the formula, the space group, which atoms took the default
    thermal motion)."""
    text = Path(source).read_text() if isinstance(source, Path) or "\n" not in str(source) else str(source)
    items, loops = parse(text)
    try:
        lengths = [_number(items[f"_cell_length_{x}"]) for x in "abc"]
        angles = [_number(items[f"_cell_angle_{x}"]) for x in ("alpha", "beta", "gamma")]
    except KeyError as missing:
        raise ValueError(f"the CIF has no {missing.args[0]}") from None
    lattice = bloch.lattice_from_parameters(*lengths, *angles)  # type: ignore[arg-type]
    ops_loop = _loop_with(loops, "_space_group_symop_operation_xyz") or _loop_with(
        loops, "_symmetry_equiv_pos_as_xyz"
    )
    texts = ["x,y,z"]
    if ops_loop is not None:
        texts = ops_loop.get("_space_group_symop_operation_xyz") or ops_loop["_symmetry_equiv_pos_as_xyz"]
    ops = [operation(t) for t in texts]
    atoms = _loop_with(loops, "_atom_site_fract_x")
    if atoms is None:
        raise ValueError("the CIF has no atoms (_atom_site_fract_x)")
    aniso = _loop_with(loops, "_atom_site_aniso_u_11")
    u_eq: dict[str, float] = {}
    if aniso is not None:
        for j, label in enumerate(aniso["_atom_site_aniso_label"]):
            us = [_number(aniso[f"_atom_site_aniso_u_{k}{k}"][j]) for k in (1, 2, 3)]
            if all(u is not None for u in us):
                u_eq[label] = sum(us) / 3.0  # type: ignore[arg-type]
    count = len(atoms["_atom_site_fract_x"])
    sites: list[bloch.Site] = []
    defaulted: list[str] = []
    for j in range(count):
        label = atoms.get("_atom_site_label", [f"atom{j}"] * count)[j]
        symbol = atoms.get("_atom_site_type_symbol", atoms.get("_atom_site_label"))[j]  # type: ignore[index]
        z = element_number(symbol)
        f = _snapped(np.array([_number(atoms[f"_atom_site_fract_{x}"][j]) for x in "xyz"], dtype=float))
        occ = _number(atoms.get("_atom_site_occupancy", ["1"] * count)[j])
        b = _number(atoms.get("_atom_site_b_iso_or_equiv", ["?"] * count)[j])
        if b is None:
            u = _number(atoms.get("_atom_site_u_iso_or_equiv", ["?"] * count)[j])
            u = u if u is not None else u_eq.get(label)
            b = None if u is None else 8.0 * math.pi**2 * u
        if b is None:
            b = default_b_a2
            defaulted.append(label)
        mine: list[np.ndarray] = []
        for matrix, shift in ops:
            moved = _snapped((matrix @ f + shift) % 1.0) % 1.0
            if any(_close(moved, other, lattice) for other in mine):
                continue
            mine.append(moved)
            sites.append(bloch.Site(z, tuple(float(v) for v in np.round(moved, 9) % 1.0), float(b), float(occ if occ is not None else 1.0)))  # type: ignore[arg-type]
    record = {
        "formula": items.get("_chemical_formula_sum", ""),
        "space_group": items.get("_space_group_name_h-m_alt", items.get("_symmetry_space_group_name_h-m", "")),
        "operations": len(ops),
        "atoms": len(sites),
        "default_b_a2": default_b_a2 if defaulted else None,
        "defaulted": defaulted,
    }
    return bloch.cell_from_lattice(lattice, tuple(sites)), record


def _close(a: np.ndarray, b: np.ndarray, lattice: np.ndarray) -> bool:
    d = (a - b + 0.5) % 1.0 - 0.5
    return float(np.linalg.norm(d @ lattice)) < _SAME_A


def names() -> list[str]:
    """The crystals the twin ships (``data/crystals/<name>.cif``)."""
    folder = resources.files(__package__).joinpath("data", "crystals")
    return sorted(p.name[:-4] for p in folder.iterdir() if p.name.endswith(".cif"))


@lru_cache(maxsize=16)
def shipped(name: str) -> tuple[bloch.Cell, dict]:
    """A crystal the twin ships, by name (:func:`names`)."""
    if name not in names():
        raise ValueError(f"no shipped crystal {name!r}; there are {names()}")
    with resources.as_file(resources.files(__package__).joinpath("data", "crystals", f"{name}.cif")) as path:
        return read(Path(path))


def crystal(spec: str) -> tuple[bloch.Cell, dict]:
    """A shipped crystal by name, or a CIF file by path."""
    if spec in names():
        return shipped(spec)
    path = Path(spec).expanduser()
    if not path.is_file():
        raise ValueError(f"{spec!r} is neither a shipped crystal ({names()}) nor a CIF file")
    return read(path)


__all__ = ["ELEMENTS", "crystal", "element_number", "names", "operation", "parse", "read", "shipped"]
