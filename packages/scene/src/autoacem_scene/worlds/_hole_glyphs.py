"""Hole glyphs: characters drawn as through-holes on a perforated membrane.

A perforated window can carry its own index: letters and numerals written as dots, each dot
one hole of the same size as the lattice's (the Norcada NH050D2 labels its 6 x 6 hole
blocks so: row letters A-F left of the block rows, Roman column numerals I-VI above the
columns). This module is the generic part: a glyph
is a set of dot centres in units of the membrane's hole pitch, written in a READING FRAME
(u to the right, v down, as a person reads the glyph upright) relative to the glyph's
origin, so the same font serves any perforated membrane at any pitch. Nothing here renders:
the membrane that holds a glyph turns each dot into a one-hole lattice
(with ``role`` "glyph"), drawn and labelled as any perforation hole.

A glyph comes in one of two forms:

- ``HoleGlyph.from_matrix(name, rows, top_left, step)``: a 0/1 matrix, top row first, one
  hole per "1", its top-left node at ``top_left`` (pitches) and its nodes ``step`` pitches
  apart: a glyph written on the hole lattice itself (I, II, III, E and F of the NH050D2);
- ``HoleGlyph.from_dots(name, dots)``: measured dot centres, for dotted strokes that lie
  off any square lattice (A-D and IV-VI of the NH050D2).

``HoleGlyph.matrix(step)`` returns a glyph's matrix on a lattice of that step (rows, the
top-left node, the largest snapping error), the inverse of ``from_matrix``.

Fonts (``FONTS``) are data, not code: ``data/hole_fonts.json`` holds each font's
glyphs (a matrix and its top-left node, or measured dots) and how its numbers were found.
``"norcada_nh050d2"`` is the twelve NH050D2 glyphs measured on an optical photo: a letter's origin
is 3.5 pitches left of the first-hole column of block column I at its block row's centre, a
numeral's its block column's centre 4 pitches above the top hole row of block row A (a carrier
places them from ``grid_glyph_row_u_pitches`` and ``grid_glyph_col_v_pitches``). 160 dots in all.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HoleGlyph:
    """One glyph: ``dots`` (n, 2) of (u, v) in hole pitches from its origin, reading frame
    (u right, v down), in font order (top row first, left to right)."""

    name: str
    dots: np.ndarray = field(repr=False)

    @classmethod
    def from_matrix(
        cls,
        name: str,
        rows: Sequence[str],
        top_left: tuple[float, float] = (0.0, 0.0),
        step: float = 1.0,
    ) -> HoleGlyph:
        """A glyph from a 0/1 matrix (top row first; "1" a hole, "0" none)."""
        if not rows or len({len(r) for r in rows}) != 1 or set("".join(rows)) - {"0", "1"}:
            raise ValueError(f"glyph {name!r}: rows must be equal-length strings of 0 and 1")
        if not step > 0.0:
            raise ValueError(f"glyph {name!r}: step must be > 0")
        u0, v0 = float(top_left[0]), float(top_left[1])
        pts = [(u0 + j * step, v0 + i * step) for i, r in enumerate(rows)
               for j, ch in enumerate(r) if ch == "1"]  # fmt: skip
        if not pts:
            raise ValueError(f"glyph {name!r} has no dot")
        return cls(name, np.asarray(pts, dtype=np.float64))

    @classmethod
    def from_dots(cls, name: str, dots: Sequence[tuple[float, float]]) -> HoleGlyph:
        """A glyph from measured dot centres (pitches, reading frame), in font order."""
        d = np.asarray(dots, dtype=np.float64).reshape(-1, 2)
        if d.shape[0] == 0 or not np.all(np.isfinite(d)):
            raise ValueError(f"glyph {name!r}: dots must be finite (u, v) pairs")
        return cls(name, d)

    @property
    def n(self) -> int:
        return int(self.dots.shape[0])

    def box(self) -> tuple[float, float, float, float]:
        """The dot centres' box (u0, v0, u1, v1), pitches from the origin."""
        d = self.dots
        return (float(d[:, 0].min()), float(d[:, 1].min()), float(d[:, 0].max()),
                float(d[:, 1].max()))  # fmt: skip

    def matrix(self, step: float = 1.0) -> tuple[list[str], tuple[float, float], float]:
        """The glyph on a lattice of ``step`` pitches through its top-left dot: (rows, top-left
        node, the largest distance of a dot from its node, in pitches)."""
        u0, v0, u1, v1 = self.box()
        nu = round((u1 - u0) / step) + 1
        nv = round((v1 - v0) / step) + 1
        grid = [["0"] * nu for _ in range(nv)]
        err = 0.0
        for u, v in self.dots:
            j, i = round((u - u0) / step), round((v - v0) / step)
            grid[i][j] = "1"
            err = max(err, math.hypot(u - (u0 + j * step), v - (v0 + i * step)))
        return ["".join(r) for r in grid], (u0, v0), err


@dataclass(frozen=True)
class HoleFont:
    """Named hole glyphs with their source."""

    name: str
    glyphs: Mapping[str, HoleGlyph]
    source: str

    def __getitem__(self, key: str) -> HoleGlyph:
        if key not in self.glyphs:
            raise KeyError(f"hole font {self.name!r} has no glyph {key!r}; it holds "
                           f"{', '.join(self.glyphs)}")  # fmt: skip
        return self.glyphs[key]


# --- the fonts: data, not code (data/hole_fonts.json) -----------------------------------

#: The packaged hole-font table: per font its source and, per glyph, a matrix or measured dots.
TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "hole_fonts.json"


def _font(name: str, e: Mapping[str, Any]) -> HoleFont:
    """One font of the table (its glyphs in the table's ``order``)."""
    where = f"{TABLE_PATH.name}: {name}"
    raw = e.get("glyphs", {})
    order = list(e.get("order", list(raw)))
    if set(order) != set(raw):
        raise ValueError(f"{where}: 'order' must list every glyph once")
    glyphs: dict[str, HoleGlyph] = {}
    for key in order:
        g = raw[key]
        if ("matrix" in g) == ("dots" in g):
            raise ValueError(f"{where}: glyph {key!r} needs either 'matrix' or 'dots'")
        if "matrix" in g:
            tl = g.get("top_left", (0.0, 0.0))
            glyphs[key] = HoleGlyph.from_matrix(key, tuple(g["matrix"]),
                                                (float(tl[0]), float(tl[1])),
                                                float(g.get("step", 1.0)))  # fmt: skip
        else:
            glyphs[key] = HoleGlyph.from_dots(key, [tuple(d) for d in g["dots"]])
    if not glyphs or not str(e.get("source", "")).strip():
        raise ValueError(f"{where}: a font needs glyphs and a source")
    return HoleFont(name, glyphs, str(e["source"]))


@lru_cache(maxsize=1)
def fonts() -> dict[str, HoleFont]:
    """The packaged hole fonts (read and checked once per process)."""
    with TABLE_PATH.open(encoding="utf-8") as f:
        raw = json.load(f)
    return {name: _font(name, e) for name, e in raw["fonts"].items()}


#: The hole fonts a membrane may name (``grid_glyph_font``).
FONTS: Mapping[str, HoleFont] = fonts()


def place(
    glyph: HoleGlyph, origin_uv: tuple[float, float], to_world: object
) -> np.ndarray:
    """World dot centres (n, 2) of ``glyph`` with its origin at ``origin_uv`` (pitches, the
    membrane's reading frame); ``to_world(u, v)`` maps reading-frame pitches to metres."""
    u = glyph.dots[:, 0] + origin_uv[0]
    v = glyph.dots[:, 1] + origin_uv[1]
    x, y = to_world(u, v)  # type: ignore[operator]
    return np.stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)], axis=1)


__all__ = ["FONTS", "TABLE_PATH", "HoleFont", "HoleGlyph", "fonts", "place"]
