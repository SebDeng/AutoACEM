"""The aberration terms: how a reading becomes a state, and how a value is shown.

A state maps a CEOS name to an ``(x, y)`` array in metres (``WD`` in radians). ``C1`` and ``C3``
are rotationally symmetric, so their second component is zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

State = dict[str, np.ndarray]

#: The rotationally symmetric terms: one value, the second component zero.
SCALAR: tuple[str, ...] = ("C1", "C3")
#: Every term a write may name, in the order the tables show them.
WRITABLE: tuple[str, ...] = ("C1", "A1", "B2", "A2", "WD", "C3", "A3", "S3", "A4", "D4", "B4")
#: What the tables show, low orders first.
DISPLAY_ORDER: tuple[str, ...] = (
    "A1", "A2", "B2", "WD", "C1", "C3", "S3", "A3", "D4", "B4", "A4",
)

_NANOMETRES = frozenset({"C1", "A1", "A2", "B2"})


def unit_of(term: str) -> tuple[float, str]:
    """The factor from a stored value to the shown one, and the unit's name."""
    if term == "WD":
        return 1e3, "mrad"
    if term in _NANOMETRES:
        return 1e9, "nm"
    return 1e6, "um"


def to_state(coefficients: Mapping[str, Sequence[float]]) -> State:
    """A reply's coefficients as a state; a scalar's missing second component becomes zero."""
    return {k: np.array((list(v) + [0.0])[:2], dtype=float) for k, v in coefficients.items()}


def state_to_lists(state: Mapping[str, Any]) -> dict[str, list[float]]:
    """A state as JSON can hold it."""
    return {k: [float(x) for x in np.asarray(v, dtype=float).ravel()] for k, v in state.items()}


def size_of(value: Any) -> float:
    """A value's length: a vector's norm, a scalar's magnitude."""
    v = np.asarray(value, dtype=float).ravel()
    return float(np.hypot(*v[:2])) if v.size >= 2 else abs(float(v[0]))


def show_size(term: str, value: Any) -> str:
    """``21.79 nm``, ``5.56 mrad``, ``3.17 um``: a value's length in its unit."""
    factor, unit = unit_of(term)
    return f"{size_of(value) * factor:.2f} {unit}"


def show_value(term: str, value: Any) -> str:
    """``+2.00 nm`` for a scalar, ``(+16.73, +0.80) nm`` otherwise."""
    factor, unit = unit_of(term)
    v = np.asarray(value, dtype=float).ravel() * factor
    if term in SCALAR or v.size == 1:
        return f"{v[0]:+.2f} {unit}"
    return f"({v[0]:+.2f}, {v[1]:+.2f}) {unit}"


__all__ = [
    "DISPLAY_ORDER",
    "SCALAR",
    "WRITABLE",
    "State",
    "show_size",
    "show_value",
    "size_of",
    "state_to_lists",
    "to_state",
    "unit_of",
]
