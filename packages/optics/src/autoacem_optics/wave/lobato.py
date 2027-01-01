"""Electron scattering factors: Lobato & Van Dyck (2014) parametrisation.

f_e(g) = sum_i a_i (2 + b_i g^2) / (1 + b_i g^2)^2, g = 2 sin(theta)/lambda
in 1/Å (the FFT spatial frequency), f_e in Å. Parameters a_i (Å), b_i (Å^2)
for Z = 1..103 from Lobato, I. & Van Dyck, D., Acta Cryst. A70, 636-649
(2014), held in ``data/lobato-2014.json``. They agree digit for digit with the
table that abTEM 1.0.x distributes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np

_TABLE_RESOURCE = "lobato-2014.json"


@lru_cache(maxsize=1)
def _table() -> dict[int, tuple[tuple[float, ...], tuple[float, ...]]]:
    raw = json.loads(
        resources.files(__package__).joinpath("data", _TABLE_RESOURCE).read_text("utf-8")
    )
    return {
        int(z): (tuple(float(v) for v in entry["a"]), tuple(float(v) for v in entry["b"]))
        for z, entry in raw["elements"].items()
    }


def parameters(z: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(a_1..a_5, b_1..b_5) for atomic number ``z``; KeyError outside 1..103."""
    return _table()[int(z)]


def scattering_factor(z: int, g2: Any, *, xp: Any = np) -> Any:
    """f_e(g) in Å for atomic number ``z`` at squared spatial frequency ``g2`` (Å^-2)."""
    a, b = parameters(z)
    g2 = xp.asarray(g2)
    f = xp.zeros(g2.shape, dtype=g2.dtype if g2.dtype.kind == "f" else xp.float64)
    for a_i, b_i in zip(a, b, strict=True):
        bg = b_i * g2
        f = f + a_i * (2.0 + bg) / (1.0 + bg) ** 2
    return f


__all__ = ["parameters", "scattering_factor"]
