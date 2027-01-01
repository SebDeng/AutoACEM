"""Recorded catalogue-grid worlds, and the digest ``test_finder.py`` holds them to.

Every case is a world and its views; ``fingerprint`` hashes everything a render returns (the
amounts, the opaque map, footprints and the instance table). A case that drifts by one bit
fails on the platform that recorded it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from autoacem_scene.types import Grid
from autoacem_scene.worlds.films_on_grid import FilmsOnGrid

_QUIET = {"square_film_missing_fraction": 0.05, "contamination_per_square": 0.0}

#: (name, world factory, grids)
CASES: list[tuple[str, Any, list[Grid]]] = [
    ("films_asbestos_index", lambda: FilmsOnGrid(5, {"carrier": "catalogue",
                                                     "grid_template": "asbestos_index", **_QUIET}),
     [Grid(256, 256, 12e-6), Grid(256, 256, 0.6e-6, 300e-6, 300e-6, 0.3)]),
    ("films_london_h2", lambda: FilmsOnGrid(6, {"carrier": "catalogue",
                                                "grid_template": "london_h2", **_QUIET}),
     [Grid(256, 256, 12e-6), Grid(200, 200, 0.8e-6, -150e-6, 200e-6)]),
    ("films_gilder_f1_150", lambda: FilmsOnGrid(7, {"carrier": "catalogue",
                                                    "grid_template": "gilder_f1_150", **_QUIET}),
     [Grid(256, 256, 12e-6)]),
]  # fmt: skip


def _h(*arrays: Any) -> str:
    d = hashlib.sha256()
    for a in arrays:
        d.update(np.ascontiguousarray(a).tobytes())
    return d.hexdigest()[:16]


def _table(instances: Any) -> str:
    rows = []
    for i in sorted(instances, key=lambda i: (i.id, i.cls)):
        attrs = {k: ("nan" if isinstance(v, float) and np.isnan(v) else v)
                 for k, v in i.attrs.items()}  # fmt: skip
        rows.append([int(i.id), int(i.parent_id), i.cls, json.dumps(attrs, sort_keys=True,
                     default=str), _h(np.asarray(i.pixels, np.int64),
                                      np.asarray(i.weights, np.float32))])  # fmt: skip
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def fingerprint(mm: Any) -> str:
    """A render's digest: amounts, opaque, footprints, compact maps and instances."""
    parts = [k + _h(mm.amounts[k]) for k in sorted(mm.amounts)]
    parts.append(_h(mm.opaque) if mm.opaque is not None else "-")
    for f in getattr(mm, "footprints", []) or []:
        parts.append(_h(f.pixels, f.coverage) + "".join(k + _h(v) for k, v in
                                                         sorted(f.amounts.items())))  # fmt: skip
    for k, (c, a) in sorted((getattr(mm, "compact", {}) or {}).items()):
        parts.append(k + _h(c, a))
    parts.append(_table(mm.instances))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
