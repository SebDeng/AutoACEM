"""Bloch-wave tables for any crystal down any zone, computed once and kept on disk.

The three tables about a zone (``kikuchi``: the Kikuchi pattern; ``rocking``: what passes an
aperture, so bend contours; ``columns``: the atomic columns a focused probe sees) depend only on
the crystal, the zone, the high tension and how finely they are computed. So a table is named
by a hash of exactly those, computed the first time it is asked for (minutes on a few cores),
and read from disk after.

**Where they are kept.** ``$AUTOACEM_BLOCH_TABLES`` if set, else ``~/.cache/autoacem/bloch``
(``%LOCALAPPDATA%\\autoacem\\bloch`` on Windows). A table is written to a temporary name and
renamed, so two processes asking at once each compute it and neither reads half a file.
:data:`VERSION` is in every name: bump it when a change to the kernel or a table's format
alters what a name stands for.

**The crystal** is a shipped one by name (``cif.names``: ``SrTiO3``, ``Si``, ``GaN``, ``AlN``,
``SiC`` (4H), ``Al2O3``, ``MgO``) or a CIF
file by path, turned so the zone ``[uvw]`` (three indices on the cell's own axes; a hexagonal
``[UVTW]`` is ``[U-T, V-T, W]``) lies along the beam and the reflection ``first`` (by default
the zone's shortest) along ``x`` (``bloch.zone_frame``).

``python -m autoacem_optics.wave.tables all --crystal Si --zone 1 1 0`` computes the three for
a crystal ahead of a session.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import bloch, cif, columns, kikuchi, rocking

#: Part of every table's name: what a name stands for changes with it.
VERSION = 1
_ENV = "AUTOACEM_BLOCH_TABLES"

#: How finely each table is computed unless asked otherwise: the shipped SrTiO3 tables'
#: settings (``kikuchi.main``, ``rocking.main``, ``columns.main``).
KIKUCHI = {
    "extent": 0.5,
    "step_deg": 0.05,
    "n_beams": 96,
    "g_max": 1.8,
    "oversample": 2,
    "thickness_nm": [30.0, 60.0, 100.0, 150.0, 220.0],
}
ROCKING = {
    "extent": 0.45,
    "step_deg": 0.1,
    "n_beams": 64,
    "g_max": 1.8,
    "oversample": 2,
    "thickness_nm": [20.0 * k for k in range(1, 11)],
    # The direct beam alone; with the first rings; further; everything.
    "aperture_mrad": [3.0, 8.0, 16.0, math.inf],
}
COLUMNS = {
    "thickness_nm": [5.0, 10.0, 20.0, 40.0, 60.0, 90.0, 130.0, 200.0],
    "tilt_ladder_mrad": [0.0, 3.0, 6.0, 9.0, 12.0, 16.0, 21.0, 28.0, 38.0, 50.0],
    "reach": 6,
    "cells": 6,
}


def cache_dir() -> Path:
    """Where tables are kept (the module's docstring)."""
    if os.environ.get(_ENV):
        return Path(os.environ[_ENV]).expanduser()
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "autoacem" / "bloch"
    return Path.home() / ".cache" / "autoacem" / "bloch"


def oriented(
    crystal: str, zone: tuple[int, int, int], first: tuple[int, int, int] | None = None
) -> bloch.Cell:
    """The crystal turned so the zone lies along the beam."""
    cell, _ = cif.crystal(crystal)
    return bloch.zone_frame(cell, tuple(int(v) for v in zone), first)  # type: ignore[arg-type]


def _key(kind: str, cell: bloch.Cell, ht_v: float, settings: dict) -> str:
    text = json.dumps(
        {"version": VERSION, "kind": kind, "cell": bloch.describe(cell), "ht_v": float(ht_v),
         "settings": settings},
        sort_keys=True, default=float,
    )  # fmt: skip
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _name(kind: str, crystal: str, cell: bloch.Cell, ht_v: float, settings: dict) -> str:
    stem = Path(crystal).stem if crystal not in cif.names() else crystal
    zone = "".join(f"{v}" if v >= 0 else f"m{-v}" for v in cell.zone)
    return f"{kind}-{stem.lower()}-{zone}-{ht_v / 1e3:.0f}kv-v{VERSION}-{_key(kind, cell, ht_v, settings)}.npz"


def path_for(
    kind: str,
    crystal: str,
    zone: tuple[int, int, int],
    ht_v: float,
    *,
    first: tuple[int, int, int] | None = None,
    directory: Path | None = None,
    **settings,
) -> Path:
    """Where a table would be kept: its name says what it is of and hashes how."""
    merged = _settings(kind, settings)
    cell = oriented(crystal, zone, first)
    return (directory or cache_dir()) / _name(kind, crystal, cell, ht_v, merged)


def _settings(kind: str, given: dict) -> dict:
    base = {"kikuchi": KIKUCHI, "rocking": ROCKING, "columns": COLUMNS}[kind]
    unknown = set(given) - set(base) - {"aperture_mrad"}
    if unknown:
        raise ValueError(f"{kind} tables take {sorted(base)}; not {sorted(unknown)}")
    merged = {**base, **given}
    if kind == "columns" and "aperture_mrad" not in merged:
        raise ValueError("a columns table is for one probe: give aperture_mrad")
    return merged


def _write_atomically(save, table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.npz")
    try:
        save(table, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _compute(kind: str, cell: bloch.Cell, ht_v: float, s: dict, workers: int, progress: bool):
    if kind == "kikuchi":
        return kikuchi.compute(
            cell, ht_v, thickness_a=np.asarray(s["thickness_nm"]) * 10.0, extent=s["extent"],
            step=math.tan(math.radians(s["step_deg"])), n_beams=s["n_beams"], g_max=s["g_max"],
            oversample=s["oversample"], workers=workers, progress=progress,
        )  # fmt: skip
    if kind == "rocking":
        return rocking.compute(
            cell, ht_v, thickness_a=np.asarray(s["thickness_nm"]) * 10.0,
            aperture_rad=np.asarray(s["aperture_mrad"], dtype=float) * 1e-3, extent=s["extent"],
            step=math.tan(math.radians(s["step_deg"])), n_beams=s["n_beams"], g_max=s["g_max"],
            oversample=s["oversample"], workers=workers, progress=progress,
        )  # fmt: skip
    return columns.compute(
        cell, ht_v, aperture_rad=float(s["aperture_mrad"]) * 1e-3,
        thickness_a=np.asarray(s["thickness_nm"]) * 10.0,
        tilt_ladder_rad=tuple(float(v) * 1e-3 for v in s["tilt_ladder_mrad"]),
        reach=int(s["reach"]), cells=int(s["cells"]), workers=workers, progress=progress,
    )  # fmt: skip


_READ = {"kikuchi": kikuchi.read, "rocking": rocking.read, "columns": columns.read}
_SAVE = {"kikuchi": kikuchi.save, "rocking": rocking.save, "columns": columns.save}


def table(
    kind: str,
    crystal: str,
    zone: tuple[int, int, int],
    ht_v: float = 300e3,
    *,
    first: tuple[int, int, int] | None = None,
    directory: Path | None = None,
    workers: int = 4,
    progress: bool = False,
    compute: bool = True,
    **settings,
):
    """A table (``kind`` ``kikuchi``, ``rocking`` or ``columns``) for ``crystal`` down ``zone``:
    read from disk if kept, otherwise computed and kept. ``compute=False`` refuses to compute
    and raises ``FileNotFoundError`` instead, for a caller that must not spend minutes."""
    merged = _settings(kind, settings)
    cell = oriented(crystal, zone, first)
    path = (directory or cache_dir()) / _name(kind, crystal, cell, ht_v, merged)
    return _cached(kind, str(path), crystal, tuple(zone), first, ht_v, json.dumps(merged, default=float),
                   workers, progress, compute)  # fmt: skip


@lru_cache(maxsize=8)
def _cached(kind, path_text, crystal, zone, first, ht_v, merged_text, workers, progress, compute):
    path = Path(path_text)
    if path.is_file():
        return _READ[kind](path)
    if not compute:
        raise FileNotFoundError(f"no {kind} table kept for {crystal} {list(zone)} at {path}")
    merged = json.loads(merged_text)
    cell = oriented(crystal, zone, first)
    started = time.time()
    made = _compute(kind, cell, ht_v, merged, workers, progress)
    made.about["recipe"] = {"crystal": crystal, "zone": list(zone), "first": first, "settings": merged,
                            "version": VERSION, "seconds": round(time.time() - started, 1)}  # fmt: skip
    _write_atomically(_SAVE[kind], made, path)
    return _READ[kind](path)


_SPEC = re.compile(r"^\s*(?P<crystal>.+?)\s*\[(?P<zone>[-\d\s,]+)\]\s*$")


def parse_spec(spec: str) -> tuple[str, tuple[int, int, int]]:
    """A crystal down a zone as people write it: ``Si [110]``, ``GaN [2 -1 0]``,
    ``/path/to/x.cif [1,0,0]``. Three single digits may run together; with a sign or a digit
    past nine they are separated. A hexagonal four-index zone ``[11-20]`` is written in three
    (``[1 1 0]``): the cell's own axes."""
    match = _SPEC.match(spec)
    if match is None:
        raise ValueError(f"{spec!r} is not a crystal and a zone, as 'Si [110]'")
    text = match.group("zone").replace(",", " ").strip()
    parts = text.split()
    if len(parts) == 1 and re.fullmatch(r"\d{3}", parts[0]):
        parts = list(parts[0])
    if len(parts) != 3:
        raise ValueError(f"{spec!r}: a zone has three indices on the cell's axes")
    return match.group("crystal"), (int(parts[0]), int(parts[1]), int(parts[2]))


def resolve(kind: str, name: str, ht_v: float, *, aperture_rad: float | None = None, compute: bool = True):
    """A table by what a configuration calls it: a file the package ships or a path
    (``*.npz``), as before; or a crystal down a zone (:func:`parse_spec`), computed for this
    high tension (and, for columns, this probe) if it is not kept yet."""
    if name.endswith(".npz"):
        load = {"kikuchi": kikuchi.load, "rocking": rocking.load, "columns": columns.load}[kind]
        path = Path(name).expanduser()
        return _READ[kind](path) if path.is_file() else load(name)
    crystal, zone = parse_spec(name)
    extra = {}
    if kind == "columns":
        if aperture_rad is None:
            raise ValueError("a columns table is for one probe: give aperture_rad")
        extra["aperture_mrad"] = round(aperture_rad * 1e3, 6)
    return table(kind, crystal, zone, ht_v, compute=compute, **extra)


def main(argv: list[str] | None = None) -> int:
    """Compute and keep the tables for a crystal down a zone."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("kind", choices=["kikuchi", "rocking", "columns", "all"])
    parser.add_argument("--crystal", required=True, help=f"one of {cif.names()}, or a CIF path")
    parser.add_argument("--zone", type=int, nargs=3, required=True, metavar=("U", "V", "W"))
    parser.add_argument("--first", type=int, nargs=3, default=None, metavar=("H", "K", "L"))
    parser.add_argument("--ht-kv", type=float, default=300.0)
    parser.add_argument("--aperture-mrad", type=float, default=30.0, help="the probe's, for columns")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dir", type=Path, default=None, help=f"default {cache_dir()}")
    args = parser.parse_args(argv)
    kinds = ["kikuchi", "rocking", "columns"] if args.kind == "all" else [args.kind]
    first = tuple(args.first) if args.first else None
    for kind in kinds:
        extra = {"aperture_mrad": args.aperture_mrad} if kind == "columns" else {}
        started = time.time()
        made = table(
            kind, args.crystal, tuple(args.zone), args.ht_kv * 1e3, first=first,
            directory=args.dir, workers=args.workers, progress=True, **extra,
        )  # fmt: skip
        where = path_for(kind, args.crystal, tuple(args.zone), args.ht_kv * 1e3, first=first,
                         directory=args.dir, **extra)  # fmt: skip
        print(f"{kind}: {where} ({time.time() - started:.0f} s; symmetry {made.about['symmetry']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "COLUMNS",
    "KIKUCHI",
    "ROCKING",
    "VERSION",
    "cache_dir",
    "main",
    "oriented",
    "parse_spec",
    "path_for",
    "resolve",
    "table",
]
