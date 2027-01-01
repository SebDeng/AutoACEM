"""The S-matrix cache: one build per key, on disk (.npz) and in memory."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .grid import Grid
from .probe import Beams
from .smatrix import SMatrix, build_smatrix
from .structure import Crystal, structure_hash
from .units import wavelength_a

_CACHE_VERSION = 3
"""Bump whenever a kernel change alters the waves a key stands for.

The disk cache outlives the process and travels between machines, so a
key that no longer means what it meant must not resolve to stale physics.

Version 3 (2026-09-05): the beam set is sized for ``tilt_headroom_rad`` as well
as for the aperture, so a key that stood for a 30 mrad set must not answer for
a 50 mrad one, and a loaded ``Beams`` has to carry the headroom, the aperture
and the tilt quantum that ``at_tilt`` moves in.
"""


def smatrix_key(
    structure_hash_: str,
    ht_v: float,
    aperture_rad: float,
    grid: Grid,
    interpolation: int,
    slice_thickness_a: float,
    tilt_headroom_rad: float = 0.0,
) -> str:
    payload = json.dumps(
        [
            _CACHE_VERSION,
            structure_hash_,
            round(float(ht_v), 3),
            round(float(aperture_rad), 9),
            grid.nx,
            grid.ny,
            round(grid.lx_a, 6),
            round(grid.ly_a, 6),
            int(interpolation),
            round(float(slice_thickness_a), 6),
            round(float(tilt_headroom_rad), 9),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class SMatrixCache:
    """One S-matrix per key, in memory and (when a directory is given) on disk.

    An entry is large: the shipped 8 x 5 MoS2 supercell at f = 4 and a 240 mrad
    band stores **127 MB** of complex64 waves in one .npz. The disk tier has no
    size policy on purpose — a key is a structure and an optic, and a sample
    that comes back is meant to be free — but a sample that CHANGES is a
    different matter: contamination growth
    re-atomises the sample every ``rebuild_step_a``, and a burn to the 50 A cap
    at the default step is up to a hundred structures, which would leave 12.7 GB
    of dead films behind on disk. :meth:`evict` is the door for that,
    and ``adapters.twin`` walks the chain through it: each rebuild drops the
    film the one before it left, never the clean lattice.
    """

    def __init__(self, directory: Path | str | None, *, memory_entries: int = 4) -> None:
        self._dir = None if directory is None else Path(directory)
        self._memory: OrderedDict[str, SMatrix] = OrderedDict()
        self._memory_entries = max(1, int(memory_entries))
        # Which cache keys this process has produced for a given structure.
        # A key is a one-way hash of the structure AND the optics, so there is
        # no other way back from a crystal to the files it wrote — and one
        # structure has as many keys as it has been imaged at bands. Only this
        # process's own entries are tracked, which is what an eviction chain
        # within one session needs; a file some earlier run left is not ours
        # to guess at.
        self._keys_by_structure: dict[str, set[str]] = {}

    def path_for(self, key: str) -> Path:
        if self._dir is None:
            raise ValueError("this cache is memory-only")
        return self._dir / f"{key}.npz"

    def clear_memory(self) -> None:
        self._memory.clear()

    def evict(self, structure_hash_: str) -> int:
        """Drop every entry this process holds for one structure; count the files.

        Both tiers: the held S-matrices go out of memory (all backends of a
        key, since only the in-memory key names one) and the .npz files are
        unlinked. Missing files are not an error — another process may have
        cleaned up, or the cache may be memory-only — so the return is what was
        actually removed from disk rather than what was asked for.
        """
        keys = self._keys_by_structure.pop(structure_hash_, set())
        removed = 0
        for key in keys:
            for memory_key in [k for k in self._memory if k.split(":", 1)[0] == key]:
                del self._memory[memory_key]
            if self._dir is not None:
                path = self.path_for(key)
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                except OSError as error:  # a locked or read-only cache is not fatal
                    warnings.warn(
                        f"could not evict the S-matrix at {path}: {error!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                removed += 1
        return removed

    def _remember(self, memory_key: str, smatrix: SMatrix) -> SMatrix:
        self._memory[memory_key] = smatrix
        self._memory.move_to_end(memory_key)
        while len(self._memory) > self._memory_entries:
            self._memory.popitem(last=False)
        return smatrix

    def _load(self, path: Path, grid: Grid, xp: Any) -> SMatrix | None:
        """The stored S-matrix, or None if the file cannot be read as one.

        A cache file is data a user may have copied in half-finished from
        another machine, so every way it can be malformed is a rebuild, not a
        crash: a truncated archive raises ``zipfile.BadZipFile`` and an empty
        one ``EOFError``, neither of which is an ``OSError``.
        """
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                lam = wavelength_a(float(meta["ht_v"]))
                interpolation = int(meta["interpolation"])
                headroom = float(meta["tilt_headroom_rad"])
                beams = Beams(
                    m=data["m"],
                    n=data["n"],
                    gx_inv_a=data["gx"],
                    gy_inv_a=data["gy"],
                    interpolation=interpolation,
                    # Derived, not stored: the quantum is lambda * f / L and the
                    # grid is the caller's, so storing it would be a second copy
                    # of a number that can disagree with the first.
                    tilt_quantum_rad=(
                        lam * interpolation / grid.lx_a,
                        lam * interpolation / grid.ly_a,
                    ),
                    aperture_rad=float(meta["aperture_rad"]),
                    headroom_rad=headroom,
                    wavelength_a=lam,
                    # A set with headroom holds more beams than the aperture
                    # lights even untilted, and ``build_smatrix`` applies that
                    # mask on the way in: a loaded set has to arrive with it too.
                ).at_tilt((0.0, 0.0))
                waves = xp.asarray(data["waves"])
        except Exception as error:  # noqa: BLE001 - the body is a pure load; see the docstring
            warnings.warn(
                f"rebuilding the S-matrix: {path} could not be read ({error!r})",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        return SMatrix(
            beams=beams,
            waves=waves,
            grid=grid,
            ht_v=float(meta["ht_v"]),
            aperture_rad=float(meta["aperture_rad"]),
            structure_hash=str(meta["structure_hash"]),
            slice_thickness_a=float(meta["slice_thickness_a"]),
            tilt_headroom_rad=headroom,
        )

    def _store(self, path: Path, smatrix: SMatrix) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "ht_v": smatrix.ht_v,
            "aperture_rad": smatrix.aperture_rad,
            "structure_hash": smatrix.structure_hash,
            "slice_thickness_a": smatrix.slice_thickness_a,
            "interpolation": smatrix.beams.interpolation,
            "tilt_headroom_rad": smatrix.tilt_headroom_rad,
        }
        # One temp per writer, so two processes building the same key cannot
        # interleave bytes into one file; the rename is what publishes it.
        # np.savez would append .npz to a name that lacks it and the leftover
        # would then be counted by a glob("*.npz"), so write to an open file.
        tmp = path.with_name(f"{path.stem}.{os.getpid()}-{uuid.uuid4().hex}.tmp")
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                waves=np.asarray(smatrix.waves),
                m=smatrix.beams.m,
                n=smatrix.beams.n,
                gx=smatrix.beams.gx_inv_a,
                gy=smatrix.beams.gy_inv_a,
                meta=json.dumps(meta),
            )
        tmp.replace(path)

    def get_or_build(
        self,
        crystal: Crystal,
        grid: Grid,
        ht_v: float,
        aperture_rad: float,
        *,
        interpolation: int,
        slice_thickness_a: float = 1.0,
        tilt_headroom_rad: float = 0.0,
        xp: Any = np,
    ) -> SMatrix:
        structure = structure_hash(crystal)
        key = smatrix_key(
            structure, ht_v, aperture_rad, grid, interpolation, slice_thickness_a, tilt_headroom_rad
        )
        self._keys_by_structure.setdefault(structure, set()).add(key)
        # The file on disk is backend-agnostic, but a held SMatrix carries its
        # arrays in one backend's memory, so only the in-memory key names it.
        memory_key = f"{key}:{xp.__name__}"
        hit = self._memory.get(memory_key)
        if hit is not None:
            self._memory.move_to_end(memory_key)
            return hit
        if self._dir is not None:
            path = self.path_for(key)
            if path.is_file():
                loaded = self._load(path, grid, xp)
                if loaded is not None:
                    return self._remember(memory_key, loaded)
        built = build_smatrix(
            crystal,
            grid,
            ht_v,
            aperture_rad,
            interpolation=interpolation,
            slice_thickness_a=slice_thickness_a,
            tilt_headroom_rad=tilt_headroom_rad,
            xp=xp,
        )
        if self._dir is not None:
            self._store(self.path_for(key), built)
        return self._remember(memory_key, built)


__all__ = ["SMatrixCache", "smatrix_key"]
