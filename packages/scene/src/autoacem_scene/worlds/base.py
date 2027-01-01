"""What a world is: a seeded specimen that rasterises any view of itself.

A world is a pure function of its seed and spec. ``render(grid)`` evaluates
only what reaches the grid (features are generated per world tile from a hash
of the seed and the tile indices), so a 5 um view and a 3 mm view of the same
world agree where they overlap, and the cost scales with the view's pixels and
the features in it, never with the size of the world.

API:

- ``World`` (Protocol): attributes ``seed: int``; methods
  ``phases() -> tuple[str, ...]`` (every phase key it can emit, keys of
  ``materials.PHASES``), ``extent_m() -> (x0, y0, x1, y1)`` (world box), and
  ``render(grid) -> types.MaterialMap``.
- ``render`` returns amounts as float32 arrays of thickness over each pixel's open
  part (1 - opaque), not averages over the whole pixel: imaging multiplies every
  signal by the open share (``phasetable._gather_inputs``). Zeros are omitted for
  phases not present. It also returns ``opaque`` coverage, and the instances that reach the
  view with their sparse pixels/weights for THIS grid, parents before children,
  ids stable across views of the same world (hash-derived, not counters).
- Optional, outside the Protocol: ``render`` may return a
  :class:`CompactMaterialMap`, a MaterialMap whose ``compact`` marks the part of
  a phase's amount that sits in compact dense objects (particles) with their
  footprint coverage, so imaging can treat a sub-pixel gold sphere as what it is
  (a small, thick footprint) and not as its volume spread thin over the pixel:
  the signal is nonlinear in thickness, and the thin spread made particles 2-3x
  too dark in TEM at 156 nm/px. ``types.MaterialMap`` has no field for it yet;
  every consumer that ignores it still sees correct, complete ``amounts``.
- Optional, outside the Protocol: a CompactMaterialMap's ``footprints``, a
  list of :class:`Footprint`: disjoint regions of a pixel (a share of its open
  part) that each hold their own amounts of one or more phases, so imaging
  evaluates each region at its own thickness and mixes the signals by area.
  An edge where a 25 um sheet thins to nothing (a lift-out grid's rim) or a
  thinned window beside a 1.5 um frame is a few pixels wide at survey scale and
  narrower than one at LM 40x; its area average imaged as one thickness was
  1.4-3x too bright in HAADF and up to 50x too dark in DF-S (2026-10-14).
- Optional, outside the Protocol: a CompactMaterialMap's ``layers``, a list of
  :class:`Layer`: material that lies ``dz_m`` above or below the plane the
  probe is focused on (a lamella welded to a post 20 um higher than its
  neighbour's). In STEM the probe there is a disc of radius alpha |dz|, so
  imaging blurs the signal the layer adds by that disc; mass-thickness contrast
  in TEM is not blurred by defocus to first order (the electrons a specimen
  scatters out of the acceptance are what make it), so TEM ignores layers.
- Optional, outside the Protocol: ``placement_boxes() -> float64 (n, 4)``, the
  world boxes (x0, y0, x1, y1) a view is worth centring in (the open area of
  each grid square, each chip window). a view sampler draws a box
  with probability proportional to its area and a centre inside it; a world
  without the method is sampled uniformly over ``extent_m()``. Without it a
  chip, whose windows cover ~1 % of its frame, would be imaged almost only on
  the bare frame. With ``placement_weights() -> float64 (n,)`` as well, a box
  is drawn with probability proportional to its weight instead of its area
  (a lamella of 50 um^2 is worth as many views as a 200 um band of post flank).
- Instance hierarchy (``parent_id``; 0 is the root): grid or chip > square or
  window > support region (hole, support, broken) > film region (layer class) >
  feature (fold, scroll, curled_edge, wrinkle, tear, pmma, bubble, particle,
  contamination); for a lift-out half grid, carrier > post or label_mark, post
  > lamella > thin_window, pt_cap, weld, redeposition, contamination. The class
  names are ``labels.VOCABULARY``.

Shared helpers for worlds, and why they look the way they do:

- Every random draw is a HASH of integers (seed, purpose, tile or cell indices,
  slot), never a stateful generator: a draw then does not depend on which other
  draws a view needed, which is what makes two views of one world agree. The
  hash is splitmix64's finalizer chained over the keys, on unsigned 64-bit
  integers, so it is exact and identical on every platform. Purposes given as
  strings go through 64-bit FNV-1a (Python's ``hash`` is salted per process).
- ``uniform_cols`` cuts each 64-bit hash into three 21-bit uniforms: one mix
  per three parameters instead of one per parameter, and 2^-21 of a 50 um tile
  is 0.02 nm, far below any feature here.
- ``instance_ids`` folds a hash to 31 bits, non-zero: ``labels.instance_map``
  is int32 and 0 is the root. Two instances of one view collide with
  probability ~ n^2 / 2^32 (about 1e-4 for a thousand instances);
  ``attach_to_present`` re-hashes the later one (its material is in the view and
  must stay labelled).
- ``poisson_counts`` inverts the Poisson CDF at a hashed uniform, so a tile's
  feature count is a pure function of its indices as well.
- ``attach_to_present`` re-parents an instance whose ancestors did not reach
  the view to its nearest ancestor that did, so every view's table is a
  well-formed tree (parents before children, no dangling ``parent_id``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from ..types import Grid, Instance, MaterialMap

_M64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U21 = (1 << 21) - 1
_INV21 = 1.0 / (1 << 21)


class Footprint(NamedTuple):
    """A region of some pixels that holds its own material (see the module docstring).

    ``pixels`` are flat indices (int64, each at most once), ``coverage`` the
    region's share of each pixel's OPEN part (1 - opaque; float32, 0..1), and
    ``amounts[phase]`` the part
    of ``MaterialMap.amounts[phase]`` that lies in the region at those pixels
    (a thickness over the open part, as every amount, so the region holds
    amount / coverage of the phase). The footprints of one map are disjoint within a
    pixel (coverages sum to at most 1) and disjoint from its ``compact`` objects.
    ``bragg``, optional: (fraction, lattice spacing in metres[, open share]), the share of
    the region's electrons a crystal diffracts by lambda / d at each pixel (bend contours;
    ``imaging``): all of it leaves a TEM image whose acceptance is smaller than
    lambda / d, and the open share of it (default 0) when the acceptance passes the
    reflection (no objective aperture: the contours still show, weaker): the
    procedural stand-in. ``crystal``, optional: a :class:`~autoacem_scene.contours.
    CrystalPatch` aligned with ``pixels`` (the region is a crystal whose lattice tilt
    and crystalline thickness it gives per pixel): imaging computes its bend contours
    for the view's optics (``contours``).
    """

    pixels: np.ndarray
    coverage: np.ndarray
    amounts: dict[str, np.ndarray]
    bragg: tuple[np.ndarray, float] | tuple[np.ndarray, float, float] | None = None
    crystal: Any = None


class Layer(NamedTuple):
    """Material out of the focal plane (see the module docstring).

    ``pixels`` (flat, unique) hold the layer's ``amounts``, thicknesses over the open
    part as every amount (the part of ``MaterialMap.amounts`` that is the layer's,
    outside its footprints), and
    ``footprints`` are the indices of the map's footprints that belong to it;
    ``dz_m`` is its height above (or below) the focal plane, metres.
    """

    pixels: np.ndarray
    amounts: dict[str, np.ndarray]
    footprints: tuple[int, ...]
    dz_m: float


@dataclass
class CompactMaterialMap(MaterialMap):
    """A MaterialMap that also marks compact dense objects (see the module docstring).

    ``compact[phase] = (coverage, amount)``, float32 of ``grid.shape``: the share
    of each pixel the objects' footprints cover (0..1) and the part of
    ``amounts[phase]`` (a thickness over the open part, as every amount) that lies
    in them, so the footprint holds amount / coverage of the phase. ``footprints``:
    regions of several phases at their own thickness (:class:`Footprint`).
    ``layers``: material out of the focal plane (:class:`Layer`). ``amounts`` stays
    complete: the whole thickness over the open part, footprints and compact
    objects included.
    """

    compact: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    footprints: list[Footprint] = field(default_factory=list)
    layers: list[Layer] = field(default_factory=list)


@runtime_checkable
class World(Protocol):
    """A seeded specimen that rasterises any view of itself (see the module docstring)."""

    seed: int

    def phases(self) -> tuple[str, ...]:
        """Every phase key ``render`` can emit (keys of ``materials.PHASES``)."""
        ...

    def extent_m(self) -> tuple[float, float, float, float]:
        """The world box (x0, y0, x1, y1) in metres; outside it there is nothing."""
        ...

    def render(self, grid: Grid) -> MaterialMap:
        """Amounts (thicknesses over each pixel's open part), opaque coverage and the
        instances that reach ``grid``."""
        ...


# ---------------------------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------------------------


def _mix_int(z: int) -> int:
    """splitmix64 finalizer on a Python int."""
    z &= _M64
    z = ((z ^ (z >> 30)) * _C1) & _M64
    z = ((z ^ (z >> 27)) * _C2) & _M64
    return z ^ (z >> 31)


def mix64(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer on a uint64 array (wraps modulo 2^64; returns a new array)."""
    z = z ^ (z >> np.uint64(30))
    z *= np.uint64(_C1)
    z ^= z >> np.uint64(27)
    z *= np.uint64(_C2)
    z ^= z >> np.uint64(31)
    return z


def _fnv1a(text: str) -> int:
    h = _FNV_OFFSET
    for b in text.encode("utf-8"):
        h = ((h ^ b) * _FNV_PRIME) & _M64
    return h


def hash_key(seed: int, *labels: int | str) -> int:
    """A 64-bit key from a seed and a purpose path (strings or integers), as a Python int."""
    h = _mix_int(int(seed) * _GOLDEN + 0x5EED)
    for lab in labels:
        v = _fnv1a(lab) if isinstance(lab, str) else int(lab)
        h = _mix_int(h ^ _mix_int(v + _GOLDEN))
    return h


def _as_u64(a: object) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(a))
    if arr.dtype.kind == "f":
        arr = np.floor(arr)
    return arr.astype(np.int64).view(np.uint64)


def hash_ints(key: int, *ints: object) -> np.ndarray:
    """uint64 hashes of integer index arrays (broadcast together) under ``key``.

    Arrays, never numpy scalars, go through the arithmetic: scalar uint64
    arithmetic warns on the intended wrap-around.
    """
    parts = [_as_u64(a) for a in ints]
    shape = np.broadcast_shapes(*(p.shape for p in parts)) if parts else (1,)
    h = np.full(shape, key & _M64, dtype=np.uint64)
    for k, p in enumerate(parts):
        h = mix64(h + p * np.uint64((_GOLDEN * (2 * k + 1)) & _M64))
    return h


def uniform_cols(h: np.ndarray, n: int) -> np.ndarray:
    """``n`` uniforms in (0, 1) per hash, shape ``h.shape + (n,)``, three per 64-bit mix.

    The values are (k + 1/2) 2^-21, never 0 or 1, so logs and inverse CDFs are safe.
    """
    h = np.asarray(h, dtype=np.uint64)
    out = np.empty(h.shape + (n,), dtype=np.float64)
    for j in range((n + 2) // 3):
        m = mix64(h + np.uint64((0xD1B54A32D192ED03 * (j + 1)) & _M64))
        for s in range(3):
            c = 3 * j + s
            if c >= n:
                break
            bits = (m >> np.uint64(21 * s)) & np.uint64(_U21)
            out[..., c] = (bits.astype(np.float64) + 0.5) * _INV21
    return out


def instance_ids(h: np.ndarray) -> np.ndarray:
    """31-bit non-zero instance ids (int64) from hashes."""
    ids = (mix64(np.asarray(h, dtype=np.uint64) ^ np.uint64(0x1D)) >> np.uint64(33)).astype(
        np.int64
    )
    ids[ids == 0] = 1
    return ids


def instance_id(key: int, *ints: int) -> int:
    """One instance id from a key and integer indices (the scalar form of the above)."""
    return int(instance_ids(hash_ints(key, *[np.array([i]) for i in ints]))[0])


def poisson_counts(u: np.ndarray, lam: float) -> np.ndarray:
    """Poisson(``lam``) counts at uniforms ``u`` (inverse CDF), int64."""
    u = np.asarray(u, dtype=np.float64)
    if lam <= 0.0:
        return np.zeros(u.shape, dtype=np.int64)
    kmax = int(lam + 12.0 * math.sqrt(lam) + 12)
    k = np.arange(kmax + 1)
    logp = k * math.log(lam) - lam - np.array([math.lgamma(i + 1.0) for i in k])
    cdf = np.cumsum(np.exp(logp))
    return np.minimum(np.searchsorted(cdf, u, side="right"), kmax).astype(np.int64)


def log_uniform(u: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map uniforms to a log-uniform draw on [lo, hi] (lo == hi gives the constant)."""
    if hi <= lo:
        return np.full(np.shape(u), float(lo))
    return lo * np.exp(np.asarray(u) * math.log(hi / lo))


def tiles_overlapping(
    bounds: tuple[float, float, float, float], tile_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Integer indices (tx, ty) of the world tiles [tx T, (tx+1) T) x ... that meet ``bounds``."""
    x0, y0, x1, y1 = bounds
    ix = np.arange(math.floor(x0 / tile_m), math.floor(x1 / tile_m) + 1, dtype=np.int64)
    iy = np.arange(math.floor(y0 / tile_m), math.floor(y1 / tile_m) + 1, dtype=np.int64)
    tx, ty = np.meshgrid(ix, iy, indexing="xy")
    return tx.ravel(), ty.ravel()


# ---------------------------------------------------------------------------------------------
# instance trees
# ---------------------------------------------------------------------------------------------


def attach_to_present(
    instances: Iterable[Instance], parent_of: Mapping[int, int]
) -> list[Instance]:
    """Drop empty instances and re-parent the rest onto their nearest present ancestor.

    ``parent_of`` maps every id the world knows (present or not) to its parent in
    the full hierarchy. The input order must already put parents before children;
    re-parenting only moves a parent up its own chain, so the order stays valid.
    """
    kept = [inst for inst in instances if inst.pixels.size > 0]
    out: list[Instance] = []
    seen: set[int] = set()
    for inst in kept:
        p = inst.parent_id
        hops = 0
        while p != 0 and p not in seen:
            p = parent_of.get(p, 0)
            hops += 1
            if hops > 64:  # a cycle would be a world bug; cut it at the root
                p = 0
                break
        if p != inst.parent_id:
            inst.parent_id = p
        salt = 0
        while inst.id in seen:
            # an id collision (~n^2 / 2^32 per view): the later instance takes a salted
            # re-hash of its id, so it stays labelled; ids remain unique per view. A
            # child naming the shared id still finds the first, as before.
            salt += 1
            inst.id = int(instance_ids(hash_ints(0xC011, np.array([inst.id]), salt))[0])
        seen.add(inst.id)
        out.append(inst)
    return out


__all__ = [
    "CompactMaterialMap",
    "Footprint",
    "Layer",
    "World",
    "attach_to_present",
    "hash_ints",
    "hash_key",
    "instance_id",
    "instance_ids",
    "log_uniform",
    "mix64",
    "poisson_counts",
    "tiles_overlapping",
    "uniform_cols",
]
