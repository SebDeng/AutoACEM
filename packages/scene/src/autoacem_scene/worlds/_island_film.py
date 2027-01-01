"""A sputtered or evaporated metal island film over the particles-on-film world's support.

A common resolution specimen: 10 nm of sputtered Au on thin carbon is a percolated maze of
islands with 12-19 % gaps; "Au on holey carbon" resolution specimens are thinner evaporations
of separate islands. Millions of 3-15 nm islands a micrometre are a texture, not objects, so the
film is a field: ``metal_film_nm`` of ``metal_film_material`` (mass-equivalent, the deposited
thickness) in islands covering ``metal_film_coverage`` of the support, of a size
``metal_film_island_nm``, over the support only (``metal_film_over_holes`` of it spans the
openings).

Islands are where two octaves of value noise (periods 2 D and D, the second's amplitude
``metal_film_roughness`` of the first's, each on its own turned lattice) exceed the
threshold that leaves the coverage; an island's thickness rises over ``metal_film_edge``
noise units to its flat top, scaled so the mean is the deposited thickness. Threshold and
scale come from the noise's own distribution, measured once per world on a sample of
points (and tabulated over coverage for the heat-affected zones), so coverage and mass are
the spec's.

Level of detail, by the finer octave's period in pixels (D / pixel): from 2 pixels the film
is the field at the pixel centres; from 1 to 2 it is the mean of 2 x 2 samples a pixel (the
islands' partial volume); from 0.5 to 1 the field at the pixel centres fades linearly to
the deposited thickness (the islands average away within a pixel); under 0.5 the film is
that thickness. Each step keeps the expected mass, so the
same mass lies in every view and the texture fades without a jump.

Laser burns (``_burns``) coarsen the islands in their heat-affected zones: there the film is
a second field of islands ``haz_coarse`` times larger covering ``haz_drop`` less (each burn
its own, hashed by its coarsening's half octave, evaluated on the box of the view's pixels
the zones reach), blended in by the zone's share of the pixel, with the same mean
thickness: fewer, thicker islands, the mass kept. At survey
pixels the zone shows where its coarse islands are resolved and the film's are not.

The film is plain area-averaged amounts (a thin layer, imaged as such); the support
instances under it record it. Nothing here holds state beyond the world's cached sample.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import texture
from ..types import Grid
from . import _particles as P
from ._common import _NM
from .base import hash_ints, uniform_cols

#: Octaves of the island field, and the points its distribution is measured on.
_OCTAVES = 2
_SAMPLES = 8192
#: The coverages the heat-affected zones' threshold and scale are tabulated at.
_COV_TABLE = np.linspace(0.005, 0.995, 199)
#: Level of detail: the finer octave's period in pixels from which the field is sampled once
#: a pixel, from which 2 x 2 times, and below which it fades to its mean (gone at half).
_POINT_PX = 2.0
_SUPER_PX = 1.0
_FADE_PX = 0.5


def _seed(world: Any) -> int:
    return int(world.key("metal_film") & 0x7FFFFFFF)


def _profile(n: np.ndarray, thr: Any, edge: float) -> np.ndarray:
    return np.clip((n - thr) / max(edge, 1e-6), 0.0, 1.0)


def _sample(world: Any) -> np.ndarray:
    """The field's values at hashed points over many islands, sorted (cached on the world)."""
    hit = getattr(world, "_metal_film_sample", None)
    if hit is not None:
        return hit
    s = world.spec
    period = 2.0 * s.metal_film_island_nm * _NM
    u = uniform_cols(hash_ints(_seed(world) ^ 0xCA1, np.arange(_SAMPLES)), 2)
    span = 200.0 * period
    n = P.fbm_at(u[:, 0] * span, u[:, 1] * span, _seed(world), period, _OCTAVES,
                 s.metal_film_roughness)  # fmt: skip
    world._metal_film_sample = np.sort(n)
    return world._metal_film_sample


def calibration(world: Any) -> tuple[float, float]:
    """(threshold, thickness scale) of the world's film: the noise level above which the
    coverage lies, and the factor that makes the profile's mean the deposited thickness,
    from the noise sampled at hashed points over many islands (cached on the world)."""
    hit = getattr(world, "_metal_film_cal", None)
    if hit is not None:
        return hit
    s = world.spec
    n = _sample(world)
    thr = float(np.quantile(n, 1.0 - s.metal_film_coverage))
    mean = float(np.mean(_profile(n, thr, s.metal_film_edge)))
    world._metal_film_cal = (thr, s.metal_film_nm / max(mean, 1e-9))
    return world._metal_film_cal


def _table(world: Any) -> tuple[np.ndarray, np.ndarray]:
    """Threshold and thickness scale at the coverages ``_COV_TABLE`` (cached on the world;
    the field's distribution does not depend on its period)."""
    hit = getattr(world, "_metal_film_table", None)
    if hit is not None:
        return hit
    s = world.spec
    n = _sample(world)
    thr = np.quantile(n, 1.0 - _COV_TABLE)
    mean = _profile(n[None, :], thr[:, None], s.metal_film_edge).mean(axis=1)
    world._metal_film_table = (thr, s.metal_film_nm / np.maximum(mean, 1e-9))
    return world._metal_film_table


def _field(world: Any, grid: Grid, island_m: float, seed: int, thr: Any, scale: Any
           ) -> np.ndarray:  # fmt: skip
    """The film (nm, flat) of islands of size ``island_m`` (the finer octave's period) of
    the noise of ``seed``, threshold and scale per pixel or one for all, at the view's level
    of detail (module docstring)."""
    s = world.spec
    npx = grid.nx * grid.ny
    per_px = island_m / grid.pixel_m
    if per_px < _FADE_PX:
        return np.full(npx, s.metal_film_nm)
    q = 2 if _SUPER_PX <= per_px < _POINT_PX else 1
    amp, ang = P.fbm_octaves(seed, _OCTAVES, s.metal_film_roughness)
    n = np.zeros((grid.ny * q, grid.nx * q), dtype=np.float32)
    for k in range(_OCTAVES):
        if amp[k] == 0.0:
            continue
        c, sn = math.cos(float(ang[k])), math.sin(float(ang[k]))
        gk = Grid(grid.nx * q, grid.ny * q, grid.pixel_m / q,
                  c * grid.center_x_m - sn * grid.center_y_m,
                  sn * grid.center_x_m + c * grid.center_y_m, grid.rotation_rad + float(ang[k]),
                  grid.mirror)  # fmt: skip
        n += amp[k] * texture.value_noise(gk, seed ^ (k + 1), 2.0 * island_m / 2.0**k)
    if q > 1:
        def up(a: Any) -> Any:
            if np.ndim(a) == 0:
                return a
            a = np.asarray(a).reshape(grid.ny, grid.nx)
            return np.repeat(np.repeat(a, q, axis=0), q, axis=1)

        t = up(scale) * _profile(n, up(thr), s.metal_film_edge)
        t = t.reshape(grid.ny, q, grid.nx, q).mean(axis=(1, 3)).ravel()
    else:
        t = (np.asarray(scale) * _profile(n.ravel(), np.asarray(thr), s.metal_film_edge)).ravel()
    if per_px < _SUPER_PX:  # fade to the mean (the islands average away)
        a = (per_px - _FADE_PX) / (_SUPER_PX - _FADE_PX)
        t = s.metal_film_nm + a * (t - s.metal_film_nm)
    return t


def thickness(world: Any, grid: Grid, burns: Any = None) -> np.ndarray:
    """The film's thickness (nm) at the view's pixels where the support holds it (flat),
    with the heat-affected zones of ``burns`` (``_burns.Burns``) coarsened."""
    s = world.spec
    island = s.metal_film_island_nm * _NM
    thr, scale = calibration(world)
    t = _field(world, grid, island, _seed(world), thr, scale)
    if burns is None or not np.any(burns.haz > 0.0):
        return t
    c_thr, c_scale = _table(world)
    zone = np.flatnonzero(burns.haz > 0.0)
    for level in np.unique(burns.haz_coarse[zone]):
        sel = zone[burns.haz_coarse[zone] == level]
        # the zone's pixels' box, as a grid of its own (the same pixels)
        rows, cols = np.divmod(sel, grid.nx)
        i0, i1, j0, j1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
        cx, cy = grid.pixel_to_world(0.5 * (j0 + j1), 0.5 * (i0 + i1))
        sub = Grid(j1 - j0, i1 - i0, grid.pixel_m, float(cx), float(cy), grid.rotation_rad,
                   grid.mirror)  # fmt: skip
        local = (rows - i0) * sub.nx + (cols - j0)
        cov = np.full(sub.nx * sub.ny, s.metal_film_coverage)
        cov[local] = s.metal_film_coverage * (1.0 - burns.haz_drop[sel])
        cov = np.clip(cov, _COV_TABLE[0], _COV_TABLE[-1])
        thr_px = np.interp(cov, _COV_TABLE, c_thr)
        scale_px = np.interp(cov, _COV_TABLE, c_scale)
        salt = 0xC0A75E + round(2.0 * math.log2(float(level)))
        t1 = _field(world, sub, island * float(level), _seed(world) ^ salt, thr_px, scale_px)
        h = burns.haz[sel]
        t[sel] = (1.0 - h) * t[sel] + h * t1[local]
    return t


def amounts(r: Any, burns: Any = None) -> dict[str, np.ndarray]:
    """The film per pixel of a view (``_Render``), on the support's share of each pixel and
    ``metal_film_over_holes`` of its openings' share, with what ``burns`` take or pile up
    (their deposit factor) and their heat-affected zones."""
    s = r.s
    sup, holes = r._open_maps()
    share = (sup + s.metal_film_over_holes * holes) * r.sq_share
    t = thickness(r.w, r.g, burns) * share
    if burns is not None:
        t = t * burns.f_dep
    return {s.metal_film_material: t}


def instance_attrs(s: Any) -> dict[str, float | str]:
    """What a support instance under the film records of it."""
    return {"metal_film_material": s.metal_film_material, "metal_film_nm": s.metal_film_nm,
            "metal_film_coverage": s.metal_film_coverage,
            "metal_film_island_nm": s.metal_film_island_nm}  # fmt: skip


__all__ = ["amounts", "calibration", "instance_attrs", "thickness"]
