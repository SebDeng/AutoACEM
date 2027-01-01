"""A small analytic specimen implementing ``worlds.base.World``, for the imaging tests.

Geometry, in world micrometres (the world box is +-20 um):

- ``square`` (id 1, root): x < 15 um, the grid square's opening;
- ``grid_bar`` (id 2, root): x >= 15 um, opaque;
- ``support_aC`` (id 3, parent 1): ``support_nm`` of a-C over the square, less the hole;
- ``hole`` (id 4, parent 1): a disc, no support;
- ``film_1L`` (id 5, parent 3): ``film_layers`` of graphene for ``film_x0_um`` <= x < ``film_x1_um``;
- ``particle`` (id 6, parent 5): a disc of ``particle_phase``, ``particle_nm`` thick;
- ``scroll`` (id 7, parent 5) and ``wrinkle`` (id 8, parent 5): lines on the film.

Every feature can be switched off, so a test can render the same place with and
without one and take the difference as the true matched-filter template.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from autoacem_scene import raster
from autoacem_scene.types import Grid, Instance, MaterialMap

DEFAULTS: dict[str, Any] = {
    "support_nm": 12.0,
    "hole_x_um": -6.0,
    "hole_y_um": 0.0,
    "hole_r_um": 2.0,
    "bar_x_um": 15.0,
    "film_x0_um": -2.5,
    "film_x1_um": 8.0,
    "film_layers": 1.0,
    "particle": True,
    "particle_x_um": 3.0,
    "particle_y_um": 3.0,
    "particle_r_nm": 200.0,
    "particle_nm": 30.0,
    "particle_phase": "Au",
    "scroll": True,
    "scroll_d_nm": 50.0,
    "scroll_turns": 3,
    "wrinkle": True,
    "wrinkle_h_nm": 2.0,
}

_HALF = 20e-6


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


class ToyWorld:
    def __init__(self, seed: int = 0, spec: dict[str, Any] | None = None) -> None:
        unknown = set(spec or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown toy-world keys {sorted(unknown)}")
        self.seed = int(seed)
        self.spec = {**DEFAULTS, **(spec or {})}

    def phases(self) -> tuple[str, ...]:
        return ("Au", "a-C", "graphene", "hydrocarbon")

    def extent_m(self) -> tuple[float, float, float, float]:
        return (-_HALF, -_HALF, _HALF, _HALF)

    def render(self, grid: Grid) -> MaterialMap:
        s = self.spec
        um, nm = 1e-6, 1e-9
        shape = grid.shape

        def dense(pix: np.ndarray, val: np.ndarray) -> np.ndarray:
            out = np.zeros(shape, np.float32)
            raster.accumulate(out, pix, val)
            return out

        insts: list[Instance] = []

        def add(i: int, parent: int, cls: str, pix: np.ndarray, w: Any, **attrs: Any) -> None:
            w = np.asarray(w, np.float32)
            keep = w != 0.0
            insts.append(Instance(i, parent, cls, dict(attrs), pix[keep], w[keep]))

        bar_x = s["bar_x_um"] * um
        sq = raster.polygon_coverage(grid, _box(-_HALF, -_HALF, bar_x, _HALF))
        bar = raster.polygon_coverage(grid, _box(bar_x, -_HALF, _HALF, _HALF))
        hole = raster.disc_coverage(
            grid, s["hole_x_um"] * um, s["hole_y_um"] * um, s["hole_r_um"] * um
        )
        sq_d, hole_d = dense(*sq), dense(*hole)
        support_d = np.clip(sq_d - hole_d, 0.0, 1.0)
        add(1, 0, "square", *sq)
        add(2, 0, "grid_bar", *bar)
        flat = np.arange(grid.nx * grid.ny, dtype=np.int64)
        add(3, 1, "support_aC", flat, support_d.ravel(), thickness_nm=s["support_nm"])
        add(4, 1, "hole", *hole)
        film = raster.polygon_coverage(
            grid, _box(s["film_x0_um"] * um, -_HALF, s["film_x1_um"] * um, _HALF)
        )
        film_d = dense(*film) * sq_d
        add(5, 3, "film_1L", flat, film_d.ravel(), layers=s["film_layers"])
        graphene = film_d * np.float32(s["film_layers"])
        amounts = {"a-C": support_d * np.float32(s["support_nm"])}
        if s["particle"]:
            part = raster.disc_coverage(
                grid, s["particle_x_um"] * um, s["particle_y_um"] * um, s["particle_r_nm"] * nm
            )
            amounts[s["particle_phase"]] = amounts.get(s["particle_phase"], 0.0) + dense(
                *part
            ) * np.float32(s["particle_nm"])
            add(
                6,
                5,
                "particle",
                *part,
                diameter_nm=2 * s["particle_r_nm"],
                thickness_nm=s["particle_nm"],
            )
        if s["scroll"]:
            prof = raster.scroll_profile(s["scroll_d_nm"] * nm, int(s["scroll_turns"]))
            line = np.array([[-2.0, -6.0], [6.0, -6.0]]) * um
            pix, mass = raster.line_mass(grid, line, prof)
            graphene = graphene + dense(pix, mass)
            add(
                7,
                5,
                "scroll",
                pix,
                mass,
                line_mass_layer_nm=prof.line_mass / nm,
                turns=int(s["scroll_turns"]),
                diameter_nm=s["scroll_d_nm"],
            )
        if s["wrinkle"]:
            prof = raster.wrinkle_profile(s["wrinkle_h_nm"] * nm)
            line = np.array([[-2.0, 6.0], [6.0, 6.0]]) * um
            pix, mass = raster.line_mass(grid, line, prof)
            graphene = graphene + dense(pix, mass)
            add(
                8,
                5,
                "wrinkle",
                pix,
                mass,
                line_mass_layer_nm=prof.line_mass / nm,
                height_nm=s["wrinkle_h_nm"],
            )
        amounts["graphene"] = graphene.astype(np.float32)
        amounts = {k: np.asarray(v, np.float32) for k, v in amounts.items() if np.any(v)}
        reached = [i for i in insts if i.pixels.size]
        return MaterialMap(grid, amounts, dense(*bar), reached)


def toy_factory(seed: int, spec: dict[str, Any]) -> ToyWorld:
    """``world_factory`` for a view sampler: the toy world, spec keys passed through."""
    return ToyWorld(seed, spec)
