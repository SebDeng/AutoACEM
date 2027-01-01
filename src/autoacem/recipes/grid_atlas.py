"""Grid atlas: stage-tiled map of the sample.

Tiles are laid out on a rows x cols grid starting at the current stage
position, stepped by the field of view minus the requested overlap. All
tiles are archived under one key in row-major order (each frame's metadata
records the stage position it was acquired at), followed by the stitched
map as its own key. The engine's restore returns the stage to the origin
afterwards (and the walk moves back explicitly as well, belt and braces).

The walk is :func:`autoacem.plans.steps.tile`, which also carries the
``between``/``every`` seam — so "refocus every N tiles" is two arguments
rather than a seventh recipe.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field

from ..instrument.types import OpticalMode
from ..plans import Plan, ScanParams, montage_step, tile
from .engine import Recipe


class GridAtlas(Recipe):
    """Grid atlas: stage-tiled map of the sample."""

    name: ClassVar[str] = "grid_atlas"
    title: ClassVar[str] = "Grid atlas"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Tile the stage over a grid and archive a map of the sample."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True

    class Params(ScanParams):
        rows: int = Field(default=3, ge=1, le=20)
        cols: int = Field(default=3, ge=1, le=20)
        overlap: float = Field(default=0.1, ge=0.0, le=0.5)

    def plan(self, params: GridAtlas.Params) -> Plan[dict[str, Any]]:
        walked = yield from tile(
            rows=params.rows,
            cols=params.cols,
            overlap=params.overlap,
            settings=params.scan_settings(),
            detector=params.detector,
            key_prefix="atlas-tiles",
            label="atlas tile",
        )

        # The stitched map is the recipe's face: archived last, shown first.
        map_key = yield from montage_step(
            walked.tiles,
            rows=params.rows,
            cols=params.cols,
            overlap=params.overlap,
            key_prefix="atlas-map",
        )
        return {
            "tiles": params.rows * params.cols,
            "rows": params.rows,
            "cols": params.cols,
            "step_m": walked.step_m,
            "field_of_view_m": walked.field_of_view_m,
            "tiles_key": walked.key,
            "map_key": map_key,
            "keys": [walked.key, map_key],
            "grid": walked.grid,
        }


__all__ = ["GridAtlas"]
