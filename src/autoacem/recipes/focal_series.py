"""Focal series: acquire frames across a defocus range and score sharpness.

Offsets are centered on the current defocus; the whole series is archived
under one key (each frame carries its own defocus in metadata) and scored
with the normalized-variance sharpness metric. A measurement, not tuning —
the engine's restore returns the defocus to its starting value.

The walk itself is :func:`autoacem.plans.steps.sweep`, shared with
``tilt_series``: one loop, one archive-the-series rule, and one answer for
what happens to a series whose run is stopped half way.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field

from ..instrument.types import OpticalMode
from ..plans import Axis, Plan, Read, ScanParams, sweep
from ..plans.metrics import metric
from .engine import Recipe

_METRIC = "normalized_variance"


class FocalSeries(Recipe):
    """Focal series: acquire frames across a defocus range and score sharpness."""

    name: ClassVar[str] = "focal_series"
    title: ClassVar[str] = "Focal series"
    category: ClassVar[str] = "series"
    summary: ClassVar[str] = (
        "Step through a defocus range and score each frame's sharpness."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(ScanParams):
        count: int = Field(default=7, ge=2, le=64)
        step_m: float = Field(
            default=2e-7, json_schema_extra={"unit": "m", "scale": "nm"}
        )

    def plan(self, params: FocalSeries.Params) -> Plan[dict[str, Any]]:
        axis = Axis.defocus()
        center = yield Read(axis=axis)
        offsets = [
            (i - (params.count - 1) / 2.0) * params.step_m
            for i in range(params.count)
        ]

        result = yield from sweep(
            axis,
            [center + offset for offset in offsets],
            settings=params.scan_settings(),
            detector=params.detector,
            key_prefix="focal-series",
            label="focal step",
            metric=metric(_METRIC),
        )
        return {
            "count": params.count,
            "step_m": params.step_m,
            "center_defocus_m": center,
            "best_offset_m": offsets[result.best_index],
            "best_index": result.best_index,
            "metrics": list(result.metrics),
            "key": result.key,
        }


__all__ = ["FocalSeries"]
