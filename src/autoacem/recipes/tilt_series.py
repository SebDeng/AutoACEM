"""Tilt series: acquire frames across an alpha-tilt range.

Alpha values are evenly spaced from start to end (radians internally, shown
in degrees at the UI edge). The whole series is archived under one key —
each frame's metadata records the stage alpha it was acquired at. The
engine's restore returns the tilt afterwards.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from ..instrument.types import OpticalMode
from ..plans import Axis, Plan, ScanParams, sweep
from .engine import Recipe


class TiltSeries(Recipe):
    """Tilt series: acquire frames across an alpha-tilt range."""

    name: ClassVar[str] = "tilt_series"
    title: ClassVar[str] = "Tilt series"
    category: ClassVar[str] = "series"
    summary: ClassVar[str] = (
        "Step the alpha tilt through a range, acquiring a frame at each angle."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(ScanParams):
        start_rad: float = Field(
            default=-0.0873, json_schema_extra={"unit": "rad", "scale": "deg"}
        )
        end_rad: float = Field(
            default=0.0873, json_schema_extra={"unit": "rad", "scale": "deg"}
        )
        steps: int = Field(default=5, ge=2, le=90)

    def plan(self, params: TiltSeries.Params) -> Plan[dict[str, Any]]:
        alphas = np.linspace(params.start_rad, params.end_rad, params.steps)
        result = yield from sweep(
            Axis.stage("alpha"),
            [float(alpha) for alpha in alphas],
            settings=params.scan_settings(),
            detector=params.detector,
            key_prefix="tilt-series",
            label="tilt step",
        )
        return {
            "steps": params.steps,
            "alphas_rad": [float(alpha) for alpha in alphas],
            "key": result.key,
        }


__all__ = ["TiltSeries"]
