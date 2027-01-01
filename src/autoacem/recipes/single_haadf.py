"""Simplest useful recipe: acquire one STEM frame and archive it."""

from __future__ import annotations

from typing import Any, ClassVar

from ..instrument.types import OpticalMode
from ..plans import Plan, ScanParams, SizePx, acquire_and_stash
from .engine import Recipe


class SingleHaadf(Recipe):
    name: ClassVar[str] = "single_haadf"
    title: ClassVar[str] = "Single HAADF image"
    category: ClassVar[str] = "acquire"
    summary: ClassVar[str] = (
        "Acquire one HAADF frame and archive it with full metadata."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(ScanParams):
        size_px: SizePx = 512

    def plan(self, params: SingleHaadf.Params) -> Plan[dict[str, Any]]:
        frames, key = yield from acquire_and_stash(
            settings=params.scan_settings(),
            detector=params.detector,
            prefix=f"single-{params.detector.lower()}",
        )
        data = frames[0].data
        return {"key": key, "mean": float(data.mean()), "max": int(data.max())}


__all__ = ["SingleHaadf"]
