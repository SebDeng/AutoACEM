"""Acquire a 4D-STEM set for ptychography, and export it for PtyRAD on request.

The plan saves state, sets the camera length and the
defocus, DECLARES the probe current and the high tension (the interface has
no reader for either; a recipe states the values it believes in and they go
into the run's provenance), streams ``Acquire4D`` row by row into the session
series — progress per row, stop between rows, the stream's own record (dose,
pitch, current, camera pixel, phonons, rotation) in the series' attributes —
exports the set in the EMPAD's layout when asked, and restores.

Two refusals land before the first probe position: a camera length the wave
renderer's band cannot hold is refused by the adapter at ``Set`` (DESIGN
§3.13), and a set the session's disk cannot hold is refused by the driver with
the arithmetic (``PlanDriver._refuse_past_the_disk``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from ..instrument.types import FourDSettings, OpticalMode, ScanRegion
from ..plans import Acquire4D, Axis, Export4D, Mark, Plan, Set, scoped
from .engine import Recipe


class PtychographyScan(Recipe):
    name: ClassVar[str] = "ptychography_scan"
    title: ClassVar[str] = "Ptychography scan"
    category: ClassVar[str] = "acquire"
    summary: ClassVar[str] = (
        "Stream a 4D-STEM set at a declared camera length, defocus and probe current, "
        "and export it for PtyRAD."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        camera: str = "EMPAD"
        size_px: int = Field(default=64, ge=2, le=1024, json_schema_extra={"unit": "px"})
        dwell_time_s: float = Field(
            default=1e-3, gt=0.0, le=1.0, json_schema_extra={"unit": "s", "scale": "ms"}
        )
        region: ScanRegion | None = None
        #: None leaves the column where it is.
        camera_length_m: float | None = Field(default=None, gt=0.0, json_schema_extra={"unit": "m"})
        defocus_m: float | None = Field(default=None, json_schema_extra={"unit": "m"})
        #: Declared, not set: the value the operator read off the column.
        probe_current_a: float | None = Field(default=None, gt=0.0, json_schema_extra={"unit": "A"})
        #: Declared for the exporter's PtyRAD parameters.
        ht_v: float = Field(default=80e3, gt=0.0, json_schema_extra={"unit": "V"})
        export: Literal["none", "empad-raw"] = "none"
        export_dir: Path | None = None
        export_name: str | None = None
        #: The real camera's frame is mirrored relative to the scan.
        mirror: bool = True
        probe_modes: int = Field(default=10, ge=1, le=64)
        niter: int = Field(default=600, ge=1)

        @model_validator(mode="after")
        def _an_export_needs_a_folder(self) -> PtychographyScan.Params:
            if self.export != "none" and self.export_dir is None:
                raise ValueError("export needs export_dir: where the EMPAD-layout folder goes")
            return self

        def fourd_settings(self) -> FourDSettings:
            return FourDSettings(
                camera=self.camera,
                size_px=self.size_px,
                dwell_time_s=self.dwell_time_s,
                region=self.region,
            )

    def plan(self, params: PtychographyScan.Params) -> Plan[dict[str, Any]]:
        touches: list[Axis] = []
        if params.camera_length_m is not None:
            touches.append(Axis.camera_length(restore="step"))
        if params.defocus_m is not None:
            touches.append(Axis.defocus(restore="step"))

        def body() -> Plan[dict[str, Any]]:
            if params.camera_length_m is not None:
                yield Set(Axis.camera_length(restore="step"), params.camera_length_m)
            if params.defocus_m is not None:
                yield Set(Axis.defocus(restore="step"), params.defocus_m)
            declared = {"ht_v": params.ht_v, "probe_current_a": params.probe_current_a}
            yield Mark(label="ptychography: declared", fields=declared)
            series = yield Acquire4D(settings=params.fourd_settings(), prefix="ptycho")
            summary: dict[str, Any] = {
                "key": series.key,
                "scan_shape": list(series.scan_shape),
                "positions": int(series.positions),
                "complete": series.complete,
                "camera": params.camera,
                "dwell_time_s": params.dwell_time_s,
                "camera_length_m": params.camera_length_m,
                "defocus_m": params.defocus_m,
                "declared": declared,
            }
            if params.export != "none" and series.complete and params.export_dir is not None:
                summary["export"] = yield Export4D(
                    key=series.key,
                    folder=params.export_dir,
                    name=params.export_name or series.key,
                    ht_v=params.ht_v,
                    mirror=params.mirror,
                    probe_modes=params.probe_modes,
                    niter=params.niter,
                )
            return summary

        return (yield from scoped("ptychography", touches, body))


__all__ = ["PtychographyScan"]
