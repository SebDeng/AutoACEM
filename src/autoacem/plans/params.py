"""Parameter mixins shared by every scanning plan.

The three-field scan block (detector / size_px / dwell_time_s) and the
character-identical ``ScanSettings(...)`` construction were declared once per
recipe in all six. Declaring them once here keeps the unit/scale schema extras
— the single source that drives the Qt form, the web form and the future MCP
tool definitions — in one place too.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from ..instrument.types import ScanSettings

#: The scan ceilings, carried by the type rather than by one Field() call.
#:
#: ScanSettings enforces the same numbers, but it is constructed inside plan()
#: — i.e. AFTER the engine has switched the column's optical mode and taken its
#: snapshot. Declaring them here moves the refusal into
#: ``Engine._validate_params``, ahead of the first write to the instrument, and
#: gives every form a real range instead of the +/-1e9 px it offered before.
#:
#: Annotated, not Field(...), because three recipes redeclare these fields to
#: change a default: pydantic replaces the whole FieldInfo on redeclaration, so
#: bounds attached to the base class's Field() would be dropped by exactly the
#: subclasses that acquire the most data.
SizePx = Annotated[int, Field(ge=16, le=8192, json_schema_extra={"unit": "px"})]
DwellSeconds = Annotated[
    float, Field(gt=0.0, le=1.0, json_schema_extra={"unit": "s", "scale": "us"})
]


class ScanParams(BaseModel):
    """Detector and scan geometry, in SI, with human units declared."""

    detector: str = "HAADF"
    size_px: SizePx = 256
    dwell_time_s: DwellSeconds = 1e-6

    def scan_settings(self) -> ScanSettings:
        return ScanSettings(size_px=self.size_px, dwell_time_s=self.dwell_time_s)


__all__ = ["DwellSeconds", "ScanParams", "SizePx"]
