"""What the tool needs from a column: a small interface, a simulator, and the column itself."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ColumnState:
    """Everything read at once. ``None`` where this column cannot say; a check then treats it as unknown."""

    optical_mode: str | None
    vacuum: str | None
    valves: str | None
    scan_rotation_rad: float | None
    field_nm: float | None
    #: x, y, z, um.
    stage_um: dict[str, float] | None
    #: alpha, beta, deg.
    tilt_deg: dict[str, float] | None
    #: Each axis's travel, um. An axis the column will not answer for is left out: unknown, not unlimited.
    stage_limits_um: dict[str, tuple[float, float]] | None
    blanked: bool | None
    #: Each tilt's range, deg, as the column reads it (stage.get_axis_limits): an axis it will not answer for is left
    #: out, and is not unlimited.
    tilt_limits_deg: dict[str, tuple[float, float]] | None = None

    def tilt_beyond(self, axis: str, value: float, alpha_deg: float) -> str | None:
        """Why ``axis`` may not be at ``value``, or ``None``: alpha past ``alpha_deg``, the holder's rating, which holds
        whatever the column reads; or either axis past what the column reads."""
        if axis == "alpha" and abs(value) > alpha_deg:
            return f"alpha is {value:+.2f} deg, past the bound of +-{alpha_deg:g}, the holder's rating"
        read = (self.tilt_limits_deg or {}).get(axis)
        if read is None:
            # A single-tilt holder has no beta to answer for, and reads 0.
            return None if value == 0.0 else f"the column did not say the range of {axis}: unknown is not unlimited"
        if not read[0] <= value <= read[1]:
            return f"{axis} is {value:+.2f} deg, past the bound of {read[0]:+.1f} to {read[1]:+.1f}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "optical_mode": self.optical_mode,
            "vacuum": self.vacuum,
            "valves": self.valves,
            "scan_rotation_rad": self.scan_rotation_rad,
            "field_nm": self.field_nm,
            "stage_um": self.stage_um,
            "tilt_deg": self.tilt_deg,
            "stage_limits_um": None
            if self.stage_limits_um is None
            else {k: list(v) for k, v in self.stage_limits_um.items()},
            "tilt_limits_deg": None
            if self.tilt_limits_deg is None
            else {k: list(v) for k, v in self.tilt_limits_deg.items()},
            "blanked": self.blanked,
        }


class Backend(Protocol):
    """A column. Frames come in this package's convention (``geometry``): AutoScript's rows flipped."""

    label: str

    def clock(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...

    def blank(self) -> None: ...

    def is_blanked(self) -> bool | None: ...

    def state(self) -> ColumnState: ...

    def set_field(self, field_nm: float) -> None: ...

    def scan(self, px: int, dwell_s: float, detector: str) -> np.ndarray:
        """One frame of the present field. A column may leave the beam open after it."""

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        """A relative x, y move, returning when it has ended. Nothing can stop it once sent."""

    def close(self) -> None: ...


__all__ = ["Backend", "ColumnState"]
