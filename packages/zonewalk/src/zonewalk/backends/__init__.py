"""What the tool needs from a column: a small interface, a simulator, and the column itself."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ColumnState:
    """Everything read at once. ``None`` where this column cannot say; a check then treats it as unknown."""

    optical_mode: str | None
    vacuum: str | None
    valves: str | None
    scan_rotation_rad: float | None
    field_nm: float | None
    park: tuple[float, float] | None
    stage_um: dict[str, float] | None
    tilt_deg: dict[str, float] | None
    #: Each axis's travel, um: an axis the column will not answer for is left out, and is not unlimited.
    stage_limits_um: dict[str, tuple[float, float]] | None
    blanked: bool | None
    #: The HAADF detector and the main screen, read back: ``None`` where the column would not say.
    haadf_inserted: bool | None = None
    screen_inserted: bool | None = None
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


class Backend(Protocol):
    """A column. Frames come with rows as ``geometry`` says; a park is in 0..1 of the field."""

    label: str

    def clock(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...

    def blank(self) -> None: ...

    def unblank(self) -> None: ...

    def is_blanked(self) -> bool | None: ...

    def state(self) -> ColumnState: ...

    def set_park(self, x: float, y: float) -> None: ...

    def camera_frame(self) -> tuple[np.ndarray, float]:
        """What the camera shows now, grey, and its mrad per pixel."""

    def flucam_frame(self, exposure_s: float) -> np.ndarray:
        """One raw FluCam frame (the 1024 px preset), as the camera counts it. Never another camera."""

    def haadf_inserted(self) -> bool | None:
        """Whether the HAADF detector reads back inserted; ``None`` while it moves or when it will not say."""

    def retract_haadf(self) -> None: ...

    def insert_haadf(self) -> None: ...

    def scan(self, px: int, dwell_s: float) -> np.ndarray:
        """One HAADF frame of the present field. A column may leave the beam open after it."""

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        """A relative x, y move, returning when it has ended. Nothing can stop it once sent."""

    def move_z(self, dz_um: float) -> None:
        """A relative Z move, returning when it has ended. Nothing can stop it once sent."""

    def tilt(self, alpha_deg: float | None = None, beta_deg: float | None = None) -> None:
        """An absolute tilt of one axis: the other is ``None``. Returns when it has ended; nothing can stop it."""

    def close(self) -> None: ...


__all__ = ["Backend", "ColumnState"]
