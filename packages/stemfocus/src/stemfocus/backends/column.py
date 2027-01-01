"""A Thermo Fisher column through its AutoScript client, which a site installs itself.

On a column it has not driven before, watch its first run.

The client is one socket with no timeout of its own, so one call at a time goes through a lock, and a call
that does not come back ends in a named failure. Otherwise a wedged connection would hold a run in its last
step for ever, with nobody told that the beam may be open.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

from ..errors import RunFailed


class Column(Protocol):
    """What a run needs from the microscope."""

    label: str

    def blank(self) -> None: ...

    def is_blanked(self) -> bool | None:
        """Whether the blanker is closed; ``None`` when this column cannot say."""
        ...

    def frame(self, size_px: int, dwell_s: float, detector: str) -> Any:
        """One scanned frame, as a 2-D array. May open the beam and leave it open."""
        ...

    def objective_m(self) -> float: ...

    def set_objective(self, value_m: float) -> None: ...

    def z_m(self) -> float: ...

    def move_z_by(self, delta_m: float) -> None: ...

    def z_limits_m(self) -> tuple[float, float] | None:
        """The stage's travel in Z, or ``None`` when this column will not say."""
        ...

    def xy_m(self) -> list[float]: ...

    def field_m(self) -> float: ...

    def set_field(self, field_m: float) -> None: ...

    def readiness(self, detector: str) -> dict[str, tuple[bool, str]]:
        """What must be true before a frame, by name: (is it, what was read)."""
        ...

    def wait(self, seconds: float) -> None: ...


#: A frame's scan is its dwell times its pixels; on top, the column takes this long to answer.
_FRAME_OVERHEAD_S = 20.0
#: A few microns of Z. AutoScript cannot stop it, so all there is to do is to wait and say so.
_STAGE_MOVE_S = 60.0


class AutoScriptColumn:
    label = "AutoScript"

    def __init__(
        self, host: str, port: int = 7521, *, client: Any = None, timeout_s: float = 20.0
    ) -> None:
        if client is None:
            # The client announces its connection on stdout, which belongs to --json.
            with contextlib.redirect_stdout(sys.stderr):
                from autoscript_tem_microscope_client import TemMicroscopeClient

                client = TemMicroscopeClient()
                client.connect(host, port)
        self._client = client
        self._lock = threading.Lock()
        self.timeout_s = timeout_s

    def _call(self, what: str, fn: Callable[[], Any], timeout_s: float | None = None) -> Any:
        done: dict[str, Any] = {}

        def work() -> None:
            with self._lock:
                try:
                    done["value"] = fn()
                except Exception as exc:  # noqa: BLE001 - raised again on the caller's thread
                    done["error"] = exc

        limit = self.timeout_s if timeout_s is None else timeout_s
        thread = threading.Thread(target=work, name=f"autoscript-{what}", daemon=True)
        thread.start()
        thread.join(limit)
        if thread.is_alive():
            raise RunFailed(f"AutoScript did not answer {what} in {limit:g} s")
        if "error" in done:
            raise done["error"]
        return done.get("value")

    # -- the beam ----------------------------------------------------------------------------------

    def blank(self) -> None:
        self._call("blank", lambda: self._client.optics.blanker.blank())

    def is_blanked(self) -> bool | None:
        return bool(self._call("is_beam_blanked", lambda: self._client.optics.blanker.is_beam_blanked))

    def frame(self, size_px: int, dwell_s: float, detector: str) -> Any:
        scan_s = size_px * size_px * dwell_s
        images = self._call(
            "acquire_stem_images",
            lambda: self._client.acquisition.acquire_stem_images([detector], size_px, dwell_s),
            timeout_s=scan_s + _FRAME_OVERHEAD_S,
        )
        images = list(images)
        if len(images) != 1:
            raise RunFailed(f"AutoScript returned {len(images)} images for one detector")
        return self._call("image data", lambda: images[0].data)

    # -- the axes ----------------------------------------------------------------------------------

    def objective_m(self) -> float:
        # The operator's channel: the focus knob moves this one.
        return float(
            self._call("read defocus", lambda: self._client.optics.focusing.stem.objective.defocus)
        )

    def set_objective(self, value_m: float) -> None:
        self._call(
            "write defocus",
            lambda: setattr(self._client.optics.focusing.stem.objective, "defocus", float(value_m)),
        )

    def z_m(self) -> float:
        return float(self._call("read stage", lambda: self._client.specimen.stage.position.z))

    def xy_m(self) -> list[float]:
        pos = self._call("read stage", lambda: self._client.specimen.stage.position)
        return [float(pos.x), float(pos.y)]

    def move_z_by(self, delta_m: float) -> None:
        from autoscript_tem_microscope_client.structures import StagePosition

        move = StagePosition(z=float(delta_m))
        self._call(
            "stage move",
            lambda: self._client.specimen.stage.relative_move(move),
            timeout_s=_STAGE_MOVE_S,
        )

    def z_limits_m(self) -> tuple[float, float] | None:
        try:
            limits = self._call("Z limits", lambda: self._client.specimen.stage.get_axis_limits("z"))
            return float(limits.min), float(limits.max)
        except Exception:  # noqa: BLE001 - "this column will not say" is the answer, and it is shown
            return None

    def field_m(self) -> float:
        return float(self._call("read field", lambda: self._client.optics.scan_field_of_view))

    def set_field(self, field_m: float) -> None:
        self._call(
            "write field",
            lambda: setattr(self._client.optics, "scan_field_of_view", float(field_m)),
        )

    # -- before a run ------------------------------------------------------------------------------

    def readiness(self, detector: str) -> dict[str, tuple[bool, str]]:
        client = self._client
        mode = str(self._call("optical mode", lambda: client.optics.optical_mode))
        valves = str(self._call("column valves", lambda: client.vacuum.column_valves.state))
        vacuum = str(self._call("vacuum", lambda: client.vacuum.state))
        handle = self._call(
            "detector", lambda: client.detectors.get_scanning_detector(detector)
        )
        inserted = str(self._call("detector state", lambda: handle.insertion_state))
        return {
            "STEM mode": ("stem" in mode.casefold(), mode),
            # A gun flash closes them, and every frame after it is detector noise.
            "column valves open": (valves.casefold() == "opened", valves),
            "vacuum ready": (vacuum.casefold() == "ready", vacuum),
            f"{detector} inserted": (inserted.casefold() == "inserted", inserted),
        }

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


__all__ = ["AutoScriptColumn", "Column"]
