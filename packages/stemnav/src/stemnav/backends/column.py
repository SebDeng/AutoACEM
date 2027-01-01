"""The column, through AutoScript, which a site installs itself. Read TOOL-CARD.md before using it.

Every call here is one that AutoACEM's adapter or the backends of zonewalk and stemfocus also make:

* ``acquisition.acquire_stem_images([detector], px, dwell_s)`` is the frame, with the detector by name and the
  size in pixels, as the adapter sends it. It leaves the beam open, so the driver closes and reads it after each;
* its rows are flipped (``data[::-1]``), as the adapter flips them (``scan_flip_y``) and as
  zonewalk does, so that every frame here is in AutoACEM's convention, the one the stage map was measured in;
* ``specimen.stage.relative_move(StagePosition(x=..., y=...))``, metres, with only the axes that move;
* ``optics.scan_field_of_view`` (m) is read and written; ``optics.scan_rotation`` (rad) is only ever read.

The client is one socket with no timeout of its own, so one call at a time goes through a lock, and a call that
does not come back ends in a named failure: a wedged connection must not hold a run for ever with nobody told
that the beam may be open.
"""

from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..errors import Refused, RunFailed
from . import ColumnState

#: A frame's scan is its dwell times its pixels; on top, the column takes this long to answer.
_FRAME_OVERHEAD_S = 20.0
#: A few microns of stage. AutoScript cannot stop it, so all there is to do is to wait and say so.
_STAGE_MOVE_S = 120.0


def _text(state: Any) -> str:
    """A vendor enum as its word: ``str()`` on one gives ``'Class.MEMBER'``, not the word."""
    value = getattr(state, "value", state)
    return value if isinstance(value, str) else str(getattr(state, "name", state))


class AutoScriptColumn:
    """A Thermo Fisher column."""

    label = "AutoScript"

    def __init__(
        self, host: str = "", port: int = 7521, *, client: Any = None, timeout_s: float = 20.0
    ) -> None:
        if client is None:
            if not host:
                raise Refused("the local policy file gives no host: nothing to connect to")
            # The client announces its connection on stdout, which belongs to --json.
            with contextlib.redirect_stdout(sys.stderr):
                from autoscript_tem_microscope_client import TemMicroscopeClient

                client = TemMicroscopeClient()
                client.connect(host, port)
        self._client = client
        self._lock = threading.Lock()
        self.timeout_s = timeout_s
        self._limits: dict[str, tuple[float, float]] | None = None
        self._tilts: dict[str, tuple[float, float]] | None = None

    def _call(self, what: str, fn: Callable[[], Any], timeout_s: float | None = None) -> Any:
        done: dict[str, Any] = {}

        def work() -> None:
            with self._lock:
                try:
                    done["value"] = fn()
                except Exception as exc:  # noqa: BLE001 - raised again on the caller's thread
                    done["error"] = exc

        thread = threading.Thread(target=work, name=f"autoscript-{what}", daemon=True)
        thread.start()
        limit = self.timeout_s if timeout_s is None else timeout_s
        thread.join(limit)
        if thread.is_alive():
            raise RunFailed(f"AutoScript did not answer {what} in {limit:g} s")
        if "error" in done:
            raise done["error"]
        return done.get("value")

    # -- time -----------------------------------------------------------------------------------

    def clock(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    # -- the beam -------------------------------------------------------------------------------

    def blank(self) -> None:
        self._call("blank", lambda: self._client.optics.blanker.blank())

    def is_blanked(self) -> bool | None:
        return bool(self._call("is_beam_blanked", lambda: self._client.optics.blanker.is_beam_blanked))

    # -- reading --------------------------------------------------------------------------------

    def _read(self, what: str, fn: Callable[[], Any]) -> Any:
        """A reading, or ``None`` if this column would not give it: the checks treat that as unknown."""
        try:
            return self._call(what, fn)
        except RunFailed:
            raise
        except Exception:  # noqa: BLE001 - the attribute may not exist on this client
            return None

    def _stage_limits(self) -> dict[str, tuple[float, float]]:
        """x and y travel, um, once. An axis the column will not answer for is left out."""
        if self._limits is None:
            limits: dict[str, tuple[float, float]] = {}
            for axis in ("x", "y"):
                try:
                    answer = self._call(
                        f"limits of {axis}",
                        lambda a=axis: self._client.specimen.stage.get_axis_limits(a),
                    )
                    low, high = float(answer.min) * 1e6, float(answer.max) * 1e6
                except RunFailed:
                    raise
                except Exception:  # noqa: BLE001, S112 - absent means unknown, not unlimited
                    continue
                if high > low:
                    limits[axis] = (low, high)
            self._limits = limits
        return dict(self._limits)

    def _tilt_limits(self) -> dict[str, tuple[float, float]]:
        """Each tilt's range, deg, once, as the column reads it. An axis it will not answer for is left out."""
        if self._tilts is None:
            limits: dict[str, tuple[float, float]] = {}
            for name, axis in (("alpha", "a"), ("beta", "b")):
                try:
                    answer = self._call(
                        f"limits of {name}",
                        lambda a=axis: self._client.specimen.stage.get_axis_limits(a),
                    )
                    low, high = math.degrees(float(answer.min)), math.degrees(float(answer.max))
                except RunFailed:
                    raise
                except Exception:  # noqa: BLE001, S112 - absent means unknown, not unlimited
                    continue
                if high > low:
                    limits[name] = (low, high)
            self._tilts = limits
        return dict(self._tilts)

    def state(self) -> ColumnState:
        c = self._client
        mode = self._read("optical mode", lambda: c.optics.optical_mode)
        vacuum = self._read("vacuum", lambda: c.vacuum.state)
        valves = self._read("valves", lambda: c.vacuum.column_valves.state)
        rotation = self._read("scan rotation", lambda: c.optics.scan_rotation)
        fov = self._read("field", lambda: c.optics.scan_field_of_view)
        position = self._read("stage", lambda: c.specimen.stage.position)
        blanked = self._read("blanker", lambda: c.optics.blanker.is_beam_blanked)
        stage, tilt = None, None
        if position is not None:
            stage = {k: float(getattr(position, k)) * 1e6 for k in ("x", "y", "z")}
            # AutoScript spells the tilts a and b; b is None on a single-tilt holder.
            b = getattr(position, "b", None)
            tilt = {
                "alpha": math.degrees(float(position.a)),
                "beta": math.degrees(float(b)) if b is not None else 0.0,
            }
        return ColumnState(
            optical_mode=None if mode is None else _text(mode),
            vacuum=None if vacuum is None else _text(vacuum),
            valves=None if valves is None else _text(valves),
            scan_rotation_rad=None if rotation is None else float(rotation),
            field_nm=None if fov is None else float(fov) * 1e9,
            stage_um=stage,
            tilt_deg=tilt,
            stage_limits_um=self._stage_limits(),
            tilt_limits_deg=self._tilt_limits(),
            blanked=None if blanked is None else bool(blanked),
        )

    # -- acting ---------------------------------------------------------------------------------

    def set_field(self, field_nm: float) -> None:
        self._call(
            "write field",
            lambda: setattr(self._client.optics, "scan_field_of_view", float(field_nm) * 1e-9),
        )

    def scan(self, px: int, dwell_s: float, detector: str) -> np.ndarray:
        seconds = px * px * dwell_s
        images = self._call(
            "a frame",
            lambda: self._client.acquisition.acquire_stem_images([detector], px, dwell_s),
            timeout_s=seconds + _FRAME_OVERHEAD_S,
        )
        images = list(images)
        if len(images) != 1:
            raise RunFailed(f"AutoScript returned {len(images)} images for one detector")
        data = self._call("the frame's data", lambda: np.asarray(images[0].data))
        # AutoACEM's convention: the vendor's rows flipped (scan_flip_y).
        return np.ascontiguousarray(data[::-1])

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        try:
            from autoscript_tem_microscope_client.structures import StagePosition
        except ImportError as exc:
            structures = getattr(self._client, "structures", None)
            if structures is None:
                raise RunFailed("no AutoScript client to build a stage move with") from exc
            StagePosition = structures.StagePosition
        axes = {k: v * 1e-6 for k, v in (("x", dx_um), ("y", dy_um)) if v != 0.0}
        if not axes:
            return
        move = StagePosition(**axes)
        self._call(
            "a stage move",
            lambda: self._client.specimen.stage.relative_move(move),
            timeout_s=_STAGE_MOVE_S,
        )

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._client.disconnect()


__all__ = ["AutoScriptColumn"]
