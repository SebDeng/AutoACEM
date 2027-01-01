"""The column, through AutoScript, which a site installs itself. Read TOOL-CARD.md before using it.

Every call here is one of the public AutoScript client's. What to know about them:

* ``optics.paused_scan_beam_position`` moves the parked probe while SmartCam is live. Velox's marker does not
  follow, and Velox puts its own value back on its next park, so a click in Velox moves it too;
* ``acquisition.acquire_stem_images`` is the frame. It leaves the beam open, and the blanker reading True does
  not mean no dose during a scan, so the driver closes and reads it after each one;
* frame rows are flipped as the adapter flips them (``scan_flip_y``), so that ``geometry``'s conventions and
  the stage map, which were measured on such frames, hold;
* the FluCam look: ``acquire_camera_image("Flucam", 1024, exposure)`` with the HAADF detector retracted
  (``detectors.get_scanning_detector("HAADF").retract()``, read back by its ``insertion_state``) and inserted
  again after. **Only ever the FluCam**: a STEM probe is far more than a camera such as the Ceta may take. The
  camera's name is a literal here, never a parameter;
* tilts and Z: ``specimen.stage.absolute_move`` of one tilt axis at a time, and ``relative_move`` of Z, each a
  ``StagePosition`` with that one axis set.

The client is one socket with no timeout of its own, so one call at a time goes through a lock, and a call
that does not come back ends in a named failure. A wedged connection must not hold a run in its last step for
ever, with nobody told that the beam may be open. So a stop's blank waits for the running call, up to a frame.
"""

from __future__ import annotations

import contextlib
import math
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import Refused, RunFailed

#: The one camera this tool reads raw, and its size: AutoScript's ``CameraType.FLUCAM`` and ``ImageSize.PRESET_1024``.
FLUCAM = "Flucam"
FLUCAM_PX = 1024
#: AutoScript's ``DetectorType.HAADF``.
HAADF = "HAADF"
from ..profile import Profile
from . import ColumnState
from .velox import VeloxCamera


def _text(state: Any) -> str:
    """A vendor enum as its word: ``str()`` on one gives ``'Class.MEMBER'``, not the word."""
    value = getattr(state, "value", state)
    return value if isinstance(value, str) else str(getattr(state, "name", state))


def mcp_screenshot(helper_dir: str, window: str, width_px: int) -> Callable[[], Path]:
    """A screenshot through the site's own helper: a module ``mcp_http`` in ``helper_dir``, which a site supplies.

    Its ``Session`` has ``open()`` and ``call("screenshot", {"window": ..., "max_width": ...})``, which returns a
    pair whose second item is a list of image files.
    """
    if helper_dir and helper_dir not in sys.path:
        sys.path.insert(0, helper_dir)
    session: Any = None

    def shoot() -> Path:
        nonlocal session
        if session is None:
            import mcp_http

            session = mcp_http.Session()
            session.open()
        _, images = session.call("screenshot", {"window": window, "max_width": width_px})
        if not images:
            raise RunFailed(f"no screenshot of {window!r}: is the window up?")
        return Path(images[0])

    return shoot


class AutoScriptColumn:
    """A Thermo Fisher column."""

    label = "AutoScript"

    def __init__(
        self,
        profile: Profile,
        *,
        client: Any = None,
        camera: Any = None,
        timeout_s: float = 20.0,
    ) -> None:
        policy = profile.policy
        if client is None:
            if not policy.host:
                raise Refused("the local policy file gives no host: nothing to connect to")
            # The client announces its connection on stdout, which belongs to --json.
            with contextlib.redirect_stdout(sys.stderr):
                from autoscript_tem_microscope_client import TemMicroscopeClient

                client = TemMicroscopeClient()
                client.connect(policy.host, policy.port)
        self._client = client
        self._lock = threading.Lock()
        self.timeout_s = timeout_s
        velox = profile.velox
        self._camera = camera or VeloxCamera(
            mcp_screenshot(policy.screenshot_helper, velox.window, velox.width_px), velox
        )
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

    def unblank(self) -> None:
        self._call("unblank", lambda: self._client.optics.blanker.unblank())

    def is_blanked(self) -> bool | None:
        return bool(self._call("is_beam_blanked", lambda: self._client.optics.blanker.is_beam_blanked))

    # -- reading --------------------------------------------------------------------------------

    def _stage_limits(self) -> dict[str, tuple[float, float]]:
        """Each axis's travel, um, once. An axis the column will not answer for is left out."""
        if self._limits is None:
            limits: dict[str, tuple[float, float]] = {}
            for axis in ("x", "y", "z"):
                try:
                    answer = self._call(
                        f"limits of {axis}", lambda a=axis: self._client.specimen.stage.get_axis_limits(a)
                    )
                    low, high = float(answer.min) * 1e6, float(answer.max) * 1e6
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
                        f"limits of {name}", lambda a=axis: self._client.specimen.stage.get_axis_limits(a)
                    )
                    low, high = math.degrees(float(answer.min)), math.degrees(float(answer.max))
                except Exception:  # noqa: BLE001, S112 - absent means unknown, not unlimited
                    continue
                if high > low:
                    limits[name] = (low, high)
            self._tilts = limits
        return dict(self._tilts)

    def _read(self, what: str, fn: Callable[[], Any]) -> Any:
        """A reading, or ``None`` if this column would not give it: the checks treat that as unknown."""
        try:
            return self._call(what, fn)
        except RunFailed:
            raise
        except Exception:  # noqa: BLE001 - the attribute may not exist on this client
            return None

    def state(self) -> ColumnState:
        c = self._client
        mode = self._read("optical mode", lambda: c.optics.optical_mode)
        vacuum = self._read("vacuum", lambda: c.vacuum.state)
        valves = self._read("valves", lambda: c.vacuum.column_valves.state)
        rotation = self._read("scan rotation", lambda: c.optics.scan_rotation)
        fov = self._read("field", lambda: c.optics.scan_field_of_view)
        park = self._read("park", lambda: c.optics.paused_scan_beam_position)
        position = self._read("stage", lambda: c.specimen.stage.position)
        stage, tilt = None, None
        if position is not None:
            stage = {k: float(getattr(position, k)) * 1e6 for k in ("x", "y", "z")}
            # AutoScript spells the tilts a and b; b is None on a single-tilt holder.
            tilt = {
                "alpha": math.degrees(float(position.a)),
                "beta": math.degrees(float(position.b)) if position.b is not None else 0.0,
            }
        return ColumnState(
            optical_mode=None if mode is None else _text(mode),
            vacuum=None if vacuum is None else _text(vacuum),
            valves=None if valves is None else _text(valves),
            scan_rotation_rad=None if rotation is None else float(rotation),
            field_nm=None if fov is None else float(fov) * 1e9,
            park=None if park is None else (float(park.x), float(park.y)),
            stage_um=stage,
            tilt_deg=tilt,
            stage_limits_um=self._stage_limits(),
            tilt_limits_deg=self._tilt_limits(),
            blanked=self._read("blanker", lambda: c.optics.blanker.is_beam_blanked),
            haadf_inserted=self.haadf_inserted(),
            screen_inserted=_inserted(self._read("screen", lambda: c.detectors.screen.position)),
        )

    # -- acting ---------------------------------------------------------------------------------

    def set_park(self, x: float, y: float) -> None:
        self._call(
            "park", lambda: setattr(self._client.optics, "paused_scan_beam_position", (x, y))
        )

    def camera_frame(self) -> tuple[np.ndarray, float]:
        return self._camera.frame()

    def flucam_frame(self, exposure_s: float) -> np.ndarray:
        """The raw FluCam, 1024 px. The name is fixed: this tool never asks for another camera."""
        image = self._call(
            "a FluCam frame",
            lambda: self._client.acquisition.acquire_camera_image(FLUCAM, FLUCAM_PX, float(exposure_s)),
            timeout_s=exposure_s + self.timeout_s,
        )
        return np.asarray(self._call("the FluCam frame's data", lambda: np.asarray(image.data)), dtype=float)

    def _haadf(self) -> Any:
        return self._client.detectors.get_scanning_detector(HAADF)

    def haadf_inserted(self) -> bool | None:
        return _inserted(self._read("HAADF state", lambda: self._haadf().insertion_state))

    def retract_haadf(self) -> None:
        self._call("HAADF retract", lambda: self._haadf().retract(), timeout_s=60.0)

    def insert_haadf(self) -> None:
        self._call("HAADF insert", lambda: self._haadf().insert(), timeout_s=60.0)

    def scan(self, px: int, dwell_s: float) -> np.ndarray:
        seconds = px**2 * dwell_s
        images = self._call(
            "a HAADF frame",
            lambda: self._client.acquisition.acquire_stem_images(["HAADF"], px, dwell_s),
            timeout_s=seconds + self.timeout_s,
        )
        data = self._call("the frame's data", lambda: np.asarray(images[0].data))
        return np.ascontiguousarray(data[::-1])

    def _position(self, **axes: float) -> Any:
        """A vendor stage position with only these axes set: the others do not move."""
        try:
            from autoscript_tem_microscope_client.structures import StagePosition
        except ImportError as exc:
            structures = getattr(self._client, "structures", None)
            if structures is None:
                raise RunFailed("no AutoScript client to build a stage move with") from exc
            StagePosition = structures.StagePosition
        return StagePosition(**axes)

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        move = self._position(x=dx_um * 1e-6, y=dy_um * 1e-6)
        self._call(
            "a stage move", lambda: self._client.specimen.stage.relative_move(move), timeout_s=120.0
        )

    def move_z(self, dz_um: float) -> None:
        move = self._position(z=dz_um * 1e-6)
        self._call("a Z move", lambda: self._client.specimen.stage.relative_move(move), timeout_s=120.0)

    def tilt(self, alpha_deg: float | None = None, beta_deg: float | None = None) -> None:
        """One axis, absolute. Both at once is refused: alpha, then beta, never together."""
        if (alpha_deg is None) == (beta_deg is None):
            raise Refused("a tilt moves one axis at a time (alpha, then beta)")
        axis, deg = ("a", alpha_deg) if alpha_deg is not None else ("b", beta_deg)
        target = self._position(**{axis: math.radians(float(deg))})
        self._call("a tilt", lambda: self._client.specimen.stage.absolute_move(target), timeout_s=120.0)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._client.disconnect()


def _inserted(state: Any) -> bool | None:
    """A vendor insertion state as True, False, or ``None`` while it moves or when unknown."""
    if state is None:
        return None
    word = _text(state).rsplit(".", 1)[-1].strip().lower()
    return {"inserted": True, "retracted": False}.get(word)


__all__ = ["FLUCAM", "HAADF", "AutoScriptColumn", "mcp_screenshot"]
