"""The microscope around the corrector: the blanker, the field, and for a fine tune the rest.

A tune opens the beam only during its tableaux and checks the field before each one. Both go
through this small interface, so a site without AutoScript can still use the tool, by hand. A fine
tune also scans frames and moves the condenser stigmator and the objective. Nothing can do that by
hand, so a column without ``can_image`` cannot run one.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from ..errors import RunFailed


class Column(Protocol):
    """What a tune needs from the microscope."""

    label: str

    def blank(self) -> None: ...

    def unblank(self) -> None: ...

    def is_blanked(self) -> bool | None:
        """Whether the blanker is closed; ``None`` when this column cannot say."""

    def field_of_view_m(self) -> float | None:
        """The scan's field of view; ``None`` when this column cannot say."""


class ImagingColumn(Column, Protocol):
    """What a fine tune needs beside: a scan of the crystal, and the two knobs that are not the
    corrector's. A frame opens the beam itself and leaves it as it was, as AutoScript's does, so
    the driver closes it after each one and checks."""

    can_image: bool

    def set_field_of_view_m(self, value: float) -> None: ...

    def acquire_frame(self, size_px: int, dwell_s: float) -> np.ndarray: ...

    def stigmator(self) -> tuple[float, float]: ...

    def set_stigmator(self, x: float, y: float) -> None: ...

    def defocus_m(self) -> float: ...

    def set_defocus_m(self, value: float) -> None: ...


class ManualColumn:
    """No connection to the microscope: the operator keeps the beam open and sets the field."""

    label = "manual: the operator holds the beam and the field"
    #: The tool cannot blank or read the field here, so a run needs the operator's word.
    by_hand = True

    def blank(self) -> None:
        pass

    def unblank(self) -> None:
        pass

    def is_blanked(self) -> bool | None:
        return None

    def field_of_view_m(self) -> float | None:
        return None


class AutoScriptColumn:
    """A Thermo Fisher column through its AutoScript client, which a site installs itself.

    The client is one socket with no timeout of its own, so one call at a time goes through a lock,
    and a call that does not come back ends in a named failure. Otherwise a wedged connection would
    hold a run in its last step for ever, with nobody told that the beam may be open.
    """

    label = "AutoScript"
    can_image = True

    def __init__(
        self,
        host: str,
        port: int = 7521,
        *,
        client: Any = None,
        timeout_s: float = 20.0,
        point: Callable[[float, float], Any] | None = None,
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
        self._point = point

    def _call(
        self, what: str, fn: Callable[[], Any], *, extra_s: float = 0.0, late_ok: bool = False
    ) -> Any:
        """``late_ok``: still worth doing after the caller has given up on it. Only the blanker is. Any
        other call still waiting for the lock by then is dropped: nobody would be in charge of it."""
        done: dict[str, Any] = {}
        abandoned = threading.Event()

        def work() -> None:
            with self._lock:
                if abandoned.is_set() and not late_ok:
                    return
                try:
                    done["value"] = fn()
                except Exception as exc:  # noqa: BLE001 - raised again on the caller's thread
                    done["error"] = exc

        thread = threading.Thread(target=work, name=f"autoscript-{what}", daemon=True)
        thread.start()
        thread.join(self.timeout_s + extra_s)
        if thread.is_alive():
            abandoned.set()
            raise RunFailed(f"AutoScript did not answer {what} in {self.timeout_s + extra_s:g} s")
        if "error" in done:
            raise done["error"]
        return done.get("value")

    def blank(self) -> None:
        self._call("blank", lambda: self._client.optics.blanker.blank(), late_ok=True)

    def unblank(self) -> None:
        self._call("unblank", lambda: self._client.optics.blanker.unblank())

    def is_blanked(self) -> bool | None:
        return bool(self._call("is_beam_blanked", lambda: self._client.optics.blanker.is_beam_blanked))

    def field_of_view_m(self) -> float | None:
        return float(self._call("field of view", lambda: self._client.optics.scan_field_of_view))

    def set_field_of_view_m(self, value: float) -> None:
        self._call(
            "set field of view",
            lambda: setattr(self._client.optics, "scan_field_of_view", float(value)),
        )

    def acquire_frame(self, size_px: int, dwell_s: float) -> np.ndarray:
        images = self._call(
            "a frame",
            lambda: self._client.acquisition.acquire_stem_images(["HAADF"], size_px, dwell_s),
            extra_s=size_px**2 * dwell_s,
        )
        return np.asarray(images[0].data, dtype=float)

    def stigmator(self) -> tuple[float, float]:
        value = self._call(
            "read the stigmator", lambda: self._client.optics.stigmators.condenser_stigmator
        )
        return float(value.x), float(value.y)

    def _vendor_point(self, x: float, y: float) -> Any:
        if self._point is not None:
            return self._point(x, y)
        from autoscript_tem_microscope_client import structures

        return structures.Point(x=x, y=y)

    def set_stigmator(self, x: float, y: float) -> None:
        point = self._vendor_point(float(x), float(y))
        self._call(
            "set the stigmator",
            lambda: setattr(self._client.optics.stigmators, "condenser_stigmator", point),
        )

    def defocus_m(self) -> float:
        return float(
            self._call(
                "read the objective", lambda: self._client.optics.focusing.stem.objective.defocus
            )
        )

    def set_defocus_m(self, value: float) -> None:
        self._call(
            "set the objective",
            lambda: setattr(self._client.optics.focusing.stem.objective, "defocus", float(value)),
        )


__all__ = ["AutoScriptColumn", "Column", "ImagingColumn", "ManualColumn"]
