"""AutoScript TEM backend adapter — the real-microscope side of the Microscope ABC.

Wraps Thermo Fisher's ``autoscript_tem_microscope_client`` (AutoScript 1.18)
behind the uniform command surface. The vendor package is installed on site
from the official wheels and is **never** vendored into this repo or listed as
a dependency; every import of it is lazy, and constructing the adapter without
it degrades to a clear NotSupportedError.

Unit conventions match AutoScript's own (SI everywhere: meters, radians,
seconds), so values pass through unconverted. Three translations happen here:
the optical mode ("Stem"/"Tem" <-> OpticalMode), the stage tilt axes
(AutoScript ``a``/``b`` <-> our ``alpha``/``beta``), and defocus, which routes
to the mode's focusing channel (STEM: ``focusing.stem.objective``, the
operator's knob; TEM: ``focusing.tem``, since 1.18 has no
``optics.defocus`` shorthand).

Vendor exceptions never escape: every vendor call is wrapped and re-raised as
``AdapterError`` with the original chained.

Segments (the Panther): ``BF-S`` and ``DF-S`` are the
*segmented* detectors, eight segments each, and the whole ``BF-S`` image goes
through ``acquire_stem_images`` while a segment goes through
``acquire_stem_segment_images`` with ``DetectorSegment`` handles resolved from
``get_segments()``. That path's calls are checked and its *values* are not:
read a segment with a sample in and the beam on before trusting its counts.
Two side effects are undone here: the server inserts a retracted detector to
acquire, and the blanker can be open afterwards where it had been closed
before.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np

from ..config import AutoScriptBackendConfig, CetaDiffractionConfig
from ..errors import AdapterError, AutoAcemError, NotSupportedError, SafetyError
from ..events import EventBus
from ..instrument.microscope import (
    APERTURE_MECHANISMS,
    BEAM_STOP_POSITIONS,
    DETECTOR_INSERTED,
    DETECTOR_RETRACTED,
    OBJECTIVE_LENS_MODES,
    PROJECTOR_MODES,
    TEM_DEFLECTORS,
    VALVES_CLOSED,
    VALVES_OPEN,
    CetaPermit,
    Microscope,
    is_ceta,
    label_key,
    offer_completed_frames,
    refuse_ceta_in_diffraction,
)
from ..instrument.types import (
    ApertureState,
    BeamShift,
    CameraLength,
    CameraSettings,
    Frame,
    FrameMetadata,
    InstrumentInfo,
    Magnification,
    OpticalMode,
    PiezoState,
    ScanRegion,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TimingOverheads,
    utc_now,
)

_EVENT_SOURCE = "adapter.autoscript"

# AutoScript's OpticalMode enum members are string aliases spelled "Stem"/"Tem".
_MODE_TO_VENDOR: dict[OpticalMode, str] = {
    OpticalMode.STEM: "Stem",
    OpticalMode.TEM: "Tem",
}

#: What separates a detector from one of its segments in a detector name.
#: ``BF-S/Inner1`` is a name a recipe writes; the vendor knows only the two
#: halves, and this adapter is where they are taken apart.
_SEGMENT_SEPARATOR = "/"

_MISSING_CLIENT_MESSAGE = (
    "the AutoScript client package (autoscript_tem_microscope_client) is not installed "
    "in this environment; install the official Thermo Fisher wheels (they are never "
    "vendored into this repo) to use the autoscript backend"
)

# How long stop_live_view waits for the pump thread after telling the column
# to stop. The thread is a daemon, so a wedged vendor call cannot hold the
# process open past this.
_LIVE_VIEW_JOIN_S = 5.0

_BEAM_CONTROL_OFF_MESSAGE = (
    "beam positioning is switched off on this AutoScript backend (config "
    "beam_control: off). Find out first where the probe rests on your column while the "
    "scan generator is idle, with a burn test on a part of the sample you can spare, then "
    "set beam_control: beam_shift in configs/local/"
)

_TEM_CONTROLS_OFF_MESSAGE = (
    "the TEM-mode controls are switched off on this AutoScript backend (config "
    "tem_controls: off). Try each control once on your column with an operator watching, "
    "then set tem_controls: on in configs/local/"
)

_REGION_SCAN_SHIFT_MESSAGE = (
    "beam_control: region_scan holds the probe with the scan generator and never drives "
    "the deflectors, so the scan frame cannot be re-centred (set_beam_shift); park_beam "
    "positions the probe, and the beam shift reads as the unshifted centre. Set "
    "region_scan_recentre: true in configs/local/ to re-centre with the deflector"
)

#: How long a TEM mechanism (valves, screen, aperture, beam stop) may take to
#: read its new state after the call returns, and how often it is asked. A
#: client can read "Inserting"/"Retracting" for up to 8.9 s on the STEM
#: detectors; a read-back that catches such a word is not a failure.
_MECHANISM_SETTLE_S = 10.0
_MECHANISM_POLL_S = 0.25

#: ScanSettings caps a pixel dwell at 1 s; a longer park is several region frames.
_PARK_MAX_PIXEL_DWELL_S = 1.0

T = TypeVar("T")

# Vendor failures an operator can actually fix, mapped to what to do about them.
# AutoScript reports these as a generic "An unexpected error occurred in the
# application server" with the real cause on a later line, so the useful part is
# easy to miss. Match on the specific phrase, never on the generic wrapper.
_VENDOR_HINTS: tuple[tuple[str, str], ...] = (
    (
        "another scantask is already active",
        (
            "another application holds the scan generator. Close Velox live view or stop a "
            "TIA search on the control PC, then retry. The scan generator is exclusive "
            "and arbitrated by the AutoScript server, first-come-first-served, so nothing "
            "on our side can take it"
        ),
    ),
    (
        "valid analytical license is needed",
        (
            "this AutoScript server has no Analytical licence, so EDS/EELS are unavailable "
            "on it. Not a fault in the instrument or in this code"
        ),
    ),
)


def _hint_for(exc: Exception) -> str:
    """Append operator-actionable guidance to a known vendor failure, if any."""
    text = str(exc).casefold()
    for needle, hint in _VENDOR_HINTS:
        if needle in text:
            return f"\n  hint: {hint}"
    return ""


class _SettingsStandIn:
    """Attribute bag standing in for a vendor settings structure.

    Same role as ``_StagePositionStandIn``: used only when the vendor package
    is absent, in which case the connected client is necessarily an injected
    test fake and the object just needs to carry its fields.
    """

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)

    def __repr__(self) -> str:  # pragma: no cover — debugging aid
        inner = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"_SettingsStandIn({inner})"


def _enum_text(state: Any) -> str:
    """A vendor enum member as its own word, case kept (``ObjectiveLensMode.HM`` -> ``HM``).

    See ``_insertion_state_name`` for why ``str()`` is not enough.
    """
    value = getattr(state, "value", state)
    if not isinstance(value, str):
        value = getattr(state, "name", value)
    return str(value).strip()


def _insertion_state_name(state: Any) -> str:
    """One vendor insertion state as a bare lowercase word.

    AutoScript spells its enums as ``(str, Enum)`` aliases, and ``str()`` on
    such a member gives ``'RetractableDeviceState.RETRACTED'``, not
    ``'Retracted'``. Comparing that against the literal would quietly decide a
    detector the server inserted had never been retracted, and leave it in the
    column — so take ``.value`` when it is a string, fall back to ``.name``,
    and compare case-insensitively. A plain string passes through unchanged.
    """
    return _enum_text(state).lower()


_RETRACTED = "retracted"


def _region_settings(
    settings: ScanSettings, detector_names: list[str], region: ScanRegion
) -> Any:
    """StemAcquisitionSettings for one sub-rectangle, in relative coordinates.

    The one call that scans part of a frame: fractions of the current field,
    origin top-left, any aspect ratio, and the image comes back cropped. A
    live-view band and a region scan are the same vendor mechanism, so they
    are built here together — ``region`` is in the VENDOR's frame, which is
    not the contract's when the column scans north-up (see
    ``AutoScriptMicroscope._vendor_region``).

    Vendor import is lazy and optional, as everywhere in this module: without
    the package we hand back a stand-in carrying the same fields, which is all
    an injected test fake needs.
    """
    try:
        from autoscript_tem_microscope_client.enumerations import RegionCoordinateSystem
        from autoscript_tem_microscope_client.structures import (
            Rectangle,
            Region,
            StemAcquisitionSettings,
        )
    except ImportError:
        # The stand-in must mirror the vendor structure's *shape*, not just
        # carry the same numbers: Region nests its geometry under .rectangle.
        # A stand-in that flattens it makes the no-vendor path behave
        # differently from the real one, which is precisely the divergence a
        # stand-in exists to avoid — and it hides, because the machine that
        # writes the code has the vendor package installed and CI does not.
        return _SettingsStandIn(
            dwell_time=settings.dwell_time_s,
            detector_types=list(detector_names),
            size=settings.size_px,
            region=_SettingsStandIn(
                coordinate_system="Relative",
                rectangle=_SettingsStandIn(
                    left=region.left,
                    top=region.top,
                    width=region.width,
                    height=region.height,
                ),
            ),
        )
    return StemAcquisitionSettings(
        dwell_time=settings.dwell_time_s,
        detector_types=list(detector_names),
        size=settings.size_px,
        region=Region(
            coordinate_system=RegionCoordinateSystem.RELATIVE,
            rectangle=Rectangle(
                left=region.left,
                top=region.top,
                width=region.width,
                height=region.height,
            ),
        ),
    )


def _continuous_settings(settings: ScanSettings, detector: str) -> tuple[Any, Any]:
    """(StemAcquisitionSettings, ContinuousScanSettings) for a live view.

    Vendor import is lazy and optional, matching the rest of this module: with
    the real package we build the real structures; without it we hand back
    stand-ins carrying the same field names, which is all an injected fake
    needs.
    """
    try:
        from autoscript_tem_microscope_client.structures import (
            ContinuousScanSettings,
            StemAcquisitionSettings,
        )
    except ImportError:
        return (
            _SettingsStandIn(
                dwell_time=settings.dwell_time_s,
                detector_types=[detector],
                size=settings.size_px,
            ),
            _SettingsStandIn(buffer_size=1),
        )
    return (
        StemAcquisitionSettings(
            dwell_time=settings.dwell_time_s,
            detector_types=[detector],
            size=settings.size_px,
        ),
        ContinuousScanSettings(buffer_size=1),
    )


class _StagePositionStandIn:
    """Minimal stand-in for ``autoscript...structures.StagePosition`` (and StageVelocity).

    Used only when the vendor package is absent — in which case the connected
    client is necessarily an injected test fake, never a real AutoScript
    client. Mirrors the vendor structure's shape: keyword axes x/y/z/a/b,
    unspecified axes left as None ("do not move").
    """

    def __init__(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        a: float | None = None,
        b: float | None = None,
    ) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.a = a
        self.b = b


#: The FluCam's full scale as AutoScript reads it: 4095 << 4.
_FLUCAM_FULL_SCALE = 65520


def _full_scale(data: np.ndarray) -> tuple[float | None, int]:
    """A camera frame's full scale, and how many low bits its values never use.

    The FluCam reads as uint16 but is a 12-bit sensor shifted left by four: every
    value is a multiple of 16 and the brightest pixel reads 65520, never 65535.
    A saturation test against the dtype's maximum would then report 0 % while
    pixels sat at full scale.
    """
    if data.dtype.kind not in "iu" or data.size == 0:
        return None, 0
    top = int(np.iinfo(data.dtype).max)
    bits = int(np.bitwise_or.reduce(data.ravel().astype(np.int64)))
    if bits <= 0:
        return float(top), 0
    shift = (bits & -bits).bit_length() - 1
    return float((top >> shift) << shift), shift


class AutoScriptMicroscope(Microscope):
    """Microscope adapter over a connected AutoScript TEM client."""

    def __init__(
        self,
        config: AutoScriptBackendConfig,
        events: EventBus | None = None,
        *,
        client_factory: Callable[[], Any] | None = None,
        ceta_diffraction: CetaDiffractionConfig | None = None,
    ) -> None:
        self._config = config
        self._events = events
        # Before anything emits: every write this adapter reports passes through it.
        self._ceta = CetaPermit(ceta_diffraction, clock=time.monotonic)
        self._closed = False
        # Travel does not change under us and a survey asks before every
        # move, so the five vendor calls happen once.
        self._stage_limits: dict[str, tuple[float, float]] | None = None

        factory = client_factory if client_factory is not None else self._default_client_factory
        try:
            self._client = factory()
        except AutoAcemError:
            raise
        except ImportError as exc:
            raise NotSupportedError(_MISSING_CLIENT_MESSAGE) from exc
        except Exception as exc:
            target = config.host if config.port is None else f"{config.host}:{config.port}"
            raise AdapterError(
                f"autoscript: failed to connect to AutoScript server at {target}: {exc}"
            ) from exc
        # Round-trip budget (DESIGN 4.0): every vendor access is a TCP round
        # trip. This adapter is the single writer of instrument state during a
        # recipe, so successful writes prime this cache and hot paths read from
        # it instead of the wire. refresh_state() drops it when an operator may
        # have touched the column outside our session.
        self._state: dict[str, Any] = {}
        # Live view: sink plus the continuous acquisition
        # handle and the thread pumping it.
        self._live_sink: Callable[[np.ndarray, dict], None] | None = None
        self._live_acquisition: Any | None = None
        self._live_thread: threading.Thread | None = None
        self._live_stop = threading.Event()
        # Beam park episode (DESIGN §3.12): the shift the first park found,
        # restored by unpark. None while not parked.
        self._park_origin: BeamShift | None = None

    def _default_client_factory(self) -> Any:
        # Lazy vendor import; ImportError is translated by __init__.
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        if self._config.port is not None:
            client.connect(self._config.host, self._config.port)
        else:
            client.connect(self._config.host)
        return client

    # -- internals ----------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise AdapterError("autoscript adapter is closed")

    def _emit(self, name: str, **args: Any) -> None:
        self._ceta.saw(name)
        if self._events is not None:
            self._events.emit(_EVENT_SOURCE, "command", {"name": name, **args})

    def _vendor_region(self, region: ScanRegion) -> ScanRegion:
        """Restate a contract-frame region in the column's own scan frame.

        The y-flip that ``_orient`` applies to a frame's pixels has to apply
        to a region's *placement* too, and before the scan rather than after:
        the column scans north-up, so the contract's rows
        ``[top, top+height)`` — counted from stage -y — are the vendor's rows
        counted from the other end. Without this a plan that scans the top
        strip on the twin scans the bottom strip on the column, silently and
        with the beam.
        """
        if not self._config.scan_flip_y:
            return region
        return region.model_copy(update={"top": max(0.0, 1.0 - region.top - region.height)})

    def _orient(self, data: np.ndarray) -> np.ndarray:
        """Normalize vendor frame orientation to the ABC contract (rows = +y).

        The column delivers north-up frames: stage +y is toward row 0. Applied
        at every point pixels leave this adapter, so the twin and the column
        agree.
        """
        if self._config.scan_flip_y:
            return np.ascontiguousarray(data[::-1])
        return data

    def _vendor(self, what: str, call: Callable[[], T]) -> T:
        """Run one vendor call; re-raise any failure as AdapterError (chained)."""
        try:
            return call()
        except AutoAcemError:
            raise
        except Exception as exc:
            raise AdapterError(f"autoscript: {what} failed: {exc}{_hint_for(exc)}") from exc

    @staticmethod
    def _to_our_mode(raw: Any) -> OpticalMode:
        text = str(raw).strip().lower()
        try:
            return OpticalMode(text)
        except ValueError as exc:
            raise AdapterError(
                f"autoscript: unrecognized optical mode {raw!r} (expected 'Stem' or 'Tem')"
            ) from exc

    def _read_mode(self) -> OpticalMode:
        raw = self._vendor("read optics.optical_mode", lambda: self._client.optics.optical_mode)
        mode = self._to_our_mode(raw)
        self._state["mode"] = mode
        return mode

    def refresh_state(self) -> None:
        """Drop the write-through state cache.

        Call when someone may have operated the instrument outside this
        adapter (vendor UI, another client) so the next reads hit the wire.
        """
        self._state.clear()
        self._check_intensity_parked()

    def _check_intensity_parked(self) -> None:
        """Warn if the STEM intensity defocus channel has left its reference.

        We report ``objective`` as *the* STEM defocus and pay
        no round trip to read intensity on the hot path. That is correct
        exactly while intensity stays parked at 0.0, as it does in normal use:
        the operator's knob never moves it. If some other client parks
        it somewhere else, our defocus silently understates the truth, so we
        say so here rather than let it pass. Checked only on ``refresh_state``,
        which is already the "someone else may have touched it" seam, so the
        cost is one round trip per resync and none per frame.

        Never raises: a warning must not break a resync.
        """
        try:
            if self._read_mode() is not OpticalMode.STEM:
                return
            parked = float(self._client.optics.focusing.stem.intensity.defocus)
        except Exception:  # noqa: BLE001 — advisory only; a failed probe is not a failed resync
            return
        if parked != 0.0:
            self._emit(
                "intensity_defocus_not_parked",
                intensity_defocus_m=parked,
                message=(
                    "optics.focusing.stem.intensity.defocus is "
                    f"{parked:.3e} m, not 0. AutoACEM reports the objective "
                    "channel as defocus and never writes intensity, so the "
                    "reported defocus is offset by this amount. Something "
                    "outside AutoACEM set it."
                ),
            )

    def _require_stem(self, what: str) -> None:
        mode = self._read_mode()
        if mode is not OpticalMode.STEM:
            raise AdapterError(
                f"{what} is STEM-only (AutoScript scan_field_of_view); live optical mode "
                f"is {mode.value} — switch to STEM mode first"
            )

    def _read_fov(self) -> float:
        fov = float(
            self._vendor(
                "read optics.scan_field_of_view",
                lambda: self._client.optics.scan_field_of_view,
            )
        )
        self._state["fov_m"] = fov
        return fov

    # AutoScript 1.18 has no ``optics.defocus`` shorthand: focusing splits into
    # ``focusing.tem`` and ``focusing.stem`` (intensity/objective channels). We
    # route by optical mode and, in STEM, use the **objective** channel.
    #
    # Objective is the operator's channel: turning
    # the console focus knob moves objective and leaves intensity pinned at
    # 0.0, and the console readout tracks objective to its display precision.
    # Intensity is never read on this path and never written at all — three
    # reasons, in increasing order of importance:
    #
    #   1. It costs a round trip we do not need (DESIGN §4.0) to read a channel
    #      that is 0.0 in normal use.
    #   2. Driving it would change focus by a knob the operator does not use,
    #      so our defocus and theirs would diverge silently from the first
    #      write.
    #   3. It does not appear on the console at all. State we leave there is
    #      state the operator cannot see, which is the exact failure
    #      save->operate->restore exists to prevent. "Do not automate what the
    #      operator does not touch" applies to aberrations too.
    #
    # ``_check_intensity_parked`` covers the one case this simplification would
    # otherwise get wrong: somebody else's software setting intensity.

    def _read_defocus(self, mode: OpticalMode | None = None) -> float:
        if mode is None:
            mode = self._read_mode()
        if mode is OpticalMode.STEM:
            value = float(
                self._vendor(
                    "read optics.focusing.stem.objective.defocus",
                    lambda: self._client.optics.focusing.stem.objective.defocus,
                )
            )
            self._state["defocus_m"] = value
            return value
        value = float(
            self._vendor(
                "read optics.focusing.tem.defocus",
                lambda: self._client.optics.focusing.tem.defocus,
            )
        )
        self._state["defocus_m"] = value
        return value

    def _write_defocus(self, meters: float, mode: OpticalMode | None = None) -> None:
        if mode is None:
            mode = self._read_mode()
        if mode is OpticalMode.STEM:
            self._vendor(
                "write optics.focusing.stem.objective.defocus",
                lambda: setattr(self._client.optics.focusing.stem.objective, "defocus", meters),
            )
        else:
            self._vendor(
                "write optics.focusing.tem.defocus",
                lambda: setattr(self._client.optics.focusing.tem, "defocus", meters),
            )

    def _read_blanked(self) -> bool:
        blanked = bool(
            self._vendor(
                "read optics.blanker.is_beam_blanked",
                lambda: self._client.optics.blanker.is_beam_blanked,
            )
        )
        self._state["blanked"] = blanked
        return blanked

    def _read_scan_rotation(self) -> float:
        """Read the scan rotation (radians; vendor docs: applicable only in STEM)."""
        rotation = float(
            self._vendor(
                "read optics.scan_rotation",
                lambda: self._client.optics.scan_rotation,
            )
        )
        self._state["scan_rotation_rad"] = rotation
        return rotation

    def _read_stage(self) -> StagePosition:
        pos = self._vendor(
            "read specimen.stage.position", lambda: self._client.specimen.stage.position
        )

        def axis(name: str) -> float | None:
            value = getattr(pos, name, None)
            return None if value is None else float(value)

        # AutoScript spells the tilts a/b; b is None on single-tilt holders.
        stage = StagePosition(
            x=axis("x"), y=axis("y"), z=axis("z"), alpha=axis("a"), beta=axis("b")
        )
        self._state["stage"] = stage
        return stage

    def _vendor_stage_position(self, axes: dict[str, float]) -> Any:
        """Build an AutoScript StagePosition holding only the requested axes."""
        try:
            from autoscript_tem_microscope_client.structures import (
                StagePosition as VendorStagePosition,
            )
        except ImportError:
            # No vendor package -> the client is a test fake; use the stand-in.
            return _StagePositionStandIn(**axes)
        return self._vendor("build structures.StagePosition", lambda: VendorStagePosition(**axes))

    def _vendor_stage_velocity(self, axes: dict[str, float]) -> Any:
        """Build an AutoScript StageVelocity: the same keyword axes as a StagePosition."""
        try:
            from autoscript_tem_microscope_client.structures import (
                StageVelocity as VendorStageVelocity,
            )
        except ImportError:
            return _StagePositionStandIn(**axes)
        return self._vendor("build structures.StageVelocity", lambda: VendorStageVelocity(**axes))

    def _vendor_point(self, x: float, y: float) -> Any:
        """Build the vendor Point a deflector write takes.

        Imports the structures *module* first and only then looks the class
        up, unlike ``_vendor_stage_position``'s narrow import: Point is an
        unverified structure name, and a narrow ``from ... import Point``
        would turn "the client spells it differently" into the same
        ImportError as "no vendor package", silently handing the server a
        stand-in. A wrong name must fail loudly with its own message instead.
        """
        try:
            from autoscript_tem_microscope_client import structures
        except ImportError:
            # No vendor package -> the client is a test fake; use the stand-in.
            return _SettingsStandIn(x=x, y=y)
        point_cls = getattr(structures, "Point", None)
        if point_cls is None:
            raise AdapterError(
                "autoscript: this client has no structures.Point — the deflector "
                "write needs the real structure name; look it up in the installed "
                "client and fix _vendor_point"
            )
        return self._vendor("build structures.Point", lambda: point_cls(x=x, y=y))

    @staticmethod
    def _pixel_size_from_image(image: Any) -> float | None:
        try:
            value = image.metadata.binary_result.pixel_size.x
        except Exception:  # noqa: BLE001 — absent/partial vendor metadata falls back to fov/size
            return None
        if value is None:
            return None
        value = float(value)
        return value if value > 0 else None

    # -- identity / capabilities -------------------------------------------

    def describe(self) -> InstrumentInfo:
        self._ensure_open()
        name = self._vendor(
            "read service.system.name", lambda: self._client.service.system.name
        )
        serial = self._vendor(
            "read service.system.serial_number",
            lambda: self._client.service.system.serial_number,
        )
        return InstrumentInfo(
            vendor="Thermo Fisher Scientific",
            model=str(name),
            backend="autoscript",
            serial_number=str(serial) if serial is not None else None,
        )

    def get_vacuum_state(self) -> str:
        # Not cached in self._state: that cache exists for the acquisition hot
        # path and is write-through, and vacuum has no writer here.
        self._ensure_open()
        return str(
            self._vendor("read vacuum.state", lambda: self._client.vacuum.state)
        )

    def timing_overheads(self) -> TimingOverheads:
        """The site's measured per-park and per-scan overheads (config)."""
        park_s = self._config.park_overhead_s
        if self._config.beam_control == "region_scan":
            # A region park is a scan, so it costs what a scan costs.
            park_s = self._config.scan_overhead_s
        return TimingOverheads(park_s=park_s, scan_s=self._config.scan_overhead_s)

    def list_stem_detectors(self) -> list[str]:
        self._ensure_open()
        names = self._vendor(
            "read detectors.scanning_detectors",
            lambda: self._client.detectors.scanning_detectors,
        )
        return [str(name) for name in names]

    def _scanning_detector(self, name: str) -> Any:
        """The vendor's ``ScanningDetector`` proxy for one detector name."""
        return self._vendor(
            f"detectors.get_scanning_detector({name!r})",
            lambda: self._client.detectors.get_scanning_detector(name),
        )

    def list_stem_segments(self) -> list[str]:
        """``'<detector>/<segment>'`` for every segment of every scanning detector.

        ``BF-S`` and ``DF-S`` answer eight each (``Inner1..4``,
        ``Outer1..4``) and ``HAADF`` one (``Single``) — the names
        ``get_segments()`` returns, unedited, so a recipe's
        string is the vendor's string.

        Not cached, unlike the hybrid's roster: this adapter caches only what
        it writes (``_state``), because the column is a live instrument an
        operator shares — a detector can be reconfigured at the console
        between two calls, and ``list_stem_detectors`` re-reads the wire for
        the same reason. The cost is paid only when a caller asks, never on
        the acquisition hot path.
        """
        self._ensure_open()
        names: list[str] = []
        for detector in self.list_stem_detectors():
            handle = self._scanning_detector(detector)
            segments = self._vendor(
                f"{detector}.get_segments()", lambda h=handle: h.get_segments()
            )
            names.extend(
                f"{detector}{_SEGMENT_SEPARATOR}{segment.name}" for segment in segments
            )
        return names

    def _split_segment_request(
        self, detector_names: Sequence[str]
    ) -> tuple[list[str], dict[str, list[str]]]:
        """``(whole detectors, {detector: [segment, …]})``, both in request order."""
        whole: list[str] = []
        grouped: dict[str, list[str]] = {}
        for name in detector_names:
            if _SEGMENT_SEPARATOR not in name:
                whole.append(name)
                continue
            detector, segment = name.split(_SEGMENT_SEPARATOR, 1)
            grouped.setdefault(detector, []).append(segment)
        return whole, grouped

    def _segment_insertion_states(
        self, grouped: dict[str, list[str]]
    ) -> tuple[dict[str, Any], list[tuple[str, Any]]]:
        """``({detector: handle}, [(detector, handle), …] found RETRACTED)``.

        Read before ANY scan of this acquisition, which is the whole reason
        this is a method of its own rather than a line in the loop below. A
        segment acquisition inserts a retracted detector and leaves it in.
        Whether the whole-detector ``acquire_stem_images`` does the same is
        not known, and a scan plausibly needs
        the metal in the beam whichever call asked for it, so this adapter
        must not depend on the answer. Reading before both calls is right
        under either: a mixed request like ``["BF-S", "BF-S/Inner1"]`` that
        read the state after the whole-detector scan would, if that scan does
        insert, find ``BF-S`` already Inserted, record nothing, and leave in
        the column a detector the caller found out of it. What the restore
        puts back is what the CALLER found.

        The handles come back with the states because a proxy lookup is a
        round trip and the segment path wants the same ones.
        """
        handles: dict[str, Any] = {}
        # In group order — the order the acquisition will touch them; the
        # restore walks it backwards.
        found_retracted: list[tuple[str, Any]] = []
        for detector in grouped:
            handle = self._scanning_detector(detector)
            handles[detector] = handle
            state = self._vendor(
                f"{detector}.insertion_state", lambda h=handle: h.insertion_state
            )
            if _insertion_state_name(state) == _RETRACTED:
                found_retracted.append((detector, handle))
        return handles, found_retracted

    def _acquire_segments(
        self,
        settings: ScanSettings,
        grouped: dict[str, list[str]],
        handles_by_detector: dict[str, Any],
        found_retracted: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        """One ``acquire_stem_segment_images`` per detector; images by full name.

        The handles go out in the detector's own ``get_segments()`` order, and
        the images are put back into the caller's order here. A call that asks
        for the WHOLE canonical list cannot tell "the order you asked in" from
        "the detector's own order"; sending a canonically ordered subset makes
        the two conventions identical, so the pairing is right under either.

        ``handles_by_detector`` and ``found_retracted`` come from
        :meth:`_segment_insertion_states`, read by the caller before anything
        scanned; a call that raises half-way still inserted its detector, and
        so did any whole-detector scan that ran first, which is why the list
        is complete before the first vendor call here.

        The blanker is read from the WIRE here, not taken from the
        write-through cache: an operator shares this column, and a blank made
        at the console since the adapter's last write is exactly the state
        that must not be undone by an acquisition. One read, 0.4 ms, against
        leaving the beam open on a column somebody blanked by hand.

        Whatever this call changed is put back in
        :meth:`_restore_after_segments`, on the failing path too — and a
        detector that would not go back is raised over the acquisition's own
        error, which stays attached as the chained context: a detector left in
        the column outranks a scan that did not finish.
        """
        blanked_before = self._read_blanked()
        images: dict[str, Any] = {}
        try:
            for detector, wanted in grouped.items():
                handle = handles_by_detector[detector]
                available = {
                    str(segment.name): segment
                    for segment in self._vendor(
                        f"{detector}.get_segments()", lambda h=handle: h.get_segments()
                    )
                }
                missing = [s for s in wanted if s not in available]
                if missing:
                    raise AdapterError(
                        f"{detector} has no segment(s) "
                        f"{[f'{detector}{_SEGMENT_SEPARATOR}{s}' for s in missing]}; "
                        f"available: {sorted(available)}"
                    )
                # ``available`` is built from get_segments(), so iterating it
                # yields the canonical order; this also collapses a segment
                # asked for twice into one handle and one readout.
                asked = set(wanted)
                order = [name for name in available if name in asked]
                handles = [available[name] for name in order]
                acquired = self._vendor(
                    f"acquisition.acquire_stem_segment_images({detector}: {order})",
                    lambda h=handles: self._client.acquisition.acquire_stem_segment_images(
                        h, settings.size_px, settings.dwell_time_s
                    ),
                )
                acquired = list(acquired)
                if len(acquired) != len(handles):
                    raise AdapterError(
                        f"autoscript: acquire_stem_segment_images returned "
                        f"{len(acquired)} images for {len(handles)} requested "
                        f"segments of {detector}"
                    )
                for segment, image in zip(order, acquired, strict=True):
                    images[f"{detector}{_SEGMENT_SEPARATOR}{segment}"] = image
        finally:
            stuck, blanker_error = self._restore_after_segments(
                found_retracted, blanked_before=blanked_before
            )
            problems: list[str] = []
            if stuck:
                problems.append(
                    f"left detector(s) {stuck} IN the column: retracting them failed. "
                    f"Retract them at the console before the next acquisition"
                )
            if blanker_error is not None:
                problems.append(
                    f"could not read the blanker back ({blanker_error}), so whether "
                    f"the beam is open is unknown; check it at the console"
                )
            if problems:
                raise AdapterError("a segment acquisition " + "; and ".join(problems))
        return images

    def _restore_after_segments(
        self, found_retracted: list[tuple[str, Any]], *, blanked_before: bool
    ) -> tuple[list[str], str | None]:
        """Put back what a segment acquisition changed; name what would not go.

        Returns the detectors that would not retract and, beside them, the
        vendor error that stopped the blanker being read back (``None`` when
        it was read).

        Reverse order of what was changed, and each detector guarded on its
        own: one that refuses to retract must not strand the detectors behind
        it in the column, which is why the failures are collected and returned
        rather than raised from inside the loop. The blanker half is collected
        the same way and for the same reason: a dead vendor link is a likely
        reason this restore is running at all, and a raise from inside it
        would leave before the caller ever heard which detectors are still in
        the column — the more urgent of the two facts.

        The blanker restore is in a ``finally`` because it is the
        safety-relevant half — a recipe that blanked the beam must not find it
        open because an acquisition opened it — so it runs whatever the
        detectors did. It is also ONE-DIRECTIONAL, deliberately: only
        blanked → open is undone. A beam this acquisition found OPEN and
        something blanked stays blanked, because closing a shutter is never
        the unsafe direction and re-opening one nobody asked to open is not
        this method's call.
        """
        stuck: list[str] = []
        blanker_error: str | None = None
        try:
            for detector, handle in reversed(found_retracted):
                try:
                    state = self._vendor(
                        f"{detector}.insertion_state", lambda h=handle: h.insertion_state
                    )
                    if _insertion_state_name(state) != _RETRACTED:
                        self._vendor(f"{detector}.retract()", lambda h=handle: h.retract())
                except AutoAcemError:
                    # Every vendor call here comes back through _vendor, so
                    # this is the whole failure surface; the ones behind it
                    # still get their turn.
                    stuck.append(detector)
        finally:
            # Read the blanker after every segment call.
            # Unconditionally, even when there is nothing to restore: the
            # read is what keeps the write-through cache honest, so the
            # NEXT frame is not stamped blanked over an open beam.
            try:
                blanked_now = self._read_blanked()
                if blanked_before and not blanked_now:
                    self._vendor(
                        "optics.blanker.blank", lambda: self._client.optics.blanker.blank()
                    )
                    self._state["blanked"] = True
            except AutoAcemError as exc:
                blanker_error = str(exc)
        return stuck, blanker_error

    # -- the piezo stage (DESIGN §3.24) -----------------------------------------
    #
    # ``specimen.piezo_stage``: ``position``, ``is_moving``, ``jogging_velocity``,
    # ``get_axis_limits(axis)``, ``start_jogging(jogging_velocity)``, ``stop()``.
    # Reads are ungated, since they move nothing, and read x/y off whatever
    # structure answers. The jog is gated by ``piezo_jog``: which way a jog
    # moves the picture has to be measured on each column.

    def _piezo(self) -> Any:
        return self._vendor("specimen.piezo_stage", lambda: self._client.specimen.piezo_stage)

    @staticmethod
    def _xy(value: Any) -> tuple[float, float]:
        """``(x, y)`` off a vendor position or velocity; a missing axis reads 0.0."""

        def axis(name: str) -> float:
            raw = getattr(value, name, None)
            return 0.0 if raw is None else float(raw)

        return axis("x"), axis("y")

    def get_piezo_state(self) -> PiezoState:
        """The piezo's position and, while it moves, its jog velocity — off the wire."""
        self._ensure_open()
        piezo = self._piezo()
        x, y = self._xy(self._vendor("piezo_stage.position", lambda: piezo.position))
        moving = bool(self._vendor("piezo_stage.is_moving", lambda: piezo.is_moving))
        vx, vy = 0.0, 0.0
        if moving:
            vx, vy = self._xy(
                self._vendor("piezo_stage.jogging_velocity", lambda: piezo.jogging_velocity)
            )
        return PiezoState(x=x, y=y, vx=vx, vy=vy, moving=moving)

    def get_piezo_limits(self) -> dict[str, tuple[float, float]]:
        """Travel per axis, as ``get_stage_limits`` reads the stage's: absent means unknown."""
        self._ensure_open()
        piezo = self._piezo()
        limits: dict[str, tuple[float, float]] = {}
        for axis in ("x", "y"):
            try:
                answer = piezo.get_axis_limits(axis)
                low, high = float(answer.min), float(answer.max)
            except Exception:  # noqa: BLE001,S112 — an axis the column will not answer for
                continue
            if high > low:
                limits[axis] = (low, high)
        return limits

    def _require_piezo_jog(self) -> None:
        if self._config.piezo_jog == "off":
            raise NotSupportedError(
                "piezo jogging is off (piezo_jog: off): measure first, with an operator "
                "watching, which way a jog moves the picture on your column, "
                "then set piezo_jog: on in configs/local/"
            )

    def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
        """``start_jogging(StageVelocity(x, y))``: asynchronous, returns at once.

        The signature is
        ``start_jogging(jogging_velocity: StageVelocity | list | tuple)``; the
        ``jogging_velocity`` property is the read-back, not the way in. z is
        left unset, as a StagePosition leaves an axis it does not move.
        """
        self._ensure_open()
        self._require_piezo_jog()
        piezo = self._piezo()
        velocity = self._vendor_stage_velocity({"x": float(vx_m_per_s), "y": float(vy_m_per_s)})
        self._vendor("piezo_stage.start_jogging(velocity)", lambda: piezo.start_jogging(velocity))
        self._emit("start_piezo_jog", vx_m_per_s=float(vx_m_per_s), vy_m_per_s=float(vy_m_per_s))

    def stop_piezo_jog(self) -> None:
        """``piezo_stage.stop()``. Not gated: stopping is never the unsafe direction."""
        self._ensure_open()
        piezo = self._piezo()
        self._vendor("piezo_stage.stop()", lambda: piezo.stop())
        self._emit("stop_piezo_jog")

    # -- detector insertion ---------------------------------------------------

    @staticmethod
    def _whole_detector(detector: str) -> str:
        if _SEGMENT_SEPARATOR in detector:
            raise AdapterError(
                f"{detector!r} is a segment; a segment moves with its detector — "
                f"name {detector.split(_SEGMENT_SEPARATOR, 1)[0]!r}"
            )
        return detector

    def _insertion_word(self, detector: str, handle: Any) -> str:
        state = self._vendor(f"{detector}.insertion_state", lambda: handle.insertion_state)
        return _insertion_state_name(state)

    def get_detector_insertion(self, detector: str) -> str:
        """The vendor's ``insertion_state`` as one lowercase word, off the wire.

        Never cached, for the reason the blanker is read off the wire before a
        segment acquisition: an operator moves detectors at the console, and a
        restore that trusted a remembered state would undo what they did.
        The proxy lookup takes ~85 ms and the read 2-4 ms warm, ~320 ms cold.
        """
        self._ensure_open()
        name = self._whole_detector(detector)
        return self._insertion_word(name, self._scanning_detector(name))

    def set_detector_inserted(self, detector: str, inserted: bool) -> None:
        """``insert()`` or ``retract()``, then read back, and refuse a mismatch.

        No mode gate and no confirmation: every detector may be in the beam at
        once, at the cost of their shadowing each other. A detector whose proxy
        reports ``is_insertable`` False is refused by name before anything moves.
        """
        self._ensure_open()
        name = self._whole_detector(detector)
        handle = self._scanning_detector(name)
        target = DETECTOR_INSERTED if inserted else DETECTOR_RETRACTED
        if self._insertion_word(name, handle) == target:
            return
        insertable = self._vendor(
            f"{name}.is_insertable", lambda: getattr(handle, "is_insertable", True)
        )
        if insertable is False:
            raise AdapterError(f"{name} reports is_insertable False; it cannot be moved")
        verb = "insert" if inserted else "retract"
        self._vendor(f"{name}.{verb}()", lambda: getattr(handle, verb)())
        now = self._insertion_word(name, handle)
        if now != target:
            raise AdapterError(f"asked to {verb} {name}; it reads {now!r} afterwards")
        self._emit(f"{verb}_detector", detector=name)

    def get_detector_gain(self, detector: str) -> float:
        """The scanning detector's ``gain``, off the wire."""
        self._ensure_open()
        name = self._whole_detector(detector)
        handle = self._scanning_detector(name)
        return float(self._vendor(f"read {name}.gain", lambda: handle.gain))

    def set_detector_gain(self, detector: str, gain: float) -> None:
        """Write the gain, read it back, refuse a mismatch; the offset is never touched.

        The range is the API's (0-81), which refuses anything outside it.
        """
        self._ensure_open()
        gain = float(gain)
        if not math.isfinite(gain):
            raise SafetyError(f"detector gain {gain} is not a number; nothing was written")
        name = self._whole_detector(detector)
        handle = self._scanning_detector(name)
        self._vendor(f"write {name}.gain", lambda: setattr(handle, "gain", gain))
        now = float(self._vendor(f"read {name}.gain", lambda: handle.gain))
        if not math.isclose(now, gain, rel_tol=1e-6, abs_tol=1e-6):
            raise AdapterError(f"asked for {name} gain {gain:g}; it reads {now:g} afterwards")
        self._emit("set_detector_gain", detector=name, gain=gain)

    # -- the paused probe -----------------------------------------------------------

    def _paused_probe_fraction(self, y: float) -> float:
        """Frame rows to the vendor's and back: ``optics.paused_scan_beam_position``
        counts y along the vendor's own rows, which ``scan_flip_y`` reverses
        (as ``_vendor_region`` does for a scan region): pixel (u, v) of a 1024 px
        AutoACEM frame is parked at (u/1024, 1 - v/1024)."""
        return 1.0 - y if self._config.scan_flip_y else y

    def _require_stem_for(self, what: str) -> None:
        mode = self._read_mode()
        if mode is not OpticalMode.STEM:
            raise AdapterError(
                f"{what} is STEM-only; live optical mode is {mode.value}: switch to STEM first"
            )

    def get_paused_probe_position(self) -> tuple[float, float]:
        self._ensure_open()
        self._require_stem_for("the paused probe")
        raw = self._vendor(
            "read optics.paused_scan_beam_position",
            lambda: self._client.optics.paused_scan_beam_position,
        )
        return float(raw.x), self._paused_probe_fraction(float(raw.y))

    def set_paused_probe_position(self, x: float, y: float) -> None:
        """Write ``optics.paused_scan_beam_position``, read it back, refuse a mismatch.

        It moves the parked probe while SmartCam is live; Velox puts its own value
        back on its next park (zonewalk's column backend). Nothing here blanks.
        """
        self._ensure_open()
        x, y = float(x), float(y)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):  # NaN fails
            raise SafetyError(f"the paused probe at ({x}, {y}) is off the field; nothing written")
        self._require_stem_for("the paused probe")
        vendor = (x, self._paused_probe_fraction(y))
        self._vendor(
            "write optics.paused_scan_beam_position",
            lambda: setattr(self._client.optics, "paused_scan_beam_position", vendor),
        )
        now = self.get_paused_probe_position()
        if not (math.isclose(now[0], x, abs_tol=1e-4) and math.isclose(now[1], y, abs_tol=1e-4)):
            raise AdapterError(
                f"asked to rest the probe at ({x:.4f}, {y:.4f}); it reads "
                f"({now[0]:.4f}, {now[1]:.4f}) afterwards"
            )
        self._emit("set_paused_probe_position", x=x, y=y)

    def _insertion_snapshot(self) -> dict[str, str] | None:
        """Every scanning detector's insertion, for the snapshot; never raises.

        A detector whose read fails is left out — restore then leaves it where
        it is — rather than failing the snapshot, and with it the run, over a
        state the run may never touch.
        """
        try:
            names = self.list_stem_detectors()
        except AutoAcemError:
            return None
        found: dict[str, str] = {}
        for name in names:
            with contextlib.suppress(AutoAcemError):
                found[name] = self.get_detector_insertion(name)
        return found

    def _restore_insertion(self, wanted: dict[str, str] | None) -> list[str]:
        """Put each detector back as the snapshot found it; name the ones that would not go.

        Only the two words a detector can be SET to are acted on; a snapshot
        that caught one mid-move says nothing a restore could honour.
        """
        problems: list[str] = []
        for name, word in (wanted or {}).items():
            if word not in (DETECTOR_INSERTED, DETECTOR_RETRACTED):
                continue
            try:
                self.set_detector_inserted(name, word == DETECTOR_INSERTED)
            except AutoAcemError as exc:
                problems.append(f"{name}: {exc}")
        return problems

    # -- optical mode -------------------------------------------------------

    def get_optical_mode(self) -> OpticalMode:
        self._ensure_open()
        return self._read_mode()

    def set_optical_mode(self, mode: OpticalMode) -> None:
        self._ensure_open()
        try:
            mode = OpticalMode(mode)
        except ValueError as exc:
            raise AdapterError(f"unknown optical mode: {mode!r}") from exc
        vendor_value = _MODE_TO_VENDOR[mode]
        self._vendor(
            "write optics.optical_mode",
            lambda: setattr(self._client.optics, "optical_mode", vendor_value),
        )
        # A mode switch cascades through the optical subsystem, so everything
        # we thought we knew is stale except the mode itself.
        self._state.clear()
        self._state["mode"] = mode
        self._emit("set_optical_mode", mode=mode.value)

    # -- optics -------------------------------------------------------------

    def get_field_of_view(self) -> float:
        self._ensure_open()
        self._require_stem("field of view")
        return self._read_fov()

    def set_field_of_view(self, meters: float) -> None:
        self._ensure_open()
        meters = float(meters)
        self._require_stem("field of view")
        self._vendor(
            "write optics.scan_field_of_view",
            lambda: setattr(self._client.optics, "scan_field_of_view", meters),
        )
        self._state["fov_m"] = meters
        self._emit("set_field_of_view", field_of_view_m=meters)

    def get_defocus(self) -> float:
        self._ensure_open()
        return self._read_defocus()

    def set_defocus(self, meters: float) -> None:
        self._ensure_open()
        meters = float(meters)
        if not math.isfinite(meters):
            raise SafetyError(f"defocus {meters} m is not a number; nothing was written")
        mode = self._read_mode()
        if mode is not OpticalMode.STEM:
            # The TEM focus is a TEM-surface write like the spot and the
            # deflectors: it waits for `tem_controls: on`.
            self._require_tem_controls("write optics.focusing.tem.defocus")
        self._write_defocus(meters, mode)
        self._state["defocus_m"] = meters
        self._emit("set_defocus", defocus_m=meters)

    # -- beam ---------------------------------------------------------------

    def blank_beam(self) -> None:
        self._ensure_open()
        self._vendor("optics.blanker.blank", lambda: self._client.optics.blanker.blank())
        self._state["blanked"] = True
        self._emit("blank_beam")

    def unblank_beam(self) -> None:
        self._ensure_open()
        self._vendor("optics.blanker.unblank", lambda: self._client.optics.blanker.unblank())
        self._state["blanked"] = False
        self._emit("unblank_beam")

    def is_beam_blanked(self) -> bool:
        self._ensure_open()
        return self._read_blanked()

    # -- beam position (DESIGN §3.12; gated by config.beam_control) ----------
    #
    # The corrector proper (A1/B2/A2...) is NOT here: it lives on the CEOS
    # side (``autoacem.corrector``), and the hybrid backend routes
    # those names to the twin. What AutoScript does own is the pre-specimen
    # deflectors, and beam shift is the one the beam seam needs; the
    # "beam_shift.x/.y" string controls reach it through the ABC's routing.
    #
    # The vendor path (optics.deflectors.beam_shift, metres, Point) may be
    # spelled differently by another client version.
    # Failures are loud and name the path, and the whole seam sits behind the
    # ``beam_control`` config gate (off by default), so a wrong path
    # cannot break any recipe's save->operate->restore: snapshot()/restore()
    # touch the deflectors only once the gate is open.

    def _require_beam_control(self) -> None:
        if self._config.beam_control == "off":
            raise NotSupportedError(_BEAM_CONTROL_OFF_MESSAGE)

    def _virtual_shift_only(self) -> bool:
        """region_scan without re-centring: the deflector is nobody's business."""
        return self._config.beam_control == "region_scan" and not self._config.region_scan_recentre

    def _drives_deflector(self) -> bool:
        """The real beam shift is read, written, snapshotted and restored."""
        return self._config.beam_control == "beam_shift" or (
            self._config.beam_control == "region_scan" and self._config.region_scan_recentre
        )

    def _read_beam_shift(self) -> BeamShift:
        """Read the pre-specimen beam shift (metres), priming the cache.

        Vendor path: ``optics.deflectors.beam_shift``, a Point in metres at the
        specimen plane; a failure names the path.
        """
        raw = self._vendor(
            "read optics.deflectors.beam_shift",
            lambda: self._client.optics.deflectors.beam_shift,
        )
        shift = self._deflector_to_frame(float(raw.x), float(raw.y))
        self._state["beam_shift"] = shift
        return shift

    def _deflector_to_frame(self, x: float, y: float) -> BeamShift:
        """Deflector axes -> the contract frame the plans speak (rows = +y).

        ``beam_shift_rotation_deg`` is how far the window's displacement is
        turned from the deflector vector. At +90 deg, +y on the deflector
        slides the features right in Velox and +x slides them down.
        """
        a = math.radians(self._config.beam_shift_rotation_deg)
        c, s = math.cos(a), math.sin(a)
        return BeamShift(x=c * x - s * y, y=s * x + c * y)

    def _frame_to_deflector(self, shift: BeamShift) -> tuple[float, float]:
        a = math.radians(self._config.beam_shift_rotation_deg)
        c, s = math.cos(a), math.sin(a)
        return c * shift.x + s * shift.y, -s * shift.x + c * shift.y

    def _write_beam_shift(self, shift: BeamShift) -> None:
        shift = BeamShift(x=float(shift.x), y=float(shift.y))
        limit = self._config.beam_shift_max_m
        if not (shift.radius <= limit):
            raise SafetyError(
                f"beam shift of {shift.radius * 1e6:.2f} um exceeds the configured "
                f"deflector reach of {limit * 1e6:.1f} um (beam_shift_max_m) — refused "
                "before the write"
            )
        point = self._vendor_point(*self._frame_to_deflector(shift))
        self._vendor(
            "write optics.deflectors.beam_shift",
            lambda: setattr(self._client.optics.deflectors, "beam_shift", point),
        )
        self._state["beam_shift"] = shift

    def _virtual_beam_shift(self) -> BeamShift:
        """region_scan has no deflector state: the baseline is the unshifted centre."""
        shift = self._state.get("beam_shift")
        if shift is None:
            shift = BeamShift()
            self._state["beam_shift"] = shift
        return shift

    def _park_detector(self) -> str:
        name = self._config.park_detector
        if name is None:
            name = self._state.get("park_detector")
            if name is None:
                names = self.list_stem_detectors()
                if not names:
                    raise AdapterError("region_scan park: the column lists no STEM detector")
                name = names[0]
                self._state["park_detector"] = name
        return str(name)

    def _park_by_region(self, shift: BeamShift, dwell_s: float) -> None:
        """Hold the probe by scanning a ``park_box_px`` box at the point.

        The dependable way to put a stationary probe where it was
        told: a sub-rectangle of the current
        field, the same call the banded live view and region shapes use.
        Dwell is spread over the box's pixels and chunked at the 1 s per-pixel
        cap, so a 10 ms park is one short frame and a 32 s park is eight.
        The frames are discarded. A zero dwell scans nothing — the generator
        positions the probe at scan time, so there is nothing to move.
        """
        fov_m = self._state.get("fov_m")
        if fov_m is None:
            fov_m = self._read_fov()
        raster = self._config.park_raster_px
        box = self._config.park_box_px
        # With re-centring on, the region is a sub-rectangle of the SHIFTED
        # frame, so the point is placed relative to where the deflector holds
        # the frame centre; without it the centre is the unshifted origin.
        centre = self.get_beam_shift() if self._drives_deflector() else BeamShift()
        u = 0.5 + (float(shift.x) - centre.x) / fov_m
        v = 0.5 + (float(shift.y) - centre.y) / fov_m
        half = box / (2.0 * raster)
        if not (half <= u <= 1.0 - half and half <= v <= 1.0 - half):
            raise SafetyError(
                f"beam park at ({shift.x * 1e9:+.2f}, {shift.y * 1e9:+.2f}) nm is off the "
                f"{fov_m * 1e9:.1f} nm field: the scan generator can only hold the probe "
                "inside the current field of view — refused before the scan"
            )
        region = ScanRegion(left=u - half, top=v - half, width=box / raster, height=box / raster)
        detector = self._park_detector()
        pixels = box * box
        remaining = float(dwell_s)
        while remaining > 1e-9:
            chunk = min(remaining, _PARK_MAX_PIXEL_DWELL_S * pixels)
            settings = ScanSettings(size_px=raster, dwell_time_s=chunk / pixels, region=region)
            self.acquire_stem_frames(settings, [detector])
            remaining -= chunk

    def get_beam_shift(self) -> BeamShift:
        self._ensure_open()
        self._require_beam_control()
        if self._virtual_shift_only():
            return self._virtual_beam_shift()
        cached = self._state.get("beam_shift")
        return cached if cached is not None else self._read_beam_shift()

    def set_beam_shift(self, shift: BeamShift) -> None:
        self._ensure_open()
        self._require_beam_control()
        if self._virtual_shift_only():
            raise NotSupportedError(_REGION_SCAN_SHIFT_MESSAGE)
        self._require_stem("beam shift")
        if self._park_origin is not None:
            raise AdapterError("the beam is parked; unpark it before shifting the scan frame")
        self._write_beam_shift(shift)
        self._emit("set_beam_shift", x_m=float(shift.x), y_m=float(shift.y))

    def park_beam(self, shift: BeamShift, dwell_s: float) -> None:
        self._ensure_open()
        self._require_beam_control()
        self._require_stem("beam park")
        dwell_s = float(dwell_s)
        if dwell_s < 0.0:
            raise AdapterError(f"park dwell must be >= 0 s, got {dwell_s}")
        if self._config.beam_control == "region_scan":
            # Nothing is held between parks: the generator releases the probe
            # when the region frame ends, so there is no park origin to keep
            # and unpark_beam has nothing to put back.
            self._park_by_region(shift, dwell_s)
            self._emit(
                "park_beam",
                x_m=float(shift.x),
                y_m=float(shift.y),
                dwell_s=dwell_s,
                mechanism="region_scan",
            )
            return
        if self._park_origin is None:
            # First park of an episode: the probe only rests where the shift
            # says while nothing is scanning, so refuse while anyone holds
            # the generator: ours or an orphan.
            if self.is_live_view_running():
                raise AdapterError("our live view holds the scan generator; stop it before parking")
            tasks = self._server_scan_tasks()
            if tasks:
                raise AdapterError(
                    f"{len(tasks)} continuous acquisition(s) hold the scan generator; the "
                    "probe cannot rest at a point while the column scans. Release them "
                    "(release_scan_generator) before parking"
                )
            self._park_origin = self.get_beam_shift()
        self._write_beam_shift(shift)
        if dwell_s > 0.0:
            time.sleep(dwell_s)
        self._emit("park_beam", x_m=float(shift.x), y_m=float(shift.y), dwell_s=dwell_s)

    def unpark_beam(self) -> None:
        self._ensure_open()
        if self._park_origin is None:
            return
        origin, self._park_origin = self._park_origin, None
        self._write_beam_shift(origin)
        self._emit("unpark_beam", x_m=origin.x, y_m=origin.y)

    def is_beam_parked(self) -> bool:
        return self._park_origin is not None

    # -- stage --------------------------------------------------------------

    def get_stage(self) -> StagePosition:
        self._ensure_open()
        return self._read_stage()

    def get_stage_limits(self) -> dict[str, tuple[float, float]]:
        """Travel per axis, read from the column and cached for the session.

        ``specimen.stage.get_axis_limits`` answers one axis at a time and
        returns a ``Limits`` with ``.min``/``.max`` in metres or radians, so
        this is five vendor calls — done once, because travel does not change
        under us and a survey plan asks before every move.

        An axis the column will not answer for is left out of the mapping
        rather than defaulted. Absent means unknown; a caller must not read
        it as unlimited, and the driver does not.
        """
        self._ensure_open()
        if self._stage_limits is not None:
            return dict(self._stage_limits)
        limits: dict[str, tuple[float, float]] = {}
        for axis, vendor_axis in (
            ("x", "x"),
            ("y", "y"),
            ("z", "z"),
            ("alpha", "a"),
            ("beta", "b"),
        ):
            try:
                answer = self._client.specimen.stage.get_axis_limits(vendor_axis)
                low, high = float(answer.min), float(answer.max)
            except Exception:  # noqa: BLE001,S112 — an axis the holder/column lacks
                # Deliberately silent and deliberately absent from the result:
                # "this column will not tell me" is the answer, and the guard
                # treats a missing axis as unknown rather than unlimited.
                continue
            if high > low:
                limits[axis] = (low, high)
        self._stage_limits = limits
        return dict(limits)

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self._ensure_open()
        requested = {k: v for k, v in position.model_dump().items() if v is not None}
        if requested:
            axes = {
                "x": position.x,
                "y": position.y,
                "z": position.z,
                "a": position.alpha,
                "b": position.beta,
            }
            vendor_pos = self._vendor_stage_position(
                {k: float(v) for k, v in axes.items() if v is not None}
            )
            if relative:
                self._vendor(
                    "specimen.stage.relative_move",
                    lambda: self._client.specimen.stage.relative_move(vendor_pos),
                )
                self._state.pop("stage", None)  # offsets: read back on next need
            else:
                self._vendor(
                    "specimen.stage.absolute_move",
                    lambda: self._client.specimen.stage.absolute_move(vendor_pos),
                )
                cached = self._state.get("stage")
                if cached is not None:
                    self._state["stage"] = position.merged_over(cached)
                else:
                    self._state.pop("stage", None)
        self._emit("move_stage", relative=relative, **requested)

    # -- acquisition --------------------------------------------------------

    def acquire_stem_frames(
        self, settings: ScanSettings, detectors: Sequence[str]
    ) -> list[Frame]:
        self._ensure_open()
        detector_names = [str(d) for d in detectors]
        if not detector_names:
            raise AdapterError("at least one detector must be requested")

        # Round-trip budget: hot path serves state from the write-through cache
        # and only touches the wire on a cold miss (first acquisition, or after
        # refresh_state()/a relative move). An atlas of a thousand tiles pays
        # zero extra round trips instead of six per tile.
        mode = self._state.get("mode") or self._read_mode()
        if mode is not OpticalMode.STEM:
            raise AdapterError(
                f"STEM acquisition requires STEM optical mode; live mode is {mode.value}"
            )
        if self._park_origin is not None:
            raise AdapterError("the beam is parked; unpark it before scanning")
        fov_m = self._state.get("fov_m")
        if fov_m is None:
            fov_m = self._read_fov()
        defocus_m = self._state.get("defocus_m")
        if defocus_m is None:
            defocus_m = self._read_defocus(mode)
        stage = self._state.get("stage")
        if stage is None:
            stage = self._read_stage()
        blanked = self._state.get("blanked")
        if blanked is None:
            blanked = self._read_blanked()
        scan_rotation_rad = self._state.get("scan_rotation_rad")
        if scan_rotation_rad is None:
            scan_rotation_rad = self._read_scan_rotation()
        # Only a backend with beam control may claim where the frame was
        # centred; with it off the deflectors are nobody's business and the
        # frame says so with None rather than a zero it never read.
        beam_shift: BeamShift | None = None
        if self._virtual_shift_only():
            beam_shift = self._virtual_beam_shift()
        elif self._config.beam_control != "off":
            beam_shift = self._state.get("beam_shift") or self._read_beam_shift()

        acquired_at = utc_now()
        whole_names, grouped = self._split_segment_request(detector_names)
        # One roster read for the whole request, not one per group.
        known = self.list_stem_detectors() if grouped else []
        unknown_detectors = [d for d in grouped if d not in known]
        if unknown_detectors:
            raise AdapterError(
                f"unknown STEM detector(s) {unknown_detectors} in a segment request"
            )
        region = settings.region
        if region is not None and grouped:
            # acquire_stem_segment_images takes a size and a dwell and
            # nothing else: there is no sub-rectangle form of it, and
            # scanning the whole field and cropping would spend beam the
            # caller did not ask for.
            raise AdapterError(
                "a segment acquisition has no sub-rectangle form on this column; "
                "ask for the whole field, or for whole detectors"
            )
        # Read BEFORE anything scans. A segment acquisition inserts a
        # retracted detector and leaves it in, and the
        # whole-detector call may well do the same, so a mixed request like
        # ["BF-S", "BF-S/Inner1"] that read the state afterwards could find
        # BF-S Inserted and leave it in the column. The restore puts back what
        # the CALLER found, whichever call did the inserting.
        segment_handles: dict[str, Any] = {}
        found_retracted: list[tuple[str, Any]] = []
        if grouped:
            segment_handles, found_retracted = self._segment_insertion_states(grouped)
        by_name: dict[str, Any] = {}
        # The vendor is told each detector once: one scan reads a detector out
        # once, however many times the caller wrote its name. The frames stay
        # one per requested name (the loop below).
        # The whole-detector path does not manage insertion: inserting a
        # detector and leaving it in is known of the SEGMENT call only. A
        # mixed request reads insertion before this branch (above) so the
        # segment restore puts back what the caller found; a
        # whole-detector-only request that finds a detector retracted may
        # leave it inserted.
        unique_whole = list(dict.fromkeys(whole_names))
        if unique_whole:
            if region is not None:
                # A region is already a partial scan; splitting it into bands
                # would only multiply the per-band settling for nothing, so the
                # sub-rectangle path takes precedence over banding.
                vendor_region = self._vendor_region(region)
                stem_settings = _region_settings(settings, unique_whole, vendor_region)
                images = self._vendor(
                    "acquisition.acquire_stem_images_advanced (region)",
                    lambda: self._client.acquisition.acquire_stem_images_advanced(
                        stem_settings
                    ),
                )
            elif (bands := self._band_count(settings)) > 1:
                images = self._acquire_banded(settings, unique_whole, bands)
            else:
                images = self._vendor(
                    "acquisition.acquire_stem_images",
                    lambda: self._client.acquisition.acquire_stem_images(
                        unique_whole, settings.size_px, settings.dwell_time_s
                    ),
                )
            images = list(images)
            if len(images) != len(unique_whole):
                raise AdapterError(
                    f"autoscript: acquire_stem_images returned {len(images)} images "
                    f"for {len(unique_whole)} requested detectors"
                )
            by_name.update(dict(zip(unique_whole, images, strict=True)))
        if grouped:
            by_name.update(
                self._acquire_segments(settings, grouped, segment_handles, found_retracted)
            )
            # That path read the blanker from the wire (an operator can blank
            # at the console between two commands) and put the column back to
            # what it found, so the frames are stamped with what it read and
            # not with what the cache remembered.
            blanked = bool(self._state.get("blanked", blanked))

        frames: list[Frame] = []
        seen: set[str] = set()
        for detector in detector_names:
            image = by_name[detector]
            data = self._orient(
                np.asarray(self._vendor("read image data", lambda image=image: image.data))
            )
            if detector in seen:
                # A name asked for twice reads out once, but its two frames
                # must not share one buffer: a caller that scaled one would
                # silently scale the other.
                data = data.copy()
            seen.add(detector)
            pixel_size_m = self._pixel_size_from_image(image)
            if pixel_size_m is None:
                pixel_size_m = fov_m / settings.size_px
            metadata = FrameMetadata(
                acquired_at=acquired_at,
                detector=detector,
                optical_mode=mode,
                field_of_view_m=fov_m,
                pixel_size_m=pixel_size_m,
                defocus_m=defocus_m,
                dwell_time_s=settings.dwell_time_s,
                stage=stage,
                is_beam_blanked=blanked,
                # Live column reading (optics.scan_rotation, radians), cached
                # like fov/defocus. Rotation-requiring recipes verify this is
                # exactly zero per frame and refuse otherwise.
                scan_rotation_rad=scan_rotation_rad,
                beam_shift=beam_shift,
                extra={
                    "source": "autoscript",
                    # Calibrated scan-to-stage residual angle (config; 0.0 =
                    # uncalibrated). Archived so any later analysis can
                    # correct content-derived directions.
                    "scan_to_stage_rotation_rad": self._config.scan_to_stage_rotation_rad,
                    # A cropped frame carries the crop it is, in the contract's
                    # frame — with field_of_view_m above, that places it.
                    **({} if region is None else {"region": region.model_dump()}),
                    # The vendor's two halves, and nothing invented from them:
                    # the ring radii and the quadrant numbering are not known here,
                    # so the adapter records the name it was given and claims no
                    # geometry.
                    **(
                        {}
                        if _SEGMENT_SEPARATOR not in detector
                        else {
                            "segment": dict(
                                zip(
                                    ("detector", "segment"),
                                    detector.split(_SEGMENT_SEPARATOR, 1),
                                    strict=True,
                                )
                            )
                        }
                    ),
                },
            )
            frames.append(Frame(data=data, metadata=metadata))

        offer_completed_frames(self._live_sink, frames)
        self._emit(
            "acquire_stem_frames",
            size_px=settings.size_px,
            dwell_time_s=settings.dwell_time_s,
            detectors=detector_names,
        )
        return frames

    # -- banded (progressive) acquisition ------------------------------------

    def _band_count(self, settings: ScanSettings) -> int:
        """How many horizontal bands to scan this acquisition in.

        1 means one shot. Banding only earns its per-band overhead on scans
        long enough for a person to sit through, and only pays for itself at
        all when somebody is watching — so it is off without a live sink.
        """
        bands = int(self._config.live_bands)
        if bands <= 1 or self._live_sink is None:
            return 1
        estimated_s = settings.dwell_time_s * settings.size_px**2
        if estimated_s < self._config.live_band_min_scan_s:
            return 1
        return min(bands, settings.size_px)  # never more bands than rows

    def _acquire_banded(
        self, settings: ScanSettings, detector_names: list[str], bands: int
    ) -> list[Any]:
        """Scan one frame as horizontal bands, revealing it as it fills.

        AutoScript cannot hand back a half-scanned frame — there is no push
        channel and no partial-readout call, so progressive
        display means asking for several smaller scans and assembling them.
        Each band is a `Region` in relative coordinates.

        If the *first* band fails the acquisition falls back to a single
        unbanded scan: the region may be unsupported, and little dose has been
        spent finding out. A later failure is not recoverable that way and
        raises, because re-scanning would double the dose already delivered.
        """
        canvases: dict[str, np.ndarray] = {}
        rows_total = settings.size_px
        for index in range(bands):
            top = index / bands
            height = 1.0 / bands
            try:
                images = self._acquire_band(settings, detector_names, top, height)
            except Exception as exc:
                if index == 0:
                    self._emit("banded_acquire_unsupported", error=str(exc))
                    return list(
                        self._vendor(
                            "acquisition.acquire_stem_images",
                            lambda: self._client.acquisition.acquire_stem_images(
                                list(detector_names), settings.size_px, settings.dwell_time_s
                            ),
                        )
                    )
                raise AdapterError(
                    f"autoscript: banded acquisition failed on band {index + 1}/{bands} "
                    f"after {index} bands were already scanned: {exc}{_hint_for(exc)}"
                ) from exc

            for detector, image in zip(detector_names, images, strict=True):
                band_data = np.asarray(image.data)
                canvas = canvases.get(detector)
                if canvas is None:
                    canvas = np.zeros((rows_total, band_data.shape[1]), dtype=band_data.dtype)
                    canvases[detector] = canvas
                start = round(top * rows_total)
                stop = min(start + band_data.shape[0], rows_total)
                canvas[start:stop] = band_data[: stop - start]

            self._feed_band(detector_names[0], canvases, rows_total, index + 1, bands)

        # Same shape the one-shot path returns: objects carrying `.data`.
        return [_SettingsStandIn(data=canvases[name]) for name in detector_names]

    def _acquire_band(
        self, settings: ScanSettings, detector_names: list[str], top: float, height: float
    ) -> list[Any]:
        # Bands are stated in the vendor's own frame: they tile the whole
        # frame and the assembled canvas is oriented once, as a unit, so no
        # y-flip belongs here.
        band = ScanRegion(left=0.0, top=top, width=1.0, height=height)
        stem_settings = _region_settings(settings, detector_names, band)
        return list(
            self._vendor(
                f"acquisition.acquire_stem_images_advanced (band top={top:.3f})",
                lambda: self._client.acquisition.acquire_stem_images_advanced(stem_settings),
            )
        )

    def _feed_band(
        self,
        detector: str,
        canvases: dict[str, np.ndarray],
        rows_total: int,
        done: int,
        bands: int,
    ) -> None:
        """Hand the partially filled canvas to the live sink. Never raises."""
        sink = self._live_sink
        canvas = canvases.get(detector)
        if sink is None or canvas is None:
            return
        rows_done = round(rows_total * done / bands)
        info = {
            "detector": detector,
            "rows_done": rows_done,
            "rows_total": rows_total,
            "fraction": done / bands,
        }
        with contextlib.suppress(Exception):  # observation must not perturb control
            sink(self._orient(canvas.copy()), info)

    # -- live view -----------------------------------------------------------

    def set_live_sink(self, sink: Callable[[np.ndarray, dict], None] | None) -> None:
        """Store the live-frame sink (see ``Microscope.set_live_sink``).

        Never gated on ``_ensure_open``: installing or clearing an observation
        hook must always be safe.
        """
        self._live_sink = sink

    def is_live_view_running(self) -> bool:
        return self._live_thread is not None and self._live_thread.is_alive()

    def start_live_view(self, settings: ScanSettings, detector: str) -> None:
        """Free-running scan via AutoScript's continuous acquisition.

        Uses ``start_acquire_stem_images_advanced`` with ContinuousScanSettings
        and pumps ``wait_for_next_frame`` on a worker thread, handing each whole
        frame to the live sink. The
        one-shot ``acquire_stem_images`` we use elsewhere cannot stream.

        The pump runs on a thread because ``wait_for_next_frame`` blocks until
        the column delivers, and the caller — the Qt event loop — must not.
        """
        self._ensure_open()
        if self.is_live_view_running():
            raise AdapterError("a live view is already running; stop it first")
        mode = self._state.get("mode") or self._read_mode()
        if mode is not OpticalMode.STEM:
            raise AdapterError(
                f"live view requires STEM optical mode; live mode is {mode.value}"
            )
        # Reclaim the generator before taking it: a continuous acquisition left
        # running by a dead or amnesiac session would make the
        # start below fail with the vendor's "another scantask" error.
        self.release_scan_generator()

        acquisition = self._vendor(
            "acquisition.start_acquire_stem_images_advanced",
            lambda: self._start_continuous(settings, detector),
        )
        self._live_stop.clear()
        self._live_acquisition = acquisition
        thread = threading.Thread(
            target=self._live_pump,
            args=(acquisition, detector, settings),
            name="autoacem-live-view",
            daemon=True,  # never hold process exit open on a vendor call
        )
        self._live_thread = thread
        thread.start()
        self._emit(
            "start_live_view",
            size_px=settings.size_px,
            dwell_time_s=settings.dwell_time_s,
            detector=detector,
        )

    def _start_continuous(self, settings: ScanSettings, detector: str) -> Any:
        """Build the vendor settings and start a continuous STEM acquisition.

        ``buffer_size=1`` with the default CIRCULAR buffer: a live view wants
        the newest frame, not a backlog — a deeper buffer would show the
        operator the past while claiming to be live.

        ``auto_beam_blank`` is deliberately left unset, i.e. at the server's
        default. Blanking policy belongs to the operator and to the recipe
        engine, not to an observation feature.
        """
        stem_settings, continuous = _continuous_settings(settings, detector)
        return self._client.acquisition.start_acquire_stem_images_advanced(
            stem_settings, continuous
        )

    def _live_pump(self, acquisition: Any, detector: str, settings: ScanSettings) -> None:
        """Feed whole frames to the sink until stopped. Never raises."""
        while not self._live_stop.is_set():
            try:
                image = acquisition.wait_for_next_frame(detector)
                data = self._orient(np.asarray(image.data))
            except Exception:  # noqa: BLE001 — a dead stream ends the pump, it does not crash
                break
            if self._live_stop.is_set():
                break
            sink = self._live_sink
            if sink is None:
                continue
            info = {
                "detector": detector,
                "rows_done": int(data.shape[0]),
                "rows_total": int(data.shape[0]),
                "fraction": 1.0,  # whole frames, not a partial reveal
                "live_view": True,
                # When the frame arrived, on this machine's monotonic clock:
                # the time base a live-frame tool (the drift tracker, DESIGN
                # §3.25) measures rates against. The column's own frame time
                # is not on this surface; arrival is one frame late and
                # steady, which a rate does not see.
                "time_s": time.monotonic(),
                # How image axes map to stage axes, for a tool that moves the
                # stage from what it sees: the configured raster-to-stage angle
                # and the scan rotation as last read (cached; never a wire read
                # from this thread — None when nothing has read it yet).
                "scan_to_stage_rotation_rad": self._config.scan_to_stage_rotation_rad,
                "scan_rotation_rad": self._state.get("scan_rotation_rad"),
            }
            # The pixel from the image's own calibration, read off the frame
            # already in hand — never a second wire read from this thread.
            with contextlib.suppress(Exception):
                pixel = self._pixel_size_from_image(image)
                if pixel is not None:
                    info["pixel_size_m"] = float(pixel)
                    info["fov_m"] = float(pixel) * int(data.shape[1])
            with contextlib.suppress(Exception):  # observation must not perturb control
                sink(data, info)

    def stop_live_view(self) -> None:
        """Stop the live view and release the scan generator. Idempotent.

        A failed stop must never be silent. The server-side scan task would
        keep running with no owner, and every acquisition on the column,
        Velox's included, would fail with
        "another scantask is already active" until a fresh client reclaimed it.
        A failed stop falls back to the server's own task list, and only if
        the task still cannot be stopped does this raise: a held scan generator
        is the operator's problem to know about, not this method's to hide.
        """
        self._live_stop.set()
        acquisition, self._live_acquisition = self._live_acquisition, None
        thread, self._live_thread = self._live_thread, None
        stop_error: Exception | None = None
        if acquisition is not None:
            # Stop the column first: the pump is blocked in wait_for_next_frame
            # and only returns once the vendor releases it.
            try:
                acquisition.stop_acquisition()
            except Exception as exc:  # noqa: BLE001 — judged below against the server's own list
                stop_error = exc
        if thread is not None and thread.is_alive():
            thread.join(timeout=_LIVE_VIEW_JOIN_S)
        if stop_error is not None:
            # The handle failed; the server registry is the authority. With the
            # pump parked, the socket is free for the retry.
            try:
                self.release_scan_generator()
            except AutoAcemError as exc:
                raise AdapterError(
                    "autoscript: live view stop failed and the scan generator "
                    "could not be reclaimed — the column may still be scanning "
                    f"(original failure: {stop_error})"
                ) from exc
        if acquisition is not None:
            self._emit("stop_live_view")

    def release_scan_generator(self) -> int:
        """Stop every continuous acquisition registered on the server.

        The server's registry is the authoritative record of who holds the
        scan generator. Unlike our handle it survives a client that crashed,
        was killed, or lost its handle to a swallowed stop failure — each of
        which orphans the task and blocks every acquisition on the column
        until someone stops it. Any client may stop any listed acquisition, so
        this reclaims orphans left by sessions that no longer exist.

        Believed safe with respect to the operator: Velox's own live view is
        not an AutoScript acquisition and is not expected in this list
        (unverified).
        """
        self._ensure_open()
        leftovers = self._server_scan_tasks()
        for leftover in leftovers:
            self._vendor("continuous acquisition stop_acquisition", leftover.stop_acquisition)
        if leftovers:
            self._emit("release_scan_generator", stopped=len(leftovers))
        return len(leftovers)

    def _server_scan_tasks(self) -> list[Any]:
        """The server's list of continuous STEM acquisitions, [] if unexposed."""

        def read() -> list[Any]:
            handles = getattr(self._client.acquisition, "continuous_stem_acquisitions", None)
            return [] if handles is None else list(handles)

        return self._vendor("read acquisition.continuous_stem_acquisitions", read)

    # -- offline-simulator hooks --------------------------------------------

    def inject_offline_image(self, data: np.ndarray) -> None:
        """Push an image into the offline simulator's acquisition pipeline.

        Wraps ``service.offline.set_image``: subsequent acquisitions return
        this image (resized to the requested scan size) through the official
        vendor path. Offline-simulator only — an online server exposes no
        ``service.offline``, so the call fails with AdapterError there. The
        hybrid backend uses this hook to place twin physics behind the real
        AutoScript acquisition path. No column state changes, so the
        write-through cache is deliberately left untouched.
        """
        self._ensure_open()
        array = np.ascontiguousarray(data)
        try:
            from autoscript_tem_microscope_client.structures import AdornedImage
        except ImportError:
            # No vendor package -> the client is a test fake; pass raw data.
            image: Any = array
        else:
            image = self._vendor("build structures.AdornedImage", lambda: AdornedImage(array))
        self._vendor(
            "service.offline.set_image (an offline-simulator-only service — "
            "is this server the offline simulator?)",
            lambda: self._client.service.offline.set_image(image),
        )
        self._emit("inject_offline_image", shape=list(array.shape))

    # -- the TEM-mode surface --------------------------------------------------
    #
    # Reads are always on; writes wait for ``tem_controls: on``. Every write
    # reads its state back and refuses a mismatch: the column does not always do
    # what it was asked (a clipped intensity, a label the table does not have).

    @staticmethod
    def _await(read: Callable[[], T], done: Callable[[T], bool]) -> T:
        """Read until ``done`` or ``_MECHANISM_SETTLE_S``; return the last reading."""
        deadline = time.monotonic() + _MECHANISM_SETTLE_S
        while True:
            now = read()
            if done(now) or time.monotonic() >= deadline:
                return now
            time.sleep(_MECHANISM_POLL_S)

    def _require_tem_controls(self, what: str) -> None:
        if self._config.tem_controls != "on":
            raise NotSupportedError(f"{what}: {_TEM_CONTROLS_OFF_MESSAGE}")

    def _vendor_enum(self, enum_name: str, member: str) -> Any:
        """A member of an AutoScript enumeration, looked up by name.

        Like ``_vendor_point``: without the vendor package the client is a
        test fake and gets the member's name; a client that lacks the enum
        fails loudly with its name rather than being handed a string.
        """
        try:
            from autoscript_tem_microscope_client import enumerations
        except ImportError:
            return member
        cls = getattr(enumerations, enum_name, None)
        if cls is None:
            raise AdapterError(
                f"autoscript: this client has no enumerations.{enum_name}; look up the "
                "correct spelling in the installed client and fix the adapter"
            )
        return self._vendor(
            f"enumerations.{enum_name}.{member}", lambda: getattr(cls, member)
        )

    def get_column_valves(self) -> str:
        self._ensure_open()
        state = self._vendor(
            "read vacuum.column_valves.state", lambda: self._client.vacuum.column_valves.state
        )
        word = _insertion_state_name(state)
        return {"opened": VALVES_OPEN, "open": VALVES_OPEN}.get(word, word)

    def set_column_valves(self, opened: bool) -> None:
        self._ensure_open()
        self._require_tem_controls("column valves")
        target = VALVES_OPEN if opened else VALVES_CLOSED
        if self.get_column_valves() == target:
            return
        verb = "open" if opened else "close"
        valves = self._client.vacuum.column_valves
        self._vendor(f"vacuum.column_valves.{verb}()", lambda: getattr(valves, verb)())
        now = self._await(self.get_column_valves, lambda word: word == target)
        if now != target:
            raise AdapterError(f"asked to {verb} the column valves; they read {now!r} afterwards")
        self._emit("set_column_valves", state=target)

    def get_screen_position(self) -> str:
        self._ensure_open()
        return _insertion_state_name(
            self._vendor(
                "read detectors.screen.position", lambda: self._client.detectors.screen.position
            )
        )

    def set_screen_inserted(self, inserted: bool) -> None:
        self._ensure_open()
        self._require_tem_controls("viewing screen")
        target = DETECTOR_INSERTED if inserted else DETECTOR_RETRACTED
        if self.get_screen_position() == target:
            return
        verb = "insert" if inserted else "retract"
        screen = self._client.detectors.screen
        self._vendor(f"detectors.screen.{verb}()", lambda: getattr(screen, verb)())
        now = self._await(self.get_screen_position, lambda word: word == target)
        if now != target:
            raise AdapterError(f"asked to {verb} the screen; it reads {now!r} afterwards")
        self._emit(f"{verb}_screen")

    def measure_screen_current(self) -> float:
        """The screen's current, amperes; also the Ceta permit's reading.

        The screen and the blanker are read beside it, because a reading counts for
        the Ceta only when the beam was on the screen as it was taken.
        """
        self._ensure_open()
        current = float(
            self._vendor(
                "detectors.screen.measure_current()",
                lambda: self._client.detectors.screen.measure_current(),
            )
        )
        try:
            on_screen = self.get_screen_position() == DETECTOR_INSERTED
            on_screen = on_screen and not self.is_beam_blanked()
        except Exception:  # noqa: BLE001 - a reading that cannot be placed permits nothing
            on_screen = False
        self._ceta.note_reading(current, beam_on_screen=on_screen)
        return current

    def get_projector_mode(self) -> str:
        self._ensure_open()
        return _insertion_state_name(
            self._vendor(
                "read optics.projector_mode", lambda: self._client.optics.projector_mode
            )
        )

    def set_projector_mode(self, mode: str) -> None:
        self._ensure_open()
        self._require_tem_controls("projector mode")
        if mode not in PROJECTOR_MODES:
            raise AdapterError(f"unknown projector mode {mode!r}; one of {PROJECTOR_MODES}")
        value = self._vendor_enum("ProjectorMode", mode.upper())
        self._vendor(
            "write optics.projector_mode",
            lambda: setattr(self._client.optics, "projector_mode", value),
        )
        now = self.get_projector_mode()
        if now != mode:
            raise AdapterError(f"asked for projector {mode}; it reads {now!r} afterwards")
        self._emit("set_projector_mode", mode=mode)

    def get_objective_lens_mode(self) -> str:
        self._ensure_open()
        return _enum_text(
            self._vendor(
                "read optics.objective_lens_mode",
                lambda: self._client.optics.objective_lens_mode,
            )
        ).upper()

    def set_objective_lens_mode(self, mode: str) -> None:
        self._ensure_open()
        self._require_tem_controls("objective lens mode")
        if mode not in OBJECTIVE_LENS_MODES:
            raise AdapterError(
                f"unknown objective lens mode {mode!r}; one of {OBJECTIVE_LENS_MODES}"
            )
        value = self._vendor_enum("ObjectiveLensMode", mode)
        self._vendor(
            "write optics.objective_lens_mode",
            lambda: setattr(self._client.optics, "objective_lens_mode", value),
        )
        now = self.get_objective_lens_mode()
        if now != mode:
            raise AdapterError(f"asked for lens mode {mode}; it reads {now!r} afterwards")
        self._emit("set_objective_lens_mode", mode=mode)

    @staticmethod
    def _magnification(item: Any) -> Magnification:
        """A vendor MagnificationData as ours. ``float(item)`` raises on 1.18: use .nominal."""
        lens = getattr(item, "objective_lens_mode", None)
        sub = getattr(item, "magnification_sub_mode", None)
        return Magnification(
            label=str(item.label),
            nominal=float(item.nominal),
            lens_mode=None if lens is None else _enum_text(lens).upper(),
            sub_mode=None if sub is None else _enum_text(sub),
        )

    def _vendor_magnifications(self) -> list[Any]:
        return list(
            self._vendor(
                "read optics.magnification.available_values",
                lambda: self._client.optics.magnification.available_values,
            )
        )

    def list_magnifications(self) -> list[Magnification]:
        self._ensure_open()
        return [self._magnification(item) for item in self._vendor_magnifications()]

    def get_magnification(self) -> Magnification:
        self._ensure_open()
        item = self._vendor(
            "read optics.magnification.value", lambda: self._client.optics.magnification.value
        )
        return self._vendor("read MagnificationData", lambda: self._magnification(item))

    def set_magnification(self, label: str) -> None:
        self._ensure_open()
        self._require_tem_controls("magnification")
        items = self._vendor_magnifications()
        key = label_key(label)
        match = [item for item in items if label_key(str(item.label)) == key]
        if not match:
            raise AdapterError(
                f"no magnification labelled {label!r}; the column offers "
                + ", ".join(str(item.label) for item in items)
            )
        target = match[0]
        self._vendor(
            "write optics.magnification.value",
            lambda: setattr(self._client.optics.magnification, "value", target),
        )
        now = self.get_magnification()
        if label_key(now.label) != key:
            raise AdapterError(f"asked for {label!r}; the column reads {now.label!r} afterwards")
        self._emit("set_magnification", label=now.label)

    def get_beam_diameter(self) -> float:
        self._ensure_open()
        return float(
            self._vendor("read optics.beam_diameter", lambda: self._client.optics.beam_diameter)
        )

    def set_beam_diameter(self, meters: float) -> None:
        """The column clips the intensity; the value read back is the truth."""
        self._ensure_open()
        self._require_tem_controls("beam diameter")
        meters = float(meters)
        if not meters > 0.0:
            raise AdapterError(f"beam diameter must be > 0 m, got {meters}")
        self._vendor(
            "write optics.beam_diameter",
            lambda: setattr(self._client.optics, "beam_diameter", meters),
        )
        self._emit("set_beam_diameter", beam_diameter_m=meters)

    def get_spot_size_index(self) -> int:
        self._ensure_open()
        return int(
            self._vendor("read optics.spot_size_index", lambda: self._client.optics.spot_size_index)
        )

    def set_spot_size_index(self, index: int) -> None:
        self._ensure_open()
        self._require_tem_controls("spot size")
        index = int(index)
        self._vendor(
            "write optics.spot_size_index",
            lambda: setattr(self._client.optics, "spot_size_index", index),
        )
        now = self._await(self.get_spot_size_index, lambda value: value == index)
        if now != index:
            raise AdapterError(f"asked for spot {index}; it reads {now} afterwards")
        self._emit("set_spot_size_index", spot_size_index=index)

    def get_illumination_mode(self) -> str:
        self._ensure_open()
        return _insertion_state_name(
            self._vendor(
                "read optics.illumination_mode", lambda: self._client.optics.illumination_mode
            )
        )

    def _deflector_owner(self, name: str) -> tuple[Any, str]:
        """(vendor object, attribute) holding one TEM deflector pair."""
        if name not in TEM_DEFLECTORS:
            raise NotSupportedError(f"no TEM deflector {name!r}; one of {TEM_DEFLECTORS}")
        if name == "condenser_stigmator":
            return self._client.optics.stigmators, name
        return self._client.optics.deflectors, name

    def get_tem_deflector(self, name: str) -> tuple[float, float]:
        self._ensure_open()
        owner, attr = self._deflector_owner(name)
        point = self._vendor(f"read optics.{attr}", lambda: getattr(owner, attr))
        return float(point.x), float(point.y)

    def set_tem_deflector(self, name: str, x: float, y: float) -> None:
        """Vendor axes, no rotation: TEM calibrations are taken in them.

        ``beam_shift`` refuses outside TEM: in STEM that deflector belongs to
        the park seam (``set_beam_shift``), its frame rotation, its reach and
        its ``beam_control`` gate.
        """
        self._ensure_open()
        self._require_tem_controls(f"TEM {name}")
        owner, attr = self._deflector_owner(name)
        if name == "beam_shift" and self._read_mode() is not OpticalMode.TEM:
            raise AdapterError(
                "the TEM beam shift is a TEM-mode control; in STEM the deflector is the "
                "beam-park seam's (set_beam_shift, gated by beam_control)"
            )
        point = self._vendor_point(float(x), float(y))
        self._vendor(f"write optics.{attr}", lambda: setattr(owner, attr, point))
        if name == "beam_shift":
            self._state.pop("beam_shift", None)  # the STEM seam's cache is stale now
        self._emit("set_tem_deflector", deflector=name, x=float(x), y=float(y))

    def _aperture_mechanism(self, mechanism: str) -> Any:
        if mechanism not in APERTURE_MECHANISMS:
            raise NotSupportedError(
                f"no aperture mechanism {mechanism!r}; one of {APERTURE_MECHANISMS}"
            )
        mechanisms = self._vendor(
            "read optics.aperture_mechanisms", lambda: self._client.optics.aperture_mechanisms
        )
        handle = getattr(mechanisms, mechanism, None)
        if handle is None:
            raise NotSupportedError(f"this column exposes no {mechanism} aperture mechanism")
        return handle

    def get_aperture(self, mechanism: str) -> ApertureState:
        self._ensure_open()
        mech = self._aperture_mechanism(mechanism)
        state = _insertion_state_name(
            self._vendor(f"{mechanism}.insertion_state", lambda: mech.insertion_state)
        )
        available = tuple(
            str(getattr(a, "name", a))
            for a in self._vendor(f"{mechanism}.apertures", lambda: list(mech.apertures))
        )
        selected: str | None
        try:
            chosen = mech.aperture
            name = getattr(chosen, "name", chosen)
            selected = None if name is None else str(name)
        except Exception:  # noqa: BLE001 — a mechanism with nothing selected says so this way
            selected = None
        try:
            point = mech.position
            position: tuple[float, float] | None = (float(point.x), float(point.y))
        except Exception:  # noqa: BLE001 — a position the mechanism will not give is unknown
            position = None
        return ApertureState(
            mechanism=mechanism,
            state=state,
            selected=selected,
            available=available,
            position_m=position,
        )

    def set_aperture(self, mechanism: str, name: str | None) -> None:
        self._ensure_open()
        self._require_tem_controls(f"{mechanism} aperture")
        mech = self._aperture_mechanism(mechanism)
        if name is None:
            self._vendor(f"{mechanism}.retract()", lambda: mech.retract())
            now = self._await(
                lambda: self.get_aperture(mechanism), lambda a: a.state == DETECTOR_RETRACTED
            )
            if now.state != DETECTOR_RETRACTED:
                raise AdapterError(f"asked to retract {mechanism}; it reads {now.state!r}")
            self._emit("retract_aperture", mechanism=mechanism)
            return
        choices = self._vendor(f"{mechanism}.apertures", lambda: list(mech.apertures))
        match = [a for a in choices if str(getattr(a, "name", a)) == name]
        if not match:
            raise AdapterError(
                f"no {mechanism} aperture named {name!r}; it has "
                f"{[str(getattr(a, 'name', a)) for a in choices]}"
            )
        self._vendor(f"write {mechanism}.aperture", lambda: setattr(mech, "aperture", match[0]))
        self._vendor(f"{mechanism}.insert()", lambda: mech.insert())
        now = self._await(
            lambda: self.get_aperture(mechanism),
            lambda a: a.state == DETECTOR_INSERTED and a.selected == name,
        )
        if now.state != DETECTOR_INSERTED or now.selected != name:
            raise AdapterError(
                f"asked to insert {mechanism} {name}; it reads {now.state!r}, {now.selected!r}"
            )
        self._emit("insert_aperture", mechanism=mechanism, aperture=name)

    def set_aperture_position(self, mechanism: str, x: float, y: float) -> None:
        self._ensure_open()
        self._require_tem_controls(f"{mechanism} aperture position")
        mech = self._aperture_mechanism(mechanism)
        point = self._vendor_point(float(x), float(y))
        self._vendor(f"write {mechanism}.position", lambda: setattr(mech, "position", point))
        self._emit("set_aperture_position", mechanism=mechanism, x=float(x), y=float(y))

    def acquire_camera(self, settings: CameraSettings) -> Frame:
        """A TEM camera's counts through ``acquisition.acquire_camera_image``.

        The Ceta's rule runs first, so a plan that asks for the Ceta in
        diffraction learns why it may not have it, not merely that it cannot
        have it yet: this adapter's own screen-current reading must stand
        (``CetaPermit``). Then ``tem_camera`` decides: ``off`` refuses every
        camera, ``flucam`` reads the FluCam and still refuses the Ceta, and
        ``flucam+ceta`` adds the Ceta for patterns only. When another
        application holds the camera, a vendor error says so instead of a
        picture.
        """
        self._ensure_open()
        try:
            projector: str | None = self.get_projector_mode()
        except Exception:  # noqa: BLE001 - an unreadable projector counts as diffraction
            projector = None
        refuse_ceta_in_diffraction(settings.camera, projector, self._ceta)
        ceta = is_ceta(settings.camera)
        if ceta:
            readable = self._config.tem_camera == "flucam+ceta" and projector == "diffraction"
        else:
            readable = self._config.tem_camera != "off" and "flucam" in settings.camera.casefold()
        if not readable:
            raise NotSupportedError(
                f"{settings.camera}: TEM camera acquisition is not verified on this column "
                f"(tem_camera: {self._config.tem_camera}"
                + ("; the Ceta is read for patterns only" if ceta else "")
                + ")"
            )
        if projector is None:
            raise AdapterError("the projector mode is unreadable; the frame could not be placed")
        size = self._config.ceta_size_px if ceta else self._config.flucam_size_px
        size_px = size // settings.binning
        limits = self._flucam_exposure_limits(settings.camera)
        if limits is not None and not limits[0] <= settings.exposure_s <= limits[1]:
            raise SafetyError(
                f"a {settings.exposure_s:g} s exposure is outside the {settings.camera}'s "
                f"{limits[0]:g}-{limits[1]:g} s"
            )
        stage = self._read_stage()
        blanked = self.is_beam_blanked()
        camera_length_m = self.get_camera_length() if projector == "diffraction" else None
        magnification = self.get_magnification() if projector == "imaging" else None
        defocus_unread: str | None = None
        try:
            defocus_m = self.get_defocus()
        except Exception as exc:  # noqa: BLE001 - the frame is worth more than one missing read
            defocus_m, defocus_unread = 0.0, f"{type(exc).__name__}: {exc}"
        acquired_at = utc_now()
        image = self._vendor(
            f"acquisition.acquire_camera_image({settings.camera})",
            lambda: self._client.acquisition.acquire_camera_image(
                settings.camera, size_px, float(settings.exposure_s)
            ),
        )
        data = np.asarray(self._vendor("read image data", lambda: image.data))
        if projector == "diffraction":
            # A pattern's pixels are angles: no real-space pixel (FrameMetadata).
            pixel_size_m = 0.0
        else:
            pixel_size_m = self._pixel_size_from_image(image) or 0.0
        full_scale, low_bits = _full_scale(data)
        if data.dtype == np.uint16 and not ceta:
            # The FluCam's 12 bits shifted by four, measured at full size. A binned
            # frame may average away the multiple-of-16 pattern the inference reads,
            # and would then be tested against 65535.
            full_scale = float(_FLUCAM_FULL_SCALE)
        extra: dict[str, Any] = {
            "source": "autoscript",
            # The twin's names for the two planes (twin_tem_camera.py).
            "plane": "tem-diffraction" if projector == "diffraction" else "tem-image",
            "binning": settings.binning,
            "size_px": size_px,
            "exposure_limits_s": limits,
            "dtype": str(data.dtype),
            "full_scale": full_scale,
            "unused_low_bits": low_bits,
            "saturated_fraction": (
                float(np.mean(data >= full_scale)) if full_scale is not None else 0.0
            ),
        }
        if magnification is not None:
            extra["magnification"] = magnification.model_dump(mode="json")
        if defocus_unread is not None:
            extra["defocus_unread"] = defocus_unread
        metadata = FrameMetadata(
            acquired_at=acquired_at,
            detector=settings.camera,
            optical_mode=OpticalMode.TEM,
            field_of_view_m=pixel_size_m * data.shape[-1],
            pixel_size_m=pixel_size_m,
            defocus_m=defocus_m,
            dwell_time_s=float(settings.exposure_s),
            stage=stage,
            is_beam_blanked=blanked,
            # The camera's orientation against the stage is unmeasured;
            # no rotation is claimed.
            scan_rotation_rad=None,
            beam_shift=None,
            camera_length_m=camera_length_m,
            collection_angles_rad=None,
            extra=extra,
        )
        self._emit(
            "acquire_camera",
            camera=settings.camera,
            exposure_s=settings.exposure_s,
            plane=extra["plane"],
        )
        return Frame(data=data, metadata=metadata)

    def _flucam_exposure_limits(self, camera: str) -> tuple[float, float] | None:
        """A TEM camera's exposure limits, seconds, or ``None`` when the column will not say."""
        try:
            detector = self._client.detectors.get_camera_detector(camera)
            limits = detector.exposure_time_limits
            return (float(limits.min), float(limits.max))
        except Exception:  # noqa: BLE001 - a missing read leaves the vendor to refuse
            return None

    def get_beam_stop(self) -> str:
        self._ensure_open()
        word = _insertion_state_name(
            self._vendor(
                "read optics.beam_stopper.insertion_state",
                lambda: self._client.optics.beam_stopper.insertion_state,
            )
        )
        return "half" if "half" in word else word

    def set_beam_stop(self, position: str) -> None:
        self._ensure_open()
        self._require_tem_controls("beam stop")
        verbs = {"inserted": "insert", "half": "half_insert", "retracted": "retract"}
        if position not in verbs:
            raise AdapterError(
                f"unknown beam-stop position {position!r}; one of {BEAM_STOP_POSITIONS}"
            )
        stopper = self._client.optics.beam_stopper
        verb = verbs[position]
        self._vendor(f"optics.beam_stopper.{verb}()", lambda: getattr(stopper, verb)())
        now = self._await(self.get_beam_stop, lambda word: word == position)
        if now != position:
            raise AdapterError(f"asked for beam stop {position}; it reads {now!r} afterwards")
        self._emit("set_beam_stop", position=position)

    def _camera_length_items(self) -> list[Any]:
        return list(
            self._vendor(
                "read optics.camera_length.available_values",
                lambda: self._client.optics.camera_length.available_values,
            )
        )

    def _refuse_camera_length_in_imaging(self) -> None:
        """In TEM a camera length exists only in diffraction."""
        if self._read_mode() is OpticalMode.TEM and self.get_projector_mode() != "diffraction":
            raise SafetyError(
                "camera lengths exist only in diffraction; the projector is in imaging: "
                "switch the projector to diffraction first"
            )

    def _refuse_camera_length_with_the_screen_out(self) -> None:
        """In TEM a camera length changes only with the screen in: with it out, a shorter
        one could shrink the 000 onto the Ceta below it."""
        if self._read_mode() is OpticalMode.TEM and self.get_screen_position() != DETECTOR_INSERTED:
            raise SafetyError(
                "the fluorescent screen is out: a camera-length change could shrink the 000 "
                "onto the Ceta below it: insert the screen first"
            )

    def list_camera_lengths(self) -> list[CameraLength]:
        self._ensure_open()
        return [
            CameraLength(label=str(item.label), nominal_m=float(item.nominal))
            for item in self._camera_length_items()
        ]

    def get_camera_length(self) -> float:
        """The camera length's nominal value, metres (``optics.camera_length.value``)."""
        self._ensure_open()
        self._refuse_camera_length_in_imaging()
        item = self._vendor(
            "read optics.camera_length.value", lambda: self._client.optics.camera_length.value
        )
        return float(self._vendor("read camera length nominal", lambda: item.nominal))

    def set_camera_length(self, meters: float) -> None:
        """One of the column's presets, by its nominal value; anything else is refused."""
        self._ensure_open()
        self._require_tem_controls("camera length")
        meters = float(meters)
        self._refuse_camera_length_in_imaging()
        self._refuse_camera_length_with_the_screen_out()
        items = self._camera_length_items()
        match = [i for i in items if math.isclose(float(i.nominal), meters, rel_tol=1e-3)]
        if not match:
            raise AdapterError(
                f"no camera length of {meters * 1e3:g} mm; the column offers "
                + (", ".join(str(i.label) for i in items) or "none (is it in diffraction?)")
            )
        target = match[0]
        self._vendor(
            "write optics.camera_length.value",
            lambda: setattr(self._client.optics.camera_length, "value", target),
        )
        now = self.get_camera_length()
        if not math.isclose(now, float(target.nominal), rel_tol=1e-3):
            raise AdapterError(
                f"asked for {target.label}; the column reads {now * 1e3:g} mm afterwards"
            )
        self._emit("set_camera_length", camera_length_m=float(target.nominal))

    def get_holder_type(self) -> str:
        self._ensure_open()
        return _enum_text(
            self._vendor(
                "specimen.stage.get_holder_type()",
                lambda: self._client.specimen.stage.get_holder_type(),
            )
        )

    def is_stage_moving(self) -> bool:
        self._ensure_open()
        return bool(
            self._vendor(
                "read specimen.stage.is_moving", lambda: self._client.specimen.stage.is_moving
            )
        )

    # -- state discipline ---------------------------------------------------

    def snapshot(self) -> StateSnapshot:
        self._ensure_open()
        mode = self._read_mode()
        fov_valid = mode is OpticalMode.STEM
        return StateSnapshot(
            taken_at=utc_now(),
            optical_mode=mode,
            field_of_view_m=self._read_fov() if fov_valid else 0.0,
            defocus_m=self._read_defocus(mode),
            stage=self._read_stage(),
            is_beam_blanked=self._read_blanked(),
            beam_shift=(
                self._virtual_beam_shift()
                if self._virtual_shift_only()
                else self._read_beam_shift()
                if self._config.beam_control != "off" and fov_valid
                else None
            ),
            detectors=self._insertion_snapshot(),
            extra={"fov_valid": fov_valid},
        )

    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        self._ensure_open()
        live_mode = self._read_mode()
        if snap.optical_mode != live_mode:
            if not allow_mode_switch:
                raise SafetyError(
                    f"snapshot mode {snap.optical_mode.value} differs from live mode "
                    f"{live_mode.value}; pass allow_mode_switch=True to acknowledge "
                    "the tuned correction state is already lost"
                )
            vendor_value = _MODE_TO_VENDOR[snap.optical_mode]
            self._vendor(
                "write optics.optical_mode",
                lambda: setattr(self._client.optics, "optical_mode", vendor_value),
            )

        self._write_defocus(float(snap.defocus_m), snap.optical_mode)
        fov_valid = bool(snap.extra.get("fov_valid", True))
        if fov_valid and snap.optical_mode is OpticalMode.STEM:
            self._vendor(
                "write optics.scan_field_of_view",
                lambda: setattr(
                    self._client.optics, "scan_field_of_view", float(snap.field_of_view_m)
                ),
            )
        axes = {
            "x": snap.stage.x,
            "y": snap.stage.y,
            "z": snap.stage.z,
            "a": snap.stage.alpha,
            "b": snap.stage.beta,
        }
        requested = {k: float(v) for k, v in axes.items() if v is not None}
        if requested:
            vendor_pos = self._vendor_stage_position(requested)
            self._vendor(
                "specimen.stage.absolute_move",
                lambda: self._client.specimen.stage.absolute_move(vendor_pos),
            )
        if snap.is_beam_blanked:
            self._vendor("optics.blanker.blank", lambda: self._client.optics.blanker.blank())
        else:
            self._vendor("optics.blanker.unblank", lambda: self._client.optics.blanker.unblank())
        restored_shift: BeamShift | None = None
        if (
            snap.beam_shift is not None
            and self._drives_deflector()
            and snap.optical_mode is OpticalMode.STEM
        ):
            self._park_origin = None
            self._write_beam_shift(snap.beam_shift)
            restored_shift = self._state["beam_shift"]
        # Last, after the blanker: a detector that will not move is reported,
        # not allowed to stop the rest of the state going back.
        stuck_detectors = self._restore_insertion(snap.detectors)

        # The snapshot we just applied is now the truth — prime the cache with it.
        self._state.clear()
        if restored_shift is not None:
            self._state["beam_shift"] = restored_shift
        self._state["mode"] = snap.optical_mode
        self._state["defocus_m"] = float(snap.defocus_m)
        if fov_valid and snap.optical_mode is OpticalMode.STEM:
            self._state["fov_m"] = float(snap.field_of_view_m)
        self._state["stage"] = snap.stage
        self._state["blanked"] = snap.is_beam_blanked

        self._emit(
            "restore",
            optical_mode=snap.optical_mode.value,
            field_of_view_m=snap.field_of_view_m if fov_valid else None,
            defocus_m=snap.defocus_m,
            is_beam_blanked=snap.is_beam_blanked,
        )
        if stuck_detectors:
            raise AdapterError(
                "restore put everything back except detector insertion: "
                + "; ".join(stuck_detectors)
            )

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        # Release the scan generator before dropping the session. Closing with a
        # live view still running would leave the column scanning for a client
        # that no longer exists, and the generator is exclusive
        # — the next person would find it held by nothing they can see.
        with contextlib.suppress(Exception):
            self.stop_live_view()
        self._closed = True
        self._vendor("disconnect", lambda: self._client.disconnect())
        self._emit("close")


__all__ = ["AutoScriptMicroscope"]
