"""The twin's TEM column: the state behind the TEM-mode surface, and its camera.

The state lets the policy above the adapter (``autoacem.tem``) be tested
without a column: bounds, units, refusals, sub-mode selection, a camera length
that exists only in diffraction, a TEM beam shift refused outside TEM. What the
state is, and what it starts as, is ``TwinBackendConfig.tem``.

The pixels (DESIGN §3.29): ``acquire_camera`` forms the image or the
selected-area pattern on the FluCam or the Ceta from that state, through
``adapters.twin_tem_camera``. It draws from its own seeded stream, so no STEM
frame's random draws move.

A mixin rather than a second object so the verbs are ``TwinMicroscope``'s own
methods — the ABC's refusals are overridden by name — while their state and
rules stay out of the twin's rendering module.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ..errors import AdapterError, NotSupportedError, SafetyError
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
    label_key,
)
from ..instrument.types import (
    ApertureState,
    CameraLength,
    CameraSettings,
    Frame,
    Magnification,
    OpticalMode,
)
from . import twin_tem_camera

if TYPE_CHECKING:
    from ..config import TwinTemConfig


#: The salt of the TEM camera's random stream.
_TEM_STREAM = 0x7E3C
#: Spot numbers the twin offers (the Spectra's TEM spots run 1-11).
_SPOT_MAX = 11


class _TemBook:
    """The TEM column's state, as plain values."""

    def __init__(self, config: TwinTemConfig) -> None:
        self.config = config
        self.table = [
            Magnification(
                label=row.label, nominal=row.nominal, lens_mode=row.lens_mode, sub_mode=row.sub_mode
            )
            for row in config.magnifications
        ]
        self.valves = VALVES_CLOSED
        self.screen = DETECTOR_RETRACTED
        self.projector = "imaging"
        self.lens_mode = config.start_lens_mode
        #: The column remembers the last magnification per lens mode.
        self.last_label = dict(config.start_magnification)
        self.beam_diameter_m = config.beam_diameter_start_m
        self.spot_size_index = config.spot_size_index
        self.deflectors: dict[str, tuple[float, float]] = {n: (0.0, 0.0) for n in TEM_DEFLECTORS}
        self.beam_stop = "retracted"
        self.selected = {
            name: mech.inserted or mech.names[0] for name, mech in config.apertures.items()
        }
        self.inserted = {name: mech.inserted is not None for name, mech in config.apertures.items()}
        #: Position per (mechanism, aperture): each slot has its own centre.
        self.positions: dict[tuple[str, str], tuple[float, float]] = {}
        #: Every lit TEM exposure: (beam centre x, y, beam radius, electrons) in
        #: stage metres. A parallel beam's dose is spread over its disc, so it
        #: is kept apart from the STEM ledger, whose parks and scans drive the
        #: sputtering and contamination models.
        self.exposures: list[tuple[float, float, float, float]] = []

    def row(self, label: str) -> Magnification | None:
        key = label_key(label)
        return next((m for m in self.table if label_key(m.label) == key), None)


class TwinTemMixin:
    """TEM-mode verbs for ``TwinMicroscope``.

    Relies on the twin's ``_config``, ``_mode``, ``_blanked``, ``_ceta``,
    ``_ensure_open``, ``_emit`` and ``current_probe_current``; ``_init_tem`` is
    called from its constructor.
    """

    _config: Any
    _mode: OpticalMode
    _blanked: bool
    _ceta: CetaPermit
    _tem: _TemBook
    _states: Any

    if TYPE_CHECKING:

        def _ensure_open(self) -> None: ...

        def _emit(self, name: str, **args: Any) -> None: ...

        def current_probe_current(self) -> float: ...

        def _probe_transmission(self) -> float: ...

        def _beam_reaches_specimen(self, kind: str) -> bool: ...

    def _init_tem(self) -> None:
        self._tem = _TemBook(self._config.tem)
        self._mode = OpticalMode(self._config.tem.start_optical_mode)
        # Its own stream, keyed off the seed, so a TEM exposure never moves a
        # STEM frame's draws (the golden hashes pin those).
        self._tem_rng = np.random.default_rng([int(self._config.seed), _TEM_STREAM])

    def _require_tem_mode(self, what: str) -> None:
        if self._mode is not OpticalMode.TEM:
            raise AdapterError(
                f"{what} is a TEM-mode control; the optical mode is {self._mode.value} — "
                "switch to TEM first"
            )

    # -- valves, screen, projector -------------------------------------------

    def get_column_valves(self) -> str:
        self._ensure_open()
        return self._tem.valves

    def set_column_valves(self, opened: bool) -> None:
        self._ensure_open()
        self._tem.valves = VALVES_OPEN if opened else VALVES_CLOSED
        self._emit("set_column_valves", state=self._tem.valves)

    def get_screen_position(self) -> str:
        self._ensure_open()
        return self._tem.screen

    def set_screen_inserted(self, inserted: bool) -> None:
        self._ensure_open()
        self._tem.screen = DETECTOR_INSERTED if inserted else DETECTOR_RETRACTED
        self._emit("set_screen", state=self._tem.screen)

    def measure_screen_current(self) -> float:
        """The beam current on the screen when anything reaches it; zero otherwise.

        In TEM that is the parallel beam's current (``tem.optics``); in STEM,
        the probe's. The reading is also the Ceta permit's (DESIGN §3.29). Whether the beam
        gets there is the "screen" row of ``twin_states.BEAM_RULES``.
        """
        self._ensure_open()
        book = self._tem
        lit = book.screen == DETECTOR_INSERTED and self._beam_reaches_specimen("screen")
        if not lit:
            current = 0.0
        elif self._mode is OpticalMode.TEM:
            current = float(self._tem_beam_current())
        else:
            # What the specimen scatters away never reaches the screen: on a thick rim the
            # reading is far below the probe's.
            current = float(self.current_probe_current()) * self._probe_transmission()
        self._ceta.note_reading(current, beam_on_screen=lit)
        return current

    # -- the camera ----------------------------------------------------------------

    def acquire_camera(self, settings: CameraSettings) -> Frame:
        """The image or the selected-area pattern on a TEM camera (DESIGN §3.29)."""
        return twin_tem_camera.acquire_camera(self, settings)  # type: ignore[arg-type]

    def get_projector_mode(self) -> str:
        self._ensure_open()
        return self._tem.projector

    def set_projector_mode(self, mode: str) -> None:
        self._ensure_open()
        if mode not in PROJECTOR_MODES:
            raise AdapterError(f"unknown projector mode {mode!r}; one of {PROJECTOR_MODES}")
        self._tem.projector = mode
        self._emit("set_projector_mode", mode=mode)

    # -- lenses ----------------------------------------------------------------

    def get_objective_lens_mode(self) -> str:
        self._ensure_open()
        return self._tem.lens_mode

    def set_objective_lens_mode(self, mode: str) -> None:
        self._ensure_open()
        if mode not in OBJECTIVE_LENS_MODES:
            raise AdapterError(
                f"unknown objective lens mode {mode!r}; one of {OBJECTIVE_LENS_MODES}"
            )
        self._tem.lens_mode = mode
        self._emit("set_objective_lens_mode", mode=mode)

    def list_magnifications(self) -> list[Magnification]:
        self._ensure_open()
        return list(self._tem.table)

    def get_magnification(self) -> Magnification:
        self._ensure_open()
        book = self._tem
        row = book.row(book.last_label[book.lens_mode])
        assert row is not None  # the config validator guarantees it
        return row

    def set_magnification(self, label: str) -> None:
        self._ensure_open()
        book = self._tem
        row = book.row(label)
        if row is None:
            raise AdapterError(
                f"no magnification labelled {label!r}; the table is "
                + ", ".join(m.label for m in book.table)
            )
        # A label in the other lens mode switches it, as the column does.
        book.lens_mode = row.lens_mode or book.lens_mode
        book.last_label[book.lens_mode] = row.label
        self._emit("set_magnification", label=row.label)

    def get_beam_diameter(self) -> float:
        self._ensure_open()
        return self._tem.beam_diameter_m

    def set_beam_diameter(self, meters: float) -> None:
        """Clipped to the configured maximum — the column clips, so the twin does."""
        self._ensure_open()
        meters = float(meters)
        if not meters > 0.0:
            raise AdapterError(f"beam diameter must be > 0 m, got {meters}")
        self._tem.beam_diameter_m = min(meters, self._config.tem.beam_diameter_max_m)
        self._emit("set_beam_diameter", beam_diameter_m=self._tem.beam_diameter_m)

    def get_spot_size_index(self) -> int:
        self._ensure_open()
        return int(self._tem.spot_size_index)

    def set_spot_size_index(self, index: int) -> None:
        """The twin keeps the number; its beam current does not follow it yet."""
        self._ensure_open()
        if not 1 <= int(index) <= _SPOT_MAX:
            raise AdapterError(f"no spot {index}; spots run 1-{_SPOT_MAX}")
        self._tem.spot_size_index = int(index)
        self._emit("set_spot_size_index", spot_size_index=int(index))

    def get_illumination_mode(self) -> str:
        self._ensure_open()
        return str(self._config.tem.illumination_mode)

    # -- deflectors --------------------------------------------------------------

    def get_tem_deflector(self, name: str) -> tuple[float, float]:
        self._ensure_open()
        if name not in TEM_DEFLECTORS:
            raise NotSupportedError(f"no TEM deflector {name!r}; one of {TEM_DEFLECTORS}")
        return self._tem.deflectors[name]

    def set_tem_deflector(self, name: str, x: float, y: float) -> None:
        self._ensure_open()
        if name not in TEM_DEFLECTORS:
            raise NotSupportedError(f"no TEM deflector {name!r}; one of {TEM_DEFLECTORS}")
        if name == "beam_shift":
            # In STEM this deflector is the park seam's (set_beam_shift).
            self._require_tem_mode("the TEM beam shift")
        self._tem.deflectors[name] = (float(x), float(y))
        self._emit("set_tem_deflector", deflector=name, x=float(x), y=float(y))

    # -- apertures and the beam stop ---------------------------------------------

    def _mechanism(self, mechanism: str) -> Any:
        mech = self._config.tem.apertures.get(mechanism)
        if mechanism not in APERTURE_MECHANISMS or mech is None:
            raise NotSupportedError(
                f"no aperture mechanism {mechanism!r} on this twin; it has "
                f"{sorted(self._config.tem.apertures)}"
            )
        return mech

    def get_aperture(self, mechanism: str) -> ApertureState:
        self._ensure_open()
        mech = self._mechanism(mechanism)
        book = self._tem
        selected = book.selected[mechanism]
        return ApertureState(
            mechanism=mechanism,
            state=DETECTOR_INSERTED if book.inserted[mechanism] else DETECTOR_RETRACTED,
            selected=selected,
            available=tuple(mech.names),
            position_m=book.positions.get((mechanism, selected), (0.0, 0.0)),
        )

    def set_aperture(self, mechanism: str, name: str | None) -> None:
        self._ensure_open()
        mech = self._mechanism(mechanism)
        book = self._tem
        if name is None:
            book.inserted[mechanism] = False
            self._emit("retract_aperture", mechanism=mechanism)
            return
        if name not in mech.names:
            raise AdapterError(f"no {mechanism} aperture named {name!r}; it has {list(mech.names)}")
        book.selected[mechanism] = name
        book.inserted[mechanism] = True
        self._emit("insert_aperture", mechanism=mechanism, aperture=name)

    def set_aperture_position(self, mechanism: str, x: float, y: float) -> None:
        self._ensure_open()
        self._mechanism(mechanism)
        book = self._tem
        book.positions[(mechanism, book.selected[mechanism])] = (float(x), float(y))
        self._emit("set_aperture_position", mechanism=mechanism, x=float(x), y=float(y))

    def get_beam_stop(self) -> str:
        self._ensure_open()
        return self._tem.beam_stop

    def set_beam_stop(self, position: str) -> None:
        self._ensure_open()
        if position not in BEAM_STOP_POSITIONS:
            raise AdapterError(
                f"unknown beam-stop position {position!r}; one of {BEAM_STOP_POSITIONS}"
            )
        self._tem.beam_stop = position
        self._emit("set_beam_stop", position=position)

    # -- camera length, holder ---------------------------------------------------

    def _camera_length_presets(self) -> list[CameraLength]:
        return [
            CameraLength(label=f"D {m * 1e3:g} mm", nominal_m=float(m))
            for m in self._config.tem.camera_lengths_m
        ]

    def list_camera_lengths(self) -> list[CameraLength]:
        """Empty in TEM imaging, as on the column; the presets otherwise."""
        self._ensure_open()
        if self._mode is OpticalMode.TEM and self._tem.projector != "diffraction":
            return []
        return self._camera_length_presets()

    def _check_tem_camera_length(self, meters: float) -> None:
        """In TEM a camera length exists only in diffraction, and only as a preset.

        STEM keeps the twin's continuous camera length: its detectors' angles
        are modelled at any value, and recipes set it that way.
        """
        if self._mode is not OpticalMode.TEM:
            return
        if self._tem.projector != "diffraction":
            raise SafetyError(
                "camera lengths exist only in diffraction; the projector is in imaging: "
                "switch the projector to diffraction first"
            )
        if self._tem.screen != DETECTOR_INSERTED:
            raise SafetyError(
                "the fluorescent screen is out: a camera-length change could shrink the 000 "
                "onto the Ceta below it: insert the screen first"
            )
        presets = self._camera_length_presets()
        if not any(abs(c.nominal_m - meters) <= 1e-6 * c.nominal_m for c in presets):
            raise AdapterError(
                f"no camera length of {meters * 1e3:g} mm; the presets are "
                + ", ".join(c.label for c in presets)
            )

    def get_holder_type(self) -> str:
        self._ensure_open()
        if self._states.holder is not None:  # a door's (DESIGN §3.37)
            return self._states.holder
        return "SingleTilt" if self._config.holder == "single_tilt" else "DoubleTilt"

    def is_stage_moving(self) -> bool:
        """True while a paced move is under way (a ``time_scale`` above 0 with ``action_time`` on,
        DESIGN §3.43): a second reader sees the stage move for the move's time. At ``time_scale``
        0 a move is over when its call returns."""
        self._ensure_open()
        return time.monotonic() < float(getattr(self, "_stage_busy_until", 0.0))


__all__ = ["TwinTemMixin"]
