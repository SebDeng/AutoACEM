"""Hybrid backend — twin physics injected behind the real AutoScript path.

The AutoScript offline simulator executes every vendor call for real
(connection handshake, state plumbing, acquisition pipeline) but its images
are canned. This adapter marries it to the digital twin: every write mirrors
to both columns, and each acquisition first renders the twin's physically
responsive frame, then injects it into the simulator via
``service.offline.set_image`` so the official acquisition path returns it.
Autofocus therefore genuinely converges through the real vendor pipeline.

The AutoScript side is the source of truth: writes go there first (its
validation wins), reads and snapshots come from it, and its adapter provides
the event stream — the twin runs silent.

Two deliberate exceptions, both twin-owned for the same reason — AutoScript
exposes no surface this adapter has verified — and both therefore merged back
into ``snapshot()`` so the engine's state discipline still covers them.

The corrector: AutoScript exposes no metric corrector surface (the real
column's is ``autoacem.corrector``, over CEOS's gateway), so the string-control seam
routes to the twin, the only place corrector physics exists; its state rides
in ``snapshot().extra["aberrations"]``. "C1" aliases defocus and therefore
routes through the mirrored defocus writer, keeping the two columns aligned.

The camera length: the twin's as well. It rides in
``snapshot().camera_length_m``, and the
angles it implies are stamped into every frame from the twin's own metadata.

The beam-shift pair ("beam_shift.x/.y") is the other exception the other
way: it is the string spelling of the typed beam seam, so it goes to the
AutoScript side first and mirrors to the twin like every beam command.

The sample (``load_sample`` / ``current_sample``) is not an exception but a
twin-only door, off the ``Microscope`` ABC entirely: no column has a command
for what sits on the stage, and the AutoScript side's own images are canned
and thrown away, so what is imaged here is the twin's alone.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from ..config import (
    AutoScriptBackendConfig,
    HybridBackendConfig,
    SampleSpec,
    TwinBackendConfig,
    TwinNoiseConfig,
)
from ..errors import AdapterError
from ..events import EventBus
from ..instrument.microscope import BEAM_SHIFT_CONTROLS, Microscope
from ..instrument.types import (
    ApertureState,
    BeamShift,
    CameraLength,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    FourDStream,
    Frame,
    InstrumentInfo,
    Magnification,
    OpticalMode,
    PiezoState,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TemState,
    TimingOverheads,
)

_EVENT_SOURCE = "adapter.hybrid"


class HybridTwinMicroscope(Microscope):
    """AutoScript offline simulator with the digital twin as its physics engine."""

    def __init__(
        self,
        config: HybridBackendConfig,
        events: EventBus | None = None,
        *,
        inner: Microscope | None = None,
        twin: Microscope | None = None,
    ) -> None:
        self._closed = False
        self._events = events
        # The twin's config is built before anything dials the column: it
        # validates, and a config error must not strand an open vendor
        # session that nothing holds a reference to.
        twin_config = (
            None
            if twin is not None
            else TwinBackendConfig(
                seed=config.seed,
                particle_count=config.particle_count,
                time_scale=config.time_scale,
                physics=config.physics,
                sample=config.sample,
                gold_film=config.gold_film,
                transfer_grid=config.transfer_grid,
                projected_probe=config.projected_probe,
                physical_probe=config.physical_probe,
                projected_signal_rate_per_s=config.projected_signal_rate_per_s,
                ht_v=config.ht_v,
                aperture_rad=config.aperture_rad,
                c3_m=config.c3_m,
                c5_m=config.c5_m,
                clock=config.clock,
                noise=config.noise,
                illumination=config.illumination,
                cameras=config.cameras,
                max_4d_bytes=config.max_4d_bytes,
                beam_tilt_headroom_rad=config.beam_tilt_headroom_rad,
            )
        )
        if inner is None:
            from .autoscript import AutoScriptMicroscope

            inner = AutoScriptMicroscope(
                AutoScriptBackendConfig(host=config.host, port=config.port), events
            )
        if twin_config is not None:
            from .twin import TwinMicroscope

            # The twin is silent: the inner adapter provides the event stream.
            twin = TwinMicroscope(twin_config, events=None)
        self._inner = inner
        # Typed loosely on purpose: the twin-owned surfaces named in the module
        # docstring (the corrector, the camera length, the sample) are wider
        # than the Microscope ABC, which a real column's twin-only commands can
        # never join.
        self._twin: Any = twin
        self._detectors: list[str] | None = None
        self._segments: list[str] | None = None
        try:
            self._sync_twin_from_inner()
        except BaseException:
            self.close()
            raise

    # -- internals ----------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise AdapterError("hybrid adapter is closed")

    def _emit(self, name: str, **args: object) -> None:
        if self._events is not None:
            self._events.emit(_EVENT_SOURCE, "command", {"name": name, **args})

    def _mirror(self, what: str, call: Callable[[], None]) -> None:
        """Apply one already-validated write to the twin; never fail silently."""
        try:
            call()
        except Exception as exc:
            raise AdapterError(
                f"hybrid mirror desync: twin {what} failed after the AutoScript "
                f"side accepted it: {exc}"
            ) from exc

    def refresh_state(self) -> None:
        """Drop the inner adapter's cache and re-align the twin to the column.

        The human-machine seam must reach both columns: the inner adapter
        re-reads the wire on its next access, and the twin is re-synced from
        the fresh state so external operation (vendor UI, another client)
        cannot leave the pair diverged. Twin-owned corrector state is
        deliberately untouched — nothing external can have changed it.
        """
        self._ensure_open()
        refresh = getattr(self._inner, "refresh_state", None)
        if callable(refresh):
            refresh()
        self._sync_twin_from_inner()

    def _sync_twin_from_inner(self) -> None:
        """Initial sync: make the twin start from the simulator's actual state.

        Under ``hold_clock``, because a re-sync spends no instrument time. The
        column is *already* in the state these writes copy — nothing moves,
        nothing settles — so charging the twin's virtual clock a settle per
        write would make ``refresh_state()`` cost seconds that never passed,
        and a drifted frame taken after one would be drifted by them.
        """
        snap = self._inner.snapshot()
        hold = getattr(self._twin, "hold_clock", None)
        with hold() if callable(hold) else nullcontext():
            self._mirror(
                "set_optical_mode", lambda: self._twin.set_optical_mode(snap.optical_mode)
            )
            self._mirror("set_defocus", lambda: self._twin.set_defocus(snap.defocus_m))
            if snap.extra.get("fov_valid") and snap.optical_mode is OpticalMode.STEM:
                self._mirror(
                    "set_field_of_view",
                    lambda: self._twin.set_field_of_view(snap.field_of_view_m),
                )
            self._mirror("move_stage", lambda: self._twin.move_stage(snap.stage))
            if snap.is_beam_blanked:
                self._mirror("blank_beam", self._twin.blank_beam)
            else:
                self._mirror("unblank_beam", self._twin.unblank_beam)
            if snap.beam_shift is not None:
                shift = snap.beam_shift
                self._mirror("set_beam_shift", lambda: self._twin.set_beam_shift(shift))

    # -- identity / capabilities -------------------------------------------

    def describe(self) -> InstrumentInfo:
        self._ensure_open()
        base = self._inner.describe()
        return InstrumentInfo(
            vendor=base.vendor,
            model=f"{base.model} (hybrid twin)",
            backend="autoscript-hybrid",
            serial_number=base.serial_number,
        )

    def timing_overheads(self) -> TimingOverheads:
        """The column's overheads, not the twin's: the vendor path is what runs.

        Every command here goes through the AutoScript side for real — only
        the *pixels* come from the twin — so what a park and a scan cost is
        the inner adapter's answer.
        """
        return self._inner.timing_overheads()

    def get_vacuum_state(self) -> str:
        # To the inner adapter, never the twin's physics: the twin has no
        # vacuum system to model, so answering from it would invent a healthy
        # reading for something that does not exist.
        self._ensure_open()
        return self._inner.get_vacuum_state()

    def list_stem_detectors(self) -> list[str]:
        self._ensure_open()
        if self._detectors is None:
            # Twin physics exists only for the twin's detectors; the simulator
            # must expose them too. Twin order; cached (a detector roster does
            # not change mid-session, and acquisitions validate against it).
            inner_names = set(self._inner.list_stem_detectors())
            self._detectors = [
                d for d in self._twin.list_stem_detectors() if d in inner_names
            ]
        return list(self._detectors)

    def list_stem_segments(self) -> list[str]:
        self._ensure_open()
        if self._segments is None:
            # The same rule as the detector roster, for the same reason: twin
            # physics exists only for the twin's segments, and a name the
            # simulator cannot be asked for is a name no frame can come back
            # from. Twin order; cached (a roster does not change mid-session).
            inner_names = set(self._inner.list_stem_segments())
            self._segments = [
                s for s in self._twin.list_stem_segments() if s in inner_names
            ]
        return list(self._segments)

    # -- optical mode -------------------------------------------------------

    def get_optical_mode(self) -> OpticalMode:
        self._ensure_open()
        return self._inner.get_optical_mode()

    def set_optical_mode(self, mode: OpticalMode) -> None:
        self._ensure_open()
        self._inner.set_optical_mode(mode)
        self._mirror("set_optical_mode", lambda: self._twin.set_optical_mode(mode))

    # -- optics -------------------------------------------------------------

    def get_field_of_view(self) -> float:
        self._ensure_open()
        return self._inner.get_field_of_view()

    def set_field_of_view(self, meters: float) -> None:
        self._ensure_open()
        self._inner.set_field_of_view(meters)
        self._mirror("set_field_of_view", lambda: self._twin.set_field_of_view(meters))

    def get_defocus(self) -> float:
        self._ensure_open()
        return self._inner.get_defocus()

    def set_defocus(self, meters: float) -> None:
        self._ensure_open()
        self._inner.set_defocus(meters)
        self._mirror("set_defocus", lambda: self._twin.set_defocus(meters))

    # -- camera length: the twin's, like the corrector ------------------------
    # This adapter drives no camera length on the AutoScript side: the twin is the
    # only holder, and a hybrid session can still exercise detector angles.

    def get_camera_length(self) -> float:
        self._ensure_open()
        return self._twin.get_camera_length()

    def set_camera_length(self, meters: float) -> None:
        self._ensure_open()
        self._twin.set_camera_length(meters)

    # -- the sample: the twin's business --------------------------------------
    # Nothing to mirror: the AutoScript side's images are canned and thrown
    # away, so what sits on the stage is entirely the twin's.

    def current_sample(self) -> SampleSpec:
        self._ensure_open()
        return self._twin.current_sample()

    def load_sample(self, spec: SampleSpec) -> None:
        self._ensure_open()
        # NOT through _mirror: that wrapper exists to report a twin write
        # that diverged from an AutoScript write the column already took, and
        # the column never sees this one. A twin refusal here — parked beam,
        # wrong physics — is a legitimate answer to the caller, so it travels
        # as itself rather than as "hybrid mirror desync". The twin runs
        # silent, so the audit event is emitted here, like set_control_value.
        self._twin.load_sample(spec)
        self._emit("load_sample", **spec.model_dump(mode="json"))

    def current_noise(self) -> TwinNoiseConfig:
        self._ensure_open()
        return self._twin.current_noise()

    def set_noise(self, noise: TwinNoiseConfig) -> None:
        """What the world does under the probe is the twin's too — same route as load_sample."""
        self._ensure_open()
        self._twin.set_noise(noise)
        self._emit("set_noise", **noise.model_dump(mode="json"))

    def current_probe_current(self) -> float:
        self._ensure_open()
        return self._twin.current_probe_current()

    def set_probe_current(self, amps: float) -> None:
        """The counts are the twin's, so the current behind them is too — same route as set_noise.

        The column's own current is read, never written, from here: AutoScript
        has no beam-current setter, and a measured screen current belongs in
        the config as the declared value.
        """
        self._ensure_open()
        self._twin.set_probe_current(amps)
        self._emit("set_probe_current", probe_current_a=float(amps))

    # -- generic controls (routed to the twin — see the module docstring) ----

    def get_control_value(self, name: str) -> float:
        self._ensure_open()
        if name in BEAM_SHIFT_CONTROLS:  # the typed beam seam: inner first, mirrored
            return super().get_control_value(name)
        if name == "C1":  # C1 IS the defocus; the AutoScript side owns it
            return self._inner.get_defocus()
        return self._twin.get_control_value(name)

    def set_control_value(self, name: str, value: float) -> None:
        self._ensure_open()
        value = float(value)
        if name in BEAM_SHIFT_CONTROLS:  # the typed beam seam: inner first, mirrored
            super().set_control_value(name, value)
            return
        if name == "C1":  # route through the mirrored writer: both columns move
            self.set_defocus(value)
            return
        # The twin validates and clamps; it runs silent, so the audit event is
        # emitted here — recording the value actually applied, never a
        # clamped-away request (the request rides along when they differ).
        self._twin.set_control_value(name, value)
        applied = self._twin.get_control_value(name)
        if applied != value:
            self._emit("set_control_value", control=name, value=applied, requested=value)
        else:
            self._emit("set_control_value", control=name, value=applied)

    # -- beam ---------------------------------------------------------------

    # -- the piezo stage: the column's, mirrored into the twin ------------------

    def get_piezo_state(self) -> PiezoState:
        self._ensure_open()
        return self._inner.get_piezo_state()

    def get_piezo_limits(self) -> dict[str, tuple[float, float]]:
        self._ensure_open()
        return self._inner.get_piezo_limits()

    def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
        self._ensure_open()
        self._inner.start_piezo_jog(vx_m_per_s, vy_m_per_s)
        self._mirror("start_piezo_jog", lambda: self._twin.start_piezo_jog(vx_m_per_s, vy_m_per_s))

    def stop_piezo_jog(self) -> None:
        self._ensure_open()
        self._inner.stop_piezo_jog()
        self._mirror("stop_piezo_jog", self._twin.stop_piezo_jog)

    # -- detector insertion: the column's, mirrored where the twin has it -----

    def get_detector_insertion(self, detector: str) -> str:
        self._ensure_open()
        return self._inner.get_detector_insertion(detector)

    def set_detector_inserted(self, detector: str, inserted: bool) -> None:
        self._ensure_open()
        self._inner.set_detector_inserted(detector, inserted)
        if detector in self._twin.list_stem_detectors():
            self._mirror(
                "set_detector_inserted",
                lambda: self._twin.set_detector_inserted(detector, inserted),
            )

    def get_detector_gain(self, detector: str) -> float:
        self._ensure_open()
        return self._inner.get_detector_gain(detector)

    def set_detector_gain(self, detector: str, gain: float) -> None:
        self._ensure_open()
        self._inner.set_detector_gain(detector, gain)
        if detector in self._twin.list_stem_detectors():
            self._mirror(
                "set_detector_gain", lambda: self._twin.set_detector_gain(detector, gain)
            )

    def get_paused_probe_position(self) -> tuple[float, float]:
        self._ensure_open()
        return self._inner.get_paused_probe_position()

    def set_paused_probe_position(self, x: float, y: float) -> None:
        self._ensure_open()
        self._inner.set_paused_probe_position(x, y)
        self._mirror(
            "set_paused_probe_position", lambda: self._twin.set_paused_probe_position(x, y)
        )

    def blank_beam(self) -> None:
        self._ensure_open()
        self._inner.blank_beam()
        self._mirror("blank_beam", self._twin.blank_beam)

    def unblank_beam(self) -> None:
        self._ensure_open()
        self._inner.unblank_beam()
        self._mirror("unblank_beam", self._twin.unblank_beam)

    def is_beam_blanked(self) -> bool:
        self._ensure_open()
        return self._inner.is_beam_blanked()

    # -- beam position ------------------------------------------------------
    #
    # AutoScript side first, as with every write: its gate (config
    # ``beam_control``) and its reach decide whether the probe moves at all.
    # The twin then mirrors the same command, which is where the dose lands
    # — so a patterned hybrid run drills the same twin sample a twin run
    # would, through the real vendor pipeline.

    def get_beam_shift(self) -> BeamShift:
        self._ensure_open()
        return self._inner.get_beam_shift()

    def set_beam_shift(self, shift: BeamShift) -> None:
        self._ensure_open()
        self._inner.set_beam_shift(shift)
        self._mirror("set_beam_shift", lambda: self._twin.set_beam_shift(shift))

    def park_beam(self, shift: BeamShift, dwell_s: float) -> None:
        self._ensure_open()
        self._inner.park_beam(shift, dwell_s)
        # The inner adapter spent the dwell in wall time; the twin records
        # the dose and paces its own park by its time_scale, so a hybrid
        # built with a non-zero time_scale dwells twice. Accepted: the
        # hybrid is a development backend, and the dose it remembers is
        # the point.
        self._mirror("park_beam", lambda: self._twin.park_beam(shift, dwell_s))

    def unpark_beam(self) -> None:
        self._ensure_open()
        self._inner.unpark_beam()
        self._mirror("unpark_beam", self._twin.unpark_beam)

    def is_beam_parked(self) -> bool:
        self._ensure_open()
        return self._inner.is_beam_parked()

    # -- the TEM-mode surface -------------------------------------------------
    #
    # The column's alone: the twin models no TEM optics a hybrid run could
    # render, so these go to the AutoScript side and are not mirrored. Its
    # tem_controls gate is off here (the hybrid builds its AutoScript config
    # from host and port only), so over the offline simulator the TEM surface
    # reads and refuses writes.

    def get_column_valves(self) -> str:
        self._ensure_open()
        return self._inner.get_column_valves()

    def set_column_valves(self, opened: bool) -> None:
        self._ensure_open()
        self._inner.set_column_valves(opened)

    def get_screen_position(self) -> str:
        self._ensure_open()
        return self._inner.get_screen_position()

    def set_screen_inserted(self, inserted: bool) -> None:
        self._ensure_open()
        self._inner.set_screen_inserted(inserted)

    def measure_screen_current(self) -> float:
        self._ensure_open()
        return self._inner.measure_screen_current()

    def get_projector_mode(self) -> str:
        self._ensure_open()
        return self._inner.get_projector_mode()

    def set_projector_mode(self, mode: str) -> None:
        self._ensure_open()
        self._inner.set_projector_mode(mode)

    def get_objective_lens_mode(self) -> str:
        self._ensure_open()
        return self._inner.get_objective_lens_mode()

    def set_objective_lens_mode(self, mode: str) -> None:
        self._ensure_open()
        self._inner.set_objective_lens_mode(mode)

    def list_magnifications(self) -> list[Magnification]:
        self._ensure_open()
        return self._inner.list_magnifications()

    def get_magnification(self) -> Magnification:
        self._ensure_open()
        return self._inner.get_magnification()

    def set_magnification(self, label: str) -> None:
        self._ensure_open()
        self._inner.set_magnification(label)

    def get_beam_diameter(self) -> float:
        self._ensure_open()
        return self._inner.get_beam_diameter()

    def set_beam_diameter(self, meters: float) -> None:
        self._ensure_open()
        self._inner.set_beam_diameter(meters)

    def get_spot_size_index(self) -> int:
        self._ensure_open()
        return self._inner.get_spot_size_index()

    def set_spot_size_index(self, index: int) -> None:
        self._ensure_open()
        self._inner.set_spot_size_index(index)

    def get_illumination_mode(self) -> str:
        self._ensure_open()
        return self._inner.get_illumination_mode()

    def get_tem_deflector(self, name: str) -> tuple[float, float]:
        self._ensure_open()
        return self._inner.get_tem_deflector(name)

    def set_tem_deflector(self, name: str, x: float, y: float) -> None:
        self._ensure_open()
        self._inner.set_tem_deflector(name, x, y)

    def get_aperture(self, mechanism: str) -> ApertureState:
        self._ensure_open()
        return self._inner.get_aperture(mechanism)

    def set_aperture(self, mechanism: str, name: str | None) -> None:
        self._ensure_open()
        self._inner.set_aperture(mechanism, name)

    def set_aperture_position(self, mechanism: str, x: float, y: float) -> None:
        self._ensure_open()
        self._inner.set_aperture_position(mechanism, x, y)

    def get_beam_stop(self) -> str:
        self._ensure_open()
        return self._inner.get_beam_stop()

    def set_beam_stop(self, position: str) -> None:
        self._ensure_open()
        self._inner.set_beam_stop(position)

    def list_camera_lengths(self) -> list[CameraLength]:
        self._ensure_open()
        return self._inner.list_camera_lengths()

    def get_holder_type(self) -> str:
        self._ensure_open()
        return self._inner.get_holder_type()

    def is_stage_moving(self) -> bool:
        self._ensure_open()
        return self._inner.is_stage_moving()

    def acquire_camera(self, settings: CameraSettings) -> Frame:
        """The column's alone, as the rest of the TEM surface is: the twin here does
        not hold the column's TEM state, so it could not form the picture."""
        self._ensure_open()
        return self._inner.acquire_camera(settings)

    def get_tem_state(self) -> TemState:
        self._ensure_open()
        return self._inner.get_tem_state()

    # -- stage --------------------------------------------------------------

    def get_stage(self) -> StagePosition:
        self._ensure_open()
        return self._inner.get_stage()

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self._ensure_open()
        self._inner.move_stage(position, relative=relative)
        self._mirror(
            "move_stage", lambda: self._twin.move_stage(position, relative=relative)
        )

    # -- acquisition --------------------------------------------------------

    def set_live_sink(self, sink: Callable[[np.ndarray, dict], None] | None) -> None:
        """Forward the live partial-frame feed to the twin — it renders the physics."""
        self._twin.set_live_sink(sink)

    def release_scan_generator(self) -> int:
        """Release both sides: the real server's registry and the twin's own pump."""
        return self._inner.release_scan_generator() + self._twin.release_scan_generator()

    def acquire_stem_frames(
        self, settings: ScanSettings, detectors: Sequence[str]
    ) -> list[Frame]:
        self._ensure_open()
        detector_names = [str(d) for d in detectors]
        if not detector_names:
            raise AdapterError("at least one detector must be requested")
        available = self.list_stem_detectors() + self.list_stem_segments()
        unknown = [d for d in detector_names if d not in available]
        if unknown:
            raise AdapterError(
                f"detector(s) {unknown} lack twin physics or simulator support; "
                f"available: {available}"
            )
        inject = getattr(self._inner, "inject_offline_image", None)
        if inject is None:
            raise AdapterError(
                "hybrid backend requires an inner adapter with inject_offline_image "
                "(the AutoScript offline simulator)"
            )

        # Frames come back stamped with the twin's corrector state: the image
        # physics is the twin's, so its aberrations are the honest pair label
        # for the observation plane.
        corrector = self._twin.snapshot().extra.get("aberrations")
        # One raster, one render: the twin is asked for every detector in a
        # single acquisition, because on that side one scan is one stop of the
        # virtual clock and one dose however many detectors read it out, and a
        # hybrid acquisition must not multiply either. set_image is global in
        # the simulator, so the INJECTION still runs once per detector, in
        # order, to keep multi-detector frames distinct.
        twin_frames = self._twin.acquire_stem_frames(settings, detector_names)
        # Instrument time at the start of that one raster,
        # shared by every frame of it — the same argument as the corrector.
        twin_time_s = twin_frames[0].metadata.extra.get("twin_time_s")
        frames: list[Frame] = []
        for detector, twin_frame in zip(detector_names, twin_frames, strict=True):
            twin_metadata = twin_frame.metadata
            inject(twin_frame.data)
            for frame in self._inner.acquire_stem_frames(settings, [detector]):
                extra = dict(frame.metadata.extra)
                extra["source"] = "hybrid"
                if corrector is not None:
                    extra["aberrations"] = corrector
                if twin_time_s is not None:
                    extra["twin_time_s"] = twin_time_s
                frames.append(
                    Frame(
                        data=frame.data,
                        metadata=frame.metadata.model_copy(
                            update={
                                "extra": extra,
                                # The same argument as the corrector above, and
                                # the same owner: the twin holds the camera
                                # length, so its value and the angles it implies
                                # are the honest label for a frame the twin
                                # rendered. Copying the inner adapter's ``None``
                                # would say "this backend cannot read it"
                                # (instrument/types.py), which is false here.
                                "camera_length_m": twin_metadata.camera_length_m,
                                "collection_angles_rad": twin_metadata.collection_angles_rad,
                            }
                        ),
                    )
                )
        return frames

    def acquire_diffraction(self, settings: DiffractionSettings) -> Frame:
        """Forwarded to the twin: the image physics is the twin's, as for STEM frames.

        The offline simulator has no diffraction plane to inject into, so
        unlike a STEM frame this one is not routed through it — the frame IS
        the twin's, and says so.
        """
        self._ensure_open()
        frame = self._twin.acquire_diffraction(settings)
        extra = dict(frame.metadata.extra)
        extra["source"] = "hybrid"
        return Frame(data=frame.data, metadata=frame.metadata.model_copy(update={"extra": extra}))

    def acquire_4d(self, settings: FourDSettings) -> FourDStream:
        """Forwarded to the twin, like the diffraction exposure it repeats.

        The stream is the twin's; every frame is restamped as it passes, so
        the hybrid holds one row at a time exactly as the twin does — the
        double set of metadata DESIGN §3.14 recorded as this path's memory
        peak is gone with the materialised series.
        """
        self._ensure_open()

        def restamp(frame: Frame) -> Frame:
            extra = dict(frame.metadata.extra)
            extra["source"] = "hybrid"
            return Frame(data=frame.data, metadata=frame.metadata.model_copy(update={"extra": extra}))

        return self._twin.acquire_4d(settings).restamped(restamp)

    # -- state discipline ---------------------------------------------------

    def snapshot(self) -> StateSnapshot:
        """AutoScript state, plus every axis only the twin holds.

        Two of them are state: the corrector, whose ``extra["aberrations"]`` is
        merged in, and the camera length. Both are twin-owned because
        AutoScript exposes no surface for either, and both must ride in the
        snapshot for the engine's save->operate->restore (and
        ``keep_on_success``) to cover them on this backend. Leaving either out
        is not a no-op: the field would read ``None``,
        ``TwinMicroscope.restore``'s foreign-snapshot guard would take that as
        "this snapshot knows nothing about the axis", and the axis would
        silently stay wherever the plan left it.

        The twin's ``extra["twin_time_s"]`` is merged in too, and is the one
        entry that is not state: it says WHEN this snapshot was taken in
        instrument time, and ``restore`` on either side leaves it alone.
        """
        self._ensure_open()
        snap = self._inner.snapshot()
        twin_snap = self._twin.snapshot()
        update: dict[str, object] = {}
        extra = dict(snap.extra)
        aberrations = twin_snap.extra.get("aberrations")
        if aberrations is not None:
            extra["aberrations"] = aberrations
        twin_time_s = twin_snap.extra.get("twin_time_s")
        if twin_time_s is not None:
            extra["twin_time_s"] = twin_time_s
        if extra != snap.extra:
            update["extra"] = extra
        if twin_snap.camera_length_m is not None:
            update["camera_length_m"] = twin_snap.camera_length_m
        return snap.model_copy(update=update) if update else snap

    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        self._ensure_open()
        self._inner.restore(snap, allow_mode_switch=allow_mode_switch)
        # The inner adapter guards the mode switch; the twin mirror never does
        # (its "correction state" is notional and the columns must not diverge).
        self._mirror(
            "restore", lambda: self._twin.restore(snap, allow_mode_switch=True)
        )

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._twin.close()
        finally:
            self._inner.close()


__all__ = ["HybridTwinMicroscope"]
