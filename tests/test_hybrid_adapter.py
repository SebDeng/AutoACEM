"""Unit tests for the hybrid backend (twin physics behind the AutoScript path).

CI-safe: the hybrid adapter is exercised with small in-memory fakes injected
for both sides (no vendor package, no network). The fakes record every call
into one shared log so ordering across the two columns can be asserted:
writes go inner-first, reads never touch the twin, and each acquisition runs
one twin.acquire for the whole raster, then
inner.inject_offline_image -> inner.acquire per detector.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    HybridBackendConfig,
    IlluminationSpread,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.errors import AdapterError
from autoacem.instrument.microscope import Microscope
from autoacem.instrument.types import (
    DiffractionSettings,
    Frame,
    FrameMetadata,
    InstrumentInfo,
    OpticalMode,
    ScanRegion,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TimingOverheads,
    utc_now,
)

_CONFIG = HybridBackendConfig(host="unused-fakes-injected")

_Log = list[tuple[Any, ...]]  # (owner, method, *args)


def _shape_of(settings: ScanSettings) -> tuple[int, int]:
    """Pixels a scan of these settings returns — the crop when it has a region."""
    if settings.region is None:
        return (settings.size_px, settings.size_px)
    rows, cols = settings.region.pixel_slice(settings.size_px)
    return (rows.stop - rows.start, cols.stop - cols.start)


class _FakeScope(Microscope):
    """In-memory Microscope recording every call into a shared log."""

    def __init__(
        self,
        name: str,
        log: _Log,
        *,
        detectors: tuple[str, ...] = ("HAADF", "BF"),
        mode: OpticalMode = OpticalMode.STEM,
        fov: float = 2e-6,
        defocus: float = 1e-6,
        blanked: bool = False,
        stage: StagePosition | None = None,
        frame_values: dict[str, int] | None = None,
        overheads: TimingOverheads | None = None,
    ) -> None:
        self.overheads = overheads or TimingOverheads()
        self.name = name
        self.log = log
        self.detectors = list(detectors)
        self.mode = mode
        self.fov = fov
        self.defocus = defocus
        self.blanked = blanked
        self.stage = stage if stage is not None else StagePosition(
            x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0
        )
        self.frame_values = frame_values or {"HAADF": 11, "BF": 22}
        self.close_calls = 0
        self.restore_calls: list[bool] = []  # allow_mode_switch per call

    def _rec(self, method: str, *args: Any) -> None:
        self.log.append((self.name, method, *args))

    def _frame(self, detector: str, data: np.ndarray, settings: ScanSettings) -> Frame:
        metadata = FrameMetadata(
            acquired_at=utc_now(),
            detector=detector,
            optical_mode=self.mode,
            field_of_view_m=self.fov,
            pixel_size_m=self.fov / settings.size_px,
            defocus_m=self.defocus,
            dwell_time_s=settings.dwell_time_s,
            stage=self.stage,
            is_beam_blanked=self.blanked,
        )
        return Frame(data=data, metadata=metadata)

    # -- Microscope surface --------------------------------------------------

    def describe(self) -> InstrumentInfo:
        self._rec("describe")
        return InstrumentInfo(
            vendor="FakeVendor", model="FakeScope", backend="fake", serial_number="SN-42"
        )

    def list_stem_detectors(self) -> list[str]:
        self._rec("list_stem_detectors")
        return list(self.detectors)

    def get_optical_mode(self) -> OpticalMode:
        self._rec("get_optical_mode")
        return self.mode

    def set_optical_mode(self, mode: OpticalMode) -> None:
        self._rec("set_optical_mode", mode)
        self.mode = OpticalMode(mode)

    def get_field_of_view(self) -> float:
        self._rec("get_field_of_view")
        return self.fov

    def set_field_of_view(self, meters: float) -> None:
        self._rec("set_field_of_view", meters)
        self.fov = float(meters)

    def get_defocus(self) -> float:
        self._rec("get_defocus")
        return self.defocus

    def set_defocus(self, meters: float) -> None:
        self._rec("set_defocus", meters)
        self.defocus = float(meters)

    def blank_beam(self) -> None:
        self._rec("blank_beam")
        self.blanked = True

    def unblank_beam(self) -> None:
        self._rec("unblank_beam")
        self.blanked = False

    def is_beam_blanked(self) -> bool:
        self._rec("is_beam_blanked")
        return self.blanked

    def get_stage(self) -> StagePosition:
        self._rec("get_stage")
        return self.stage

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self._rec("move_stage", position, relative)
        if relative:
            base = self.stage
            self.stage = StagePosition(
                x=(base.x or 0.0) + (position.x or 0.0),
                y=(base.y or 0.0) + (position.y or 0.0),
                z=(base.z or 0.0) + (position.z or 0.0),
                alpha=(base.alpha or 0.0) + (position.alpha or 0.0),
                beta=(base.beta or 0.0) + (position.beta or 0.0),
            )
        else:
            self.stage = position.merged_over(self.stage)

    def acquire_stem_frames(self, settings: ScanSettings, detectors) -> list[Frame]:
        self._rec("acquire_stem_frames", tuple(detectors))
        frames = []
        for detector in detectors:
            value = self.frame_values.get(detector, 1)
            data = np.full(_shape_of(settings), value, dtype=np.uint16)
            frames.append(self._frame(detector, data, settings))
        return frames

    def timing_overheads(self) -> TimingOverheads:
        self._rec("timing_overheads")
        return self.overheads

    def snapshot(self) -> StateSnapshot:
        self._rec("snapshot")
        fov_valid = self.mode is OpticalMode.STEM
        return StateSnapshot(
            taken_at=utc_now(),
            optical_mode=self.mode,
            field_of_view_m=self.fov if fov_valid else 0.0,
            defocus_m=self.defocus,
            stage=self.stage,
            is_beam_blanked=self.blanked,
            extra={"fov_valid": fov_valid},
        )

    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        self._rec("restore", allow_mode_switch)
        self.restore_calls.append(allow_mode_switch)
        self.mode = snap.optical_mode
        self.defocus = snap.defocus_m
        if snap.extra.get("fov_valid", True):
            self.fov = snap.field_of_view_m
        self.stage = snap.stage.merged_over(self.stage)
        self.blanked = snap.is_beam_blanked

    def close(self) -> None:
        self._rec("close")
        self.close_calls += 1


class _FakeInner(_FakeScope):
    """Fake AutoScript adapter: set_image makes acquisitions echo the injection."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.injected: list[np.ndarray] = []
        self._current_image: np.ndarray | None = None

    def inject_offline_image(self, data: np.ndarray) -> None:
        self._rec("inject_offline_image", np.array(data))
        self.injected.append(np.array(data))
        self._current_image = np.array(data)

    def acquire_stem_frames(self, settings: ScanSettings, detectors) -> list[Frame]:
        self._rec("acquire_stem_frames", tuple(detectors))
        frames = []
        for detector in detectors:
            if self._current_image is not None:
                data = np.array(self._current_image)
            else:
                data = np.zeros(_shape_of(settings), dtype=np.uint16)
            frames.append(self._frame(detector, data, settings))
        return frames


def _build(
    **inner_kwargs: Any,
) -> tuple[HybridTwinMicroscope, _FakeInner, _FakeScope, _Log]:
    log: _Log = []
    inner = _FakeInner("inner", log, **inner_kwargs)
    twin = _FakeScope("twin", log)
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)
    return hybrid, inner, twin, log


def _entries(log: _Log, method: str) -> list[tuple[Any, ...]]:
    return [entry for entry in log if entry[1] == method]


# -- initial sync -----------------------------------------------------------


def test_initial_sync_applies_inner_snapshot_to_twin() -> None:
    log: _Log = []
    inner = _FakeInner(
        "inner",
        log,
        mode=OpticalMode.STEM,
        fov=3e-6,
        defocus=2.5e-6,
        blanked=True,
        stage=StagePosition(x=1e-6, y=2e-6, z=3e-7, alpha=0.0, beta=0.0),
    )
    twin = _FakeScope("twin", log)
    HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)

    assert twin.mode is OpticalMode.STEM
    assert twin.fov == 3e-6
    assert twin.defocus == 2.5e-6
    assert twin.blanked is True
    assert twin.stage.x == 1e-6
    assert twin.stage.y == 2e-6
    # The stage sync is an absolute move.
    (move,) = [e for e in _entries(log, "move_stage") if e[0] == "twin"]
    assert move[3] is False


def test_initial_sync_in_tem_mode_skips_field_of_view() -> None:
    log: _Log = []
    inner = _FakeInner("inner", log, mode=OpticalMode.TEM, fov=3e-6, defocus=1e-7)
    twin = _FakeScope("twin", log)
    HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)

    assert twin.mode is OpticalMode.TEM
    assert twin.defocus == 1e-7
    assert twin.fov == 2e-6  # untouched: TEM snapshot carries no valid FOV
    assert [e for e in _entries(log, "set_field_of_view") if e[0] == "twin"] == []


# -- writes / reads ---------------------------------------------------------


def test_writes_mirror_to_both_inner_first() -> None:
    hybrid, _inner, _twin, log = _build()
    log.clear()

    hybrid.set_optical_mode(OpticalMode.STEM)
    hybrid.set_field_of_view(1e-6)
    hybrid.set_defocus(5e-7)
    hybrid.blank_beam()
    hybrid.unblank_beam()
    hybrid.move_stage(StagePosition(x=4e-6), relative=False)
    hybrid.move_stage(StagePosition(z=1e-7), relative=True)

    for method, args in [
        ("set_optical_mode", (OpticalMode.STEM,)),
        ("set_field_of_view", (1e-6,)),
        ("set_defocus", (5e-7,)),
        ("blank_beam", ()),
        ("unblank_beam", ()),
    ]:
        assert _entries(log, method) == [
            ("inner", method, *args),
            ("twin", method, *args),
        ], method

    moves = _entries(log, "move_stage")
    assert [(e[0], e[3]) for e in moves] == [
        ("inner", False),
        ("twin", False),
        ("inner", True),
        ("twin", True),
    ]
    assert moves[2][2] == StagePosition(z=1e-7)  # relative offsets pass through


def test_failed_twin_mirror_raises_desync_error() -> None:
    hybrid, inner, twin, _log = _build()

    def _boom(meters: float) -> None:
        raise RuntimeError("twin exploded")

    twin.set_defocus = _boom  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="hybrid mirror desync"):
        hybrid.set_defocus(3e-7)
    assert inner.defocus == 3e-7  # inner (source of truth) had already applied it


def test_reads_delegate_to_inner_only() -> None:
    hybrid, _inner, _twin, log = _build()
    log.clear()

    hybrid.get_optical_mode()
    hybrid.get_field_of_view()
    hybrid.get_defocus()
    hybrid.is_beam_blanked()
    hybrid.get_stage()

    assert log, "reads must be recorded"
    assert all(entry[0] == "inner" for entry in log), log


# -- acquisition ------------------------------------------------------------


def test_acquire_injects_twin_frame_per_detector_in_order() -> None:
    """One render of the raster, then one injection per detector, in order.

    The twin is asked for every detector at once because on that side a scan
    is one stop of the virtual clock and one dose however many detectors read
    it out. set_image is global in the simulator, so what stays per detector
    is the INJECTION, each one immediately before the read-out it belongs to.
    """
    hybrid, inner, _twin, log = _build()
    log.clear()
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)

    frames = hybrid.acquire_stem_frames(settings, ["HAADF", "BF"])

    flow = [
        (e[0], e[1], *e[2:3])
        for e in log
        if e[1] in ("acquire_stem_frames", "inject_offline_image")
    ]
    assert [f[:2] for f in flow] == [
        ("twin", "acquire_stem_frames"),
        ("inner", "inject_offline_image"),
        ("inner", "acquire_stem_frames"),
        ("inner", "inject_offline_image"),
        ("inner", "acquire_stem_frames"),
    ]
    assert flow[0][2] == ("HAADF", "BF")  # one raster, both detectors
    assert flow[2][2] == ("HAADF",)
    assert flow[4][2] == ("BF",)

    # The injected arrays are the twin's frames, per detector.
    assert len(inner.injected) == 2
    assert np.array_equal(inner.injected[0], np.full((32, 32), 11, dtype=np.uint16))
    assert np.array_equal(inner.injected[1], np.full((32, 32), 22, dtype=np.uint16))

    # Returned frames came through the inner (vendor) path, order preserved.
    assert [f.metadata.detector for f in frames] == ["HAADF", "BF"]
    assert np.array_equal(frames[0].data, inner.injected[0])
    assert np.array_equal(frames[1].data, inner.injected[1])


def test_detector_list_is_intersection_in_twin_order() -> None:
    log: _Log = []
    inner = _FakeInner("inner", log, detectors=("DF4", "BF", "HAADF"))
    twin = _FakeScope("twin", log, detectors=("HAADF", "BF"))
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)
    assert hybrid.list_stem_detectors() == ["HAADF", "BF"]


def test_acquire_with_a_region_injects_and_returns_the_crop() -> None:
    """The mirror renders the same sub-rectangle the vendor path is asked for.

    The twin is the physics behind the simulator, so what gets injected must
    be exactly the frame the region scan is supposed to produce — the crop,
    not the whole field.
    """
    hybrid, inner, _twin, log = _build()
    log.clear()
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6, region=region)

    (frame,) = hybrid.acquire_stem_frames(settings, ["HAADF"])

    assert len(inner.injected) == 1
    assert inner.injected[0].shape == (8, 16)
    assert frame.data.shape == (8, 16)
    assert np.array_equal(frame.data, inner.injected[0])


def test_timing_overheads_come_from_the_column_not_the_twin() -> None:
    log: _Log = []
    inner = _FakeInner("inner", log, overheads=TimingOverheads(park_s=2e-3, scan_s=0.3))
    twin = _FakeScope("twin", log)  # zeros: nothing has to move on the twin
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)

    assert hybrid.timing_overheads() == TimingOverheads(park_s=2e-3, scan_s=0.3)


def test_acquire_rejects_detectors_outside_the_intersection() -> None:
    log: _Log = []
    inner = _FakeInner("inner", log, detectors=("DF4", "HAADF"))
    twin = _FakeScope("twin", log, detectors=("HAADF", "BF"))
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)

    assert hybrid.list_stem_detectors() == ["HAADF"]
    with pytest.raises(AdapterError, match="DF4"):  # no twin physics for it
        hybrid.acquire_stem_frames(settings, ["DF4"])
    with pytest.raises(AdapterError, match="BF"):  # simulator does not have it
        hybrid.acquire_stem_frames(settings, ["BF"])
    with pytest.raises(AdapterError):
        hybrid.acquire_stem_frames(settings, [])


# -- state discipline / lifecycle ------------------------------------------


def test_restore_mirrors_to_twin_without_mode_guard() -> None:
    hybrid, inner, twin, log = _build()
    snap = hybrid.snapshot()
    hybrid.set_defocus(9e-7)
    log.clear()

    hybrid.restore(snap)

    assert inner.restore_calls == [False]  # caller's guard passes through
    assert twin.restore_calls == [True]  # the mirror never refuses
    restores = _entries(log, "restore")
    assert [e[0] for e in restores] == ["inner", "twin"]
    assert twin.defocus == snap.defocus_m


def test_failed_twin_restore_raises_desync_error() -> None:
    hybrid, _inner, twin, _log = _build()
    snap = hybrid.snapshot()

    def _boom(s: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        raise RuntimeError("twin exploded")

    twin.restore = _boom  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="hybrid mirror desync"):
        hybrid.restore(snap)


def test_describe_marks_the_hybrid_backend() -> None:
    hybrid, _inner, _twin, _log = _build()
    info = hybrid.describe()
    assert info.vendor == "FakeVendor"
    assert info.model == "FakeScope (hybrid twin)"
    assert info.backend == "autoscript-hybrid"
    assert info.serial_number == "SN-42"


def test_close_closes_both_and_is_idempotent() -> None:
    hybrid, inner, twin, _log = _build()
    hybrid.close()
    hybrid.close()
    assert twin.close_calls == 1
    assert inner.close_calls == 1
    with pytest.raises(AdapterError):
        hybrid.get_defocus()


# -- integration with the real twin ----------------------------------------


def test_real_twin_physics_flows_through_the_inner_path() -> None:
    """With the real TwinMicroscope, the frame echoed by the fake vendor path
    carries actual structure (particles), not a flat field."""
    from autoacem.adapters.twin import TwinMicroscope
    from autoacem.config import TwinBackendConfig

    log: _Log = []
    inner = _FakeInner("inner", log, mode=OpticalMode.STEM, fov=2e-6, defocus=5e-7)
    twin = TwinMicroscope(TwinBackendConfig(seed=0, particle_count=40))
    hybrid = HybridTwinMicroscope(_CONFIG, inner=inner, twin=twin)

    (frame,) = hybrid.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"]
    )
    assert frame.data.shape == (64, 64)
    assert np.array_equal(frame.data, inner.injected[0])
    data = frame.data.astype(np.float64)
    assert data.std() > 0.0
    assert data.mean() > 1.0
    hybrid.close()


# -- the string-control seam (routed to the twin) ---------------------------


def _build_with_real_twin(
    events=None,
    *,
    clock: TwinClockConfig | None = None,
    inner_detectors: tuple[str, ...] = ("HAADF", "BF"),
):
    from autoacem.adapters.twin import TwinMicroscope
    from autoacem.config import TwinBackendConfig

    log: _Log = []
    inner = _FakeInner(
        "inner",
        log,
        detectors=inner_detectors,
        mode=OpticalMode.STEM,
        fov=2e-6,
        defocus=5e-7,
    )
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=0, particle_count=10, clock=clock if clock is not None else TwinClockConfig()
        )
    )
    hybrid = HybridTwinMicroscope(_CONFIG, events, inner=inner, twin=twin)
    return hybrid, inner, twin, log


def test_control_seam_routes_to_the_twin() -> None:
    hybrid, _inner, twin, _log = _build_with_real_twin()
    hybrid.set_control_value("A1.x", 4e-9)
    assert twin.get_control_value("A1.x") == pytest.approx(4e-9)
    assert hybrid.get_control_value("A1.x") == pytest.approx(4e-9)
    hybrid.close()


def test_control_seam_emits_the_audit_event() -> None:
    from autoacem.events import EventBus

    events = EventBus()
    seen = []
    events.subscribe(seen.append)
    hybrid, _inner, _twin, _log = _build_with_real_twin(events)
    hybrid.set_control_value("A1.y", -3e-9)
    commands = [e for e in seen if e.source == "adapter.hybrid" and e.kind == "command"]
    assert commands, "hybrid must emit the audit event (the twin runs silent)"
    assert commands[-1].payload == {
        "name": "set_control_value",
        "control": "A1.y",
        "value": -3e-9,
    }
    hybrid.close()


def test_beam_shift_controls_refuse_when_the_inner_column_has_no_beam_seam() -> None:
    from autoacem.errors import NotSupportedError

    hybrid, _inner, twin, _log = _build_with_real_twin()
    # The pair is the typed beam seam (inner first), never the twin-only
    # corrector route: an inner column without beam positioning says so.
    with pytest.raises(NotSupportedError):
        hybrid.set_control_value("beam_shift.x", 1e-9)
    assert twin.get_beam_shift().x == 0.0  # and the twin was not moved behind its back
    hybrid.close()


def test_c1_control_routes_through_the_mirrored_defocus_writer() -> None:
    hybrid, inner, twin, _log = _build_with_real_twin()
    hybrid.set_control_value("C1", 2e-7)
    # Both columns moved: C1 aliases defocus and must never desync them.
    assert inner.defocus == pytest.approx(2e-7)
    assert twin.get_defocus() == pytest.approx(2e-7)
    assert hybrid.get_control_value("C1") == pytest.approx(2e-7)
    hybrid.close()


def test_one_hybrid_acquisition_charges_the_twin_clock_once() -> None:
    """Three detectors read out one raster, so one raster is what time costs."""
    hybrid, _inner, twin, _log = _build_with_real_twin(
        clock=TwinClockConfig(acquire_overhead_s=0.4),
        inner_detectors=("HAADF", "DF-S", "BF-S"),
    )
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)

    frames = hybrid.acquire_stem_frames(settings, ["HAADF", "DF-S", "BF-S"])

    one_raster = 32 * 32 * 1e-6 + 0.4
    assert twin.twin_time_s == pytest.approx(one_raster)
    # Every frame of that raster carries the moment it began — the twin's
    # clock reaches the record on this backend too, beside the corrector.
    assert [frame.metadata.extra["twin_time_s"] for frame in frames] == [0.0, 0.0, 0.0]
    hybrid.close()


def test_the_hybrid_snapshot_carries_the_twin_clock() -> None:
    hybrid, _inner, twin, _log = _build_with_real_twin(
        clock=TwinClockConfig(acquire_overhead_s=0.4)
    )
    hybrid.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    snap = hybrid.snapshot()
    assert snap.extra["fov_valid"] is True  # inner extra survives the merge
    assert snap.extra["twin_time_s"] == pytest.approx(twin.twin_time_s)
    assert snap.extra["twin_time_s"] > 0.0
    hybrid.close()


def test_snapshot_merges_twin_corrector_state() -> None:
    hybrid, _inner, _twin, _log = _build_with_real_twin()
    hybrid.set_control_value("A1.x", 7e-9)
    snap = hybrid.snapshot()
    assert snap.extra["fov_valid"] is True  # inner extra survives the merge
    assert snap.extra["aberrations"]["A1.x"] == pytest.approx(7e-9)
    hybrid.close()


def test_restore_reapplies_corrector_state_to_the_twin() -> None:
    hybrid, _inner, twin, _log = _build_with_real_twin()
    hybrid.set_control_value("A1.x", 7e-9)
    snap = hybrid.snapshot()
    hybrid.set_control_value("A1.x", 90e-9)  # walk off, then restore
    hybrid.restore(snap)
    assert twin.get_control_value("A1.x") == pytest.approx(7e-9)
    hybrid.close()


def test_control_seam_audit_reports_the_applied_value_on_clamp() -> None:
    from autoacem.events import EventBus

    events = EventBus()
    seen = []
    events.subscribe(seen.append)
    hybrid, _inner, twin, _log = _build_with_real_twin(events)
    hybrid.set_control_value("beam_tilt.x", 0.1)  # twin clamps at +/-50 mrad
    assert twin.get_control_value("beam_tilt.x") == pytest.approx(50e-3)
    (command,) = [e for e in seen if e.source == "adapter.hybrid"]
    # The audit stream records what the column holds; the request rides along.
    assert command.payload["value"] == pytest.approx(50e-3)
    assert command.payload["requested"] == pytest.approx(0.1)
    hybrid.close()


def test_refresh_state_realigns_the_twin_to_the_column() -> None:
    hybrid, inner, twin, _log = _build_with_real_twin()
    # Someone operates the column outside this session: only the inner
    # (AutoScript) side knows. The twin is now lying.
    inner.defocus = 3e-6
    inner.stage = StagePosition(x=1e-6, y=0.0, z=0.0, alpha=0.0, beta=0.0)
    assert twin.get_defocus() != pytest.approx(3e-6)

    hybrid.refresh_state()  # the dock's "Sync from column" seam
    assert twin.get_defocus() == pytest.approx(3e-6)
    assert twin.get_stage().x == pytest.approx(1e-6)
    hybrid.close()


def test_a_resync_spends_no_instrument_time() -> None:
    """``refresh_state`` copies a state the column is already in.

    Nothing moves and nothing settles, so charging the twin's virtual clock a
    settle per mirrored write would invent seconds that never passed — and a
    drifted frame taken after a sync would be drifted by them. The writes run
    under ``TwinMicroscope.hold_clock``.
    """
    clock = TwinClockConfig(stage_settle_s=2.0, optics_settle_s=0.5)
    hybrid, inner, twin, _log = _build_with_real_twin(clock=clock)
    assert twin.twin_time_s == 0.0  # the sync at construction spent nothing either

    hybrid.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"])
    spent = twin.twin_time_s
    assert spent > 0.0

    inner.defocus = 3e-6
    inner.stage = StagePosition(x=1e-6, y=0.0, z=0.0, alpha=0.0, beta=0.0)
    hybrid.refresh_state()
    assert twin.get_defocus() == pytest.approx(3e-6)  # the sync really happened
    assert twin.twin_time_s == spent  # and it cost nothing
    hybrid.close()


def test_the_hybrid_config_carries_the_clock_into_the_twin_it_builds() -> None:
    """A production hybrid builds its own twin, so its config must reach it.

    ``clock``, ``noise``, ``cameras`` and ``max_4d_bytes`` are pass-through
    fields for exactly that reason: without them the injected twin always ran
    the zero-overhead clock and no noise, whatever the site file said.
    """
    log: _Log = []
    inner = _FakeInner("inner", log, mode=OpticalMode.STEM, fov=2e-6, defocus=5e-7)
    hybrid = HybridTwinMicroscope(
        HybridBackendConfig(host="unused", clock=TwinClockConfig(acquire_overhead_s=0.25)),
        inner=inner,
    )
    try:
        settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
        (first,) = hybrid.acquire_stem_frames(settings, ["HAADF"])
        (second,) = hybrid.acquire_stem_frames(settings, ["HAADF"])
        spent = second.metadata.extra["twin_time_s"] - first.metadata.extra["twin_time_s"]
        assert spent == pytest.approx(16 * 16 * 1e-6 + 0.25)
    finally:
        hybrid.close()


def test_the_hybrid_config_carries_the_illumination_into_the_twin_it_builds() -> None:
    """The fifth pass-through, and the one nobody would notice going missing.

    ``TwinBackendConfig`` — and this config — take pydantic's default
    ``extra="ignore"``, so a site file writing ``illumination:`` under
    ``kind: autoscript-hybrid`` would be DROPPED WITHOUT A WORD and the
    hybrid's diffraction plane would stay perfectly coherent whatever the file
    asked for. That silence is exactly why ``clock``, ``noise``, ``cameras``
    and ``max_4d_bytes`` are declared here, so the same reasoning declares the
    fifth — and the one-source rule the twin enforces is enforced here too,
    out of ``load_config`` rather than beside a live vendor session.
    """
    illumination = IlluminationSpread(source_fwhm_m=1e-10, points=17)
    config = HybridBackendConfig(host="unused", illumination=illumination)
    assert config.illumination == illumination  # not silently dropped
    log: _Log = []
    inner = _FakeInner("inner", log, mode=OpticalMode.STEM, fov=2e-6, defocus=5e-7)
    hybrid = HybridTwinMicroscope(config, inner=inner)
    try:
        # The twin the hybrid built for itself, not one a test handed it.
        assert hybrid._twin._config.illumination == illumination
    finally:
        hybrid.close()
    with pytest.raises(ValueError, match="noise.source_fwhm_m.*illumination.source_fwhm_m"):
        HybridBackendConfig(
            host="unused",
            noise=TwinNoiseConfig(source_fwhm_m=2e-10),
            illumination=illumination,
        )


def test_the_hybrid_config_carries_the_beam_tilt_headroom_into_the_renderer() -> None:
    """The sixth pass-through, and the argument for it is the fifth's word for
    word: the AutoScript side has no opinion on how far a tilt moves the lit
    aperture, because the beam set that moves is the injected twin's.

    Asserted on a FRAME and not on the config, because the field has to reach
    the renderer's beam set and not merely the model: at the default the
    aperture cannot move and the whole tilt stays in ``chi``; with headroom the
    disc walks by the quantised tilt. Measured on the shipped 8 x 5
    at f = 1 (quantum 1.6518 / 1.5259 mrad, the crystal's own frame at this
    seed's rotation): a 15 mrad request lands the aperture at
    (14.570, -0.179) mrad — 14.571 of magnitude, 0.466 of residual, under half
    a quantum. One direct-multislice EMPAD exposure per state, 0.07 s each.
    """
    settings = DiffractionSettings(camera="EMPAD", exposure_s=1e-4)

    def _aperture(headroom: float) -> tuple[float, float, float]:
        config = HybridBackendConfig(
            host="unused", physics="wave", sample="mos2", seed=42, beam_tilt_headroom_rad=headroom
        )
        assert config.beam_tilt_headroom_rad == headroom  # not silently dropped
        hybrid = HybridTwinMicroscope(config, inner=TwinMicroscope(TwinBackendConfig(seed=1)))
        try:
            # The twin the hybrid built for itself, not one a test handed it.
            assert hybrid._twin._config.beam_tilt_headroom_rad == headroom
            hybrid.set_control_value("beam_tilt.x", 15e-3)
            # The tilt's split into quanta is the twin's truth (DESIGN §3.42).
            extra = hybrid._twin.frame_truth(hybrid.acquire_diffraction(settings))
        finally:
            hybrid.close()
        return (
            float(np.hypot(*extra["beam_tilt_aperture_rad"])),
            float(np.hypot(*extra["beam_tilt_residual_rad"])),
            float(np.hypot(*extra["beam_tilt_quantum_rad"])),
        )

    still, phase_only, quantum = _aperture(0.0)
    assert still == 0.0  # the default cannot move the disc, and does not
    assert phase_only == pytest.approx(15e-3)
    moved, residual, _ = _aperture(0.020)
    # measured 14.571 mrad of aperture and 0.466 of residual against a
    # 2.249 mrad quantum: half a quantum is 1.125 mrad, 2.4x the residual
    assert moved == pytest.approx(15e-3, abs=quantum)
    assert residual <= quantum / 2 + 1e-15
    assert moved > 10e-3  # 14.6x the 0 the unforwarded field would have left


def test_the_segment_roster_is_the_intersection_and_frames_forward() -> None:
    """A segment exists on the hybrid only where BOTH sides have it."""

    class _InnerTwin(TwinMicroscope):
        """A wave twin standing in for the simulator's offline-image path."""

        def inject_offline_image(self, data: Any) -> None:
            self.injected = data

    def _wave(seed: int) -> TwinBackendConfig:
        return TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=seed,
            supercell=(2, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            smatrix_interpolation=2,
        )

    inner = _InnerTwin(_wave(1))
    twin = TwinMicroscope(_wave(2))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=twin)
    try:
        hybrid.set_field_of_view(1e-9)
        assert hybrid.list_stem_detectors() == ["HAADF", "BF-S", "DF-S"]
        assert len(hybrid.list_stem_segments()) == 17
        settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
        frames = hybrid.acquire_stem_frames(settings, ["BF-S/Inner1", "HAADF"])
        assert [f.metadata.detector for f in frames] == ["BF-S/Inner1", "HAADF"]
        assert frames[0].metadata.extra["source"] == "hybrid"
        assert frames[0].metadata.collection_angles_rad == pytest.approx((0.0, 5e-3))
        # The two keys EVERY backend's segment dict carries (ABC
        # acquire_stem_frames), so analysis can group hybrid frames by their
        # detector without knowing which side drew them. The hybrid's
        # simulator half is a twin, so more rides along; the contract is the
        # common subset, and that is what is asserted.
        segment = frames[0].metadata.extra["segment"]
        assert {"detector", "segment"} <= set(segment)
        assert (segment["detector"], segment["segment"]) == ("BF-S", "Inner1")
        assert "segment" not in frames[1].metadata.extra  # a whole detector has none
        with pytest.raises(AdapterError, match="BF-S/Middle1"):
            hybrid.acquire_stem_frames(settings, ["BF-S/Middle1"])
    finally:
        hybrid.close()


def test_a_simulator_without_segments_leaves_the_hybrid_without_them() -> None:
    log: list[tuple] = []
    # Whole detectors intersect completely; segments do not intersect at all,
    # because this simulator inherits the ABC's empty default.
    inner = _FakeInner("inner", log, detectors=("HAADF", "BF-S", "DF-S"))
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave", sample="mos2", supercell=(2, 2), smatrix_interpolation=2, seed=4
        )
    )
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fakes"), inner=inner, twin=twin)
    try:
        assert twin.list_stem_segments()  # the twin has them
        assert hybrid.list_stem_segments() == []  # the intersection does not
        with pytest.raises(AdapterError, match="BF-S/Inner1"):
            hybrid.acquire_stem_frames(
                ScanSettings(size_px=16, dwell_time_s=1e-6), ["BF-S/Inner1"]
            )
    finally:
        hybrid.close()
