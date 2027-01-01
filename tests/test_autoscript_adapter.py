"""AutoScript adapter unit tests — CI-safe, driven by an injected fake client.

The fake mirrors exactly the slice of the AutoScript 1.18 object tree the
adapter touches; no vendor package is required. When the vendor package
happens to be installed, the same tests also exercise the real
``structures.StagePosition`` (the adapter builds it lazily for stage moves).
"""

from __future__ import annotations

from enum import Enum
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.config import AutoScriptBackendConfig
from autoacem.errors import AdapterError, NotSupportedError, SafetyError
from autoacem.events import Event, EventBus
from autoacem.instrument.types import (
    BeamShift,
    OpticalMode,
    ScanRegion,
    ScanSettings,
    StagePosition,
    TimingOverheads,
)

# -- fake AutoScript client -------------------------------------------------


class FakeBlanker:
    def __init__(self) -> None:
        self.is_beam_blanked = False

    def blank(self) -> None:
        self.is_beam_blanked = True

    def unblank(self) -> None:
        self.is_beam_blanked = False


class FakeOptics:
    """Mirrors the AutoScript 1.18 optics tree: no ``defocus`` shorthand —
    focusing splits into ``focusing.tem`` and ``focusing.stem.intensity/objective``."""

    def __init__(self) -> None:
        self.optical_mode = "Stem"
        self.scan_field_of_view = 2e-6
        self.scan_rotation = 0.0
        self.focusing = SimpleNamespace(
            tem=SimpleNamespace(defocus=5e-7),
            stem=SimpleNamespace(
                # Mirrors a real column: objective carries
                # the operator's defocus, intensity stays parked at its 0.0
                # reference and is neither read on the hot path nor written.
                intensity=SimpleNamespace(defocus=0.0),
                objective=SimpleNamespace(defocus=1e-6),
            ),
        )
        self.blanker = FakeBlanker()
        # Pre-specimen deflectors; nonzero so read-modify-write is visible.
        self.deflectors = SimpleNamespace(
            beam_shift=SimpleNamespace(x=2e-7, y=-1e-7)
        )
        self._paused = SimpleNamespace(x=0.5, y=0.5)
        self.paused_writes: list[tuple[float, float]] = []

    @property
    def paused_scan_beam_position(self) -> SimpleNamespace:
        """Written as a pair, read back as a point with ``.x`` and ``.y``."""
        return self._paused

    @paused_scan_beam_position.setter
    def paused_scan_beam_position(self, value: tuple[float, float]) -> None:
        self.paused_writes.append(tuple(value))
        self._paused = SimpleNamespace(x=float(value[0]), y=float(value[1]))


class FakeStage:
    """Records every move; positions merge non-None axes like a CompuStage."""

    def __init__(self) -> None:
        self.axes: dict[str, float | None] = {
            "x": 1e-6,
            "y": -2e-6,
            "z": 3e-7,
            "a": 0.01,
            "b": 0.02,
        }
        self.moves: list[tuple[str, dict[str, float]]] = []

    @property
    def position(self) -> SimpleNamespace:
        return SimpleNamespace(**self.axes)

    @staticmethod
    def _requested(vendor_pos: Any) -> dict[str, float]:
        return {
            axis: getattr(vendor_pos, axis)
            for axis in ("x", "y", "z", "a", "b")
            if getattr(vendor_pos, axis, None) is not None
        }

    def absolute_move(self, vendor_pos: Any) -> None:
        requested = self._requested(vendor_pos)
        self.moves.append(("absolute", requested))
        self.axes.update(requested)

    def relative_move(self, vendor_pos: Any) -> None:
        requested = self._requested(vendor_pos)
        self.moves.append(("relative", requested))
        for axis, delta in requested.items():
            self.axes[axis] += delta  # type: ignore[operator]


def _image_of(data: np.ndarray, pixel_size: float | None) -> SimpleNamespace:
    if pixel_size is None:
        metadata = SimpleNamespace(binary_result=SimpleNamespace())  # no pixel_size branch
    else:
        metadata = SimpleNamespace(
            binary_result=SimpleNamespace(
                pixel_size=SimpleNamespace(x=pixel_size, y=pixel_size)
            )
        )
    return SimpleNamespace(data=data, metadata=metadata)


def _fake_image(size_px: int, pixel_size: float | None, fill: int) -> SimpleNamespace:
    return _image_of(np.full((size_px, size_px), fill, dtype=np.uint16), pixel_size)


class FakeAcquisition:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int, float]] = []
        self.segment_calls: list[tuple[list[str], int, float]] = []
        self.advanced: list[Any] = []
        self.pixel_size: float | None = 4e-9
        self.detectors: Any = None
        #: Detector names whose segment acquisition raises (after the side
        #: effects), so a restore can be watched through a vendor failure.
        self.segment_failures: set[str] = set()

    def acquire_stem_images(
        self, detectors: list[str], size: int, dwell: float
    ) -> list[SimpleNamespace]:
        """The whole-detector scan — which INSERTS a retracted detector here too.

        That side effect is known for the *segment* call only, which is exactly
        why the fake takes the stricter reading: a scan plausibly needs the
        metal in the beam whichever entry point asked for it, and an adapter that only works if
        the answer is "no" would be found out on the column rather than here.
        """
        self.calls.append((list(detectors), size, dwell))
        if self.detectors is not None:
            for name in detectors:
                if name in self.detectors.scanning_detectors:
                    self.detectors.proxy(name).insert()
        return [_fake_image(size, self.pixel_size, fill=i + 1) for i in range(len(detectors))]

    def acquire_stem_images_advanced(self, settings: Any) -> list[SimpleNamespace]:
        """The sub-rectangle call: hand back the crop the region asks for.

        Every pixel carries the *vendor* row it was scanned at, so a test can
        see both which part of the field the crop came from and which way up
        the adapter delivers it (the column scans north-up).
        """
        self.advanced.append(settings)
        rect = settings.region.rectangle
        size = int(settings.size)
        top = max(0, min(round(rect.top * size), size - 1))
        left = max(0, min(round(rect.left * size), size - 1))
        rows = max(top + 1, min(round((rect.top + rect.height) * size), size)) - top
        cols = max(left + 1, min(round((rect.left + rect.width) * size), size)) - left
        images = []
        for index in range(len(settings.detector_types)):
            column = np.arange(top, top + rows, dtype=np.uint16) + index * 1000
            images.append(_image_of(np.repeat(column[:, None], cols, axis=1), self.pixel_size))
        return images

    def acquire_stem_segment_images(
        self, segments: list[Any], size: int, dwell: float
    ) -> list[SimpleNamespace]:
        """One scan, one image per handle, returned in CANONICAL order.

        A call with the whole ``get_segments()`` list cannot distinguish
        "the order you asked in" from "the detector's own order". This fake takes the stricter of the two — it
        sorts the handles it was given back into the detector's own order —
        so a caller that relies on positional pairing without sending a
        canonically ordered subset is caught here rather than on the column.

        Two side effects of a real call:
        the server INSERTS a retracted detector to acquire and leaves it
        inserted, and the blanker read False afterwards where it had read
        True before. Both are reproduced here so the restore has something
        to restore, and both happen BEFORE a requested failure raises.
        """
        self.segment_calls.append(([s.name for s in segments], size, dwell))
        detector_name = segments[0].detector_name
        if self.detectors is not None:
            self.detectors.proxy(detector_name).insert()
            self.detectors._blanker.unblank()
        if detector_name in self.segment_failures:
            raise RuntimeError(f"scan of {detector_name} failed")
        if self.detectors is not None:
            canonical = [s.name for s in self.detectors.proxy(detector_name).get_segments()]
            asked = {s.name for s in segments}
            segments = [s for s in segments if s.name in asked]
            segments.sort(key=lambda s: canonical.index(s.name))
        # The fill is the segment's position in the RETURNED list, so a test
        # can see which image was paired with which name.
        return [
            _fake_image(size, self.pixel_size, fill=100 + index)
            for index, _segment in enumerate(segments)
        ]


class FakeInsertionState(str, Enum):
    """A ``(str, Enum)`` insertion state, as AutoScript spells its enums.

    ``str(FakeInsertionState.RETRACTED)`` is ``'FakeInsertionState.RETRACTED'``,
    not ``'Retracted'`` — which is exactly the shape that makes a naive
    ``str(state) == "Retracted"`` skip a retract and leave a detector in the
    column.
    """

    RETRACTED = "Retracted"
    INSERTED = "Inserted"


class FakeSegment:
    """One ``DetectorSegment`` handle: a name, its detector, nothing else read."""

    def __init__(self, detector_name: str, name: str) -> None:
        self.detector_name = detector_name
        self.name = name
        self.is_enabled = False
        self.gain = 0.0
        self.offset = 0.0


class FakeScanningDetector:
    """The ``ScanningDetector`` proxy, as ``get_scanning_detector`` returns it.

    Mirrors what a real column answers: BF-S and
    DF-S enumerate Inner1..4 and Outer1..4, HAADF enumerates Single, all of
    them start Retracted, and an acquisition inserts the detector.
    """

    def __init__(
        self,
        name: str,
        segment_names: list[str],
        *,
        state_type: Any = str,
        log: list[tuple[str, str]] | None = None,
    ) -> None:
        self.name = name
        self._state_type = state_type
        self.insertion_state: Any = state_type("Retracted")
        self._segments = [FakeSegment(name, s) for s in segment_names]
        # The whole detector's gain and offset.
        self.gain = 33.0068
        self.offset = -1.32
        self.inserts = 0
        self.retracts = 0
        #: Set to make ``retract()`` refuse, as a detector stuck on its way
        #: out of the column would.
        self.retract_raises = False
        # Shared with every other proxy, so a test can assert the ORDER the
        # adapter changed and put back the column's detectors.
        self.log = [] if log is None else log

    def get_segments(self) -> list[FakeSegment]:
        return list(self._segments)

    def insert(self) -> None:
        self.inserts += 1
        self.insertion_state = self._state_type("Inserted")
        self.log.append((self.name, "insert"))

    def retract(self) -> None:
        if self.retract_raises:
            raise RuntimeError(f"{self.name} will not retract")
        self.retracts += 1
        self.insertion_state = self._state_type("Retracted")
        self.log.append((self.name, "retract"))


class FakeDetectors:
    def __init__(self, blanker: FakeBlanker, *, state_type: Any = str) -> None:
        self.scanning_detectors = ["BF-S", "DF-S", "HAADF"]
        quadrants = [f"{ring}{i}" for ring in ("Inner", "Outer") for i in range(1, 5)]
        self.log: list[tuple[str, str]] = []
        self._proxies = {
            name: FakeScanningDetector(
                name, segments, state_type=state_type, log=self.log
            )
            for name, segments in (
                ("BF-S", quadrants),
                ("DF-S", quadrants),
                ("HAADF", ["Single"]),
            )
        }
        self._blanker = blanker
        self.lookups: list[str] = []

    def get_scanning_detector(self, name: str) -> FakeScanningDetector:
        self.lookups.append(name)
        if name not in self._proxies:
            raise KeyError(name)
        return self._proxies[name]

    def proxy(self, name: str) -> FakeScanningDetector:
        return self._proxies[name]


class FakeClient:
    def __init__(self, *, state_type: Any = str) -> None:
        self.optics = FakeOptics()
        self.specimen = SimpleNamespace(stage=FakeStage())
        self.detectors = FakeDetectors(self.optics.blanker, state_type=state_type)
        self.acquisition = FakeAcquisition()
        self.acquisition.detectors = self.detectors
        self.service = SimpleNamespace(
            system=SimpleNamespace(name="Spectra Ultra (sim)", serial_number="0042")
        )
        self.disconnect_calls = 0

    def disconnect(self) -> None:
        self.disconnect_calls += 1


def _adapter(
    events: EventBus | None = None,
    **cfg: object,
) -> tuple[AutoScriptMicroscope, FakeClient]:
    fake = FakeClient()
    scope = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake-host", **cfg),
        events=events,
        client_factory=lambda: fake,
    )
    return scope, fake


# -- identity ---------------------------------------------------------------


def test_describe_maps_service_system() -> None:
    scope, _ = _adapter()
    info = scope.describe()
    assert info.vendor == "Thermo Fisher Scientific"
    assert info.model == "Spectra Ultra (sim)"
    assert info.backend == "autoscript"
    assert info.serial_number == "0042"


def test_list_stem_detectors() -> None:
    scope, _ = _adapter()
    assert scope.list_stem_detectors() == ["BF-S", "DF-S", "HAADF"]


# -- optical mode -----------------------------------------------------------


@pytest.mark.parametrize("raw", ["Stem", "STEM", "stem"])
def test_mode_read_maps_stem_case_insensitively(raw: str) -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = raw
    assert scope.get_optical_mode() is OpticalMode.STEM


@pytest.mark.parametrize("raw", ["Tem", "TEM", "tem"])
def test_mode_read_maps_tem_case_insensitively(raw: str) -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = raw
    assert scope.get_optical_mode() is OpticalMode.TEM


def test_mode_read_rejects_unknown_value() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Diffraction"
    with pytest.raises(AdapterError):
        scope.get_optical_mode()


def test_set_optical_mode_writes_vendor_spelling() -> None:
    scope, fake = _adapter()
    scope.set_optical_mode(OpticalMode.TEM)
    assert fake.optics.optical_mode == "Tem"
    scope.set_optical_mode(OpticalMode.STEM)
    assert fake.optics.optical_mode == "Stem"


# -- optics -----------------------------------------------------------------


def test_fov_get_set() -> None:
    scope, fake = _adapter()
    assert scope.get_field_of_view() == pytest.approx(2e-6)
    scope.set_field_of_view(5e-7)
    assert fake.optics.scan_field_of_view == pytest.approx(5e-7)
    assert scope.get_field_of_view() == pytest.approx(5e-7)


def test_fov_refused_in_tem_mode() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Tem"
    with pytest.raises(AdapterError, match="STEM"):
        scope.get_field_of_view()
    with pytest.raises(AdapterError, match="STEM"):
        scope.set_field_of_view(1e-6)
    assert fake.optics.scan_field_of_view == pytest.approx(2e-6)  # untouched


def test_defocus_get_set_routes_to_stem_objective_channel() -> None:
    """STEM defocus is the objective channel — the one the operator's knob moves.

    Driving intensity instead would move focus by a knob that does not appear on the console, so the
    operator could not see the state we left behind.
    """
    scope, fake = _adapter()
    assert scope.get_defocus() == pytest.approx(1e-6)
    scope.set_defocus(-2e-7)
    assert fake.optics.focusing.stem.objective.defocus == pytest.approx(-2e-7)
    assert fake.optics.focusing.stem.intensity.defocus == pytest.approx(0.0)  # never touched
    assert fake.optics.focusing.tem.defocus == pytest.approx(5e-7)  # untouched
    assert scope.get_defocus() == pytest.approx(-2e-7)


def test_defocus_get_set_routes_to_tem_channel_in_tem_mode() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Tem"
    assert scope.get_defocus() == pytest.approx(5e-7)
    # The TEM focus is a TEM-surface write: it waits for `tem_controls: on`.
    with pytest.raises(NotSupportedError, match="tem_controls: off"):
        scope.set_defocus(8e-9)
    assert fake.optics.focusing.tem.defocus == pytest.approx(5e-7)
    scope, fake = _adapter(tem_controls="on")
    fake.optics.optical_mode = "Tem"
    scope.set_defocus(8e-9)
    assert fake.optics.focusing.tem.defocus == pytest.approx(8e-9)
    assert fake.optics.focusing.stem.objective.defocus == pytest.approx(1e-6)  # untouched
    assert scope.get_defocus() == pytest.approx(8e-9)


def test_refresh_state_warns_when_intensity_defocus_is_not_parked() -> None:
    """Cover the one case reporting only `objective` would get wrong.

    We never write intensity and never read it on the hot path, which is
    correct while it sits at its 0.0 reference. If another client parks it
    elsewhere our defocus is offset by that amount, so `refresh_state` — the
    "someone else may have touched the column" seam — says so.
    """
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    scope, fake = _adapter(events=bus)

    events.clear()
    scope.refresh_state()
    assert [e for e in events if "intensity" in e.payload.get("name", "")] == []

    fake.optics.focusing.stem.intensity.defocus = 4e-8
    events.clear()
    scope.refresh_state()
    warnings = [e for e in events if e.payload.get("name") == "intensity_defocus_not_parked"]
    assert len(warnings) == 1
    assert warnings[0].payload["intensity_defocus_m"] == pytest.approx(4e-8)


def test_refresh_state_intensity_probe_never_breaks_a_resync() -> None:
    """A failed advisory probe must not fail the resync it rode along with."""
    scope, fake = _adapter()

    class _Exploding:
        @property
        def defocus(self) -> float:
            raise RuntimeError("vendor blew up")

    fake.optics.focusing.stem.intensity = _Exploding()
    scope.refresh_state()  # must not raise
    assert scope.get_defocus() == pytest.approx(1e-6)


def test_state_changing_commands_emit_events() -> None:
    bus = EventBus()
    events: list[Event] = []
    bus.subscribe(events.append)
    scope, _ = _adapter(events=bus)
    events.clear()
    scope.set_defocus(2e-6)
    scope.set_field_of_view(1e-6)
    scope.blank_beam()
    scope.unblank_beam()
    scope.move_stage(StagePosition(x=1e-6))
    scope.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    commands = [e for e in events if e.kind == "command"]
    assert [e.payload["name"] for e in commands] == [
        "set_defocus",
        "set_field_of_view",
        "blank_beam",
        "unblank_beam",
        "move_stage",
        "acquire_stem_frames",
    ]
    assert all(e.source == "adapter.autoscript" for e in commands)


# -- deflectors / beam shift: the typed seam spelled as strings ---------------


def test_beam_shift_controls_read_the_deflector_point() -> None:
    scope, _fake = _adapter(beam_control="beam_shift")
    assert scope.get_control_value("beam_shift.x") == pytest.approx(2e-7)
    assert scope.get_control_value("beam_shift.y") == pytest.approx(-1e-7)
    assert scope.get_beam_shift() == BeamShift(x=2e-7, y=-1e-7)


def test_beam_shift_write_is_read_modify_write_of_the_point() -> None:
    scope, fake = _adapter(beam_control="beam_shift")
    scope.set_control_value("beam_shift.x", 5e-7)
    written = fake.optics.deflectors.beam_shift
    assert written.x == pytest.approx(5e-7)
    assert written.y == pytest.approx(-1e-7)  # the other component rides along
    scope.set_control_value("beam_shift.y", 3e-7)
    written = fake.optics.deflectors.beam_shift
    assert written.x == pytest.approx(5e-7)
    assert written.y == pytest.approx(3e-7)


def test_beam_shift_controls_are_gated_like_the_typed_seam() -> None:
    scope, fake = _adapter()  # beam_control: off, the shipped default
    with pytest.raises(NotSupportedError, match="beam_control"):
        scope.get_control_value("beam_shift.x")
    with pytest.raises(NotSupportedError, match="beam_control"):
        scope.set_control_value("beam_shift.y", 1e-7)
    assert fake.optics.deflectors.beam_shift.y == pytest.approx(-1e-7)  # untouched


def test_corrector_controls_are_not_this_backends() -> None:
    scope, _fake = _adapter(beam_control="beam_shift")
    with pytest.raises(NotSupportedError):
        scope.get_control_value("A1.x")
    with pytest.raises(NotSupportedError):
        scope.set_control_value("beam_tilt.x", 1e-3)


def test_beam_shift_failure_names_the_unverified_vendor_path() -> None:
    # The 1.18 deflector path is unverified; when the client spells it
    # differently the failure must say exactly which path died.
    scope, fake = _adapter(beam_control="beam_shift")
    del fake.optics.deflectors
    with pytest.raises(AdapterError, match="optics.deflectors.beam_shift"):
        scope.get_control_value("beam_shift.x")


def test_park_and_unpark_write_the_point_and_put_it_back() -> None:
    scope, fake = _adapter(beam_control="beam_shift")
    scope.park_beam(BeamShift(x=3e-6, y=-2e-6), dwell_s=0.0)
    written = fake.optics.deflectors.beam_shift
    assert written.x == pytest.approx(3e-6)
    assert written.y == pytest.approx(-2e-6)
    assert scope.is_beam_parked()
    scope.unpark_beam()
    written = fake.optics.deflectors.beam_shift
    assert written.x == pytest.approx(2e-7)  # where the episode began
    assert written.y == pytest.approx(-1e-7)


def test_park_beam_refused_while_the_server_holds_the_scan_generator() -> None:
    scope, fake = _adapter(beam_control="beam_shift")
    holder = SimpleNamespace(stop_acquisition=lambda: None)
    fake.acquisition.continuous_stem_acquisitions = [holder]
    with pytest.raises(AdapterError, match="scan generator"):
        scope.park_beam(BeamShift(x=1e-6, y=0.0), dwell_s=0.0)
    fake.acquisition.continuous_stem_acquisitions = []
    scope.park_beam(BeamShift(x=1e-6, y=0.0), dwell_s=0.0)
    assert fake.optics.deflectors.beam_shift.x == pytest.approx(1e-6)
    scope.unpark_beam()


# -- beam -------------------------------------------------------------------


def test_blank_unblank_via_blanker() -> None:
    scope, fake = _adapter()
    assert scope.is_beam_blanked() is False
    scope.blank_beam()
    assert fake.optics.blanker.is_beam_blanked is True
    assert scope.is_beam_blanked() is True
    scope.unblank_beam()
    assert scope.is_beam_blanked() is False


# -- stage ------------------------------------------------------------------


def test_get_stage_maps_tilt_axes() -> None:
    scope, _ = _adapter()
    stage = scope.get_stage()
    assert stage.x == pytest.approx(1e-6)
    assert stage.y == pytest.approx(-2e-6)
    assert stage.z == pytest.approx(3e-7)
    assert stage.alpha == pytest.approx(0.01)
    assert stage.beta == pytest.approx(0.02)


def test_get_stage_single_tilt_beta_is_none() -> None:
    scope, fake = _adapter()
    fake.specimen.stage.axes["b"] = None
    assert scope.get_stage().beta is None


def test_move_stage_absolute_sends_only_requested_axes() -> None:
    scope, fake = _adapter()
    scope.move_stage(StagePosition(x=5e-6, alpha=0.05))
    kind, requested = fake.specimen.stage.moves[-1]
    assert kind == "absolute"
    assert requested == {"x": pytest.approx(5e-6), "a": pytest.approx(0.05)}
    # None axes untouched on the instrument
    assert fake.specimen.stage.axes["y"] == pytest.approx(-2e-6)
    assert fake.specimen.stage.axes["z"] == pytest.approx(3e-7)
    assert fake.specimen.stage.axes["b"] == pytest.approx(0.02)


def test_move_stage_relative_offsets_only_requested_axes() -> None:
    scope, fake = _adapter()
    scope.move_stage(StagePosition(z=-1e-7, beta=0.005), relative=True)
    kind, requested = fake.specimen.stage.moves[-1]
    assert kind == "relative"
    assert requested == {"z": pytest.approx(-1e-7), "b": pytest.approx(0.005)}
    assert fake.specimen.stage.axes["z"] == pytest.approx(2e-7)
    assert fake.specimen.stage.axes["b"] == pytest.approx(0.025)
    assert fake.specimen.stage.axes["x"] == pytest.approx(1e-6)  # untouched


def test_move_stage_with_no_axes_moves_nothing() -> None:
    scope, fake = _adapter()
    scope.move_stage(StagePosition())
    assert fake.specimen.stage.moves == []


# -- acquisition ------------------------------------------------------------


def test_acquire_frames_order_data_and_metadata() -> None:
    scope, fake = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=2e-6)
    frames = scope.acquire_stem_frames(settings, ["HAADF", "BF-S"])
    assert fake.acquisition.calls == [(["HAADF", "BF-S"], 64, 2e-6)]
    assert len(frames) == 2
    haadf, bfs = frames
    assert haadf.metadata.detector == "HAADF"
    assert bfs.metadata.detector == "BF-S"
    assert haadf.data.shape == (64, 64)
    assert haadf.data.dtype == np.uint16
    assert int(haadf.data[0, 0]) == 1  # order preserved: first image first
    assert int(bfs.data[0, 0]) == 2
    for frame in frames:
        md = frame.metadata
        assert md.optical_mode is OpticalMode.STEM
        assert md.field_of_view_m == pytest.approx(2e-6)
        assert md.pixel_size_m == pytest.approx(4e-9)  # from binary_result.pixel_size.x
        assert md.defocus_m == pytest.approx(1e-6)
        assert md.dwell_time_s == pytest.approx(2e-6)
        assert md.stage.x == pytest.approx(1e-6)
        assert md.stage.alpha == pytest.approx(0.01)
        assert md.is_beam_blanked is False
        assert md.scan_rotation_rad == 0.0  # live optics.scan_rotation reading
        assert md.extra == {"source": "autoscript", "scan_to_stage_rotation_rad": 0.0}


def test_acquire_frames_stamp_the_scan_to_stage_rotation() -> None:
    """The calibrated scan-to-stage angle rides in every frame's provenance.

    It is the angle between the scan axes and the stage axes at
    scan_rotation = 0, and 0.0 is 'not yet calibrated on this site', never
    'verified aligned'."""
    scope, _fake = _adapter(scan_to_stage_rotation_rad=-0.2845)
    frames = scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=2e-6), ["HAADF"])
    extra = frames[0].metadata.extra
    assert extra["scan_to_stage_rotation_rad"] == pytest.approx(-0.2845)


def test_acquire_stamps_live_scan_rotation() -> None:
    scope, fake = _adapter()
    fake.optics.scan_rotation = 0.02
    (frame,) = scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    # Stamped as read, never coerced to zero: the rotation-requiring recipes
    # are the layer that refuses a rotated scan, and they can only do that if
    # provenance carries the truth.
    assert frame.metadata.scan_rotation_rad == pytest.approx(0.02)


def test_acquire_pixel_size_falls_back_to_fov_over_size() -> None:
    scope, fake = _adapter()
    fake.acquisition.pixel_size = None
    (frame,) = scope.acquire_stem_frames(
        ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"]
    )
    assert frame.metadata.pixel_size_m == pytest.approx(2e-6 / 64)


def test_acquire_refused_in_tem_mode() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Tem"
    with pytest.raises(AdapterError, match="STEM"):
        scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    assert fake.acquisition.calls == []


def test_acquire_requires_a_detector() -> None:
    scope, _ = _adapter()
    with pytest.raises(AdapterError):
        scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), [])


# -- state discipline -------------------------------------------------------


def test_snapshot_restore_round_trip() -> None:
    scope, fake = _adapter()
    snap = scope.snapshot()
    assert snap.optical_mode is OpticalMode.STEM
    assert snap.extra == {"fov_valid": True}
    scope.set_field_of_view(8e-6)
    scope.set_defocus(-3e-6)
    scope.move_stage(StagePosition(x=9e-6, z=1e-6))
    scope.blank_beam()
    scope.restore(snap)
    assert fake.optics.scan_field_of_view == pytest.approx(2e-6)
    assert fake.optics.focusing.stem.objective.defocus == pytest.approx(1e-6)
    assert fake.specimen.stage.axes["x"] == pytest.approx(1e-6)
    assert fake.specimen.stage.axes["z"] == pytest.approx(3e-7)
    assert fake.optics.blanker.is_beam_blanked is False
    kind, _ = fake.specimen.stage.moves[-1]
    assert kind == "absolute"


def test_snapshot_in_tem_mode_marks_fov_invalid_and_restore_skips_it() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Tem"
    snap = scope.snapshot()
    assert snap.optical_mode is OpticalMode.TEM
    assert snap.extra == {"fov_valid": False}
    assert snap.field_of_view_m == 0.0
    fake.optics.scan_field_of_view = 7e-6  # sentinel: must stay untouched
    scope.restore(snap)
    assert fake.optics.scan_field_of_view == pytest.approx(7e-6)


def test_restore_refuses_mode_mismatch_unless_acknowledged() -> None:
    scope, fake = _adapter()
    snap = scope.snapshot()  # taken in STEM
    fake.optics.optical_mode = "Tem"
    with pytest.raises(SafetyError):
        scope.restore(snap)
    assert fake.optics.optical_mode == "Tem"  # refused before touching anything
    scope.restore(snap, allow_mode_switch=True)
    assert fake.optics.optical_mode == "Stem"
    assert fake.optics.focusing.stem.objective.defocus == pytest.approx(1e-6)
    assert fake.optics.scan_field_of_view == pytest.approx(2e-6)


# -- error containment ------------------------------------------------------


def test_vendor_exception_becomes_adapter_error_with_cause() -> None:
    scope, fake = _adapter()
    boom = RuntimeError("server said no")

    def _blank() -> None:
        raise boom

    fake.optics.blanker.blank = _blank  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="autoscript:") as excinfo:
        scope.blank_beam()
    assert excinfo.value.__cause__ is boom


def test_vendor_exception_in_acquisition_becomes_adapter_error() -> None:
    scope, fake = _adapter()

    def _acquire(*args: Any, **kwargs: Any) -> None:
        raise ValueError("detector busy")

    fake.acquisition.acquire_stem_images = _acquire  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match="autoscript:"):
        scope.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])


def test_scan_generator_contention_gets_an_actionable_hint() -> None:
    """The most common real-world failure must not read like a vendor stack trace.

    With Velox live view (or a TIA search) running, every acquisition
    fails this way. The scan generator is exclusive and arbitrated
    by the AutoScript server, so the fix is always "close the other
    application" — which the message should say, rather than making the
    operator infer it from "An unexpected error occurred in the application
    server".
    """
    scope, fake = _adapter()

    def _acquire(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "An unexpected error occurred in the application server.\n"
            "Another scantask is already active"
        )

    fake.acquisition.acquire_stem_images = _acquire  # type: ignore[method-assign]
    with pytest.raises(AdapterError) as excinfo:
        scope.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    message = str(excinfo.value)
    assert "Another scantask is already active" in message  # vendor text preserved
    assert "Velox live view" in message  # and what to do about it
    assert "TIA search" in message


def test_unknown_vendor_errors_get_no_invented_hint() -> None:
    """A hint we do not have must not be guessed at."""
    scope, fake = _adapter()

    def _acquire(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("some failure nobody has catalogued")

    fake.acquisition.acquire_stem_images = _acquire  # type: ignore[method-assign]
    with pytest.raises(AdapterError) as excinfo:
        scope.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"])
    assert "hint:" not in str(excinfo.value)


# -- lifecycle --------------------------------------------------------------


def test_close_is_idempotent_and_blocks_further_commands() -> None:
    scope, fake = _adapter()
    scope.close()
    scope.close()
    assert fake.disconnect_calls == 1
    with pytest.raises(AdapterError):
        scope.get_defocus()
    with pytest.raises(AdapterError):
        scope.move_stage(StagePosition(x=0.0))
    with pytest.raises(AdapterError):
        scope.describe()


def test_missing_package_raises_not_supported() -> None:
    def _factory() -> Any:
        raise ImportError("No module named 'autoscript_tem_microscope_client'")

    with pytest.raises(NotSupportedError, match="client package .* is not installed"):
        AutoScriptMicroscope(AutoScriptBackendConfig(host="fake-host"), client_factory=_factory)


def test_connect_failure_becomes_adapter_error() -> None:
    def _factory() -> Any:
        raise ConnectionRefusedError("nobody listening")

    with pytest.raises(AdapterError, match="failed to connect") as excinfo:
        AutoScriptMicroscope(
            AutoScriptBackendConfig(host="fake-host", port=9999), client_factory=_factory
        )
    assert not isinstance(excinfo.value, NotSupportedError)
    assert "fake-host:9999" in str(excinfo.value)


# -- scan regions: a sub-rectangle of the field, scanned in place ------------


def test_region_acquire_goes_through_the_advanced_call_and_never_bands() -> None:
    """A region is one sub-rectangle scan, whatever the banding config says.

    Banding exists to reveal a *whole* frame progressively; a region already
    is a partial scan, and splitting it would only multiply the settling
    overhead. So the region path takes precedence even with a live sink
    installed and banding otherwise armed.
    """
    scope, fake = _adapter(live_bands=8, live_band_min_scan_s=0.0, scan_flip_y=False)
    scope.set_live_sink(lambda data, info: None)
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6, region=region)

    (frame,) = scope.acquire_stem_frames(settings, ["HAADF"])

    assert fake.acquisition.calls == []  # never the whole-frame one-shot
    assert len(fake.acquisition.advanced) == 1  # one scan, not eight bands
    vendor = fake.acquisition.advanced[0]
    assert vendor.size == 64
    assert vendor.dwell_time == pytest.approx(1e-6)
    assert vendor.detector_types == ["HAADF"]
    assert str(vendor.region.coordinate_system).casefold().endswith("relative")
    rect = vendor.region.rectangle
    assert (rect.left, rect.top, rect.width, rect.height) == (
        pytest.approx(0.25),
        pytest.approx(0.5),
        pytest.approx(0.5),
        pytest.approx(0.25),
    )
    assert frame.data.shape == (16, 32)
    assert frame.metadata.extra["region"] == region.model_dump()
    # The field of view is the whole field: only the raster was cropped.
    assert frame.metadata.field_of_view_m == pytest.approx(2e-6)
    assert frame.metadata.pixel_size_m == pytest.approx(4e-9)


def test_region_is_expressed_in_the_columns_north_up_frame() -> None:
    """The y-flip applies to *where* a region is, not only to its pixels.

    The column scans north-up and the adapter flips rows so
    row 0 follows stage +y. A region's ``top`` is stated in that contract
    frame, so the vendor rectangle is its mirror image — without this a plan
    that scans the top strip on the twin scans the bottom strip on the column.
    """
    scope, fake = _adapter(scan_flip_y=True)
    region = ScanRegion(left=0.25, top=0.5, width=0.5, height=0.25)
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6, region=region)

    (frame,) = scope.acquire_stem_frames(settings, ["HAADF"])

    rect = fake.acquisition.advanced[0].region.rectangle
    assert rect.top == pytest.approx(1.0 - 0.5 - 0.25)
    assert rect.height == pytest.approx(0.25)
    assert rect.left == pytest.approx(0.25)  # x is not flipped
    # Vendor rows 16..31 came back; delivered with the +y row first.
    assert frame.data.shape == (16, 32)
    assert frame.data[0, 0] == 31
    assert frame.data[-1, 0] == 16


# -- region_scan: the probe held by the scan generator -------------------------


def test_region_scan_park_is_a_box_scanned_at_the_point() -> None:
    """A park is one sub-rectangle of the current field centred on the point.

    This is the mechanism that puts a stationary probe where it was told; the
    deflector is never written.
    """
    scope, fake = _adapter(beam_control="region_scan", park_raster_px=512, park_box_px=2)
    fake.optics.scan_field_of_view = 2e-6

    scope.park_beam(BeamShift(x=5e-7, y=-2.5e-7), dwell_s=0.02)

    assert len(fake.acquisition.advanced) == 1
    vendor = fake.acquisition.advanced[0]
    assert vendor.size == 512
    assert vendor.detector_types == ["BF-S"]  # the column's first STEM detector
    assert vendor.dwell_time == pytest.approx(0.02 / 4)  # spread over the box
    rect = vendor.region.rectangle
    # u = 0.5 + 0.25 = 0.75, v = 0.5 - 0.125 = 0.375, box = 2/512, y flipped
    # into the column's north-up frame like every region.
    assert rect.left == pytest.approx(0.75 - 1 / 512)
    assert rect.width == pytest.approx(2 / 512)
    assert rect.top == pytest.approx(1.0 - (0.375 - 1 / 512) - 2 / 512)
    assert rect.height == pytest.approx(2 / 512)
    # The deflector was never touched.
    assert (fake.optics.deflectors.beam_shift.x, fake.optics.deflectors.beam_shift.y) == (
        2e-7,
        -1e-7,
    )
    assert not scope.is_beam_parked()


def test_region_scan_long_dwell_is_chunked_at_the_pixel_cap() -> None:
    scope, fake = _adapter(beam_control="region_scan", park_box_px=2)

    scope.park_beam(BeamShift(), dwell_s=10.0)

    dwells = [call.dwell_time for call in fake.acquisition.advanced]
    assert len(dwells) == 3  # 4 s + 4 s + 2 s of beam over four pixels
    assert dwells[:2] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert dwells[2] == pytest.approx(0.5)


def test_region_scan_zero_dwell_scans_nothing() -> None:
    """expose() moves the probe under the blanker with a zero-dwell park; the
    generator positions at scan time, so there is nothing to do."""
    scope, fake = _adapter(beam_control="region_scan")

    scope.park_beam(BeamShift(x=1e-7, y=0.0), dwell_s=0.0)

    assert fake.acquisition.advanced == []


def test_region_scan_park_off_the_field_is_refused_before_any_scan() -> None:
    scope, fake = _adapter(beam_control="region_scan")
    fake.optics.scan_field_of_view = 2e-6

    with pytest.raises(SafetyError, match="off the .* field"):
        scope.park_beam(BeamShift(x=1.1e-6, y=0.0), dwell_s=0.01)
    assert fake.acquisition.advanced == []


def test_region_scan_prefers_the_configured_park_detector() -> None:
    scope, fake = _adapter(beam_control="region_scan", park_detector="HAADF")
    scope.park_beam(BeamShift(), dwell_s=0.01)
    assert fake.acquisition.advanced[0].detector_types == ["HAADF"]


def test_region_scan_beam_shift_is_virtual_and_cannot_be_set() -> None:
    scope, fake = _adapter(beam_control="region_scan")

    assert scope.get_beam_shift() == BeamShift()
    with pytest.raises(NotSupportedError, match="region_scan"):
        scope.set_beam_shift(BeamShift(x=1e-8, y=0.0))
    # Neither read nor wrote the deflector.
    assert (fake.optics.deflectors.beam_shift.x, fake.optics.deflectors.beam_shift.y) == (
        2e-7,
        -1e-7,
    )


def test_region_scan_snapshot_and_restore_leave_the_deflector_alone() -> None:
    scope, fake = _adapter(beam_control="region_scan")

    snap = scope.snapshot()
    assert snap.beam_shift == BeamShift()
    scope.restore(snap)

    assert (fake.optics.deflectors.beam_shift.x, fake.optics.deflectors.beam_shift.y) == (
        2e-7,
        -1e-7,
    )


def test_region_scan_frames_carry_the_virtual_shift() -> None:
    scope, _fake = _adapter(beam_control="region_scan")
    (frame,) = scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    assert frame.metadata.beam_shift == BeamShift()


def test_region_scan_park_costs_what_a_scan_costs() -> None:
    scope, _fake = _adapter(beam_control="region_scan", park_overhead_s=0.002, scan_overhead_s=1.3)
    assert scope.timing_overheads() == TimingOverheads(park_s=1.3, scan_s=1.3)


def test_autoscript_timing_overheads_come_from_its_config() -> None:
    scope, _fake = _adapter()
    assert scope.timing_overheads() == TimingOverheads(park_s=2e-3, scan_s=0.3)
    measured, _fake = _adapter(park_overhead_s=1.5e-3, scan_overhead_s=0.25)
    assert measured.timing_overheads() == TimingOverheads(park_s=1.5e-3, scan_s=0.25)


# -- Panther segments ----------------------------------------------------------


def test_list_stem_segments_enumerates_every_scanning_detector() -> None:
    scope, _ = _adapter()
    segments = scope.list_stem_segments()
    assert len(segments) == 17
    assert segments[:2] == ["BF-S/Inner1", "BF-S/Inner2"]
    assert "DF-S/Outer4" in segments and segments[-1] == "HAADF/Single"
    # Whole detectors stay whole: the two rosters are separate lists.
    assert scope.list_stem_detectors() == ["BF-S", "DF-S", "HAADF"]


def test_a_segment_request_is_one_call_per_detector_paired_by_position() -> None:
    scope, fake = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=2e-6)
    names = ["DF-S/Outer3", "HAADF", "BF-S/Inner1", "BF-S/Outer2"]
    frames = scope.acquire_stem_frames(settings, names)
    assert [f.metadata.detector for f in frames] == names  # the order asked for
    # One whole-detector call, and one segment call per detector — never one
    # scan per segment.
    assert fake.acquisition.calls == [(["HAADF"], 64, 2e-6)]
    assert fake.acquisition.segment_calls == [
        (["Outer3"], 64, 2e-6),
        (["Inner1", "Outer2"], 64, 2e-6),
    ]
    # The image a frame carries is the one at its handle's position in the
    # call: DF-S/Outer3 was alone, BF-S/Inner1 was first, Outer2 second.
    assert int(frames[0].data[0, 0]) == 100
    assert int(frames[2].data[0, 0]) == 100
    assert int(frames[3].data[0, 0]) == 101
    assert frames[0].metadata.extra["segment"] == {"detector": "DF-S", "segment": "Outer3"}
    assert "segment" not in frames[1].metadata.extra


def test_a_segment_acquisition_puts_the_detector_and_the_blanker_back() -> None:
    """The call inserts a retracted detector, and may unblank."""
    scope, fake = _adapter()
    scope.blank_beam()
    assert fake.optics.blanker.is_beam_blanked is True
    bf = fake.detectors.proxy("BF-S")
    assert bf.insertion_state == "Retracted"
    scope.acquire_stem_frames(
        ScanSettings(size_px=32, dwell_time_s=1e-6), ["BF-S/Inner1"]
    )
    assert bf.inserts == 1 and bf.retracts == 1
    assert bf.insertion_state == "Retracted"  # put back as it was found
    assert fake.optics.blanker.is_beam_blanked is True  # and so is the blanker
    # A detector that was already inserted is left inserted.
    df = fake.detectors.proxy("DF-S")
    df.insert()
    scope.acquire_stem_frames(
        ScanSettings(size_px=32, dwell_time_s=1e-6), ["DF-S/Inner1"]
    )
    assert df.insertion_state == "Inserted" and df.retracts == 0


def test_a_whole_and_a_segment_of_one_detector_still_put_it_back() -> None:
    """The insertion state is read before the whole-detector scan, not after.

    ``["BF-S", "BF-S/Inner1"]`` is the request that catches a restore reading
    insertion state too late: the whole-detector call runs first, and if it
    inserts (the fake says it does; the column has not been asked), a segment
    path reading the state afterwards would see Inserted, record nothing, and
    leave the detector in.
    """
    scope, fake = _adapter()
    bf = fake.detectors.proxy("BF-S")
    assert bf.insertion_state == "Retracted"  # as the caller found it
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    frames = scope.acquire_stem_frames(settings, ["BF-S", "BF-S/Inner1"])
    assert [f.metadata.detector for f in frames] == ["BF-S", "BF-S/Inner1"]
    # One whole-detector scan and one segment scan — not two of either.
    assert fake.acquisition.calls == [(["BF-S"], 32, 1e-6)]
    assert fake.acquisition.segment_calls == [(["Inner1"], 32, 1e-6)]
    # The whole call inserted it, the segment call inserted it again, and the
    # restore put it back where the caller found it.
    assert bf.inserts == 2 and bf.retracts == 1
    assert bf.insertion_state == "Retracted"


def test_a_segment_request_refuses_a_region_and_an_unknown_name() -> None:
    scope, _ = _adapter()
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    region = ScanSettings(
        size_px=64,
        dwell_time_s=1e-6,
        region=ScanRegion(left=0.0, top=0.0, width=0.5, height=0.5),
    )
    with pytest.raises(AdapterError, match="sub-rectangle"):
        scope.acquire_stem_frames(region, ["BF-S/Inner1"])
    with pytest.raises(AdapterError, match="BF-S/Middle1"):
        scope.acquire_stem_frames(settings, ["BF-S/Middle1"])
    with pytest.raises(AdapterError, match="NOPE"):
        scope.acquire_stem_frames(settings, ["NOPE/Inner1"])


def test_segments_go_out_in_the_detectors_own_order_and_come_back_in_the_callers() -> None:
    """Positional pairing is only safe for a canonically ordered subset.

    The return order of a call that asks for the whole ``get_segments()``
    list cannot tell the caller's order from the detector's own. Sending a
    sorted subset makes the two conventions the same call, and the reordering back happens in the adapter.
    """
    scope, fake = _adapter()
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    frames = scope.acquire_stem_frames(settings, ["BF-S/Outer2", "BF-S/Inner1"])
    assert [f.metadata.detector for f in frames] == ["BF-S/Outer2", "BF-S/Inner1"]
    # Out in the detector's own order...
    assert fake.acquisition.segment_calls == [(["Inner1", "Outer2"], 32, 1e-6)]
    # ...back in the caller's: Inner1 was first in the call (100), Outer2
    # second (101), and each frame carries its own segment's image.
    assert int(frames[0].data[0, 0]) == 101
    assert int(frames[1].data[0, 0]) == 100


def test_a_failed_group_puts_every_detector_and_the_blanker_back() -> None:
    """A vendor error is exactly when nobody is watching the column."""
    scope, fake = _adapter()
    scope.blank_beam()
    fake.acquisition.segment_failures.add("DF-S")
    bf = fake.detectors.proxy("BF-S")
    df = fake.detectors.proxy("DF-S")
    with pytest.raises(AdapterError, match=r"DF-S: \['Outer1'\]"):
        scope.acquire_stem_frames(
            ScanSettings(size_px=32, dwell_time_s=1e-6),
            ["BF-S/Inner1", "DF-S/Outer1"],
        )
    # The group that scanned and the group that raised are both put back...
    assert bf.insertion_state == "Retracted" and bf.retracts == 1
    assert df.insertion_state == "Retracted" and df.retracts == 1
    # ...in reverse order of what was changed.
    assert fake.detectors.log == [
        ("BF-S", "insert"),
        ("DF-S", "insert"),
        ("DF-S", "retract"),
        ("BF-S", "retract"),
    ]
    # The safety-relevant half runs on the failing path too.
    assert fake.optics.blanker.is_beam_blanked is True
    # And the cache agrees with the column, so the next frame is stamped
    # with what the beam is actually doing.
    (frame,) = scope.acquire_stem_frames(
        ScanSettings(size_px=32, dwell_time_s=1e-6), ["HAADF"]
    )
    assert frame.metadata.is_beam_blanked is True


def test_a_vendor_enum_insertion_state_is_still_a_retracted_detector() -> None:
    """AutoScript spells its enums ``(str, Enum)``; ``str()`` is not the word."""
    assert str(FakeInsertionState.RETRACTED) != "Retracted"
    fake = FakeClient(state_type=FakeInsertionState)
    scope = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake-host"), client_factory=lambda: fake
    )
    bf = fake.detectors.proxy("BF-S")
    scope.acquire_stem_frames(
        ScanSettings(size_px=32, dwell_time_s=1e-6), ["BF-S/Inner1"]
    )
    assert bf.retracts == 1
    assert bf.insertion_state is FakeInsertionState.RETRACTED


def test_a_detector_asked_for_twice_is_read_once_and_still_gives_two_frames() -> None:
    # scan_flip_y off so _orient hands back the vendor array itself: this is
    # the configuration where two frames of one readout could share a buffer.
    scope, fake = _adapter(scan_flip_y=False)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    frames = scope.acquire_stem_frames(settings, ["HAADF", "BF-S/Inner1", "HAADF"])
    assert [f.metadata.detector for f in frames] == ["HAADF", "BF-S/Inner1", "HAADF"]
    # One scan reads a detector out once, however often it was named...
    assert fake.acquisition.calls == [(["HAADF"], 32, 1e-6)]
    # ...and the two frames of that readout are equal but never one buffer.
    assert np.array_equal(frames[0].data, frames[2].data)
    assert frames[0].data is not frames[2].data
    # A segment named twice collapses to one handle for the same reason.
    frames = scope.acquire_stem_frames(settings, ["BF-S/Inner1", "BF-S/Inner1"])
    assert fake.acquisition.segment_calls[-1] == (["Inner1"], 32, 1e-6)
    assert len(frames) == 2 and frames[0].data is not frames[1].data


def test_a_detector_that_will_not_retract_is_named_and_strands_nobody() -> None:
    """One stuck detector must not leave the ones behind it in the column."""
    scope, fake = _adapter()
    scope.blank_beam()
    bf = fake.detectors.proxy("BF-S")
    df = fake.detectors.proxy("DF-S")
    # The restore walks backwards, so DF-S is the FIRST one put back.
    df.retract_raises = True
    with pytest.raises(AdapterError, match=r"\['DF-S'\] IN the column"):
        scope.acquire_stem_frames(
            ScanSettings(size_px=32, dwell_time_s=1e-6),
            ["BF-S/Inner1", "DF-S/Outer1"],
        )
    assert df.insertion_state == "Inserted"  # the one that would not go
    assert bf.insertion_state == "Retracted" and bf.retracts == 1  # the one behind it
    assert fake.optics.blanker.is_beam_blanked is True  # and the beam, always


def test_a_blanker_that_stops_answering_is_reported_beside_the_stuck_detector() -> None:
    """The link is a plausible reason the restore is running; it must not raise.

    A raise from the blanker read would leave ``_restore_after_segments``
    before the caller ever heard which detectors are still in the column —
    the more urgent of the two facts. Both are collected, both are named.
    """

    class _FlakyBlanker:
        """Reads once (that is ``blanked_before``), then the link is gone."""

        def __init__(self) -> None:
            self.reads = 0
            self._blanked = True

        @property
        def is_beam_blanked(self) -> bool:
            self.reads += 1
            if self.reads > 1:
                raise RuntimeError("the vendor link went down")
            return self._blanked

        def blank(self) -> None:
            self._blanked = True

        def unblank(self) -> None:
            self._blanked = False

    scope, fake = _adapter()
    blanker = _FlakyBlanker()
    fake.optics.blanker = blanker
    fake.detectors._blanker = blanker
    scope.blank_beam()
    fake.detectors.proxy("BF-S").retract_raises = True
    with pytest.raises(AdapterError) as caught:
        scope.acquire_stem_frames(
            ScanSettings(size_px=32, dwell_time_s=1e-6), ["BF-S/Inner1"]
        )
    message = str(caught.value)
    assert "['BF-S'] IN the column" in message  # the detector, first
    assert "blanker" in message and "vendor link went down" in message
    assert blanker.reads == 2  # it was tried, once, and the failure was kept


def test_a_console_blank_the_cache_never_saw_is_still_put_back() -> None:
    """The operator shares the column: the write-through cache can be behind.

    A blank made at the console is exactly the state an acquisition must not
    undo, so the segment path reads the blanker from the wire rather than
    trusting what the adapter last wrote.
    """
    scope, fake = _adapter()
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    scope.acquire_stem_frames(settings, ["HAADF"])  # cache now holds "not blanked"
    fake.optics.blanker.blank()  # ...and somebody blanks by hand
    frames = scope.acquire_stem_frames(settings, ["BF-S/Inner1"])
    assert fake.optics.blanker.is_beam_blanked is True  # put back as found
    assert frames[0].metadata.is_beam_blanked is True  # and stamped as found


# -- the detector gain and the paused probe (autoacem tem haadf-gain / park) -------------


def test_a_detector_gain_is_written_and_read_back_and_the_offset_left_alone() -> None:
    """The gain goes to the vendor's detector and reads back; the offset stays."""
    scope, fake = _adapter()
    haadf = fake.detectors.proxy("HAADF")
    assert scope.get_detector_gain("HAADF") == pytest.approx(33.0068)
    scope.set_detector_gain("HAADF", 26.0)
    assert haadf.gain == 26.0 and haadf.offset == -1.32
    with pytest.raises(SafetyError, match="not a number"):
        scope.set_detector_gain("HAADF", float("nan"))
    assert haadf.gain == 26.0
    with pytest.raises(AdapterError, match="is a segment"):
        scope.set_detector_gain("HAADF/Single", 20.0)


def test_a_gain_the_column_does_not_keep_is_a_failure() -> None:
    scope, fake = _adapter()

    class Clamping(FakeScanningDetector):
        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, min(value, 81.0) if name == "gain" else value)

    fake.detectors._proxies["HAADF"] = Clamping("HAADF", ["Single"])
    with pytest.raises(AdapterError, match="it reads 81 afterwards"):
        scope.set_detector_gain("HAADF", 90.0)


def test_the_paused_probe_is_turned_into_the_vendors_rows() -> None:
    """A pixel (u, v) of a 1024 px AutoACEM frame is parked at
    (u/1024, 1 - v/1024): the frame's rows are the vendor's, flipped."""
    scope, fake = _adapter(scan_flip_y=True)
    scope.set_paused_probe_position(0.25, 0.2)
    assert fake.optics.paused_writes == [(0.25, pytest.approx(0.8))]
    assert scope.get_paused_probe_position() == (0.25, pytest.approx(0.2))
    plain, raw = _adapter(scan_flip_y=False)
    plain.set_paused_probe_position(0.25, 0.2)
    assert raw.optics.paused_writes == [(0.25, 0.2)]


def test_the_paused_probe_is_stem_only_and_on_the_field() -> None:
    scope, fake = _adapter()
    with pytest.raises(SafetyError, match="off the field"):
        scope.set_paused_probe_position(1.2, 0.5)
    fake.optics.optical_mode = "Tem"
    with pytest.raises(AdapterError, match="STEM-only"):
        scope.set_paused_probe_position(0.5, 0.5)
    with pytest.raises(AdapterError, match="STEM-only"):
        scope.get_paused_probe_position()
    assert fake.optics.paused_writes == []


def test_a_paused_probe_the_column_moved_elsewhere_is_a_failure() -> None:
    scope, fake = _adapter(scan_flip_y=False)

    class Sticky(FakeOptics):
        @property
        def paused_scan_beam_position(self) -> SimpleNamespace:
            return SimpleNamespace(x=0.5, y=0.5)

        @paused_scan_beam_position.setter
        def paused_scan_beam_position(self, value: tuple[float, float]) -> None:
            pass  # Velox puts its own value back

    fake.optics = Sticky()
    with pytest.raises(AdapterError, match=r"it reads \(0.5000, 0.5000\) afterwards"):
        scope.set_paused_probe_position(0.3, 0.3)
