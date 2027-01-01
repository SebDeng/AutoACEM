"""Live view: a free-running scan delivering whole frames to the live sink.

The column can stream — AutoScript's continuous acquisition API, the one Velox
uses. These tests pin the behaviour the twin and the
AutoScript adapter must share, because a twin that streams differently from the
column is worse than a twin that does not stream at all.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import AutoScriptBackendConfig, TwinBackendConfig, TwinClockConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import ScanRegion, ScanSettings

_SETTINGS = ScanSettings(size_px=32, dwell_time_s=1e-6)


def _collect(scope: Any, *, want: int, timeout: float = 10.0) -> list[dict]:
    """Start a live view, gather `want` frames, stop, and return their info dicts."""
    seen: list[dict] = []
    enough = threading.Event()

    def sink(data: np.ndarray, info: dict) -> None:
        seen.append({**info, "shape": data.shape})
        if len(seen) >= want:
            enough.set()

    scope.set_live_sink(sink)
    scope.start_live_view(_SETTINGS, "HAADF")
    try:
        assert enough.wait(timeout), f"only {len(seen)} frames arrived, wanted {want}"
    finally:
        scope.stop_live_view()
        scope.set_live_sink(None)
    return seen


# -- twin --------------------------------------------------------------------


def test_twin_live_view_streams_whole_frames() -> None:
    scope = TwinMicroscope(TwinBackendConfig())
    try:
        seen = _collect(scope, want=3)
    finally:
        scope.close()
    assert len(seen) >= 3
    for info in seen:
        # Whole frames, not a partial reveal: that is what the column delivers.
        assert info["fraction"] == 1.0
        assert info["live_view"] is True
        assert info["rows_done"] == info["rows_total"] == 32
        assert info["shape"] == (32, 32)


def test_twin_live_view_keeps_the_columns_pace_even_unscaled() -> None:
    # time_scale 0 makes a wave frame 0.15 s of wall clock for 2.6 s of
    # instrument time; a live view that ran that fast fed a real-time tool one
    # frame in four (DESIGN §3.25). It now waits out each frame's twin time.
    scope = TwinMicroscope(
        TwinBackendConfig(clock=TwinClockConfig(acquire_overhead_s=0.25), time_scale=0.0)
    )
    try:
        started_wall, started_twin = time.monotonic(), scope.twin_time_s
        seen = _collect(scope, want=3)
        wall, twin = time.monotonic() - started_wall, scope.twin_time_s - started_twin
    finally:
        scope.close()
    assert len(seen) >= 3
    assert wall >= 0.7  # three frames of 0.25 s each, at least
    assert twin <= wall + 0.3  # the twin's clock never runs ahead of the room's


def test_twin_live_view_stops_and_is_idempotent() -> None:
    scope = TwinMicroscope(TwinBackendConfig())
    try:
        _collect(scope, want=1)
        assert not scope.is_live_view_running()
        scope.stop_live_view()  # already stopped
        scope.stop_live_view()  # and again
    finally:
        scope.close()


def test_twin_refuses_a_second_live_view() -> None:
    scope = TwinMicroscope(TwinBackendConfig())
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    try:
        with pytest.raises(AdapterError, match="already running"):
            scope.start_live_view(_SETTINGS, "HAADF")
    finally:
        scope.stop_live_view()
        scope.close()


def test_twin_close_stops_a_running_live_view() -> None:
    scope = TwinMicroscope(TwinBackendConfig())
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    assert scope.is_live_view_running()
    scope.close()
    assert not scope.is_live_view_running()


# -- autoscript --------------------------------------------------------------


class _FakeContinuous:
    """Stands in for ContinuousStemAcquisition.

    ``registry`` mirrors the server's task list (a stopped task leaves it);
    ``fail_stops`` makes the first N stop calls raise, which is how an
    orphaned task is made.
    """

    def __init__(self, registry: list | None = None, fail_stops: int = 0) -> None:
        self.stopped = threading.Event()
        self.frames_served = 0
        self.stop_calls = 0
        self._fail_stops = fail_stops
        self._registry = registry

    def wait_for_next_frame(self, detector_type: str | None = None, segment: Any = None) -> Any:
        if self.stopped.is_set():
            raise RuntimeError("acquisition stopped")
        self.frames_served += 1
        time.sleep(0.001)
        return SimpleNamespace(data=np.full((32, 32), self.frames_served, dtype=np.uint16))

    def stop_acquisition(self) -> None:
        self.stop_calls += 1
        if self.stop_calls <= self._fail_stops:
            raise RuntimeError("vendor stop failed")
        self.stopped.set()
        if self._registry is not None and self in self._registry:
            self._registry.remove(self)


class _FakeAcquisitionApi:
    """acquisition namespace with a server-style registry of continuous tasks.

    The registry is what ``continuous_stem_acquisitions`` reads — the
    authoritative record the adapter's reclaim path relies on.
    """

    def __init__(self, continuous: _FakeContinuous) -> None:
        self._next = continuous
        self.registry: list[_FakeContinuous] = []
        continuous._registry = self.registry

    def start_acquire_stem_images_advanced(self, settings: Any, cont: Any) -> _FakeContinuous:
        self.registry.append(self._next)
        return self._next

    @property
    def continuous_stem_acquisitions(self) -> list[_FakeContinuous]:
        return list(self.registry)


def _autoscript(continuous: _FakeContinuous) -> AutoScriptMicroscope:
    fake = SimpleNamespace()
    fake.optics = SimpleNamespace(optical_mode="Stem")
    fake.acquisition = _FakeAcquisitionApi(continuous)
    fake.disconnect = lambda: None
    return AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake"), client_factory=lambda: fake
    )


def test_autoscript_live_view_streams_whole_frames() -> None:
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    try:
        seen = _collect(scope, want=3)
    finally:
        scope.close()
    assert len(seen) >= 3
    for info in seen:
        assert info["fraction"] == 1.0
        assert info["live_view"] is True
        assert info["rows_done"] == info["rows_total"] == 32
        # What a stage-moving tool needs (DESIGN §3.25): a time base, and the
        # image-to-stage angle as configured — the scan rotation only as last
        # read, since the pump thread never reads the wire for it.
        assert isinstance(info["time_s"], float)
        assert info["scan_to_stage_rotation_rad"] == 0.0
        assert info["scan_rotation_rad"] is None
    assert continuous.stopped.is_set(), "the column must be told to stop"


def test_autoscript_stop_releases_the_scan_generator() -> None:
    """The generator is exclusive, so failing to release it blocks everyone."""
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    try:
        _collect(scope, want=1)
        assert continuous.stopped.is_set()
        assert not scope.is_live_view_running()
    finally:
        scope.close()


def test_autoscript_close_stops_a_running_live_view() -> None:
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    assert scope.is_live_view_running()
    scope.close()
    assert continuous.stopped.is_set()
    assert not scope.is_live_view_running()


def test_autoscript_live_view_requires_stem_mode() -> None:
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    scope._client.optics.optical_mode = "Tem"
    try:
        with pytest.raises(AdapterError, match="STEM"):
            scope.start_live_view(_SETTINGS, "HAADF")
    finally:
        scope.close()


def test_autoscript_failed_stop_reclaims_from_the_server_registry() -> None:
    """A stop whose handle call fails must fall back to the server's own list.

    A handle that is forgotten leaves an orphaned scan task, which blocks every
    later acquisition, in any client. So the server registry is consulted and
    the task stopped there.
    """
    continuous = _FakeContinuous(fail_stops=1)
    scope = _autoscript(continuous)
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    try:
        scope.stop_live_view()  # handle stop raises once; the registry retry lands
    finally:
        scope.close()
    assert continuous.stopped.is_set()
    assert continuous.stop_calls == 2
    assert scope._client.acquisition.registry == []


def test_autoscript_unstoppable_scan_raises_instead_of_going_quiet() -> None:
    """If even the registry retry fails, the operator must hear about it."""
    continuous = _FakeContinuous(fail_stops=99)
    scope = _autoscript(continuous)
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    with pytest.raises(AdapterError, match="scan generator"):
        scope.stop_live_view()
    assert not scope.is_live_view_running()  # the pump is down either way


def test_autoscript_start_reclaims_an_orphan_first() -> None:
    """An orphan from a dead session must not block a new live view."""
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    api = scope._client.acquisition
    orphan = _FakeContinuous(registry=api.registry)
    api.registry.append(orphan)
    scope.set_live_sink(lambda data, info: None)
    scope.start_live_view(_SETTINGS, "HAADF")
    try:
        assert orphan.stopped.is_set(), "the orphan must be stopped before taking the generator"
        assert scope.is_live_view_running()
    finally:
        scope.stop_live_view()
        scope.close()


def test_autoscript_release_scan_generator_counts_what_it_stopped() -> None:
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    api = scope._client.acquisition
    api.registry.extend(_FakeContinuous(registry=api.registry) for _ in range(2))
    try:
        assert scope.release_scan_generator() == 2
        assert api.registry == []
        assert scope.release_scan_generator() == 0
    finally:
        scope.close()


def test_twin_release_scan_generator_stops_its_own_live_view() -> None:
    """ABC parity: on the twin the generator's only holder is its own pump."""
    scope = TwinMicroscope(TwinBackendConfig())
    scope.set_live_sink(lambda data, info: None)
    try:
        assert scope.release_scan_generator() == 0
        scope.start_live_view(_SETTINGS, "HAADF")
        assert scope.release_scan_generator() == 1
        assert not scope.is_live_view_running()
    finally:
        scope.close()


def test_sink_failures_do_not_kill_the_stream() -> None:
    """Observation must never perturb control — a broken viewer is not fatal."""
    continuous = _FakeContinuous()
    scope = _autoscript(continuous)
    calls: list[int] = []
    done = threading.Event()

    def exploding_sink(data: np.ndarray, info: dict) -> None:
        calls.append(1)
        if len(calls) >= 3:
            done.set()
        raise RuntimeError("viewer blew up")

    scope.set_live_sink(exploding_sink)
    scope.start_live_view(_SETTINGS, "HAADF")
    try:
        assert done.wait(10.0), "stream died on the first sink failure"
    finally:
        scope.stop_live_view()
        scope.close()
    assert len(calls) >= 3


# -- completed-frame offers (the survey map's feed) ---------------------------


def test_twin_offers_completed_frames_with_world_placement() -> None:
    """Every finished acquisition reaches the sink once, placed in the world."""
    scope = TwinMicroscope(TwinBackendConfig())
    completed: list[dict] = []
    scope.set_live_sink(lambda data, info: completed.append(info) if info.get("completed") else None)
    try:
        from autoacem.instrument.types import StagePosition

        scope.move_stage(StagePosition(x=3e-6, y=-2e-6))
        scope.acquire_stem_frames(_SETTINGS, ["HAADF"])
    finally:
        scope.close()
    assert len(completed) == 1
    info = completed[0]
    assert info["fraction"] == 1.0
    assert info["stage_x_m"] == pytest.approx(3e-6)
    assert info["stage_y_m"] == pytest.approx(-2e-6)
    assert info["fov_m"] > 0


def test_autoscript_one_shot_offers_completed_frames() -> None:
    """The one-shot path (no banding) must feed the sink too — the real column
    would otherwise never populate the survey map."""
    client = _BandingClient()
    scope = _banding_adapter(client, live_bands=1)
    completed: list[dict] = []
    scope.set_live_sink(lambda data, info: completed.append(info) if info.get("completed") else None)
    try:
        scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    finally:
        scope.close()
    assert client.oneshots == 1
    assert len(completed) == 1
    assert completed[0]["completed"] is True
    assert completed[0]["fov_m"] == pytest.approx(2e-6)


# -- banded progressive acquisition ------------------------------------------


class _BandingClient:
    """Fake client that serves horizontal bands from a known full frame."""

    def __init__(self, size: int = 64, fail_from_band: int | None = None) -> None:
        self.full = np.arange(size * size, dtype=np.uint16).reshape(size, size)
        self.size = size
        self.bands_served = 0
        self.oneshots = 0
        self.fail_from_band = fail_from_band
        self.optics = SimpleNamespace(
            optical_mode="Stem",
            scan_field_of_view=2e-6,
            scan_rotation=0.0,
            focusing=SimpleNamespace(
                stem=SimpleNamespace(
                    objective=SimpleNamespace(defocus=1e-7),
                    intensity=SimpleNamespace(defocus=0.0),
                ),
            ),
            blanker=SimpleNamespace(is_beam_blanked=False),
        )
        self.specimen = SimpleNamespace(
            stage=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0, z=0.0, a=0.0, b=0.0))
        )
        self.acquisition = SimpleNamespace(
            acquire_stem_images=self._oneshot,
            acquire_stem_images_advanced=self._band,
        )

    def _oneshot(self, detectors: list[str], size: int, dwell: float) -> list[Any]:
        self.oneshots += 1
        return [SimpleNamespace(data=self.full) for _ in detectors]

    def _band(self, settings: Any) -> list[Any]:
        self.bands_served += 1
        if self.fail_from_band is not None and self.bands_served >= self.fail_from_band:
            raise RuntimeError("region unsupported")
        rect = settings.region.rectangle
        start = round(rect.top * self.size)
        rows = round(rect.height * self.size)
        return [SimpleNamespace(data=self.full[start : start + rows])]

    def disconnect(self) -> None:
        pass


def _banding_adapter(client: _BandingClient, **cfg: Any) -> AutoScriptMicroscope:
    # Geometry tests assert in the fake's own frame; orientation normalization
    # (scan_flip_y, on by default for the real column) has a dedicated test.
    cfg.setdefault("scan_flip_y", False)
    return AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake", **cfg), client_factory=lambda: client
    )


def test_autoscript_normalizes_vendor_frame_orientation() -> None:
    """The column is north-up (stage +y toward row 0); the adapter flips rows
    to the ABC contract."""
    client = _BandingClient()
    scope = _banding_adapter(client, scan_flip_y=True)
    try:
        frames = scope.acquire_stem_frames(
            ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"]
        )
    finally:
        scope.close()
    assert np.array_equal(frames[0].data, client.full[::-1])


_SLOW = ScanSettings(size_px=64, dwell_time_s=1e-3)  # 64^2 * 1ms = 4.1 s -> bands


def test_banded_acquisition_reveals_progressively_and_reassembles_exactly() -> None:
    client = _BandingClient()
    scope = _banding_adapter(client, live_bands=4, live_band_min_scan_s=1.0)
    seen: list[dict] = []
    scope.set_live_sink(lambda data, info: seen.append({**info, "sum": int(data.sum())}))
    try:
        frames = scope.acquire_stem_frames(_SLOW, ["HAADF"])
    finally:
        scope.close()

    assert client.bands_served == 4
    assert client.oneshots == 0
    # The stitched frame is the original, pixel for pixel.
    assert np.array_equal(frames[0].data, client.full)
    # Four reveals, monotonically filling — then the completed-frame offer
    # (world-placed, for the survey map) delivers the finished frame once more.
    assert [round(s["fraction"], 3) for s in seen] == [0.25, 0.5, 0.75, 1.0, 1.0]
    assert [s["rows_done"] for s in seen] == [16, 32, 48, 64, 64]
    assert [s["sum"] for s in seen] == sorted(s["sum"] for s in seen)
    assert seen[-1].get("completed") is True
    assert seen[-1]["fov_m"] > 0


def test_banding_is_off_without_a_live_sink() -> None:
    """Nobody is watching, so do not pay per-band overhead."""
    client = _BandingClient()
    scope = _banding_adapter(client, live_bands=8, live_band_min_scan_s=1.0)
    try:
        scope.acquire_stem_frames(_SLOW, ["HAADF"])
    finally:
        scope.close()
    assert client.bands_served == 0
    assert client.oneshots == 1


def test_banding_is_off_for_short_scans() -> None:
    """A quick frame would spend more on band overhead than the reveal is worth."""
    client = _BandingClient()
    scope = _banding_adapter(client, live_bands=8, live_band_min_scan_s=2.0)
    scope.set_live_sink(lambda data, info: None)
    try:
        scope.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    finally:
        scope.close()
    assert client.bands_served == 0
    assert client.oneshots == 1


def test_first_band_failure_falls_back_to_one_shot() -> None:
    """If regions are unsupported we find out cheaply, and still get the frame."""
    client = _BandingClient(fail_from_band=1)
    scope = _banding_adapter(client, live_bands=4, live_band_min_scan_s=1.0)
    scope.set_live_sink(lambda data, info: None)
    try:
        frames = scope.acquire_stem_frames(_SLOW, ["HAADF"])
    finally:
        scope.close()
    assert client.oneshots == 1
    assert np.array_equal(frames[0].data, client.full)


def test_later_band_failure_raises_rather_than_re_dosing() -> None:
    """Re-scanning after three bands would double the dose already delivered."""
    client = _BandingClient(fail_from_band=3)
    scope = _banding_adapter(client, live_bands=4, live_band_min_scan_s=1.0)
    scope.set_live_sink(lambda data, info: None)
    try:
        with pytest.raises(AdapterError, match="band 3/4"):
            scope.acquire_stem_frames(_SLOW, ["HAADF"])
    finally:
        scope.close()
    assert client.oneshots == 0


def test_region_settings_shape_is_identical_with_or_without_the_vendor_package() -> None:
    """The stand-in must mirror the vendor structure, not merely carry its numbers.

    `Region` nests geometry under `.rectangle`. An earlier stand-in flattened
    it, so the no-vendor path built a different shape from the real one — which
    passed locally (vendor package installed) and failed in CI (not installed).
    Asserting the access path holds in both environments is what catches that.
    """
    from autoacem.adapters.autoscript import _region_settings

    band = ScanRegion(left=0.0, top=0.25, width=1.0, height=0.25)
    built = _region_settings(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"], band)
    rect = built.region.rectangle
    assert rect.top == pytest.approx(0.25)
    assert rect.height == pytest.approx(0.25)
    assert rect.left == pytest.approx(0.0)
    assert rect.width == pytest.approx(1.0)
