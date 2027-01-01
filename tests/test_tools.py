"""Tools: the drift tracker against the twin's truth, and the manager that runs tools.

The tracker is asserted on where the sample REALLY sits against the view
(``TwinMicroscope._sample_offsets_m``), never on its own belief: a tracker
whose registration drifts believes it holds the field while the field walks,
which is exactly the failure a belief-based test would pass (DESIGN §3.25).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import BaseModel

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig, TwinClockConfig, TwinNoiseConfig
from autoacem.instrument.types import ScanSettings
from autoacem.tools import TOOLS, DriftTracker, DriftTrackerParams, Tool, ToolManager, ToolState

_SCAN = ScanSettings(size_px=128, dwell_time_s=10e-6)


def _wave(noise: TwinNoiseConfig) -> TwinMicroscope:
    """The wave twin of ``configs/twin-mos2-wave.yaml`` at 4 nm: MoS2, lattice resolved."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(8, 5),
            vacancy_fraction=0.005,
            ht_v=80e3,
            aperture_rad=30e-3,
            probe_current_a=30e-12,
            smatrix_interpolation=4,
            noise=noise,
            clock=TwinClockConfig(acquire_overhead_s=0.1),
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(4e-9)
    twin.set_defocus(0.0)
    return twin


def _feed(
    tool: Tool,
    twin: TwinMicroscope,
    until_s: float,
    scan: ScanSettings = _SCAN,
    *,
    late: int = 0,
    **info: Any,
):
    """Live frames into the tool until twin time ``until_s``; the truth after each.

    ``late`` frames are scanned before the tool sees a frame — the console's
    pipeline, where a correction lands behind the frames already in flight.
    """
    times, truth = [], []
    queue: deque[Any] = deque()
    while twin.twin_time_s < until_s:
        queue.append(twin.acquire_stem_frames(scan, ["HAADF"])[0])
        if len(queue) > late:
            frame = queue.popleft()
            tool.on_frame(
                frame.data,
                {
                    "time_s": frame.metadata.extra["twin_time_s"],
                    "pixel_size_m": frame.metadata.pixel_size_m,
                    **info,
                },
            )
        times.append(twin.twin_time_s)
        truth.append(twin._sample_offsets_m(1, 0.0, twin.twin_time_s, scan_noise=False)[0])
    return np.array(times), np.array(truth)


# -- the tracker on a crystal ----------------------------------------------------


def test_a_steady_drift_is_measured_and_the_field_held_to_picometres() -> None:
    # 360 pm/s on MoS2: untracked, the field would walk 14 nm in the 40 s.
    drift = (300e-12, 200e-12)
    twin = _wave(TwinNoiseConfig(drift_velocity_m_per_s=drift))
    tracker = DriftTracker(twin)
    tracker.start()
    times, truth = _feed(tracker, twin, 40.0)
    assert not tracker.measuring
    np.testing.assert_allclose(tracker.drift, drift, atol=5e-12)  # measured: < 1 pm/s
    held = truth[times > 20.0]
    # Measured: std (0.2, 0.1) pm, 0.7 pm peak to peak.
    assert np.ptp(held, axis=0).max() < 20e-12
    state = twin.get_piezo_state()
    assert state.jogging
    np.testing.assert_allclose((state.vx, state.vy), drift, atol=5e-12)
    assert tracker.status.startswith("correcting") and tracker.state is ToolState.RUNNING
    assert tracker.axes_verified is True


def test_a_relaxing_drift_is_followed_as_it_slows() -> None:
    # 20 pm/s plus 100 pm/s relaxing over 15 s: the estimate must follow it down.
    twin = _wave(
        TwinNoiseConfig(
            drift_velocity_m_per_s=(20e-12, -20e-12),
            drift_relaxing_velocity_m_per_s=(100e-12, 0.0),
            drift_relaxation_time_s=15.0,
        )
    )
    tracker = DriftTracker(twin)
    tracker.start()
    times, truth = _feed(tracker, twin, 60.0)
    now_vx = 20e-12 + 100e-12 * np.exp(-twin.twin_time_s / 15.0)
    np.testing.assert_allclose(tracker.drift, (now_vx, -20e-12), atol=5e-12)
    held = truth[times > 30.0]
    assert np.ptp(held, axis=0).max() < 30e-12  # measured: 4.5 pm


def test_slow_frames_hold_with_the_correction_two_frames_late() -> None:
    # 1.4 s frames, and every correction lands two frames after the frame that
    # asked for it. With the loop's gain floored at 1.5 frames this diverged
    # at ONE frame late; floored at 4 it holds (measured 0.6 pm rms).
    drift = (40e-12, -20e-12)
    twin = _wave(TwinNoiseConfig(drift_velocity_m_per_s=drift))
    tracker = DriftTracker(twin)
    tracker.start()
    scan = ScanSettings(size_px=256, dwell_time_s=20e-6)
    times, truth = _feed(tracker, twin, 120.0, scan, late=2)
    assert tracker.state is ToolState.RUNNING and tracker.axes_verified is True
    np.testing.assert_allclose(tracker.drift, drift, atol=2e-12)
    assert np.ptp(truth[times > 60.0], axis=0).max() < 20e-12


@pytest.mark.parametrize("late", [0, 2])
def test_the_sign_check_allows_for_frames_in_flight(late: int) -> None:
    # Right sign: the frames scanned before the jog arrived must not read as
    # a jog walking the field away (the first check stopped a correct jog
    # 0.6 s into the console's live path). Wrong sign: still caught.
    right = _wave(TwinNoiseConfig(drift_velocity_m_per_s=(150e-12, -80e-12)))
    tracker = DriftTracker(right)
    tracker.start()
    _feed(tracker, right, 10.0, late=late)
    assert tracker.state is ToolState.RUNNING and tracker.axes_verified is True
    wrong = _turned(_wave(TwinNoiseConfig(drift_velocity_m_per_s=(150e-12, -80e-12))), np.pi)
    tracker = DriftTracker(wrong)
    tracker.start()
    _feed(tracker, wrong, 10.0, late=late)
    assert tracker.state is ToolState.ERROR and "moved the field AWAY" in tracker.status


def test_big_frames_are_binned_only_while_the_lattice_stays_sampled() -> None:
    # A 1024 px frame costs ~0.5 s to register and ~0.1 s binned to 512; a tool
    # slower than the live view sees only some of its frames. But binning must
    # never undersample the crystal: at 40 nm a binned pixel would be 1/4 of
    # the MoS2 repeat, so that field is registered at full resolution.
    twin = _wave(TwinNoiseConfig())
    tracker = DriftTracker(twin)
    for fov_m, factor in ((4e-9, 2), (20e-9, 2), (40e-9, 1)):
        twin.set_field_of_view(fov_m)
        frame = twin.acquire_stem_frames(ScanSettings(size_px=1024, dwell_time_s=1e-6), ["HAADF"])
        radius, got = tracker._window(frame[0].data.astype(float), frame[0].metadata.pixel_size_m)
        assert got == factor
        assert radius == pytest.approx(142e-12, rel=0.02)  # the lattice's window either way


def test_the_status_states_how_fast_a_drift_this_field_can_follow() -> None:
    twin = _wave(TwinNoiseConfig(drift_velocity_m_per_s=(50e-12, 0.0)))
    tracker = DriftTracker(twin)
    tracker.start()
    _feed(tracker, twin, 0.8)
    # The window on MoS2 is 0.45 of the shortest repeat (~142 pm) and a frame
    # takes ~0.26 s here: about 540 pm/s, stated while it measures — the one
    # phase in which the drift itself, not its change, must fit the window.
    assert tracker.measuring
    assert tracker.speed_limit_m_per_s is not None
    assert 300e-12 < tracker.speed_limit_m_per_s < 800e-12
    assert "follow up to" in tracker.status


def _turned(twin: TwinMicroscope, angle_rad: float) -> TwinMicroscope:
    """The twin with its piezo's axes turned by ``angle_rad`` against the image's."""

    class Turned(TwinMicroscope):
        def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
            c, s = np.cos(angle_rad), np.sin(angle_rad)
            super().start_piezo_jog(c * vx_m_per_s - s * vy_m_per_s, s * vx_m_per_s + c * vy_m_per_s)

    twin.__class__ = Turned
    return twin


def test_a_reversed_jog_is_caught_and_stopped_with_its_cause_named() -> None:
    drift = (100e-12, -60e-12)
    twin = _turned(_wave(TwinNoiseConfig(drift_velocity_m_per_s=drift)), np.pi)
    tracker = DriftTracker(twin)
    tracker.start()
    _feed(tracker, twin, 10.0)
    # Measured: the loop otherwise runs into the lattice alias and reports
    # TOO FAST for as long as it runs, never naming the sign. Caught here on
    # the first tracked frame, and the frames after it change nothing.
    assert tracker.state is ToolState.ERROR and not tracker.running
    assert tracker.axes_verified is False
    assert "moved the field AWAY" in tracker.status and "piezo_jog" in tracker.status
    assert not twin.get_piezo_state().jogging


def test_piezo_axes_turned_from_the_images_are_held_once_the_frames_carry_the_angle() -> None:
    # A column's raster is turned from its stage; here the piezo is 30 deg off, and the frames say
    # so as the adapter stamps it.
    drift = (200e-12, 100e-12)
    turn = np.radians(30.0)
    twin = _turned(_wave(TwinNoiseConfig(drift_velocity_m_per_s=drift)), turn)
    tracker = DriftTracker(twin)
    tracker.start()
    times, truth = _feed(tracker, twin, 40.0, scan_to_stage_rotation_rad=-turn)
    assert tracker.state is ToolState.RUNNING and tracker.axes_verified is True
    np.testing.assert_allclose(tracker.drift, drift, atol=5e-12)
    assert np.ptp(truth[times > 20.0], axis=0).max() < 20e-12


def test_a_rotated_scan_pauses_the_feedback_and_says_why() -> None:
    twin = _wave(TwinNoiseConfig())
    tracker = DriftTracker(twin)
    tracker.start()
    _feed(tracker, twin, 0.5, scan_rotation_rad=np.radians(10.0))
    assert tracker.state is ToolState.WAITING and tracker.frames == 0
    assert "scan rotation is +10.0 deg" in tracker.status


def test_stop_stops_the_jog() -> None:
    twin = _wave(TwinNoiseConfig(drift_velocity_m_per_s=(100e-12, 0.0)))
    tracker = DriftTracker(twin)
    tracker.start()
    _feed(tracker, twin, 5.0)
    assert twin.get_piezo_state().jogging
    tracker.stop()
    assert not twin.get_piezo_state().jogging
    assert tracker.state is ToolState.IDLE and not tracker.running


def test_without_live_frames_the_jog_goes_on_and_feedback_resumes_after() -> None:
    drift = (150e-12, -100e-12)
    twin = _wave(TwinNoiseConfig(drift_velocity_m_per_s=drift))
    tracker = DriftTracker(twin)
    tracker.start()
    _feed(tracker, twin, 15.0)
    jog = (twin.get_piezo_state().vx, twin.get_piezo_state().vy)
    tracker.on_live_paused()
    assert tracker.state is ToolState.WAITING and "still correcting" in tracker.status
    # A workflow holds the scan generator for 20 s: nothing registers, the
    # jog carries on at its velocity, the drift stays cancelled open loop.
    twin.acquire_stem_frames(ScanSettings(size_px=512, dwell_time_s=20e-6), ["HAADF"])
    before = twin._sample_offsets_m(1, 0.0, twin.twin_time_s, scan_noise=False)[0]
    assert (twin.get_piezo_state().vx, twin.get_piezo_state().vy) == jog
    _, truth = _feed(tracker, twin, twin.twin_time_s + 20.0)
    assert tracker.state is ToolState.RUNNING and not tracker.measuring
    np.testing.assert_allclose(tracker.drift, drift, atol=5e-12)
    # It holds the field where live view found it again, not where it was.
    assert np.abs(truth[-1] - before).max() < 20e-12


def test_frames_without_time_or_pixel_size_wait_and_say_why() -> None:
    twin = _wave(TwinNoiseConfig())
    tracker = DriftTracker(twin)
    tracker.start()
    tracker.on_frame(np.zeros((8, 8)), {"pixel_size_m": 1e-10})
    assert tracker.state is ToolState.WAITING
    assert "no time or pixel size" in tracker.status


# -- the manager -----------------------------------------------------------------


class _Params(BaseModel):
    pass


class _Counter(Tool):
    name: ClassVar[str] = "counter"
    title: ClassVar[str] = "Counter"
    Params: ClassVar[type[BaseModel]] = _Params

    def __init__(self, microscope: Any) -> None:
        super().__init__(microscope)
        self.seen = 0

    def on_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        self.seen += 1
        self.state = ToolState.RUNNING


class _Broken(_Counter):
    name: ClassVar[str] = "broken"
    title: ClassVar[str] = "Broken"

    def on_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        raise RuntimeError("registration exploded")


def test_the_manager_feeds_running_tools_and_keeps_a_failure_to_its_tool() -> None:
    manager = ToolManager(object(), {"counter": _Counter, "broken": _Broken})  # type: ignore[arg-type]
    changes: list[int] = []
    manager.subscribe(lambda: changes.append(1))
    counter = manager.tool("counter")
    assert isinstance(counter, _Counter)
    manager.on_live_frame(np.zeros((4, 4)), {})
    assert counter.seen == 0 and not changes  # nothing running, nothing fed or said
    assert manager.summary() == ""

    manager.start("counter")
    manager.start("broken")
    assert manager.summary() == "2 tools: counter, broken"
    manager.on_live_frame(np.zeros((4, 4)), {})
    broken = manager.tool("broken")
    assert counter.seen == 1 and counter.state is ToolState.RUNNING
    assert broken.state is ToolState.ERROR and "registration exploded" in broken.status
    assert manager.summary() == "1 tool: counter"

    manager.on_live_paused()
    assert counter.state is ToolState.WAITING and counter.running
    manager.stop_all()
    assert counter.state is ToolState.IDLE and manager.active() == []
    assert changes


class _Slow(_Counter):
    name: ClassVar[str] = "slow"
    title: ClassVar[str] = "Slow"

    def __init__(self, microscope: Any) -> None:
        super().__init__(microscope)
        self.release = threading.Event()
        self.entered = threading.Event()
        self.threads: set[str] = set()
        self.frames_seen: list[int] = []

    def on_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        self.entered.set()
        self.threads.add(threading.current_thread().name)
        assert self.release.wait(5.0)
        self.frames_seen.append(int(info["n"]))
        super().on_frame(data, info)


def test_threaded_the_latest_frame_wins_and_stop_waits_for_the_frame_in_hand() -> None:
    manager = ToolManager(object(), {"slow": _Slow}, threaded=True)  # type: ignore[arg-type]
    slow = manager.tool("slow")
    assert isinstance(slow, _Slow)
    manager.start("slow")
    manager.on_live_frame(np.zeros((4, 4)), {"n": 1})
    assert slow.entered.wait(5.0)  # the worker holds frame 1
    for n in (2, 3, 4):  # arrive while it is busy: only the last survives
        manager.on_live_frame(np.zeros((4, 4)), {"n": n})
    assert manager.dropped == 2
    stopper = threading.Thread(target=manager.stop, args=("slow",))
    stopper.start()
    stopper.join(0.2)
    assert stopper.is_alive()  # Stop does not land in the middle of a frame
    slow.release.set()
    stopper.join(5.0)
    manager.close()
    # Frame 1 finished; 2 and 3 were replaced unseen; 4 was processed only if
    # the worker won the lock before Stop did (the scheduler's call) — and
    # either way never after the stop.
    assert slow.frames_seen in ([1], [1, 4]) and slow.state is ToolState.IDLE
    assert slow.threads == {"autoacem-tools"}
    seen = list(slow.frames_seen)
    manager.on_live_frame(np.zeros((4, 4)), {"n": 5})  # closed: ignored
    assert slow.frames_seen == seen


def test_the_console_offers_the_drift_tracker() -> None:
    assert TOOLS == {"drift_tracker": DriftTracker}


@pytest.mark.parametrize("field", ["recenter_s", "integral_s", "max_speed_m_per_s"])
def test_the_loop_constants_must_be_positive(field: str) -> None:
    with pytest.raises(ValueError):
        DriftTrackerParams(**{field: 0.0})
