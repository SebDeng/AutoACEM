"""Every action costs the column's time (DESIGN §3.43, the model ``action_time``): a stage move
by how far it goes, a tilt, a detector, a register, an alignment load and a flash take what was
measured on a column, a restore moves the stage as a move does, and a frame is stamped on the
twin's clock."""

from __future__ import annotations

import datetime as dt
import json
import threading
import time

import pytest

from autoacem.adapters import twin_actions, twin_facts
from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import ScanSettings, StagePosition, utc_now
from twin_world import trial_twin

UM = 1e-6
FACTS = twin_facts.resolve(twin_facts.DEFAULT_PRESET)


def _twin(**updates: object) -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=1, **updates))  # type: ignore[arg-type]


def _spent(twin: TwinMicroscope, act) -> float:
    before = twin.twin_time_s
    act()
    return twin.twin_time_s - before


@pytest.mark.parametrize(
    ("move", "seconds"),
    [
        ({}, 0.83),  # the command alone: the stage was already there
        ({"x": 0.1 * UM}, 1.75),  # no move under 0.3 um was ever timed: the shortest rung
        ({"x": 5 * UM}, 2.371),
        ({"x": 5 * UM, "y": 5 * UM}, 2.371),  # a diagonal costs its longer axis
        ({"y": 35 * UM}, 3.336 + (4.269 - 3.336) * 15 / 30),  # between the rungs
        ({"x": 650 * UM}, 10.48),
        ({"x": 1000 * UM}, 10.48 + (10.48 - 7.16) * 350 / 350),  # on at the last rungs' speed
        ({"z": 2 * UM}, 0.7),
        ({"alpha": 0.05}, 4.4),
        ({"beta": 0.03, "x": 50 * UM}, 6.9),  # the axes move together: the slowest part
    ],
)
def test_a_move_takes_what_the_column_took_by_its_longest_axis(move, seconds) -> None:
    twin = _twin()
    assert _spent(twin, lambda: twin.move_stage(StagePosition(**move), relative=True)) == (
        pytest.approx(seconds, rel=1e-9)
    )


def test_with_the_model_off_a_move_costs_the_clock_blocks_settles_as_before() -> None:
    from autoacem.config import TwinClockConfig

    clock = TwinClockConfig(stage_settle_s=1.5, tilt_settle_s=4.0)
    twin = _twin(clock=clock, models={"action_time": False})
    assert _spent(twin, lambda: twin.move_stage(StagePosition(x=650 * UM))) == 1.5
    assert _spent(twin, lambda: twin.move_stage(StagePosition(alpha=0.05))) == 5.5


def test_a_restore_moves_the_stage_as_a_move_does_and_a_stuck_axis_stays() -> None:
    twin = _twin()
    snap = twin.snapshot()
    twin.move_stage(StagePosition(x=200 * UM, y=-100 * UM))
    spent = _spent(twin, lambda: twin.restore(snap))
    assert spent == pytest.approx(twin_actions._lateral_s(FACTS.value("time.stage.lateral_s"), 200))
    # A restore teleported through a stuck axis before (DESIGN §3.43): now it stays, as a move's.
    twin.move_stage(StagePosition(x=200 * UM))
    twin.set_stage_stuck("x")
    twin.restore(snap)
    assert twin.get_stage().x == pytest.approx(200 * UM)


def test_a_detector_goes_in_and_out_at_its_timed_speed() -> None:
    twin = _twin()
    assert _spent(twin, lambda: twin.set_detector_inserted("HAADF", False)) == 8.81
    assert _spent(twin, lambda: twin.set_detector_inserted("HAADF", False)) == 0.0  # already out
    assert _spent(twin, lambda: twin.set_detector_inserted("HAADF", True)) == 5.10
    assert _spent(twin, lambda: twin.set_detector_inserted("DF-S", False)) == 3.84
    # A restore that puts it back pays for it too.
    snap = twin.snapshot()
    twin.set_detector_inserted("DF-S", True)
    assert _spent(twin, lambda: twin.restore(snap)) == pytest.approx(0.83 + 3.84)


def test_a_frame_is_stamped_on_the_twins_clock() -> None:
    twin = _twin()
    settings = ScanSettings(size_px=16, dwell_time_s=1e-6)
    (first,) = twin.acquire_stem_frames(settings, ["HAADF"])
    twin.move_stage(StagePosition(x=650 * UM))
    twin.pass_time(60.0)
    (second,) = twin.acquire_stem_frames(settings, ["HAADF"])
    between = (second.metadata.acquired_at - first.metadata.acquired_at).total_seconds()
    took = second.metadata.extra["twin_time_s"] - first.metadata.extra["twin_time_s"]
    # A drift read from two frames' stamps now reads instrument seconds, not the wall's.
    assert between == pytest.approx(took, abs=1e-6) and took > 70.0
    assert first.metadata.acquired_at == twin._epoch + dt.timedelta(
        seconds=first.metadata.extra["twin_time_s"]
    )
    assert twin.frame_truth(second) != {}  # the truth door still knows its own frames
    # Off, the wall clock, as before.
    wall = _twin(models={"action_time": False})
    (frame,) = wall.acquire_stem_frames(settings, ["HAADF"])
    assert abs((utc_now() - frame.metadata.acquired_at).total_seconds()) < 60.0


def test_the_trial_worlds_overheads_say_what_its_clock_charges() -> None:
    assert trial_twin().timing_overheads().scan_s == 1.5


def test_a_register_an_alignment_load_and_a_flash_take_the_columns_time() -> None:
    twin = _twin()
    gui = TwinGuiServer(microscope=twin, steps=1)
    took = _spent(twin, lambda: gui("load_feg_register", {"register": "300kV-STEM", "go": True}))
    assert took == 47.5
    took = _spent(twin, lambda: gui("load_feg_register", {"register": "300kV-TEM", "go": True}))
    assert took == 95.0
    took = _spent(
        twin, lambda: gui("load_alignment_file", {"alignment_file": "300kV-routine", "go": True})
    )
    assert took == 66.0
    twin.set_column_valves(False)
    reply = {}
    took = _spent(twin, lambda: reply.update(json.loads(gui("gun_flash", {"go": True}))))
    assert reply["status"] == "success" and took == 84.5


def test_someone_elses_move_is_logged_as_theirs_and_takes_the_columns_time() -> None:
    twin = _twin()
    took = _spent(twin, lambda: twin.move_as_someone_else(StagePosition(x=50 * UM)))
    assert took == pytest.approx(4.269)
    (move,) = [w for w in twin.write_log() if w["name"] == "move_stage"]
    assert move["actor"] == "someone else"


def test_a_paced_move_reads_as_moving_while_it_goes() -> None:
    twin = _twin(time_scale=0.02)  # a 650 um move sleeps ~0.2 s of wall time
    assert not twin.is_stage_moving()
    mover = threading.Thread(target=lambda: twin.move_stage(StagePosition(x=650 * UM)))
    mover.start()
    time.sleep(0.05)
    seen = twin.is_stage_moving()
    mover.join()
    assert seen and not twin.is_stage_moving()
