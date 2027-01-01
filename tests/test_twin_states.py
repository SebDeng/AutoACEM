"""States the column can be in, as the twin's doors (DESIGN §3.37): each shows where the column
shows it, and the truth keeps every door and every write with the twin's time."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.gui_twin import TwinGuiServer
from autoacem.adapters.twin_weather import with_weather
from autoacem.config import create_microscope, load_config
from autoacem.errors import AdapterError
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.trial import twin_tools
from twin_world import TRIAL, UM, centre, mid, trial_twin

WEATHER = Path(__file__).resolve().parents[1] / "configs" / "twin-weather.yaml"


def _on(place: str):
    """The trial's twin in STEM over one part of its first lamella, valves open, screen in."""
    twin = trial_twin()
    centre(twin, *mid(twin._sample.lamella_parts()[0][place]))
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    return twin, twin_tools.caller(twin)


def _frame(twin) -> np.ndarray:
    twin.unblank_beam()
    frame = twin.acquire_stem_frames(ScanSettings(size_px=128, dwell_time_s=2e-6), ["HAADF"])
    return np.asarray(frame[0].data, dtype=float)


def _base(tmp_path: Path, tool: str) -> list[str]:
    return ["--backend", "sim", "--state-dir", str(tmp_path / tool)]


def test_a_twin_left_alone_is_a_healthy_column() -> None:
    twin = trial_twin()
    states = twin.column_states()
    assert states["vacuum"] == "Ready" and states["gateway_up"] and states["high_tension_v"] is None
    assert states["stuck"] == [] and twin.door_log() == []
    twin.set_column_valves(True)
    (last,) = [w for w in twin.write_log() if w["name"] == "set_column_valves"]
    assert last["state"] == "open" and last["twin_s"] >= 0.0 and last["actor"] == "operator"


def test_a_write_made_as_another_actor_is_logged_as_theirs_and_stays_off_the_bus() -> None:
    from autoacem.events import EventBus

    twin = trial_twin()
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(lambda event: seen.append(event.payload.get("name", "")))
    twin._events = bus
    twin.set_defocus(1e-9)
    with twin.acting_as("someone else"):
        twin.set_defocus(2e-9)
    twin.set_defocus(3e-9)
    actors = [(w["name"], w["actor"]) for w in twin.write_log() if w["name"] == "set_defocus"]
    assert actors == [("set_defocus", "operator"), ("set_defocus", "someone else"), ("set_defocus", "operator")]
    # The other write moved the column all the same; the operator's software never sent it.
    assert seen.count("set_defocus") == 2
    with pytest.raises(AdapterError), twin.acting_as(""):
        pass


def test_a_vacuum_that_leaves_ready_closes_the_valves_and_darkens_the_frames(tmp_path) -> None:
    twin, call = _on("window")
    lit = _frame(twin)
    twin.set_vacuum("Not Ready", close_valves=True)
    state = twin.get_tem_state()
    assert state.vacuum == "Not Ready" and state.column_valves == "closed"
    dark = _frame(twin)
    assert dark.std() < 0.2 * lit.std()
    # The tools read the same words and refuse before they act.
    look = call("zonewalk", ["look", *_base(tmp_path, "zonewalk"), "--current-pa", "87.5", "--budget", "1e9", "--json"])
    assert not look.done and "vacuum" in look.reason.lower()
    (door,) = twin.door_log()
    assert door["door"] == "set_vacuum" and door["word"] == "Not Ready" and door["close_valves"]


def test_a_high_tension_that_tripped_leaves_no_beam_anywhere(tmp_path) -> None:
    twin, call = _on("cap")
    lit = _frame(twin)
    twin.set_high_tension(0.0)
    assert _frame(twin).std() < 0.2 * lit.std()
    assert twin.measure_screen_current() == 0.0
    twin.set_field_of_view(2.470439e-7)
    blind = call("probetune", ["measure", "c1a1", *_base(tmp_path, "probetune")])
    assert not blind.done and "Image contrast too low" in blind.reason
    twin.set_high_tension(None)
    assert _frame(twin).std() > 0.5 * lit.std()
    with pytest.raises(AdapterError):
        twin.set_high_tension(-1.0)


def test_a_gateway_that_is_not_running_refuses_its_port(tmp_path, capsys) -> None:
    """`probetune status` names it at once, and a measurement does not read it as a probe width."""
    from probetune import cli as probetune_cli

    twin, call = _on("cap")
    twin.set_field_of_view(2.470439e-7)
    twin.set_gateway(False)
    tune = call("probetune", ["measure", "c1a1", *_base(tmp_path, "probetune")])
    assert not tune.done and "gateway does not answer" in tune.reason
    assert "ConnectionRefusedError" in tune.reason
    with twin_tools.on_twin(twin, "probetune"):
        probetune_cli.main(["status", *_base(tmp_path, "probetune"), "--json"])
    checks = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    (gateway,) = [c for c in checks if "gateway" in c["name"]]
    assert not gateway["ok"] and "ConnectionRefusedError" in gateway["detail"]
    twin.set_gateway(True)
    assert call("probetune", ["measure", "c1a1", *_base(tmp_path, "probetune")]).done


def test_the_gui_answers_with_what_its_doors_set() -> None:
    twin = trial_twin()
    gui = TwinGuiServer(microscope=twin, steps=1)
    twin.set_gui(level="L1", dialogs=["Vacuum warning"], needs_person=["gun_flash"], stale_reads=1)
    assert json.loads(gui("system_health", {}))["max_level_now"] == "L1"
    assert "Vacuum warning" in gui("list_dialogs", {})
    assert json.loads(gui("gun_flash", {"go": True}))["status"] == "confirmation_required"
    twin.set_gui(needs_person=[], dialogs=[])
    assert gui("list_dialogs", {}) == "no dialogs open"
    assert gui("gun_flash", {"go": False}) == "plan: no fresh instrument reading yet"
    assert "flash the gun" in gui("gun_flash", {"go": False})


def test_the_gun_panel_and_a_flash_that_fails_its_check() -> None:
    """A flash that fails its own check must not read as "flashed"."""
    twin = trial_twin()
    gui = TwinGuiServer(microscope=twin, steps=1, advised=False)
    twin.set_gun(emission_ua=3.1, advised=True, flash_fails=True)
    panel = gui("read_text", {"window": gui.names.gun_window})
    assert "Emission 3.1" in panel and "Flashing advised" in panel
    failed = json.loads(gui("gun_flash", {"go": True}))
    assert failed["status"] == "failed" and "check" in failed["reason"]
    twin.set_gun(flash_fails=False)
    assert json.loads(gui("gun_flash", {"go": True}))["status"] == "success"
    assert "Flashing advised" not in gui("read_text", {"window": gui.names.gun_window})


def test_another_holder_reads_its_word_and_a_single_tilt_has_no_beta() -> None:
    twin = trial_twin()
    twin.set_holder("SingleTilt")
    assert twin.get_tem_state().holder == "SingleTilt"
    assert twin.get_stage_limits()["beta"] == (0.0, 0.0)
    twin.set_holder(None)
    assert twin.get_holder_type() == "DoubleTilt"
    assert twin.get_stage_limits()["beta"][1] > 0.0


def test_a_stuck_axis_reads_where_it_stopped() -> None:
    twin = trial_twin()
    here = twin.get_stage()
    twin.set_stage_stuck("x")
    twin.move_stage(StagePosition(x=here.x + 2 * UM, y=here.y + 2 * UM))
    there = twin.get_stage()
    assert there.x == pytest.approx(here.x) and there.y == pytest.approx(here.y + 2 * UM)
    twin.set_stage_stuck("x", False)
    twin.move_stage(StagePosition(x=here.x + 2 * UM))
    assert twin.get_stage().x == pytest.approx(here.x + 2 * UM)
    with pytest.raises(AdapterError):
        twin.set_stage_stuck("gamma")


def test_someone_else_at_the_console_moves_the_stage_and_the_truth_says_who() -> None:
    """A stage move that no journal explains: the twin's truth names the door."""
    twin = trial_twin()
    here = twin.get_stage()
    twin.move_as_someone_else(StagePosition(x=here.x + 37 * UM, beta=math.radians(-7.67)))
    there = twin.get_stage()
    assert there.x == pytest.approx(here.x + 37 * UM)
    assert there.beta == pytest.approx(math.radians(-7.67))
    (door,) = twin.door_log()
    assert door["door"] == "move_as_someone_else" and "x" in door and "beta" in door


def test_time_passes_and_the_weather_with_it() -> None:
    twin = create_microscope(with_weather(load_config(TRIAL), WEATHER))
    before, drift = twin.twin_time_s, twin.weather_state()["A1"]
    twin.pass_time(1200.0)
    assert twin.twin_time_s == pytest.approx(before + 1200.0)
    assert twin.weather_state()["A1"] != drift
    with pytest.raises(AdapterError):
        twin.pass_time(-1.0)
    assert twin.door_log()[-1] == {"twin_s": pytest.approx(before + 1200.0), "door": "pass_time",
                                   "seconds": 1200.0}
