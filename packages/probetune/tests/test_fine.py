"""The fine tune on the simulator's crystal: what it does, what it refuses, how it stops."""

from __future__ import annotations

import contextlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probetune.backends.column import AutoScriptColumn, ManualColumn
from probetune.cli import main
from probetune.driver import Driver, StopSignal
from probetune.errors import Refused, RunFailed
from probetune.fine import FineConfig, Knob, run_dose
from probetune.profile import Dose, Profile, ProfileError
from probetune.record import RunModel, read_events
from probetune.report import run_report
from probetune.session import Backends, Paths, open_sim, run_fine

#: Half the shipped frame on half its field: the same pixel and the same dose per frame, in a quarter
#: of the time, so that a whole run takes a few seconds.
_SIZE = 512


@pytest.fixture(scope="module")
def small() -> Profile:
    shipped = Profile.load("acem_spectra_ultra_300kv")
    fine = shipped.fine
    return replace(
        shipped,
        fine=replace(
            fine,
            size_px=_SIZE,
            shape_field_m=fine.shape_field_m / 2,
            score_field_m=fine.score_field_m / 2,
        ),
    )


@pytest.fixture
def crystal(small: Profile, paths: Paths) -> Backends:
    backends = open_sim(small, paths, seed=5, fresh=True)
    backends.corrector.gateway.start_crystal()
    return backends


def _named(result: dict, name: str) -> list[dict]:
    return [e for e in read_events(Path(result["record"])) if e["event"] == name]


def _notes(result: dict) -> str:
    return " | ".join(n["text"] for n in _named(result, "note"))


@pytest.fixture(scope="module")
def whole_run(small: Profile, tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """One whole fine tune, which several tests read."""
    paths = Paths.under(tmp_path_factory.mktemp("whole"))
    backends = open_sim(small, paths, seed=5, fresh=True)
    gateway = backends.corrector.gateway
    gateway.start_crystal()
    start = dict(gateway.state)
    result = run_fine(backends, small, paths, gui_idle=True)
    return SimpleNamespace(
        result=result, backends=backends, gateway=gateway, paths=paths, start=start,
        model=RunModel.from_file(Path(result["record"])),
    )


# -- a whole run ----------------------------------------------------------------------------


def test_a_fine_tune_rounds_the_columns_and_takes_a2_towards_zero(whole_run) -> None:
    run = whole_run
    assert run.result["status"] == "done", run.result["reason"]
    assert run.result["written"] is not None
    assert abs(run.gateway.state["A2"]) < 0.5 * abs(run.start["A2"])
    looks = {v.label: v for v in run.model.looks}
    assert looks["survey"].size(3) > 0.03
    assert looks["final"].size(3) < 0.02
    # The second ruler agrees: the final frame is sharper than the first.
    assert looks["final"].score > looks["survey"].score


def test_it_goes_a2_first_then_the_stigmator_and_the_objective(whole_run) -> None:
    events = [e["event"] for e in read_events(Path(whole_run.result["record"]))]
    assert events.index("fit") < events.index("scan")
    axes = [(e["knob"], e["axis"]) for e in _named(whole_run.result, "scan")]
    assert axes[:3] == [("stig", "x"), ("stig", "y"), ("focus", "z")]


def test_it_leaves_the_beam_blanked_and_the_field_as_it_found_it(whole_run, small: Profile) -> None:
    column = whole_run.backends.column
    assert column.blanked is True
    assert column.field_m == small.tableau.field_m
    assert column.frames > 0


def test_it_writes_a2_and_no_other_corrector_term(whole_run) -> None:
    ledger = whole_run.backends.corrector.ledger
    assert set(ledger.outstanding()) == {"A2"}
    assert list(ledger.outstanding()["A2"]) == pytest.approx(whole_run.result["written"], abs=1e-12)
    assert whole_run.model.writes_sent() == len(ledger.live())


def test_it_stays_inside_the_dose_it_said(whole_run, small: Profile) -> None:
    assert whole_run.result["dose_e_per_a2"] == pytest.approx(run_dose(small), rel=1e-9)
    assert run_dose(small) < small.fine.dose_budget_e_per_a2


def test_the_record_keeps_every_frame_under_a_name_any_file_system_takes(whole_run) -> None:
    for look in whole_run.model.looks:
        path = Path(look.image)
        assert path.exists()
        assert path.parent.name == Path(whole_run.result["record"]).stem
        assert not set(path.name) & set(' +<>:"|?*')
    stack = next(v for v in whole_run.model.looks if v.label == "survey")
    assert np.load(stack.image).shape == (_SIZE, _SIZE)
    assert np.load(stack.cell).shape == (64, 64)


def test_the_report_says_what_the_run_did(whole_run) -> None:
    text = run_report(whole_run.model)
    for words in ("lattice:", "survey", "fit A2", "scan A1.1 x", "final"):
        assert words in text, words
    json.dumps(whole_run.result, default=str)  # a script can have it


def test_each_field_reads_on_its_own_lattice(whole_run) -> None:
    """The simulator's calibration differs by field, as the column's does. On the small field's g, the
    wide frames' triangle would smear away, and an uncorrected A2 would read as nothing to do."""
    assert len(whole_run.model.lattices) == 2
    g_small, g_wide = (np.array(lat["g"]) for lat in whole_run.model.lattices)
    assert 0.002 < np.abs(g_small - g_wide).max() / 2.56 < 0.02
    survey = next(v for v in whole_run.model.looks if v.label == "survey")
    same_focus = next(v for v in whole_run.model.looks if v.focus_m == 0.0)
    assert same_focus.size(3) == pytest.approx(survey.size(3), rel=0.3)


# -- what it decides ----------------------------------------------------------------------------


def test_one_focus_does_not_decide_that_there_is_nothing_to_do(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    # At exact focus this A2 reads round on the simulator, as real STO read 0.011 at +4 nm with A2 in.
    gateway = crystal.corrector.gateway
    gateway.state["C1"] = 0j
    gateway.state["A1"] = 0j
    gateway.state["A2"] = complex(-78e-9, 70e-9)
    result = run_fine(crystal, small, paths, gui_idle=True)
    looks = RunModel.from_file(Path(result["record"])).looks
    assert next(v for v in looks if v.label == "survey").size(3) < 0.02
    assert max(v.size(3) for v in looks if v.focus_m is not None) > 0.02
    assert _named(result, "fit"), "it went on to read the response, at the focus where it shows"
    back = [e for e in _named(result, "knob") if e["why"] == "A2: focus back"]
    assert back and back[0]["after"] == pytest.approx([0.0], abs=1e-15)


def test_a_shape_the_site_can_produce_is_left_alone(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    gateway = crystal.corrector.gateway
    start = gateway.state["A2"]
    result = run_fine(crystal, small, paths, FineConfig(site_fold=3), gui_idle=True)
    assert result["status"] == "done"
    assert "the crystal's own" in _notes(result)
    assert not _named(result, "kick")
    assert gateway.state["A2"] == start
    assert _named(result, "scan"), "the stigmator and the objective are still tuned"


def test_a_write_that_rounds_the_columns_by_blurring_them_is_taken_back(
    small: Profile, paths: Paths
) -> None:
    # Large enough that m = 3 falls whichever way A2 goes. The score does not.
    backends = open_sim(small, paths, seed=5, fresh=True)
    gateway = backends.corrector.gateway
    now = gateway.scenario.crystal
    gateway.scenario = replace(
        gateway.scenario, crystal=replace(now, start={**now.start, "A2": (-78e-9, 70e-9)})
    )
    gateway.start_crystal()
    start = gateway.state["A2"]
    result = run_fine(backends, small, paths, gui_idle=True)
    assert result["status"] == "done"
    assert "A2 taken back" in _notes(result)
    assert gateway.state["A2"] == pytest.approx(start, abs=1e-12)
    assert result["written"] is None
    # And it looks again before it says anything: the last stack comes after the inverse write.
    events = read_events(Path(result["record"]))
    last_kick = max(i for i, e in enumerate(events) if e["event"] == "kick")
    assert any(e["event"] == "look" and e["tag"] == "final" for e in events[last_kick:])


def test_a_response_within_the_drift_is_not_written(small: Profile, paths: Paths) -> None:
    tiny = replace(small, fine=replace(small.fine, a2_kick_m=0.05e-9))
    backends = open_sim(tiny, paths, seed=5, fresh=True)
    gateway = backends.corrector.gateway
    gateway.start_crystal()
    start = gateway.state["A2"]
    result = run_fine(backends, tiny, paths, gui_idle=True)
    assert result["status"] == "done"
    assert not _named(result, "fit")[0]["clear"]
    assert "A2 not written" in _notes(result)
    assert gateway.state["A2"] == pytest.approx(start, abs=1e-12)


def test_a_frame_with_no_lattice_ends_before_anything_moves(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    column = crystal.column
    column.renderer = lambda size, dwell, field: np.random.default_rng(1).normal(100.0, 10.0, (size, size))
    start = list(column.stig), column.defocus
    result = run_fine(crystal, small, paths, gui_idle=True)
    assert result["status"] == "failed"
    assert not crystal.corrector.ledger.live()
    assert (list(column.stig), column.defocus) == start
    assert column.blanked is True


def test_a_dry_run_looks_once_and_moves_nothing(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    gateway = crystal.corrector.gateway
    before = dict(gateway.state)
    result = run_fine(crystal, small, paths, FineConfig(dry_run=True))
    assert result["status"] == "done"
    assert gateway.state == before
    assert crystal.column.stig == [0.0, 0.0] and crystal.column.defocus == 0.0
    assert crystal.column.frames == small.fine.shape_frames
    assert not _named(result, "knob") and not _named(result, "kick")
    assert "at this focus" in result["reason"]


# -- the beam, and a stop ---------------------------------------------------------------------------


def test_the_beam_is_closed_after_every_frame(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    column = crystal.column
    original = column.acquire_frame
    open_at_start = []

    def acquire(size: int, dwell: float) -> np.ndarray:
        open_at_start.append(column.blanked is False)
        return original(size, dwell)

    column.acquire_frame = acquire
    run_fine(crystal, small, paths, gui_idle=True)
    assert open_at_start and not any(open_at_start)


def test_a_blanker_that_does_not_close_ends_the_run(small: Profile, paths: Paths) -> None:
    backends = open_sim(small, paths, seed=3, fresh=True)
    backends.corrector.gateway.start_crystal()
    backends.column.fail_to_blank = True
    result = run_fine(backends, small, paths, gui_idle=True)
    assert result["status"] == "failed"
    assert "blanker" in result["reason"]
    assert backends.column.frames == 1


def test_a_stop_says_what_still_stands_and_a_second_run_does_no_harm(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    gateway = crystal.corrector.gateway
    start = gateway.state["A2"]
    stop = StopSignal()

    def sink(event: dict) -> None:
        if event["event"] == "kick":
            stop.request("the test's stop")

    result = run_fine(crystal, small, paths, gui_idle=True, stop=stop, sinks=[sink])
    assert result["status"] == "stopped"
    assert crystal.column.blanked is True
    assert "A2 sent" in result["left"]
    # Nothing more went out, the field included, and the end says so.
    assert "field is left at" in result["reason"]
    stopped_at = gateway.state["A2"]
    assert stopped_at != start
    # A second run finds the field for itself, and is judged by the same two rulers. With a large A2
    # it may well not mend it, and then it says so: the way back from there is a reload.
    again = run_fine(crystal, small, paths, gui_idle=True)
    assert again["status"] == "done", again["reason"]
    assert abs(gateway.state["A2"]) <= abs(stopped_at) + 1e-12
    assert again["written"] is not None or "A2" in _notes(again)


def test_a_stop_holding_a_focus_says_so(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    stop = StopSignal()

    def sink(event: dict) -> None:
        if event["event"] == "knob" and event["name"] == "focus":
            stop.request("the test's stop")

    result = run_fine(crystal, small, paths, gui_idle=True, stop=stop, sinks=[sink])
    assert result["status"] == "stopped"
    assert crystal.column.defocus != 0.0
    assert "the objective moved by" in result["left"]


def test_a_stop_during_a_stack_still_counts_its_beam_time(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    stop = StopSignal()
    original = crystal.column.acquire_frame

    def stop_on_second(size: int, dwell: float) -> np.ndarray:
        if crystal.column.frames == 1:
            stop.request("the test's stop")
        return original(size, dwell)

    crystal.column.acquire_frame = stop_on_second
    result = run_fine(crystal, small, paths, gui_idle=True, stop=stop)
    assert result["status"] == "stopped"
    model = RunModel.from_file(Path(result["record"]))
    assert model.beam_s > 0.0


# -- the caps -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "by"), [("stig", 0.005), ("focus", 50e-9)])
def test_a_knob_goes_to_its_target_in_one_call(
    crystal: Backends, small: Profile, name: str, by: float
) -> None:
    column = crystal.column
    sent: list[float] = []
    original_stig, original_focus = column.set_stigmator, column.set_defocus_m

    def set_stig(x: float, y: float) -> None:
        sent.append(x)
        original_stig(x, y)

    def set_focus(value: float) -> None:
        sent.append(value)
        original_focus(value)

    column.set_stigmator, column.set_defocus_m = set_stig, set_focus

    def plan():
        yield Knob("x", name, by, 0.0, "a large move")

    result = Driver(crystal.corrector, column, small).run(plan(), {"mode": "fine"})
    assert result["status"] == "done"
    assert sent == pytest.approx([by])


@pytest.mark.parametrize(
    ("name", "by", "words"),
    [("stig", 0.1, "policy.max_stig"), ("focus", 600e-9, "by Z")],
)
def test_the_driver_holds_each_knob_to_its_limit(
    crystal: Backends, small: Profile, name: str, by: float, words: str
) -> None:
    def plan():
        yield Knob("x", name, by, 0.0, "too far")

    result = Driver(crystal.corrector, crystal.column, small).run(plan(), {"mode": "fine"})
    assert result["status"] == "refused"
    assert words in result["reason"]
    assert crystal.column.stig == [0.0, 0.0] and crystal.column.defocus == 0.0


def test_a_knob_that_is_off_is_refused_by_the_driver_too(crystal: Backends, small: Profile) -> None:
    crystal.corrector.policy = replace(crystal.corrector.policy, knobs="off")

    def plan():
        yield Knob("x", "focus", 1e-9, 0.0, "off")

    result = Driver(crystal.corrector, crystal.column, small).run(plan(), {"mode": "fine"})
    assert result["status"] == "refused"
    assert crystal.column.defocus == 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_an_objective_near_its_limit_is_refused_before_any_dose(
    crystal: Backends, small: Profile, paths: Paths, sign: float
) -> None:
    start = sign * (small.policy.max_focus_m - 1e-9)
    crystal.column.defocus = start
    with pytest.raises(Refused, match="by Z"):
        run_fine(crystal, small, paths, gui_idle=True)
    assert crystal.column.defocus == start
    assert crystal.column.frames == 0


def test_a_stigmator_near_its_limit_is_refused_before_any_dose(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    crystal.column.stig = [small.policy.max_stig - 0.001, 0.0]
    with pytest.raises(Refused, match="policy.max_stig"):
        run_fine(crystal, small, paths, gui_idle=True)
    assert crystal.column.frames == 0


def test_a_ledger_near_its_cap_is_refused_before_any_dose(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    for _ in range(3):
        crystal.corrector.nudge("A2", (0.0, 290e-9), gui_idle=True, run="earlier", why="the tune")
    with pytest.raises(Refused, match="max_total_m"):
        run_fine(crystal, small, paths, gui_idle=True)
    assert crystal.column.frames == 0


def test_a_field_that_does_not_take_is_refused(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    crystal.column.set_field_of_view_m = lambda value: None  # clamped, or held by another hand
    result = run_fine(crystal, small, paths, gui_idle=True)
    assert result["status"] == "refused"
    assert "the field reads" in result["reason"]
    assert crystal.column.frames == 0


def test_a_field_changed_by_hand_mid_run_ends_it_and_says_what_stands(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    def sink(event: dict) -> None:
        if event["event"] == "kick":
            crystal.column.field_m = 5e-7

    result = run_fine(crystal, small, paths, gui_idle=True, sinks=[sink])
    assert result["status"] == "refused"
    assert "the field reads" in result["reason"]
    assert "A2 sent" in result["left"]


# -- refusals before any dose -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"knobs": "off"}, "policy.knobs is off"),
        ({"measure": "off"}, "policy.measure is off"),
        ({"writes": "off"}, "policy.writes"),
        ({"semantics": "unknown"}, "policy.semantics"),
    ],
)
def test_it_refuses_what_it_could_not_finish(
    crystal: Backends, small: Profile, paths: Paths, changes: dict, words: str
) -> None:
    crystal.corrector.policy = replace(crystal.corrector.policy, **changes)
    with pytest.raises(Refused, match=words):
        run_fine(crystal, small, paths, gui_idle=True)
    assert crystal.column.frames == 0


def test_it_needs_the_operators_word_about_the_s_corr_gui(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    with pytest.raises(Refused, match="--gui-idle"):
        run_fine(crystal, small, paths, gui_idle=False)
    assert crystal.column.frames == 0


def test_it_cannot_run_by_hand(crystal: Backends, small: Profile, paths: Paths) -> None:
    by_hand = Backends(crystal.corrector, ManualColumn(), "by hand")
    with pytest.raises(Refused, match="--autoscript-host"):
        run_fine(by_hand, small, paths, gui_idle=True)


def test_a_run_past_the_dose_budget_is_refused(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    tight = replace(small, fine=replace(small.fine, dose_budget_e_per_a2=1000.0))
    with pytest.raises(Refused, match="dose_budget"):
        run_fine(crystal, tight, paths, gui_idle=True)
    assert crystal.column.frames == 0


def test_a_current_that_is_not_known_is_refused(
    crystal: Backends, small: Profile, paths: Paths
) -> None:
    unknown = replace(small, dose=Dose(current_pa=None))
    with pytest.raises(Refused, match="current_pa"):
        run_fine(crystal, unknown, paths, gui_idle=True)
    assert crystal.column.frames == 0


# -- the profile --------------------------------------------------------------------------------


def test_the_shipped_profile_leaves_the_knobs_off() -> None:
    assert Profile.load("acem_spectra_ultra_300kv").policy.knobs == "off"


def test_a_local_policy_turns_them_on_and_can_tighten_their_caps(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    local.write_text('[policy]\nknobs = "on"\nmax_stig = 0.003\n', encoding="utf-8")
    profile = Profile.load("acem_spectra_ultra_300kv", policy=local)
    assert profile.policy.knobs == "on" and profile.policy.max_stig == 0.003


@pytest.mark.parametrize(
    "table",
    [
        {"fine": {"shape_framez": 8}},
        {"policy": {"knobs": "maybe"}},
        {"policy": {"max_focus_m": -1.0}},
    ],
)
def test_a_misspelt_or_impossible_setting_is_refused(table: dict) -> None:
    terms = ("A1", "A2", "B2", "C3", "S3", "A3", "D4", "B4", "A4", "WD", "C1")
    base = {
        "probe": {"alpha_mrad": 30.0, "kv": 300.0},
        "noise_m": dict.fromkeys(terms, 1e-9),
        "gain": dict.fromkeys(terms, 1.0),
    }
    with pytest.raises(ProfileError):
        Profile.from_dict({**base, **table})


# -- the microscope's client ----------------------------------------------------------------------


def _fake_client(frame: np.ndarray) -> SimpleNamespace:
    optics = SimpleNamespace(
        scan_field_of_view=2.5e-7,
        blanker=SimpleNamespace(blank=lambda: None, unblank=lambda: None, is_beam_blanked=True),
        stigmators=SimpleNamespace(condenser_stigmator=SimpleNamespace(x=0.1, y=-0.2)),
        focusing=SimpleNamespace(stem=SimpleNamespace(objective=SimpleNamespace(defocus=5e-9))),
    )
    calls: list = []

    def acquire(detectors: list, size: int, dwell: float) -> list:
        calls.append((detectors, size, dwell))
        return [SimpleNamespace(data=frame)]

    return SimpleNamespace(
        optics=optics, acquisition=SimpleNamespace(acquire_stem_images=acquire), calls=calls
    )


def test_autoscript_is_called_by_its_own_names_and_units() -> None:
    client = _fake_client(np.ones((8, 8), dtype=np.uint16))
    column = AutoScriptColumn(
        "h", client=client, point=lambda x, y: SimpleNamespace(x=x, y=y, built=True)
    )
    assert column.can_image
    frame = column.acquire_frame(8, 1e-6)
    assert frame.dtype == float and frame.shape == (8, 8)
    assert client.calls == [(["HAADF"], 8, 1e-6)]
    column.set_field_of_view_m(1e-8)
    assert client.optics.scan_field_of_view == 1e-8
    assert column.stigmator() == (0.1, -0.2)
    column.set_stigmator(0.3, 0.4)
    written = client.optics.stigmators.condenser_stigmator
    assert (written.x, written.y, written.built) == (0.3, 0.4, True)
    assert column.defocus_m() == 5e-9
    column.set_defocus_m(7e-9)
    assert client.optics.focusing.stem.objective.defocus == 7e-9


def test_a_frame_that_does_not_come_back_is_a_named_failure() -> None:
    release = threading.Event()
    client = _fake_client(np.ones((8, 8)))
    client.acquisition.acquire_stem_images = lambda *_: release.wait(5.0)
    column = AutoScriptColumn("h", client=client, timeout_s=0.05)
    try:
        with pytest.raises(RunFailed, match="a frame"):
            column.acquire_frame(8, 1e-6)
    finally:
        release.set()


def test_a_call_given_up_on_does_not_go_out_later() -> None:
    """A wedged read holds the lock. A write queued behind it times out; once the wedge clears, nobody
    is in charge of that write, so it must not go out. A blank still must."""
    release = threading.Event()
    client = _fake_client(np.ones((8, 8)))
    objective = client.optics.focusing.stem.objective
    blanks: list[int] = []
    client.optics.blanker.blank = lambda: blanks.append(1)
    column = AutoScriptColumn("h", client=client, timeout_s=0.05)

    def hold() -> None:
        with contextlib.suppress(RunFailed):
            column._call("wedge", lambda: release.wait(5.0))

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    while not column._lock.locked():
        pass
    with pytest.raises(RunFailed):
        column.set_defocus_m(99e-9)
    with pytest.raises(RunFailed):
        column.blank()
    release.set()
    holder.join(5.0)
    for _ in range(200):
        if blanks:
            break
        threading.Event().wait(0.01)
    assert objective.defocus == 5e-9
    assert blanks == [1]


def test_a_frame_gets_its_own_scan_time_beside_the_timeout() -> None:
    seen: list = []
    client = _fake_client(np.ones((8, 8)))
    column = AutoScriptColumn("h", client=client, timeout_s=20.0)
    original = column._call

    def spy(what, fn, *, extra_s=0.0, late_ok=False):
        seen.append((what, extra_s))
        return original(what, fn, extra_s=extra_s, late_ok=late_ok)

    column._call = spy
    column.acquire_frame(1024, 4e-6)
    assert seen[0][1] == pytest.approx(1024**2 * 4e-6)


# -- the command line -----------------------------------------------------------------------------


@pytest.fixture
def where(tmp_path: Path) -> list[str]:
    shipped = Path(__file__).parents[1] / "src/probetune/profiles/acem_spectra_ultra_300kv.toml"
    text = shipped.read_text(encoding="utf-8")
    for old, new in (
        ("size_px = 1024", f"size_px = {_SIZE}"),
        ("shape_field_m = 1.0e-8", "shape_field_m = 0.5e-8"),
        ("score_field_m = 3.706e-8", "score_field_m = 1.853e-8"),
    ):
        assert old in text
        text = text.replace(old, new)
    profile = tmp_path / "small.toml"
    profile.write_text(text, encoding="utf-8")
    return ["--backend", "sim", "--state-dir", str(tmp_path / "s"), "--profile", str(profile)]


def test_fine_from_the_command_line(where: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fine", *where, "--gui-idle", "--json", "--seed", "5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "done"
    assert main(["report", result["record"]]) == 0
    assert "survey" in capsys.readouterr().out


def test_a_dry_run_from_the_command_line_needs_no_word(
    where: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fine", *where, "--dry-run", "--seed", "5"]) == 0
    assert "nothing moved" in capsys.readouterr().out


def test_fine_refused_says_why_and_exits_non_zero(
    where: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["fine", *where]) == 2
    assert "--gui-idle" in capsys.readouterr().err


def test_a_second_fine_tune_on_the_simulator_starts_where_the_first_left_it(
    small: Profile, paths: Paths
) -> None:
    first = open_sim(small, paths, seed=3, fresh=True)
    first.corrector.gateway.start_crystal()
    first.corrector.gateway.state["A2"] = 5e-9 + 0j
    first.corrector.gateway._save()
    first.column.set_stigmator(0.001, 0.0)
    second = open_sim(small, paths, seed=4)
    second.corrector.gateway.start_crystal()
    assert second.corrector.gateway.state["A2"] == 5e-9 + 0j
    assert second.column.stig == [0.001, 0.0]
    second.corrector.gateway.reload()
    assert not second.corrector.gateway.on_crystal
