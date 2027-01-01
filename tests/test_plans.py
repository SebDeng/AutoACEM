"""The plan protocol as a specification.

Two bands. The first drives plans with canned replies, so a search's control
logic — step halving, direction flips, the stopping rule — is a pure unit test
in milliseconds with no instrument, no store and no threads. The second drives
the real driver against the twin, because the guarantees the driver makes
(bounds refused before the write, scopes unwound by the driver, a stop that
keeps what it earned) are only worth anything against a real column.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError, SafetyError
from autoacem.events import EventBus
from autoacem.instrument.types import BeamShift, OpticalMode, ScanSettings, StagePosition
from autoacem.plans import (
    BEAM_SHIFT_AXES,
    BEAM_SHIFT_KEEP_AXES,
    Acquire,
    Axis,
    Bound,
    Mark,
    Move,
    PlanDriver,
    Read,
    Scope,
    Set,
    Shift,
    Stash,
    Stopped,
    guard,
    hill_climb,
    measure,
    probe,
    scoped,
    shift_beam,
    sweep,
)
from autoacem.plans.messages import Earn
from autoacem.plans.metrics import METRICS, metric, normalized_variance
from autoacem.plans.testing import landscape_responder, run_scripted
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine, Recipe, RecipeContext

SETTINGS = ScanSettings(size_px=32, dwell_time_s=1e-6)


def _make_stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, EventBus, Engine]:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, particle_count=200))
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, bus, Engine(twin, store, bus)


def _ctx(twin: TwinMicroscope, store: DataStore, bus: EventBus) -> RecipeContext:
    return RecipeContext(
        microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="test"
    )


# -- band 1: pure control logic, no instrument -------------------------------


def test_hill_climb_finds_the_peak_of_a_known_landscape() -> None:
    """A parabola peaked at 30 nm: the walk must land on it, not near it."""
    peak = 3e-8
    respond = landscape_responder(
        lambda state: 1.0 - abs(state["defocus"] - peak) * 1e7,
        start={"defocus": 0.0},
    )
    plan = hill_climb(
        [Axis.defocus()],
        settings=SETTINGS,
        detector="HAADF",
        metric=normalized_variance,
        initial_step=4e-8,
        min_step=1e-9,
        max_iterations=64,
        prefix="probe",
        revert_rejected=False,
    )
    _messages, result = run_scripted(plan, respond)
    assert result.best[Axis.defocus()] == pytest.approx(peak, abs=2e-9)
    assert result.best_metric > result.start_metric
    assert result.improvement > 0


def test_hill_climb_halves_the_step_and_flips_direction_on_a_rejection() -> None:
    """The documented walk: a rejected candidate flips the sign and halves."""
    respond = landscape_responder(
        lambda state: -abs(state["defocus"]),  # peak at 0, we start there
        start={"defocus": 0.0},
    )
    plan = hill_climb(
        [Axis.defocus()],
        settings=SETTINGS,
        detector="HAADF",
        metric=normalized_variance,
        initial_step=8e-9,
        min_step=2e-9,
        max_iterations=64,
        prefix="probe",
        revert_rejected=False,
    )
    messages, result = run_scripted(plan, respond)
    setpoints = [m.value for m in messages if isinstance(m, Set)]
    # Every candidate is rejected (we start on the peak), so the walk is
    # +8, -4, +2 nm and then stops because 1 nm < min_step.
    assert setpoints == pytest.approx([8e-9, -4e-9, 2e-9])
    assert result.best[Axis.defocus()] == pytest.approx(0.0)
    assert result.iterations == 4


def test_revert_rejected_is_the_only_difference_between_the_two_tuners() -> None:
    """The asymmetry between the two, stated in one place."""

    def walk(revert: bool) -> list[Set]:
        respond = landscape_responder(
            lambda state: -abs(state["A1.x"]), start={"A1.x": 0.0}
        )
        plan = hill_climb(
            [Axis.control("A1.x")],
            settings=SETTINGS,
            detector="HAADF",
            metric=normalized_variance,
            initial_step=8e-9,
            min_step=4e-9,
            max_iterations=8,
            prefix="probe",
            revert_rejected=revert,
        )
        messages, _ = run_scripted(plan, respond)
        return [m for m in messages if isinstance(m, Set)]

    assert len(walk(revert=True)) > len(walk(revert=False))


def test_probe_yields_set_acquire_stash_score_in_that_order() -> None:
    respond = landscape_responder(lambda _state: 1.0, start={"defocus": 0.0})
    messages, value = run_scripted(
        probe(
            Axis.defocus(),
            1e-8,
            settings=SETTINGS,
            detector="HAADF",
            metric=normalized_variance,
            prefix="probe",
        ),
        respond,
    )
    assert [type(m).__name__ for m in messages] == [
        "Set",
        "Acquire",
        "Stash",
        "Compute",
    ]
    assert value == pytest.approx(1.0)
    assert messages[2].archival is False  # probes are ephemeral


def test_guard_raises_and_carries_the_operator_message() -> None:
    respond = landscape_responder(lambda _state: 1.0, start={"defocus": 0.0})
    plan = hill_climb(
        [Axis.defocus()],
        settings=SETTINGS,
        detector="HAADF",
        metric=normalized_variance,
        initial_step=1e-8,
        min_step=8e-9,
        max_iterations=4,
        prefix="probe",
        revert_rejected=False,
    )
    _messages, result = run_scripted(plan, respond)

    def failing() -> Any:
        yield from guard(
            result, fail_when=lambda _r: True, message=lambda _r: "nothing was kept"
        )

    with pytest.raises(RecipeError, match="nothing was kept"):
        run_scripted(failing(), respond)


def test_metric_registry_names_what_it_knows() -> None:
    assert metric("normalized_variance") is METRICS["normalized_variance"]
    with pytest.raises(KeyError, match="normalized_variance"):
        metric("no_such_metric")


def test_shift_beam_step_reads_baseline_first_and_returns_where_it_landed() -> None:
    """Absolute and relative shifts, as intents: Reads precede the Sets, so the
    run baseline (what Bound.max_excursion measures from) is the PRE-shift
    value, and the step returns the absolute shift it landed on."""
    respond = landscape_responder(
        lambda state: 0.0,
        start={"control.beam_shift.x": 1e-6, "control.beam_shift.y": -1e-6},
    )
    messages, parked = run_scripted(shift_beam(3e-6, -2e-6), respond)
    kinds = [type(m).__name__ for m in messages]
    assert kinds == ["Mark", "Read", "Read", "Set", "Set"]
    assert parked == (pytest.approx(3e-6), pytest.approx(-2e-6))

    respond = landscape_responder(
        lambda state: 0.0,
        start={"control.beam_shift.x": 1e-6, "control.beam_shift.y": -1e-6},
    )
    _messages, nudged = run_scripted(
        shift_beam(0.5e-6, 0.5e-6, relative=True), respond
    )
    assert nudged == (pytest.approx(1.5e-6), pytest.approx(-0.5e-6))


# -- band 2: the driver's guarantees, against the twin -----------------------


def test_bound_refuses_before_the_write_reaches_the_column(tmp_path: Path) -> None:
    """The stigmate hole closed: a runaway candidate never reaches the column."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))
    axis = Axis.control("A1.x")

    def plan() -> Any:
        yield Read(axis=axis)
        yield Set(axis=axis, value=90e-9, bound=Bound(max_excursion=30e-9))

    with pytest.raises(SafetyError, match="excursion bound"):
        driver.drive(plan())
    assert twin.get_control_value("A1.x") == pytest.approx(0.0)  # never written
    twin.close()


def test_an_excursion_bound_measures_from_one_baseline_per_physical_axis(
    tmp_path: Path,
) -> None:
    """`restore` says who puts an axis back; it does not say which axis it is.

    `Axis.defocus()` and `Axis.defocus(restore="keep")` are two spellings of
    one knob on one column, so the baseline a `Bound.max_excursion` is
    measured from has to be the same one for both. Keyed by the whole `Axis`
    value it would not be: the second spelling would open a baseline of its
    own, read AFTER the first spelling's write had landed, and a plan
    alternating them could walk as far as it liked 0.9 nm at a time under a
    1 nm bound.
    """
    twin, store, bus, _engine = _make_stack(tmp_path)
    keep = Axis.defocus(restore="keep")
    plain = Axis.defocus()

    def walk(second: Axis) -> Any:
        yield Read(axis=keep)
        yield Set(axis=keep, value=0.9e-9, bound=Bound(max_excursion=1e-9))
        # 1.8 nm from the baseline this run READ, whichever spelling asks.
        yield Set(axis=second, value=1.8e-9, bound=Bound(max_excursion=1e-9))

    for second in (keep, plain):
        twin.set_defocus(0.0)
        with pytest.raises(SafetyError, match="excursion bound"):
            PlanDriver(_ctx(twin, store, bus)).drive(walk(second))
        # The first write stands (it was inside the bound); the second never
        # reached the column.
        assert twin.get_defocus() == pytest.approx(0.9e-9)
    twin.close()


def test_scoped_shift_beam_puts_the_probe_back(tmp_path: Path) -> None:
    """The dodge-the-ROI pattern: shift inside a BEAM_SHIFT_AXES scope, and the
    driver returns the probe to its resting shift when the scope closes."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))

    def body() -> Any:
        parked = yield from shift_beam(3e-6, -2e-6)
        live_x = yield Read(axis=Axis.control("beam_shift.x"))
        return parked, live_x

    def plan() -> Any:
        return (yield from scoped("dodge the ROI", BEAM_SHIFT_AXES, body))

    parked, live_x = driver.drive(plan())
    assert parked == (pytest.approx(3e-6), pytest.approx(-2e-6))
    assert live_x == pytest.approx(3e-6)  # the shift really reached the column
    assert driver.restore_failures == []
    assert twin.get_control_value("beam_shift.x") == pytest.approx(0.0, abs=1e-15)
    assert twin.get_control_value("beam_shift.y") == pytest.approx(0.0, abs=1e-15)
    twin.close()


def test_driver_refuses_an_acquire_after_budget_is_empty(tmp_path: Path) -> None:
    """One multi-detector Acquire is one stop, and a second stop never images."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    acquired: list[tuple[str, ...]] = []
    original = twin.acquire_stem_frames

    def counting(settings: ScanSettings, detectors: list[str]) -> Any:
        acquired.append(tuple(detectors))
        return original(settings, detectors)

    twin.acquire_stem_frames = counting  # type: ignore[method-assign]
    driver = PlanDriver(_ctx(twin, store, bus), acquisition_budget=1)
    continued = False

    def bad_plan() -> Any:
        nonlocal continued
        yield Acquire(settings=SETTINGS, detectors=("HAADF", "BF-S"))
        try:
            yield Acquire(settings=SETTINGS, detectors=("HAADF",))
        except RecipeError:
            pass
        continued = True
        yield Acquire(settings=SETTINGS, detectors=("HAADF",))

    with pytest.raises(RecipeError, match="acquisition budget"):
        driver.drive(bad_plan())
    assert acquired == [("HAADF", "BF-S")]
    assert continued is False
    twin.close()


def test_driver_without_a_budget_preserves_unbounded_plan_behavior(tmp_path: Path) -> None:
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))

    def plan() -> Any:
        yield Acquire(settings=SETTINGS, detectors=("HAADF",))
        yield Acquire(settings=SETTINGS, detectors=("HAADF",))
        return "complete"

    assert driver.drive(plan()) == "complete"
    twin.close()


def test_engine_passes_the_recipe_acquisition_budget_to_the_driver(tmp_path: Path) -> None:
    twin, _store, _bus, engine = _make_stack(tmp_path)
    acquired = 0
    original = twin.acquire_stem_frames

    def counting(settings: ScanSettings, detectors: list[str]) -> Any:
        nonlocal acquired
        acquired += 1
        return original(settings, detectors)

    twin.acquire_stem_frames = counting  # type: ignore[method-assign]

    class BadBudgetPlan(Recipe):
        name = "bad_budget_plan"
        optical_mode = OpticalMode.STEM

        class Params(BaseModel):
            pass

        def acquisition_budget(self, params: BaseModel) -> int | None:
            return 1

        def plan(self, params: BaseModel) -> Any:
            yield Acquire(settings=SETTINGS, detectors=("HAADF",))
            yield Acquire(settings=SETTINGS, detectors=("HAADF",))
            return {}

    with pytest.raises(RecipeError, match="acquisition budget"):
        engine.run(BadBudgetPlan())
    assert acquired == 1
    twin.close()


def test_a_swallowed_guard_failure_cannot_continue(tmp_path: Path) -> None:
    """A scope left unrestored is unreachable through composition."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))
    reached_the_end = False

    def inner() -> Any:
        yield from guard(
            _climb_stub(), fail_when=lambda _r: True, message=lambda _r: "blind metric"
        )

    def swallower() -> Any:
        nonlocal reached_the_end
        try:
            yield from inner()
        except RecipeError:
            pass  # a composing plan tries to carry on regardless
        yield Read(axis=Axis.defocus())
        reached_the_end = True

    with pytest.raises(RecipeError, match="blind metric"):
        driver.drive(swallower())
    assert reached_the_end is False
    twin.close()


def _climb_stub() -> Any:
    from autoacem.plans.steps import ClimbResult

    axis = Axis.defocus()
    return ClimbResult(
        axes=(axis,),
        start={axis: 0.0},
        best={axis: 1e-6},
        start_metric=1.0,
        best_metric=1.0,
        improvement=0.0,
        excursion=1e-6,
        iterations=2,
    )


def test_scope_restores_a_step_axis_and_the_driver_unwinds_on_failure(
    tmp_path: Path,
) -> None:
    twin, store, bus, _engine = _make_stack(tmp_path)
    twin.set_defocus(1e-7)
    driver = PlanDriver(_ctx(twin, store, bus))
    axis = Axis.defocus(restore="step")

    def body() -> Any:
        yield Set(axis=axis, value=9e-7)
        raise RuntimeError("boom")

    def plan() -> Any:
        yield from scoped("tune", [axis], body)

    with pytest.raises(RuntimeError, match="boom"):
        driver.drive(plan())
    # No plan-side finally ran; the driver put it back.
    assert twin.get_defocus() == pytest.approx(1e-7)
    twin.close()


def test_stop_lands_between_steps_and_keeps_the_partial_series(
    tmp_path: Path,
) -> None:
    """A stopped sweep archives the frames it already has: 3 of 8 beats none."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    ctx = _ctx(twin, store, bus)
    stop = threading.Event()
    seen = 0

    def watch(payload: dict[str, Any]) -> None:
        # Marks always reach the callback; other messages are rate-limited.
        nonlocal seen
        if payload.get("kind") == "Mark":
            seen += 1
            if seen == 4:
                stop.set()

    driver = PlanDriver(ctx, stop=stop, progress=watch)
    plan = sweep(
        Axis.defocus(),
        [i * 1e-8 for i in range(8)],
        settings=SETTINGS,
        detector="HAADF",
        key_prefix="focal-series",
        label="focal step",
    )
    with pytest.raises(Stopped):
        driver.drive(plan)

    keys = [k for k in ctx._data_keys if k.startswith("focal-series-")]
    assert len(keys) == 1, "the partial series must be archived exactly once"
    assert len(store.get_frames(keys[0])) == 3
    twin.close()


def test_stopping_mid_walk_keeps_no_unvalidated_setpoint(tmp_path: Path) -> None:
    """Data is kept; an unvalidated setpoint is not.

    A tuning walk writes dozens of candidates it has not validated. Stopping
    part way must not leave one of them on the column just because it was the
    last thing written — the guard that would have judged the walk never ran.
    The frames already archived are still reported: those are real data.
    """
    twin, _store, _bus, engine = _make_stack(tmp_path)
    twin.set_defocus(4e-7)
    stop = threading.Event()
    marks = 0

    def watch(payload: dict[str, Any]) -> None:
        nonlocal marks
        if payload.get("kind") == "Mark":
            marks += 1
            if marks == 4:
                stop.set()

    result = engine.run(
        AutofocusHillClimb(),
        {"size_px": 32, "max_iterations": 40},
        stop=stop,
        progress=watch,
    )
    assert result.stopped is True
    assert result.succeeded is False
    assert result.summary["kept"] == []
    assert result.data_keys, "probe frames already banked are still reported"
    assert twin.get_defocus() == pytest.approx(4e-7)  # restored, not half-walked
    twin.close()


def test_stopping_after_a_commit_keeps_what_the_plan_applied(tmp_path: Path) -> None:
    """A finished tuning step survives a later stop.

    ``commit`` is the only step that earns, so a workflow stopped *after* its
    autofocus completed keeps that focus — which is what an operator means by
    "the focus was already good, I just did not want the rest".
    """
    twin, _store, _bus, engine = _make_stack(tmp_path)
    twin.set_defocus(3e-7)
    stop = threading.Event()

    class TuneThenMore(Recipe):
        name = "tune_then_more"
        optical_mode = OpticalMode.STEM
        keep_on_success = frozenset({"defocus_m"})
        Params = AutofocusHillClimb.Params

        def plan(self, params: Any) -> Any:
            summary = yield from AutofocusHillClimb().plan(params)
            stop.set()  # the operator presses Stop once the focus has landed
            yield Mark(label="second phase", index=1, total=1)
            return summary

    result = engine.run(
        TuneThenMore(),
        # min_improvement=0 disables the blind-metric guard: this test is about
        # what a stop keeps, and a guard failure is a different contract (it
        # restores everything, which the next test pins).
        {"size_px": 32, "max_iterations": 12, "min_improvement": 0.0},
        stop=stop,
    )
    assert result.stopped is True
    assert result.summary["kept"] == ["defocus_m"]
    assert twin.get_defocus() != pytest.approx(3e-7)  # the found focus stands
    twin.close()


def test_earning_a_pair_of_axes_leaves_no_half_a_value_behind(tmp_path: Path) -> None:
    """``earned_values`` is ``dict[str, float]``, and a beam shift is not a float.

    Both deflector axes carry the keep field "beam_shift", so reading each
    back under it left the LAST component's scalar there — a number that
    reads like a beam shift and is half of one. Nothing consumed it (the
    engine reads that field live on the stop path), which is what let it sit
    there unnoticed until ``correct_drift`` gave the field a plan that earns
    it. The field is still EARNED; only the meaningless scalar is gone, and
    the defocus assertion pins that a keep field which really IS one number
    still round-trips.
    """
    twin, store, bus, _engine = _make_stack(tmp_path)
    twin.set_defocus(4e-7)
    driver = PlanDriver(_ctx(twin, store, bus))

    def plan() -> Any:
        yield Shift(shift=BeamShift(x=3e-9, y=-2e-9), relative=False)
        yield Earn(axes=BEAM_SHIFT_KEEP_AXES)
        yield Earn(axes=(Axis.defocus(restore="keep"),))
        return None

    driver.drive(plan())
    assert driver.earned == {"beam_shift", "defocus_m"}
    assert driver.earned_values == {"defocus_m": pytest.approx(4e-7)}
    # And the pair itself is where the plan put it, for the engine to read.
    assert twin.get_beam_shift().y == pytest.approx(-2e-9)
    twin.close()


def test_a_keep_earned_inside_a_scope_over_the_same_pair_survives_the_close(
    tmp_path: Path,
) -> None:
    """A correction earned inside a ``Scope`` is the plan's result, not the scope's mess.

    ``correct_drift`` earns ``beam_shift.x/.y`` with ``restore="keep"``, and a
    scope over the same physical pair lists them with ``restore="step"``.
    Matched by the whole ``Axis`` value those would be two different axes, and
    the scope would write the correction back to zero at close while the run
    still reported success. Earned-ness is matched on the PHYSICAL axis: the
    kind and the name, never the ``restore`` field, which says who puts an axis
    back and not which axis it is.

    The rule the identity match was there to protect is asserted beside it,
    because it is the reason this is not simply ``axis.keep_field``: earning
    A1.x must still not suppress the restore of A1.y, and the two share one
    keep field.
    """
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))
    a1 = (Axis.control("A1.x", restore="step"), Axis.control("A1.y", restore="step"))

    def shift_and_earn() -> Any:
        yield Shift(shift=BeamShift(x=9e-10, y=-4.5e-10), relative=False)
        yield Earn(axes=BEAM_SHIFT_KEEP_AXES)
        yield Set(axis=a1[0], value=3e-9)
        yield Set(axis=a1[1], value=5e-9)
        yield Earn(axes=(Axis.control("A1.x", restore="keep"),))

    def plan() -> Any:
        yield from scoped("nested correction", (*BEAM_SHIFT_AXES, *a1), shift_and_earn)

    driver.drive(plan())

    assert driver.restore_failures == []
    # The correction is on the column after the scope closed, not zeroed.
    assert twin.get_beam_shift().x == pytest.approx(9e-10)
    assert twin.get_beam_shift().y == pytest.approx(-4.5e-10)
    # And the axis nobody earned went back, though it shares a keep field.
    assert twin.get_control_value("A1.x") == pytest.approx(3e-9)
    assert twin.get_control_value("A1.y") == pytest.approx(0.0, abs=1e-15)
    twin.close()


def test_a_guard_failure_beats_a_swallow_and_a_return(tmp_path: Path) -> None:
    """The latch must survive the other escape: catch it, then return.

    Checking the latch only when the plan yields again left a hole exactly one
    ``except GuardFailure: pass`` + ``return`` wide.
    """
    twin, store, bus, _engine = _make_stack(tmp_path)
    twin.set_defocus(1e-7)
    driver = PlanDriver(_ctx(twin, store, bus))
    axis = Axis.defocus(restore="keep")

    def swallow_and_return() -> Any:
        yield Set(axis=axis, value=9e-7)
        try:
            yield from guard(
                _climb_stub(), fail_when=lambda _r: True, message=lambda _r: "blind metric"
            )
        except RecipeError:
            pass
        return {"note": "guard swallowed by returning"}

    with pytest.raises(RecipeError, match="blind metric"):
        driver.drive(swallow_and_return())
    assert driver.earned == set(), "a condemned walk earns nothing"
    twin.close()


def test_a_plan_that_only_writes_can_still_be_stopped(tmp_path: Path) -> None:
    """The cleanup budget is finite, or an all-uninterruptible plan runs forever."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    stop = threading.Event()
    stop.set()
    driver = PlanDriver(_ctx(twin, store, bus), stop=stop)

    def only_writes() -> Any:
        while True:
            yield Read(axis=Axis.defocus())

    with pytest.raises(Stopped, match="cleanup"):
        driver.drive(only_writes())
    twin.close()


def test_scopes_must_nest(tmp_path: Path) -> None:
    """A positional close of a mismatched label would strand another scope."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    driver = PlanDriver(_ctx(twin, store, bus))

    def crossed() -> Any:
        yield Scope(action="open", label="outer", touches=(Axis.defocus(),))
        yield Scope(action="close", label="inner")

    with pytest.raises(RecipeError, match="must nest"):
        driver.drive(crossed())
    twin.close()


def test_a_guard_failure_still_restores_everything(tmp_path: Path) -> None:
    """The stop rule must not weaken the blind-metric guards."""
    twin, _store, _bus, engine = _make_stack(tmp_path)
    twin.set_field_of_view(1e-4)  # no focus signal out here
    twin.set_defocus(1e-6)
    try:
        engine.run(AutofocusHillClimb(), {"size_px": 32, "max_iterations": 12})
    except RecipeError:
        assert twin.get_defocus() == pytest.approx(1e-6)  # restored, not kept
    twin.close()


def test_move_is_one_command_for_several_axes(tmp_path: Path) -> None:
    """The round-trip budget: a tile step must not become two stage moves."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    moves: list[StagePosition] = []
    original = twin.move_stage

    def counting(position: StagePosition, *, relative: bool = False) -> None:
        moves.append(position)
        original(position, relative=relative)

    twin.move_stage = counting  # type: ignore[method-assign]
    driver = PlanDriver(_ctx(twin, store, bus))

    def plan() -> Any:
        yield Move(position=StagePosition(x=1e-7, y=2e-7))

    driver.drive(plan())
    assert len(moves) == 1
    assert moves[0].x == pytest.approx(1e-7)
    assert moves[0].y == pytest.approx(2e-7)
    twin.close()


def test_outline_derives_the_step_list_without_touching_the_column(
    tmp_path: Path,
) -> None:
    """A preview cannot drift from what executes, because it IS a dry run."""
    twin, store, bus, _engine = _make_stack(tmp_path)
    twin.set_defocus(1e-7)
    driver = PlanDriver(_ctx(twin, store, bus), dry_run=True)
    outline = driver.outline(
        sweep(
            Axis.defocus(),
            [1e-8, 2e-8, 3e-8],
            settings=SETTINGS,
            detector="HAADF",
            key_prefix="focal-series",
            label="focal step",
        )
    )
    # Consecutive marks with the same label are ONE phase with a count: a
    # forty-eight-row preview of a hill climb is a log, not a preview.
    assert [step["label"] for step in outline["steps"]] == ["focal step"]
    assert outline["steps"][0]["count"] == 3
    assert outline["acquisitions"] == 3
    assert outline["approximate"] is False
    assert twin.get_defocus() == pytest.approx(1e-7)  # nothing was written
    assert not list((tmp_path / "acquisitions").glob("*.h5"))  # nothing archived
    twin.close()


def test_marks_reach_the_event_bus_as_step_progress(tmp_path: Path) -> None:
    twin, store, bus, _engine = _make_stack(tmp_path)
    seen: list[dict[str, Any]] = []
    bus.subscribe(lambda event: seen.append(event.payload) if event.kind == "step.progress" else None)
    driver = PlanDriver(_ctx(twin, store, bus))

    def plan() -> Any:
        yield Mark(label="climb defocus", index=3, total=48, fields={"metric": 0.5})

    driver.drive(plan())
    assert seen and seen[0]["label"] == "climb defocus"
    assert seen[0]["index"] == 3
    assert seen[0]["metric"] == 0.5
    twin.close()


# -- the Recipe contract -----------------------------------------------------


def test_a_recipe_must_define_plan_or_run() -> None:
    with pytest.raises(TypeError, match="must define plan"):

        class Broken(Recipe):
            name = "broken"
            optical_mode = OpticalMode.STEM

            class Params:  # pragma: no cover - never constructed
                pass


def test_title_feeds_the_docstring_the_service_already_reads() -> None:
    assert AutofocusHillClimb.title == "Autofocus"
    assert (AutofocusHillClimb.__doc__ or "").strip()


def test_measure_is_ephemeral_and_probes_are_still_banked() -> None:
    respond = landscape_responder(lambda _state: 2.0)
    messages, value = run_scripted(
        measure(
            settings=SETTINGS, detector="HAADF", metric=normalized_variance, prefix="p"
        ),
        respond,
    )
    stash = next(m for m in messages if isinstance(m, Stash))
    assert stash.archival is False
    assert stash.observe is True  # command-response pairs are twin training data
    assert value == pytest.approx(2.0)


def test_acquire_carries_its_purpose_for_provenance() -> None:
    respond = landscape_responder(lambda _state: 1.0, start={"defocus": 0.0})
    messages, _ = run_scripted(
        probe(
            Axis.defocus(),
            0.0,
            settings=SETTINGS,
            detector="HAADF",
            metric=normalized_variance,
            prefix="p",
        ),
        respond,
    )
    acquire = next(m for m in messages if isinstance(m, Acquire))
    assert acquire.purpose == "probe"
    assert acquire.audit()["purpose"] == "probe"
    assert not isinstance(acquire.audit().get("frames"), np.ndarray)


def test_fetch_reads_a_stored_frame_in_real_and_dry_runs(tmp_path: Path) -> None:
    """A plan may read the session's own frames: the reference a pattern was drawn on."""
    from autoacem.plans import Fetch

    twin, store, bus, _engine = _make_stack(tmp_path)
    key = store.put_frames("ref", twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), ["HAADF"]))

    def plan() -> Any:
        frames = yield Fetch(key=key, index=0)
        return frames[0].metadata.field_of_view_m

    driver = PlanDriver(_ctx(twin, store, bus))
    assert driver.drive(plan()) == pytest.approx(twin.get_field_of_view())
    assert driver.trace[-1]["kind"] == "Fetch"
    # A preview reads too: geometry, not pixels, is what it needs.
    assert PlanDriver(_ctx(twin, store, bus), dry_run=True).drive(plan()) == pytest.approx(
        twin.get_field_of_view()
    )

    def missing() -> Any:
        yield Fetch(key="no-such-key")

    with pytest.raises(RecipeError, match="no-such-key"):
        PlanDriver(_ctx(twin, store, bus)).drive(missing())
    twin.close()
