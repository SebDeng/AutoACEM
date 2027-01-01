"""The stage has an end, and a plan that computes coordinates must respect it.

Other workflows take their coordinates from an operator or from a frame.
The survey computes them by arithmetic — a doubling ray search doubles
its radius until it finds metal, and nothing in that arithmetic knows where
the stage stops. On an 80-frame budget the pattern's own reach runs to tens
of metres.

The column knows its travel (AutoScript ``specimen.stage.get_axis_limits``),
so the column is asked, and the driver refuses an out-of-travel move *before*
it is commanded — the plans layer's existing rule, which stage moves were the
one write not covered by.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from pydantic import BaseModel

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError, SurveySafetyViolation
from autoacem.events import EventBus
from autoacem.instrument.microscope import Microscope
from autoacem.instrument.types import OpticalMode, StagePosition
from autoacem.plans import Move, Plan
from autoacem.recipes import FindCarrierEdge
from autoacem.recipes.engine import Engine, ModeLockedMicroscope, Recipe
from autoacem.survey_contract import SurveyContract

_UM = 1e-6


def test_the_twin_stage_ends_because_real_ones_do() -> None:
    """A twin with infinite travel cannot reproduce the failure being guarded."""
    twin = TwinMicroscope(TwinBackendConfig(stage_travel_m=1.2e-3))
    try:
        limits = twin.get_stage_limits()
        assert limits["x"] == pytest.approx((-1.2e-3, 1.2e-3))
        assert limits["y"] == pytest.approx((-1.2e-3, 1.2e-3))
    finally:
        twin.close()


def test_an_unknown_travel_is_not_read_as_unlimited() -> None:
    """The ABC's default answer is "I do not know", never an invented range.

    A backend that has not implemented this must not be mistaken for one that
    reported infinite travel — the guard skips what it does not know rather
    than waving it through under a made-up number.
    """
    assert "get_stage_limits" not in Microscope.__abstractmethods__
    assert Microscope.get_stage_limits(object()) == {}


def test_the_mode_lock_proxy_forwards_every_microscope_method() -> None:
    """The structural test, because this can break silently.

    ``ModeLockedMicroscope`` forwards method by method. Anything with a
    *concrete* default on the ABC — the optional capabilities, and stage
    travel — is therefore inherited rather than delegated if it is not listed,
    so the proxy answers for the base class instead of for the column. The
    move guard would then read travel through this proxy, get "no limits known",
    and be inert through the whole engine while looking correct. A count of methods
    is what catches the next one.
    """
    public = {
        name
        for name in dir(Microscope)
        if not name.startswith("_") and callable(getattr(Microscope, name, None))
    }
    forwarded = {name for name in vars(ModeLockedMicroscope) if not name.startswith("_")}
    assert public - forwarded == set(), (
        "ModeLockedMicroscope must forward every public Microscope method; "
        "an unforwarded one silently answers from the ABC's default"
    )


class _GoThere(Recipe):
    """The smallest recipe that commands one stage position and nothing else."""

    name = "test_go_there"
    title = "Go there"
    summary = "Command one stage position."
    optical_mode = OpticalMode.STEM

    class Params(BaseModel):
        x_m: float = 0.0
        y_m: float = 0.0
        relative: bool = False

    def plan(self, params: _GoThere.Params) -> Plan[dict]:
        yield Move(
            position=StagePosition(x=params.x_m, y=params.y_m),
            relative=params.relative,
        )
        return {"x_m": params.x_m, "y_m": params.y_m}


class _RecordingTwin(TwinMicroscope):
    """Twin that records the instrument effects relevant to run admission."""

    def __init__(self) -> None:
        super().__init__(TwinBackendConfig(stage_travel_m=990 * _UM))
        self.mode_switches: list[OpticalMode] = []
        self.snapshot_calls = 0
        self.move_calls: list[tuple[StagePosition, bool]] = []

    def set_optical_mode(self, mode: OpticalMode) -> None:
        self.mode_switches.append(mode)
        super().set_optical_mode(mode)

    def snapshot(self):
        self.snapshot_calls += 1
        return super().snapshot()

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self.move_calls.append((position, relative))
        super().move_stage(position, relative=relative)


class _ContractRequiredRecipe(Recipe):
    """A survey recipe that cannot be admitted without site geometry."""

    name = "test_contract_required"
    optical_mode = OpticalMode.TEM

    class Params(BaseModel):
        pass

    survey_contract_required = True

    def plan(self, params: _ContractRequiredRecipe.Params) -> Plan[dict]:
        yield Move(StagePosition(x=1 * _UM, y=0.0))
        return {}


class _OneMoveSurvey(Recipe):
    """One survey move, used to expose a box corner outside the radial envelope."""

    name = "test_one_move_survey"
    optical_mode = OpticalMode.STEM
    Params = _GoThere.Params
    survey_contract_required = True

    def plan(self, params: _GoThere.Params) -> Plan[dict]:
        yield Move(StagePosition(x=params.x_m, y=params.y_m), relative=params.relative)
        return {}


def _recording_engine(
    tmp_path: Path, *, survey_contract: SurveyContract | None
) -> tuple[Engine, _RecordingTwin]:
    twin = _RecordingTwin()
    return (
        Engine(
            twin,
            DataStore(tmp_path),
            EventBus(),
            survey_contract=survey_contract,
        ),
        twin,
    )


def _go(twin: TwinMicroscope, **params) -> None:
    """Drive one move through the real engine, driver and mode-lock proxy."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        engine = Engine(twin, DataStore(Path(tmp)), EventBus())
        engine.run(_GoThere(), params)


def test_a_move_past_the_travel_is_refused_before_it_is_commanded() -> None:
    """Refused, and the stage stays put — a refusal after the move is not one."""
    twin = TwinMicroscope(TwinBackendConfig(stage_travel_m=1e-3))
    try:
        twin.move_stage(StagePosition(x=900 * _UM, y=0.0))
        with pytest.raises(RecipeError, match="outside the column's travel"):
            _go(twin, x_m=1300 * _UM)
        assert twin.get_stage().x == pytest.approx(900 * _UM)
    finally:
        twin.close()


def test_a_relative_move_is_judged_by_where_it_would_land() -> None:
    """The offset is small; the destination is not. Only the destination matters."""
    twin = TwinMicroscope(TwinBackendConfig(stage_travel_m=1e-3))
    try:
        twin.move_stage(StagePosition(x=950 * _UM, y=0.0))
        with pytest.raises(RecipeError, match="outside the column's travel"):
            _go(twin, x_m=100 * _UM, relative=True)
        assert twin.get_stage().x == pytest.approx(950 * _UM)
    finally:
        twin.close()


def test_required_survey_recipe_is_refused_before_mode_switch_or_snapshot(
    tmp_path: Path,
) -> None:
    engine, twin = _recording_engine(tmp_path, survey_contract=None)
    try:
        with pytest.raises(RecipeError, match="requires a survey contract"):
            engine.run(_ContractRequiredRecipe())
        assert twin.mode_switches == []
        assert twin.snapshot_calls == 0
        assert twin.move_calls == []
    finally:
        twin.close()


def test_driver_refuses_radial_corner_before_adapter_move(tmp_path: Path) -> None:
    engine, twin = _recording_engine(
        tmp_path, survey_contract=SurveyContract.for_testing(radius_m=990 * _UM)
    )
    try:
        with pytest.raises(RecipeError, match="survey envelope") as excinfo:
            engine.run(_OneMoveSurvey(), {"x_m": 800 * _UM, "y_m": 800 * _UM})
        assert isinstance(excinfo.value.__cause__, SurveySafetyViolation)
        assert excinfo.value.__cause__.decision.reason == "survey_envelope"
        assert twin.move_calls == []
        stage = twin.get_stage()
        assert stage.x == pytest.approx(0.0, abs=1e-15)
        assert stage.y == pytest.approx(0.0, abs=1e-15)
    finally:
        twin.close()


def test_a_search_that_reaches_past_the_stage_fails_actionably() -> None:
    """The case that prompted the guard, end to end.

    A doubling star parked near the edge of travel reaches for the horizon.
    The run stops with a message naming the axis, the destination and the
    travel — and the stage never goes there.
    """
    twin = TwinMicroscope(
        TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2, stage_travel_m=1e-3)
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        engine = Engine(
            twin,
            DataStore(Path(tmp)),
            EventBus(),
            survey_contract=SurveyContract.for_testing(radius_m=10e-3),
        )
        twin.set_field_of_view(22.4e-6)
        parked = StagePosition(x=900 * _UM, y=900 * _UM)
        twin.move_stage(parked)
        with pytest.raises(RecipeError, match="outside the column's travel"):
            engine.run(
                FindCarrierEdge(),
                {"pattern": "ray_geometric", "step_m": 400e-6, "max_frames": 80},
            )
        assert twin.get_stage().x == pytest.approx(parked.x)
        assert twin.get_stage().y == pytest.approx(parked.y)
    twin.close()
