"""Engine tests: mode lock, save/restore discipline, keep_on_success, failure handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import ModeLockViolation, RecipeError
from autoacem.events import Event, EventBus
from autoacem.instrument.types import (
    BeamShift,
    OpticalMode,
    ScanSettings,
    StagePosition,
    TimingOverheads,
)
from autoacem.plans import Axis, Plan, Read, ReadStage, ReadStageLimits, ReadSurveyContract
from autoacem.recipes.engine import Engine, ModeLockedMicroscope, Recipe, RecipeResult
from autoacem.survey_contract import SurveyBudgetPolicy, SurveyContract


class _NoParams(BaseModel):
    pass


class _StateChanger(Recipe):
    name = "state_changer"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        mic = ctx.microscope
        mic.set_defocus(5e-6)
        mic.set_field_of_view(4e-6)
        mic.move_stage(StagePosition(x=1.5e-6, y=-2e-6))
        mic.blank_beam()
        return {"ok": True}


class _DefocusKeeper(Recipe):
    name = "defocus_keeper"
    optical_mode = OpticalMode.STEM
    Params = _NoParams
    keep_on_success = frozenset({"defocus_m"})

    def run(self, ctx, params):
        ctx.microscope.set_defocus(3.5e-6)
        ctx.microscope.set_field_of_view(6e-6)
        return {}


class _ShiftKeeper(Recipe):
    """A drift correction: it moves the deflectors and declares it earned."""

    name = "shift_keeper"
    optical_mode = OpticalMode.STEM
    Params = _NoParams
    keep_on_success = frozenset({"beam_shift"})

    def run(self, ctx, params):
        ctx.microscope.set_beam_shift(BeamShift(x=8e-9, y=-3e-9))
        return {}


class _ShiftForgetter(Recipe):
    """The same write, declared by nobody: the engine must put it back."""

    name = "shift_forgetter"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        ctx.microscope.set_beam_shift(BeamShift(x=8e-9, y=-3e-9))
        return {}


class _ModeBreaker(Recipe):
    name = "mode_breaker"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        ctx.microscope.set_optical_mode(OpticalMode.TEM)
        return {}


class _Boom(Recipe):
    name = "boom"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        ctx.microscope.set_defocus(9e-6)
        raise RuntimeError("boom during recipe")


class _TemNoop(Recipe):
    name = "tem_noop"
    optical_mode = OpticalMode.TEM
    Params = _NoParams

    def run(self, ctx, params):
        assert ctx.microscope.get_optical_mode() is OpticalMode.TEM
        return {}


class _Saver(Recipe):
    name = "saver"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
        frames = ctx.microscope.acquire_stem_frames(settings, ["HAADF"])
        first = ctx.save_frames("saver-a", frames, archival=False)
        second = ctx.save_frames("saver-b", frames, archival=True)
        return {"first": first, "second": second}


class _EchoParams(BaseModel):
    x: int = 1


class _ParamEcho(Recipe):
    name = "param_echo"
    optical_mode = OpticalMode.STEM
    Params = _EchoParams

    def run(self, ctx, params):
        return {"x": params.x}


class _Emitter(Recipe):
    name = "emitter"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def run(self, ctx, params):
        ctx.events.emit("recipe.emitter", "custom.ping", {"hello": 1})
        return {}


class _ContractReader(Recipe):
    name = "contract_reader"
    optical_mode = OpticalMode.STEM
    Params = _NoParams

    def plan(self, params: _NoParams) -> Plan[dict]:
        contract = yield ReadSurveyContract()
        return {"revision": None if contract is None else contract.revision}


class _RequiredNoop(Recipe):
    name = "required_noop"
    optical_mode = OpticalMode.STEM
    Params = _NoParams
    survey_contract_required = True

    def plan(self, params: _NoParams) -> Plan[dict]:
        contract = yield ReadSurveyContract()
        return {"contract_admitted": contract is not None}


class _RequiredOutlineReader(Recipe):
    name = "required_outline_reader"
    optical_mode = OpticalMode.STEM
    Params = _NoParams
    survey_contract_required = True

    def plan(self, params: _NoParams) -> Plan[dict]:
        yield Read(Axis.defocus())
        yield ReadStage()
        yield ReadStageLimits()
        return {}


class _OverContractBudget(Recipe):
    name = "over_contract_budget"
    optical_mode = OpticalMode.STEM
    Params = _NoParams
    survey_contract_required = True

    def plan(self, params: _NoParams) -> Plan[dict]:
        yield Read(Axis.defocus())
        return {}

    def acquisition_budget(self, params: _NoParams) -> int | None:
        return 3


@pytest.fixture()
def twin() -> TwinMicroscope:
    return TwinMicroscope(TwinBackendConfig(seed=5, particle_count=50))


@pytest.fixture()
def bus() -> EventBus:
    return EventBus()


@pytest.fixture()
def store(tmp_path: Path) -> DataStore:
    return DataStore(tmp_path)


@pytest.fixture()
def engine(twin: TwinMicroscope, store: DataStore, bus: EventBus) -> Engine:
    return Engine(twin, store, bus)


def test_full_state_restore_after_success(engine: Engine, twin: TwinMicroscope) -> None:
    result = engine.run(_StateChanger())
    assert isinstance(result, RecipeResult)
    assert result.succeeded is True
    assert result.recipe == "state_changer"
    assert result.summary == {"ok": True}
    assert result.data_keys == []
    assert result.started_at <= result.finished_at
    assert twin.get_defocus() == pytest.approx(1e-6)
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    stage = twin.get_stage()
    assert stage.x == pytest.approx(0.0, abs=1e-15)
    assert stage.y == pytest.approx(0.0, abs=1e-15)
    assert twin.is_beam_blanked() is False


def test_keep_on_success_preserves_live_defocus(engine: Engine, twin: TwinMicroscope) -> None:
    engine.run(_DefocusKeeper())
    assert twin.get_defocus() == pytest.approx(3.5e-6)  # kept
    assert twin.get_field_of_view() == pytest.approx(2e-6)  # restored


def test_a_correction_by_beam_shift_survives_the_engine_restore(
    engine: Engine, twin: TwinMicroscope
) -> None:
    """A drift correction the engine reverts is not a correction."""
    twin.set_beam_shift(BeamShift(x=1e-9, y=1e-9))
    engine.run(_ShiftKeeper())
    shift = twin.get_beam_shift()
    assert shift.x == pytest.approx(8e-9)
    assert shift.y == pytest.approx(-3e-9)


def test_a_beam_shift_no_recipe_declared_is_still_put_back(
    engine: Engine, twin: TwinMicroscope
) -> None:
    """The mirror case, and the reason the keep has to be declared."""
    twin.set_beam_shift(BeamShift(x=1e-9, y=1e-9))
    engine.run(_ShiftForgetter())
    shift = twin.get_beam_shift()
    assert shift.x == pytest.approx(1e-9)
    assert shift.y == pytest.approx(1e-9)


def test_the_beam_shift_control_pair_earns_the_beam_shift_field() -> None:
    """``Earn`` reaches the engine by keep_field; the pair must not claim
    ``aberrations``, which is the corrector's carrier and does not hold a
    shift (adapters/twin.py ``_corrector_state``)."""
    assert Axis.control("beam_shift.x", restore="keep").keep_field == "beam_shift"
    assert Axis.control("beam_shift.y", restore="keep").keep_field == "beam_shift"
    assert Axis.control("A1.x").keep_field == "aberrations"
    assert Axis.defocus().keep_field == "defocus_m"
    assert Axis.stage("x").keep_field == "stage"


def test_mode_lock_violation_inside_recipe(engine: Engine, twin: TwinMicroscope) -> None:
    with pytest.raises(RecipeError) as excinfo:
        engine.run(_ModeBreaker())
    assert isinstance(excinfo.value.__cause__, ModeLockViolation)
    assert twin.get_optical_mode() is OpticalMode.STEM


def test_failure_restores_state_and_emits_failed_event(
    engine: Engine, twin: TwinMicroscope, bus: EventBus
) -> None:
    events: list[Event] = []
    bus.subscribe(events.append)
    with pytest.raises(RecipeError) as excinfo:
        engine.run(_Boom())
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert twin.get_defocus() == pytest.approx(1e-6)  # fully restored on failure
    kinds = [e.kind for e in events]
    assert "recipe.started" in kinds
    assert "recipe.failed" in kinds
    assert "recipe.finished" not in kinds
    failed = next(e for e in events if e.kind == "recipe.failed")
    assert "boom during recipe" in str(failed.payload)


def test_success_emits_started_then_finished(engine: Engine, bus: EventBus) -> None:
    events: list[Event] = []
    bus.subscribe(events.append)
    engine.run(_StateChanger())
    kinds = [e.kind for e in events]
    assert kinds.index("recipe.started") < kinds.index("recipe.finished")
    assert "recipe.failed" not in kinds
    assert "mode.switched" not in kinds  # already in the recipe's mode


def test_engine_switches_mode_once_and_leaves_it(
    engine: Engine, twin: TwinMicroscope, bus: EventBus
) -> None:
    events: list[Event] = []
    bus.subscribe(events.append)
    result = engine.run(_TemNoop())
    assert result.succeeded is True
    kinds = [e.kind for e in events]
    assert kinds.count("mode.switched") == 1
    assert kinds.index("recipe.started") < kinds.index("mode.switched")
    # snapshot is taken after the explicit switch, so the mode stays TEM
    assert twin.get_optical_mode() is OpticalMode.TEM


def test_save_frames_records_keys_in_order(
    engine: Engine, store: DataStore, tmp_path: Path
) -> None:
    result = engine.run(_Saver())
    assert result.data_keys == [result.summary["first"], result.summary["second"]]
    assert store.exists(result.summary["second"])
    assert (tmp_path / "acquisitions" / f"{result.summary['second']}.h5").is_file()


def test_params_validated_from_dict_and_defaulted(engine: Engine) -> None:
    assert engine.run(_ParamEcho(), {"x": 7}).summary == {"x": 7}
    assert engine.run(_ParamEcho()).summary == {"x": 1}


def test_ctx_events_is_the_shared_bus(engine: Engine, bus: EventBus) -> None:
    events: list[Event] = []
    bus.subscribe(events.append)
    engine.run(_Emitter())
    assert any(e.kind == "custom.ping" for e in events)


@pytest.mark.parametrize(
    ("contract", "expected_revision"),
    [(None, None), (SurveyContract.for_testing(), "testing-v1")],
)
def test_plan_can_read_the_engine_survey_contract(
    twin: TwinMicroscope,
    store: DataStore,
    bus: EventBus,
    contract: SurveyContract | None,
    expected_revision: str | None,
) -> None:
    result = Engine(twin, store, bus, survey_contract=contract).run(_ContractReader())
    assert result.summary == {"revision": expected_revision}


def test_outline_refuses_required_recipe_before_any_instrument_read(
    twin: TwinMicroscope,
    store: DataStore,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []
    original_defocus = twin.get_defocus
    original_stage = twin.get_stage
    original_limits = twin.get_stage_limits
    monkeypatch.setattr(
        twin, "get_defocus", lambda: (reads.append("Read"), original_defocus())[1]
    )
    monkeypatch.setattr(
        twin, "get_stage", lambda: (reads.append("ReadStage"), original_stage())[1]
    )
    monkeypatch.setattr(
        twin,
        "get_stage_limits",
        lambda: (reads.append("ReadStageLimits"), original_limits())[1],
    )

    with pytest.raises(RecipeError, match="requires a survey contract"):
        Engine(twin, store, bus).outline(_RequiredOutlineReader())
    assert reads == []


@pytest.mark.parametrize("method", ["run", "outline"])
def test_engine_rejects_budget_above_contract_maximum_before_instrument_effects(
    twin: TwinMicroscope,
    store: DataStore,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    reads: list[str] = []
    original_mode = twin.get_optical_mode
    original_defocus = twin.get_defocus
    monkeypatch.setattr(
        twin, "get_optical_mode", lambda: (reads.append("mode"), original_mode())[1]
    )
    monkeypatch.setattr(
        twin, "get_defocus", lambda: (reads.append("defocus"), original_defocus())[1]
    )
    base = SurveyContract.for_testing()
    contract = base.model_copy(
        update={
            "budget": SurveyBudgetPolicy(
                default_total_frames=2,
                maximum_total_frames=2,
            )
        }
    )
    engine = Engine(twin, store, bus, survey_contract=contract)

    with pytest.raises(RecipeError, match="exceeds survey contract maximum"):
        getattr(engine, method)(_OverContractBudget())
    assert reads == []


def test_service_passes_site_survey_contract_to_engine(tmp_path: Path) -> None:
    from time import monotonic, sleep

    from fastapi.testclient import TestClient

    from autoacem.service import create_app

    config = SiteConfig(
        name="survey-service",
        backend=TwinBackendConfig(seed=3),
        data=DataConfig(root=tmp_path / "service-output"),
        survey=SurveyContract.for_testing(),
    )
    with TestClient(create_app(config, recipes={_RequiredNoop.name: _RequiredNoop})) as client:
        response = client.post(
            "/api/runs", json={"recipe": _RequiredNoop.name, "params": {}}
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            detail = client.get(f"/api/runs/{run_id}").json()
            if detail["state"] != "running":
                break
            sleep(0.01)
        assert detail["state"] == "succeeded", detail


def test_cli_passes_site_survey_contract_to_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import autoacem.recipes as recipes_module
    from autoacem.cli import _cmd_run

    config_path = tmp_path / "site.yaml"
    config_path.write_text(
        "name: survey-cli\n"
        "backend:\n"
        "  kind: twin\n"
        "data:\n"
        f"  root: {tmp_path / 'cli-output'}\n"
        "survey:\n"
        "  revision: cli-v1\n"
        "  stage_envelope:\n"
        "    center_x_m: 0.0\n"
        "    center_y_m: 0.0\n"
        "    radius_m: 0.00099\n"
        "  budget:\n"
        "    default_total_frames: 80\n"
        "    maximum_total_frames: 400\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(recipes_module.RECIPES, _RequiredNoop.name, _RequiredNoop)

    assert _cmd_run(str(config_path), _RequiredNoop.name, []) == 0
    assert '"contract_admitted": true' in capsys.readouterr().out


def test_mode_locked_proxy_forwards_but_refuses_mode_switch(twin: TwinMicroscope) -> None:
    proxy = ModeLockedMicroscope(twin)
    assert proxy.get_optical_mode() is OpticalMode.STEM
    assert proxy.list_stem_detectors() == ["HAADF", "BF-S", "DF-S"]
    proxy.set_defocus(2e-6)
    assert twin.get_defocus() == pytest.approx(2e-6)
    with pytest.raises(ModeLockViolation):
        proxy.set_optical_mode(OpticalMode.TEM)
    assert twin.get_optical_mode() is OpticalMode.STEM


def test_mode_locked_proxy_forwards_the_backends_timing_overheads() -> None:
    """A recipe pricing a run must read the column's numbers, not the ABC's zeros."""
    twin = TwinMicroscope(TwinBackendConfig(park_overhead_s=2e-3, scan_overhead_s=0.3))
    assert ModeLockedMicroscope(twin).timing_overheads() == TimingOverheads(
        park_s=2e-3, scan_s=0.3
    )


def test_engine_stamps_the_session_on_every_observation(
    twin: TwinMicroscope, bus: EventBus, tmp_path: Path
) -> None:
    from autoacem.observation import ObservationLog
    from autoacem.observation.log import iter_observations
    from autoacem.observation.records import ObservationSession
    from autoacem.recipes import RECIPES

    session = ObservationSession(session_id="5f1c", name="lamella 3", operator="Ada")
    store = DataStore(tmp_path / "data")
    log = ObservationLog(tmp_path / "obs")
    engine = Engine(twin, store, bus, observation_log=log, session=session)

    result = engine.run(RECIPES["single_haadf"](), {"size_px": 32})

    assert result.succeeded
    records = list(iter_observations(tmp_path / "obs"))
    assert records, "single_haadf banks its frame"
    assert {r.session for r in records} == {session}


def test_engine_without_a_session_leaves_records_unattributed(
    twin: TwinMicroscope, bus: EventBus, tmp_path: Path
) -> None:
    from autoacem.observation import ObservationLog
    from autoacem.observation.log import iter_observations
    from autoacem.recipes import RECIPES

    store = DataStore(tmp_path / "data")
    log = ObservationLog(tmp_path / "obs")
    Engine(twin, store, bus, observation_log=log).run(RECIPES["single_haadf"](), {"size_px": 32})
    assert {r.session for r in iter_observations(tmp_path / "obs")} == {None}
