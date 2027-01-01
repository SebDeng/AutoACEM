"""Recipe engine — validated params, mode lock, save->operate->restore.

A recipe declares its optical mode once. The engine performs any required
switch explicitly (and emits an event, because the correction state may be
lost), then hands the recipe a mode-locked microscope proxy so no implicit
STEM<->TEM round trip can walk the aberrations mid-recipe. Around the run,
instrument state is snapshotted and restored — except the fields a recipe
explicitly declares it earned (``keep_on_success``), e.g. a found focus.
"""

from __future__ import annotations

import logging
from abc import ABC
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from pydantic import BaseModel, ValidationError

from ..errors import ModeLockViolation, RecipeError
from ..events import EventBus
from ..instrument.microscope import Microscope
from ..instrument.types import (
    ApertureState,
    BeamShift,
    CameraLength,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    FourDStream,
    Frame,
    InstrumentInfo,
    Magnification,
    OpticalMode,
    PiezoState,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TemState,
    TimingOverheads,
    utc_now,
)
from ..observation import ObservationSession, ObservationSource, records_for_frames
from ..plans.driver import SCALAR_KEEP_FIELDS, PlanDriver
from ..plans.messages import Stopped

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Generator, Mapping, Sequence

    from ..data.store import DataStore, SeriesWriter
    from ..observation import ObservationLog
    from ..survey_contract import SurveyContract

logger = logging.getLogger(__name__)

T = TypeVar("T")

_SOURCE = "engine"
# "aberrations" names the snapshot's extra["aberrations"] carrier (the
# controls' settings + beam tilt from control-capable backends, e.g. the twin;
# DESIGN §3.42), so a
# tuning recipe's earned correction survives the restore. "beam_shift" names
# the typed snapshot().beam_shift field, which is a DIFFERENT carrier: the
# twin deliberately keeps the shift out of the corrector dict because every
# backend that has a shift restores it through the typed field.
_KEEPABLE_FIELDS = frozenset(
    {
        "defocus_m",
        "field_of_view_m",
        "stage",
        "aberrations",
        "camera_length_m",
        "beam_shift",
        "is_beam_blanked",
    }
)


class RecipeResult(BaseModel):
    """Outcome of one engine run."""

    recipe: str
    started_at: datetime
    finished_at: datetime
    succeeded: bool
    data_keys: list[str]
    summary: dict[str, Any]
    #: The operator stopped this run. Not a failure: an electron-microscopy
    #: session keeps as much real data as it honestly can, so a stopped run
    #: still returns its keys and keeps the state it demonstrably earned.
    stopped: bool = False


class RecipeContext:
    """What a running recipe may touch: the locked microscope, storage, events."""

    def __init__(
        self,
        microscope: Microscope,
        datastore: DataStore,
        events: EventBus,
        data_keys: list[str],
        observation_log: ObservationLog | None = None,
        recipe_name: str | None = None,
        instrument_info: InstrumentInfo | None = None,
        session: ObservationSession | None = None,
    ) -> None:
        self.microscope = microscope
        self.events = events
        self._datastore = datastore
        self._data_keys = data_keys
        self._observation_log = observation_log
        self._recipe_name = recipe_name
        self._instrument_info = instrument_info
        self._session = session
        #: Set by the engine before the recipe runs. A plan-based recipe drives
        #: itself through this; a recipe that overrides run() may ignore it.
        self.driver: PlanDriver | None = None

    @property
    def datastore(self) -> DataStore:
        """The run's store, for the driver's export and disk checks."""
        return self._datastore

    def drive(self, plan: Generator[Any, Any, T]) -> T:
        """Execute a plan's intents. The default ``Recipe.run`` body."""
        if self.driver is None:  # pragma: no cover - engine always attaches one
            raise RecipeError("no plan driver attached to this run")
        return self.driver.drive(plan)

    def open_series(
        self,
        key_prefix: str,
        *,
        observe: bool = True,
        attrs: Mapping[str, str] | None = None,
    ) -> _RunSeries:
        """Open an append-only archival series and record its key on the run.

        The streaming path for anything acquired frame by frame — a focal
        series, an atlas, a 4D set — so peak RAM is one frame rather than the
        whole acquisition, and an interrupted series is kept and flagged
        rather than lost. Observation records are banked per append, with the
        frame index the finished file will have.

        ``attrs`` are per-series root attributes: what the frames cannot carry
        between them, such as the scan shape of a 4D dataset.
        """
        writer = self._datastore.open_series(key_prefix, attrs=attrs)
        self._data_keys.append(writer.key)
        return _RunSeries(writer, self, observe=observe)

    def _harvest(
        self,
        frames: list[Frame],
        *,
        key: str,
        archival: bool,
        start_index: int,
        purpose: str | None,
    ) -> None:
        """Bank (state, image) pairs; never able to perturb or fail the run."""
        if self._observation_log is None or self._instrument_info is None:
            return
        try:
            self._observation_log.record(
                records_for_frames(
                    frames,
                    key=key,
                    archival=archival,
                    instrument=self._instrument_info,
                    source=ObservationSource(
                        kind="recipe", recipe=self._recipe_name, purpose=purpose
                    ),
                    start_index=start_index,
                    session=self._session,
                )
            )
        except Exception:
            logger.exception("observation harvest failed; the run continues")

    def save_frames(
        self,
        key_prefix: str,
        frames: list[Frame],
        *,
        archival: bool = True,
        observe: bool = True,
        purpose: str | None = None,
    ) -> str:
        """Store frames via the DataStore and record the key in the run result.

        Every stored frame is also banked on the observation plane — the
        passive (state, image) pair harvest of DESIGN §3.3. Harvesting is
        failure-isolated (it must never perturb or fail the run) and cheap:
        one ~1 kB JSONL append per save, dwarfed by any acquisition —
        ephemeral probe saves are deliberately included, their
        command-response pairs being prime twin-training data.

        Pass ``observe=False`` for derived products (montages, composites):
        their pixels duplicate frames already banked and their metadata is
        synthesized, so they are not genuine (state, image) observations.
        """
        key = self._datastore.put_frames(key_prefix, frames, archival=archival)
        self._data_keys.append(key)
        if observe:
            self._harvest(frames, key=key, archival=archival, start_index=0, purpose=purpose)
        return key

    def read_frames(self, key: str, sel: int | slice | Sequence[int] | None = None) -> list[Frame]:
        """Frames already in the session store (a pattern's reference frame)."""
        return self._datastore.read_frames(key, sel)


class _RunSeries:
    """A DataStore series writer that also banks observations as it goes.

    Owned by the plan driver, not by the plan: the driver closes it in its own
    ``finally``, with ``complete`` set from whether the run actually finished.
    """

    def __init__(self, writer: SeriesWriter, ctx: RecipeContext, *, observe: bool) -> None:
        self._writer = writer
        self._ctx = ctx
        self._observe = observe

    @property
    def key(self) -> str:
        return self._writer.key

    @property
    def count(self) -> int:
        return self._writer.count

    def append(
        self,
        frame: Frame,
        *,
        purpose: str | None = None,
        return_receipt: bool = False,
    ) -> Any:
        index = self._writer.count
        receipt = self._writer.append(frame, return_receipt=return_receipt)
        if self._observe:
            self._ctx._harvest(
                [frame],
                key=self._writer.key,
                archival=True,
                start_index=index,
                purpose=purpose,
            )
        return receipt

    def close(self, *, complete: bool = True) -> None:
        self._writer.close(complete=complete)


class Recipe(ABC):
    """A parameterized, mode-declared, state-disciplined procedure.

    Define :meth:`plan` — a generator that yields intent — and the engine's
    driver executes it, which is what buys progress, stop, pre-write bounds,
    scope restore and per-step provenance without a line in the recipe.

    Overriding :meth:`run` instead remains supported forever: it is the escape
    hatch for anything the protocol cannot express, at the cost of forfeiting
    all of the above.
    """

    name: ClassVar[str]
    optical_mode: ClassVar[OpticalMode]
    Params: ClassVar[type[BaseModel]]
    # Snapshot fields NOT restored on success; subset of _KEEPABLE_FIELDS.
    keep_on_success: ClassVar[frozenset[str]] = frozenset()
    #: Menu metadata. One place, so the Qt console, the web page and the
    #: service stop keeping four divergent tables — which had already diverged:
    #: three of six recipes carried no docstring, so the web menu showed
    #: `autofocus_hill_climb` where the console showed "Autofocus".
    title: ClassVar[str] = ""
    # Survey recipes that wander the stage set this: the console then opens a
    # dedicated single-panel workspace and stitches every completed frame into
    # a world-anchored map as it lands, instead of repainting one frame.
    map_mode: ClassVar[bool] = False
    category: ClassVar[str] = "acquire"
    #: One sentence, in the operator's terms, answering "what does this do to
    #: my column". Shown under the title in every menu.
    summary: ClassVar[str] = ""
    survey_contract_required: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "run" not in cls.__dict__ and "plan" not in cls.__dict__:
            raise TypeError(f"{cls.__name__} must define plan() (preferred) or run()")
        # `service._recipe_title` already reads __doc__; feeding `title` into it
        # keeps one source of truth without touching that reader.
        if cls.title and not cls.__dict__.get("__doc__"):
            cls.__doc__ = cls.title

    def plan(self, params: Any) -> Any:
        """Yield intent. Override this, or :meth:`run`, but not neither."""
        raise NotImplementedError(f"{type(self).__name__} defines neither plan() nor run()")

    def run(self, ctx: RecipeContext, params: Any) -> dict[str, Any]:
        """Execute; return the summary dict for the RecipeResult.

        The default body drives this recipe's own plan.
        """
        return ctx.drive(self.plan(params))

    def acquisition_budget(self, params: BaseModel) -> int | None:
        """Maximum acquisitions for this run, or no ledger by default.

        Every kind counts against it: ``Acquire``, ``AcquireDiffraction`` and
        ``Acquire4D`` (DESIGN §3.14) — a 4D set is one acquisition however
        many patterns it holds.
        """
        return None

    def exposure_budget_s(self, params: BaseModel) -> float | None:
        """Maximum seconds of stationary beam for this run, or no ledger by default.

        A patterning recipe derives it from its own parameters so the driver
        can refuse the park that would overrun it *before* the deflectors
        move. It is not only a patterning ledger: a diffraction exposure
        spends it too, because a stationary probe is a stationary probe
        whatever the message is called (DESIGN §3.14). A recipe that neither
        parks nor exposes leaves it None.
        """
        return None


class ModeLockedMicroscope(Microscope):
    """Proxy that forwards everything except optical-mode switches."""

    def __init__(self, inner: Microscope) -> None:
        self._inner = inner

    def describe(self) -> InstrumentInfo:
        return self._inner.describe()

    def list_stem_detectors(self) -> list[str]:
        return self._inner.list_stem_detectors()

    def list_stem_segments(self) -> list[str]:
        return self._inner.list_stem_segments()

    def get_optical_mode(self) -> OpticalMode:
        return self._inner.get_optical_mode()

    def set_optical_mode(self, mode: OpticalMode) -> None:
        raise ModeLockViolation(
            "recipe holds the optical-mode lock; declare the required mode on the "
            "recipe class instead of switching mid-run"
        )

    # Every public Microscope method is forwarded explicitly, and a test
    # asserts that none is missed. The reason is a trap this proxy walked
    # into: methods with a CONCRETE default on the ABC — the optional
    # capabilities, and stage travel — are inherited rather than delegated
    # when they are not listed here, so the proxy silently answers for the
    # base class instead of for the column. The stage-move guard read travel
    # through this proxy, got the base default of "no limits known", and was
    # inert through the entire engine while looking correct.

    def get_stage_limits(self) -> dict[str, tuple[float, float]]:
        return self._inner.get_stage_limits()

    def get_vacuum_state(self) -> str:
        return self._inner.get_vacuum_state()

    def timing_overheads(self) -> TimingOverheads:
        return self._inner.timing_overheads()

    def set_live_sink(self, sink: Any) -> None:
        self._inner.set_live_sink(sink)

    def start_live_view(self, settings: ScanSettings, detector: str) -> None:
        self._inner.start_live_view(settings, detector)

    def stop_live_view(self) -> None:
        self._inner.stop_live_view()

    def is_live_view_running(self) -> bool:
        return self._inner.is_live_view_running()

    def release_scan_generator(self) -> int:
        return self._inner.release_scan_generator()

    def get_field_of_view(self) -> float:
        return self._inner.get_field_of_view()

    def set_field_of_view(self, meters: float) -> None:
        self._inner.set_field_of_view(meters)

    def get_defocus(self) -> float:
        return self._inner.get_defocus()

    def set_defocus(self, meters: float) -> None:
        self._inner.set_defocus(meters)

    def get_camera_length(self) -> float:
        return self._inner.get_camera_length()

    def set_camera_length(self, meters: float) -> None:
        self._inner.set_camera_length(meters)

    def get_control_value(self, name: str) -> float:
        return self._inner.get_control_value(name)

    def set_control_value(self, name: str, value: float) -> None:
        self._inner.set_control_value(name, value)

    def get_detector_insertion(self, detector: str) -> str:
        return self._inner.get_detector_insertion(detector)

    def get_piezo_state(self) -> PiezoState:
        return self._inner.get_piezo_state()

    def get_piezo_limits(self) -> dict[str, tuple[float, float]]:
        return self._inner.get_piezo_limits()

    def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
        self._inner.start_piezo_jog(vx_m_per_s, vy_m_per_s)

    def stop_piezo_jog(self) -> None:
        self._inner.stop_piezo_jog()

    def set_detector_inserted(self, detector: str, inserted: bool) -> None:
        self._inner.set_detector_inserted(detector, inserted)

    def get_detector_gain(self, detector: str) -> float:
        return self._inner.get_detector_gain(detector)

    def set_detector_gain(self, detector: str, gain: float) -> None:
        self._inner.set_detector_gain(detector, gain)

    def get_paused_probe_position(self) -> tuple[float, float]:
        return self._inner.get_paused_probe_position()

    def set_paused_probe_position(self, x: float, y: float) -> None:
        self._inner.set_paused_probe_position(x, y)

    def blank_beam(self) -> None:
        self._inner.blank_beam()

    def unblank_beam(self) -> None:
        self._inner.unblank_beam()

    def is_beam_blanked(self) -> bool:
        return self._inner.is_beam_blanked()

    # Forwarded, not inherited: the ABC defaults would run over this proxy
    # and skip a backend's own guards (AutoScript's beam_control gate and its
    # scan-task registry check before a park).
    def get_beam_shift(self) -> BeamShift:
        return self._inner.get_beam_shift()

    def set_beam_shift(self, shift: BeamShift) -> None:
        self._inner.set_beam_shift(shift)

    def park_beam(self, shift: BeamShift, dwell_s: float) -> None:
        self._inner.park_beam(shift, dwell_s)

    def unpark_beam(self) -> None:
        self._inner.unpark_beam()

    def is_beam_parked(self) -> bool:
        return self._inner.is_beam_parked()

    # The TEM-mode surface. Forwarded for the same reason as the beam seam:
    # the backend's own gates (AutoScript's tem_controls switch, the TEM-only
    # beam shift) must answer, not the ABC's refusals.
    def get_column_valves(self) -> str:
        return self._inner.get_column_valves()

    def set_column_valves(self, opened: bool) -> None:
        self._inner.set_column_valves(opened)

    def get_screen_position(self) -> str:
        return self._inner.get_screen_position()

    def set_screen_inserted(self, inserted: bool) -> None:
        self._inner.set_screen_inserted(inserted)

    def measure_screen_current(self) -> float:
        return self._inner.measure_screen_current()

    def get_projector_mode(self) -> str:
        return self._inner.get_projector_mode()

    def set_projector_mode(self, mode: str) -> None:
        self._inner.set_projector_mode(mode)

    def get_objective_lens_mode(self) -> str:
        return self._inner.get_objective_lens_mode()

    def set_objective_lens_mode(self, mode: str) -> None:
        self._inner.set_objective_lens_mode(mode)

    def list_magnifications(self) -> list[Magnification]:
        return self._inner.list_magnifications()

    def get_magnification(self) -> Magnification:
        return self._inner.get_magnification()

    def set_magnification(self, label: str) -> None:
        self._inner.set_magnification(label)

    def get_beam_diameter(self) -> float:
        return self._inner.get_beam_diameter()

    def set_beam_diameter(self, meters: float) -> None:
        self._inner.set_beam_diameter(meters)

    def get_spot_size_index(self) -> int:
        return self._inner.get_spot_size_index()

    def set_spot_size_index(self, index: int) -> None:
        self._inner.set_spot_size_index(index)

    def get_illumination_mode(self) -> str:
        return self._inner.get_illumination_mode()

    def get_tem_deflector(self, name: str) -> tuple[float, float]:
        return self._inner.get_tem_deflector(name)

    def set_tem_deflector(self, name: str, x: float, y: float) -> None:
        self._inner.set_tem_deflector(name, x, y)

    def get_aperture(self, mechanism: str) -> ApertureState:
        return self._inner.get_aperture(mechanism)

    def set_aperture(self, mechanism: str, name: str | None) -> None:
        self._inner.set_aperture(mechanism, name)

    def set_aperture_position(self, mechanism: str, x: float, y: float) -> None:
        self._inner.set_aperture_position(mechanism, x, y)

    def get_beam_stop(self) -> str:
        return self._inner.get_beam_stop()

    def set_beam_stop(self, position: str) -> None:
        self._inner.set_beam_stop(position)

    def list_camera_lengths(self) -> list[CameraLength]:
        return self._inner.list_camera_lengths()

    def get_holder_type(self) -> str:
        return self._inner.get_holder_type()

    def is_stage_moving(self) -> bool:
        return self._inner.is_stage_moving()

    def get_tem_state(self) -> TemState:
        return self._inner.get_tem_state()

    def get_stage(self) -> StagePosition:
        return self._inner.get_stage()

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        self._inner.move_stage(position, relative=relative)

    def acquire_stem_frames(self, settings: ScanSettings, detectors: Sequence[str]) -> list[Frame]:
        return self._inner.acquire_stem_frames(settings, detectors)

    def acquire_diffraction(self, settings: DiffractionSettings) -> Frame:
        return self._inner.acquire_diffraction(settings)

    def acquire_4d(self, settings: FourDSettings) -> FourDStream:
        return self._inner.acquire_4d(settings)

    def acquire_camera(self, settings: CameraSettings) -> Frame:
        return self._inner.acquire_camera(settings)

    def snapshot(self) -> StateSnapshot:
        return self._inner.snapshot()

    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        self._inner.restore(snap, allow_mode_switch=allow_mode_switch)

    def close(self) -> None:
        self._inner.close()


class Engine:
    """Runs recipes under the mode lock and the state discipline."""

    def __init__(
        self,
        microscope: Microscope,
        datastore: DataStore,
        events: EventBus,
        observation_log: ObservationLog | None = None,
        survey_contract: SurveyContract | None = None,
        session: ObservationSession | None = None,
    ) -> None:
        self._microscope = microscope
        self._datastore = datastore
        self._events = events
        self._observation_log = observation_log
        self._survey_contract = survey_contract
        self._session = session
        self._instrument_info: InstrumentInfo | None = None

    def _describe_cached(self) -> InstrumentInfo:
        """Instrument identity for observation records; read once per session
        (describe() costs wire round trips on the AutoScript backend)."""
        if self._instrument_info is None:
            self._instrument_info = self._microscope.describe()
        return self._instrument_info

    def admit(self, recipe: Recipe | type[Recipe]) -> None:
        """Reject static recipe declarations this engine cannot honor.

        This check is effect-free so every entry point can call the same gate
        before it reads or changes the instrument.
        """
        unknown = recipe.keep_on_success - _KEEPABLE_FIELDS
        if unknown:
            raise RecipeError(
                f"recipe '{recipe.name}' declares unknown keep_on_success fields: {sorted(unknown)}"
            )
        if recipe.survey_contract_required and self._survey_contract is None:
            raise RecipeError(f"recipe '{recipe.name}' requires a survey contract")

    def _validate_acquisition_budget(self, recipe: Recipe, acquisition_budget: int | None) -> None:
        if (
            self._survey_contract is not None
            and acquisition_budget is not None
            and acquisition_budget > self._survey_contract.budget.maximum_total_frames
        ):
            raise RecipeError(
                f"recipe '{recipe.name}' acquisition budget {acquisition_budget} "
                "exceeds survey contract maximum "
                f"{self._survey_contract.budget.maximum_total_frames}"
            )

    def run(
        self,
        recipe: Recipe,
        params: BaseModel | dict | None = None,
        *,
        stop: threading.Event | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        observe_step: Callable[[Any, Any], None] | None = None,
    ) -> RecipeResult:
        """Run one recipe under the mode lock and the state discipline.

        ``stop`` is cooperative: the driver delivers it between steps, never
        mid-acquisition, and never before a write, read, scope close or bank —
        so cleanup always completes. A stopped run is not a failure; it keeps
        the state it earned and returns the data it already archived.

        ``observe_step`` is a failure-isolated, post-execution viewer seam.
        Callback exceptions cannot change the recipe result, and streamed
        append receipts are never exposed through it.
        """
        params_model = self._validate_params(recipe, params)
        self.admit(recipe)
        acquisition_budget = recipe.acquisition_budget(params_model)
        self._validate_acquisition_budget(recipe, acquisition_budget)

        started_at = utc_now()
        self._events.emit(
            _SOURCE,
            "recipe.started",
            {"recipe": recipe.name, "params": params_model.model_dump(mode="json")},
        )

        live_mode = self._microscope.get_optical_mode()
        if live_mode != recipe.optical_mode:
            self._microscope.set_optical_mode(recipe.optical_mode)
            self._events.emit(
                _SOURCE,
                "mode.switched",
                {
                    "from": live_mode.value,
                    "to": recipe.optical_mode.value,
                    "note": "explicit engine-level switch; correction state may be lost",
                },
            )

        # Snapshot after the mode switch, so restore never needs to switch back.
        snap = self._microscope.snapshot()
        data_keys: list[str] = []
        # Instrument identity for the harvest sits inside the harvest's own
        # failure boundary: a describe() failure (wire hiccup at run start on
        # AutoScript) disables banking for this run, never the run itself.
        observation_info: InstrumentInfo | None = None
        if self._observation_log is not None:
            try:
                observation_info = self._describe_cached()
            except Exception:
                logger.exception("observation harvest disabled for this run: describe() failed")
        ctx = RecipeContext(
            microscope=ModeLockedMicroscope(self._microscope),
            datastore=self._datastore,
            events=self._events,
            data_keys=data_keys,
            observation_log=self._observation_log,
            recipe_name=recipe.name,
            instrument_info=observation_info,
            session=self._session,
        )
        driver = PlanDriver(
            ctx,
            stop=stop,
            progress=progress,
            observe_step=observe_step,
            survey_contract=self._survey_contract,
            acquisition_budget=acquisition_budget,
            exposure_budget_s=recipe.exposure_budget_s(params_model),
        )
        ctx.driver = driver

        try:
            summary = recipe.run(ctx, params_model)
        except Stopped as exc:
            return self._finish_stopped(recipe, driver, snap, data_keys, started_at, str(exc))
        except Exception as exc:
            note = self._restore_or_note(snap, "recipe failure")
            self._events.emit(_SOURCE, "recipe.failed", {"recipe": recipe.name, "error": str(exc)})
            raise RecipeError(f"recipe '{recipe.name}' failed: {exc}{note}") from exc

        self._microscope.restore(self._restore_target(snap, recipe.keep_on_success))
        if driver.restore_failures:
            # A run that could not put a scoped axis back is not clean, even
            # when the recipe itself returned happily.
            summary = {**summary, "scope_restore_failed": list(driver.restore_failures)}

        finished_at = utc_now()
        self._events.emit(
            _SOURCE,
            "recipe.finished",
            {"recipe": recipe.name, "summary": summary, "data_keys": list(data_keys)},
        )
        return RecipeResult(
            recipe=recipe.name,
            started_at=started_at,
            finished_at=finished_at,
            succeeded=True,
            data_keys=list(data_keys),
            summary=summary,
        )

    def outline(self, recipe: Recipe, params: BaseModel | dict | None = None) -> dict:
        """Derive a workflow's step list without touching the column.

        A dry run: reads happen (a preview of "set defocus to X" is worthless
        without knowing where defocus is), writes and acquisitions do not, and
        nothing is stored or banked. Because the outline is *executed* rather
        than hand-written, it cannot drift from what the run will actually do —
        the failure mode of every hand-maintained step list.

        Closed-loop searches are approximate and say so: a hill climb branches
        on measurements a dry run does not have.
        """
        params_model = self._validate_params(recipe, params)
        self.admit(recipe)
        acquisition_budget = recipe.acquisition_budget(params_model)
        self._validate_acquisition_budget(recipe, acquisition_budget)
        ctx = RecipeContext(
            microscope=ModeLockedMicroscope(self._microscope),
            datastore=self._datastore,
            events=self._events,
            data_keys=[],
            recipe_name=recipe.name,
        )
        driver = PlanDriver(
            ctx,
            dry_run=True,
            survey_contract=self._survey_contract,
            acquisition_budget=acquisition_budget,
            exposure_budget_s=recipe.exposure_budget_s(params_model),
        )
        ctx.driver = driver
        return driver.outline(recipe.plan(params_model))

    def _restore_target(
        self,
        snap: StateSnapshot,
        keeps: frozenset[str] | set[str],
        values: dict[str, float] | None = None,
    ):
        """The snapshot to restore, with the declared kept fields read live.

        ``values`` overrides the live read with what the plan actually EARNED.
        It matters on the stop path of a composed workflow: a periodic refocus
        writes dozens of unvalidated candidates over the last committed focus,
        so re-reading the column keeps a search position, not a result.
        """
        if not keeps:
            return snap
        # Only a keep field that IS one number can come back through `values`;
        # the driver refuses to write any other into `earned_values` for the
        # same reason, off this one list (`driver.SCALAR_KEEP_FIELDS`). The
        # rest are read live below.
        earned = {
            field: value for field, value in (values or {}).items() if field in SCALAR_KEEP_FIELDS
        }
        live: dict[str, Any] = {}
        if "defocus_m" in keeps:
            live["defocus_m"] = earned.get("defocus_m", self._microscope.get_defocus())
        if "field_of_view_m" in keeps:
            live["field_of_view_m"] = earned.get(
                "field_of_view_m", self._microscope.get_field_of_view()
            )
        if "camera_length_m" in keeps:
            live["camera_length_m"] = earned.get(
                "camera_length_m", self._microscope.get_camera_length()
            )
        if "is_beam_blanked" in keeps:
            # Earned as 1.0/0.0 (driver._read_axis), so a stop keeps the
            # blanker the plan committed to, not whatever a later hold left.
            blanked = earned.get("is_beam_blanked")
            live["is_beam_blanked"] = (
                bool(blanked >= 0.5) if blanked is not None else self._microscope.is_beam_blanked()
            )
        if "stage" in keeps:
            live["stage"] = self._microscope.get_stage()
        if "beam_shift" in keeps and snap.beam_shift is not None:
            # Read live: a shift is a PAIR, so it is not in SCALAR_KEEP_FIELDS
            # and never in `earned`. Safe here in a way it would not be for a
            # hill climb: the only plan that keeps this field writes one
            # deliberate, already-decided correction, never a search candidate
            # (`steps.correct_drift` carries that obligation in its docstring).
            # `snap.beam_shift is None` means the backend has no beam control,
            # and then restore() leaves the shift alone anyway — asking for it
            # would raise NotSupportedError in the middle of a clean run.
            live["beam_shift"] = self._microscope.get_beam_shift()
        if "aberrations" in keeps:
            extra = dict(snap.extra)
            extra["aberrations"] = self._microscope.snapshot().extra.get("aberrations", {})
            live["extra"] = extra
        return snap.model_copy(update=live)

    def _restore_or_note(
        self,
        snap: StateSnapshot,
        when: str,
        keeps: frozenset[str] | set[str] | None = None,
        values: dict[str, float] | None = None,
    ) -> str:
        """Restore, returning a sentence to append if it did not work.

        A silent restore failure used to be a log line only, so nothing
        distinguished "failed, column is back where it started" from "failed,
        and the defocus is 1.4 um off". The second is the worse outcome and
        must reach the operator.

        The live read-back for kept fields happens INSIDE the try: a wire
        hiccup while reading what to keep is exactly the moment the restore
        matters most, and it must not escape as an unrelated adapter error.
        """
        try:
            target = snap if keeps is None else self._restore_target(snap, keeps, values)
            self._microscope.restore(target)
        except Exception as exc:
            logger.exception("state restore failed after %s", when)
            return (
                f" — WARNING: instrument state was NOT restored ({exc}); "
                "sync from the column before touching anything"
            )
        return ""

    def _finish_stopped(
        self,
        recipe: Recipe,
        driver: PlanDriver,
        snap: StateSnapshot,
        data_keys: list[str],
        started_at: datetime,
        reason: str,
    ) -> RecipeResult:
        """Close out a stopped run, keeping what the plan demonstrably earned.

        An electron-microscopy session keeps as much real data as it honestly
        can: the archived keys stand, and any declared field the plan actually
        drove (``keep_on_success & earned``) stays live — so stopping a
        workflow after an autofocus you watched succeed does not silently undo
        that focus. A guard failure or an exception still restores everything,
        which is what gives the blind-metric guards their force.
        """
        kept = set(recipe.keep_on_success) & driver.earned
        note = self._restore_or_note(snap, "a stop", keeps=kept, values=driver.earned_values)
        summary: dict[str, Any] = {
            "stopped": True,
            "reason": reason,
            "kept": sorted(kept),
            "steps_executed": len(driver.trace),
        }
        if driver.archived_frame_refs:
            frame_refs = [
                frame_ref.model_dump(mode="json") for frame_ref in driver.archived_frame_refs
            ]
            summary.update(
                {
                    "frames_used": len(frame_refs),
                    "classified_evidence_count": 0,
                    "unclassified_archived_frame_count": len(frame_refs),
                    "evidence": [],
                    "frame_refs": frame_refs,
                    "archive_series_keys": list(
                        dict.fromkeys(frame_ref.key for frame_ref in driver.archived_frame_refs)
                    ),
                }
            )
        if note:
            summary["restore_failed"] = note.strip(" —")
        if driver.restore_failures:
            summary["scope_restore_failed"] = list(driver.restore_failures)
        self._events.emit(
            _SOURCE,
            "recipe.stopped",
            {"recipe": recipe.name, "summary": summary, "data_keys": list(data_keys)},
        )
        return RecipeResult(
            recipe=recipe.name,
            started_at=started_at,
            finished_at=utc_now(),
            succeeded=False,
            stopped=True,
            data_keys=list(data_keys),
            summary=summary,
        )

    @staticmethod
    def _validate_params(recipe: Recipe, params: BaseModel | dict | None) -> BaseModel:
        try:
            if params is None:
                return recipe.Params()
            if isinstance(params, recipe.Params):
                return params
            if isinstance(params, BaseModel):
                return recipe.Params.model_validate(params.model_dump())
            return recipe.Params.model_validate(params)
        except ValidationError as exc:
            raise RecipeError(f"invalid params for recipe '{recipe.name}': {exc}") from exc


__all__ = [
    "Engine",
    "ModeLockedMicroscope",
    "Recipe",
    "RecipeContext",
    "RecipeResult",
]
