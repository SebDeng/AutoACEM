"""Search lab: park the stage on a drawn grid and watch the survey hunt for it.

Three questions this window exists to answer, none of which a log line can:

1. *Where did the search actually go?* A survey is sparse frames scattered
   over a millimetre-scale carrier, so its behaviour is a shape - and a shape
   is something you look at, not something you read. Every stop lands on the
   map as it is acquired, coloured by what the classifier decided it was
   standing on, joined in walk order.
2. *Does it reach the teeth?* Finding the carrier's boundary and imaging a
   post are different achievements, and the first rung only promises the
   first. The posts are drawn as ground truth and scored separately, so
   "found the edge" can never quietly pass for "found a lamella site".
3. *Does any of it survive the grid going in crooked?* A FIB lift-out grid is
   glued to a holder and the holder is seated at whatever angle it is seated
   at, so the flat edge is not generally parallel to a stage axis. **Grid
   rotation** re-seats the carrier, and the angle reaches the twin the run is
   driven against, not only the drawing - so the map and the search always
   describe the same world. Rung 1 is angle-agnostic; rung 2 defaults to the
   sparse two-sentinel tooth search and rebuilds its rotation-native posterior
   after every probe. Whole-boundary tracing remains an explicit fallback.
   Rung 3 walks the flanks of the teeth the last sparse R2 run measured,
   passing its carrier line and tooth roots through verbatim — the lab never
   reinterprets an R2 result as stage-x/stage-y values, and re-seating the
   world invalidates the measurement rather than the other way around.

**This window is twin-only by construction.** It builds its own
:class:`~autoacem.adapters.twin.TwinMicroscope` and never touches the
console's microscope, so it is safe to open during a real session: a demo or
a hundred-run sweep cannot move the real stage. That is a property of the
code, not a rule someone has to remember.

Rung 2 drives the *real* recipe through the production Engine and PlanDriver;
the lab is a viewer onto recipe-produced generations, not a second policy
implementation. Its raw frames are archived in a temporary DataStore for the
life of the Lab window.
"""

from __future__ import annotations

import math
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..adapters.twin import TwinMicroscope, carrier_detector_signal
from ..adapters.twin_samples import HalfGridSample, OrientedBox, grid_profile
from ..analysis import (
    PATTERN_NAMES,
    BoundaryGraph,
    BoundaryProbeConfig,
    BoundaryProbeRanking,
    CarrierBoundaryModel,
    CarrierFrame,
    CarrierTopologyConfig,
    FrameClass,
    FrameObservation,
    SpatialEvidenceField,
    SpatialFloodConfig,
    SpatialInferenceDomain,
    SpatialMetalPosterior,
    SpatialSurveyFrame,
    ToothObservation,
    build_spatial_evidence_field,
    build_spatial_metal_posterior,
    estimate_levels,
    interpret_carrier_topology,
    rank_boundary_probes,
    trace_boundary_graph,
)
from ..config import TwinBackendConfig
from ..data import DataStore
from ..events import EventBus
from ..instrument.types import Frame, StagePosition
from ..plans import Acquire, Compute, Mark, Msg
from ..recipes import (
    FindCarrierEdge,
    FindCarrierTeeth,
    InspectFlanks,
    MapCarrierEdge,
    TraceCarrierBoundary,
)
from ..recipes.engine import Engine, Recipe, RecipeResult
from ..recipes.find_carrier_frame import FindCarrierFrame
from ..sim.edge_search import (
    RungRun,
    Scenario,
    SearchCancelled,
    TrialOutcome,
    default_scenarios,
    lamellae_imaged,
    posts_imaged,
    run_trial,
    sweep,
    twin_config_for_scenario,
)
from ..survey_contract import MotionPolicy, SurveyContract
from .theme import palette

_UM = 1e-6
_US = 1e-6
_SURVEY_FOV_M = 22.4e-6
# The drawn world: wide enough to hold the whole 3.05 mm carrier plus room to
# park outside it, which is where the interesting failures live.
_VIEW_HALF_X_UM = 1900.0
_VIEW_TOP_UM = 1100.0
_VIEW_BOTTOM_UM = -1300.0
_MAP_COLS = 760  # carrier render width in pixels, re-rendered to whatever is on screen

# One colour per class, chosen to stay legible on both themes rather than to
# match either. The classifier's vocabulary is the legend.
_CLASS_COLOR = {
    FrameClass.VACUUM: "#4a90d9",
    FrameClass.BULK: "#e2703a",
    FrameClass.THIN: "#e8c547",
    FrameClass.EDGE: "#3fb950",
}
# Acquired but carrying no class: the edge search before its levels lock,
# and every stop of the two rungs that do not classify per frame.
_UNCLASSIFIED_COLOR = "#8b8b8b"
_R3_UNAVAILABLE_REASON = "R3 walks the teeth the last sparse R2 run measured; run rung 2 first"
_FRAME_AXIS_LENGTH_M = 4.0 * _SURVEY_FOV_M
# Preserve the open vendor stand-in's established whole-grid coverage.  The
# end-wall profile selects the mapper's tighter, proven native default below.
_OPEN_PROFILE_MAP_SPAN_M = 1600.0 * _UM
_FLOOD_NEUTRAL_RGB = np.array([128.0, 128.0, 128.0])
_FLOOD_BLUE_RGB = np.array([42.0, 107.0, 184.0])
_FLOOD_ORANGE_RGB = np.array([230.0, 130.0, 50.0])
_BOUNDARY_GRAPH_VIEW = "Inferred boundary graph"
_EVIDENCE_VIEWS = frozenset(
    (
        "Observed metal probability",
        "Observed boundary support",
        "Flood metal posterior",
        "Flood sampling confidence",
        _BOUNDARY_GRAPH_VIEW,
    )
)


def _um_to_m(value_um: float) -> float:
    """Convert a UI micrometre value without rounding below a recipe bound."""
    return value_um / 1_000_000.0


def _native_map_geometry(
    summary: dict[str, Any],
) -> tuple[CarrierFrame, tuple[ToothObservation, ...]]:
    """Decode the immutable R2 geometry without inventing stage-axis scalars."""
    try:
        frame = CarrierFrame.model_validate(summary["carrier_frame"])
        teeth = tuple(
            ToothObservation.model_validate(observation)
            for observation in summary["tooth_observations"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("R2 result has no valid native carrier-frame geometry") from exc
    return frame, teeth


def _position_um(position: StagePosition) -> tuple[float, float]:
    """Return a complete stage XY position in the plot's micrometre units."""
    if position.x is None or position.y is None:
        raise ValueError("native carrier geometry requires complete XY positions")
    return (float(position.x) / _UM, float(position.y) / _UM)


def _probability_blue_to_orange(probability: np.ndarray) -> np.ndarray:
    """Map occupancy probability to a perceptually distinct blue-orange ramp."""
    fraction = np.clip(np.asarray(probability, dtype=np.float64), 0.0, 1.0)[..., None]
    return (1.0 - fraction) * _FLOOD_BLUE_RGB + fraction * _FLOOD_ORANGE_RGB


def _nan_separated_um(paths_m: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Join stage-space paths for one Qt item without connecting separate arcs."""
    paths = [np.asarray(path, dtype=np.float64) / _UM for path in paths_m if len(path)]
    if not paths:
        empty = np.array([], dtype=np.float64)
        return empty, empty
    separator = np.full((1, 2), np.nan, dtype=np.float64)
    joined = np.concatenate(
        [
            piece
            for index, path in enumerate(paths)
            for piece in ((path,) if index == 0 else (separator, path))
        ]
    )
    return joined[:, 0], joined[:, 1]


@dataclass(frozen=True)
class _RecipeAnalysisGeneration:
    """One recipe-owned posterior and any dense products from the same rebuild."""

    posterior: SpatialMetalPosterior
    graph: BoundaryGraph | None = None
    model: CarrierBoundaryModel | None = None
    ranking: BoundaryProbeRanking | None = None


class _TraceStepEvents:
    """Translate completed R2 plan steps into Search Lab viewer events.

    Dense tracing publishes only an atomic posterior/graph/model/ranking
    generation. Sparse two-sentinel search has no dense products and publishes
    each recipe posterior immediately after the probe that rebuilt it.
    """

    def __init__(self, emit: Any) -> None:
        self._emit = emit
        self._acquired_count = 0
        self._posterior: SpatialMetalPosterior | None = None
        self._graph: BoundaryGraph | None = None
        self._model: CarrierBoundaryModel | None = None

    def __call__(self, message: Msg, reply: Any) -> None:
        if isinstance(message, Mark):
            self._emit(
                {
                    "kind": "mark",
                    "label": message.label,
                    "index": message.index,
                    "total": message.total,
                    "fields": dict(message.fields),
                }
            )
            return
        if isinstance(message, Acquire):
            if isinstance(reply, list):
                for frame in reply:
                    if isinstance(frame, Frame):
                        acquisition_index = self._acquired_count
                        self._acquired_count += 1
                        # The viewer crosses a Qt thread boundary while the plan still owns the
                        # acquired frame.  Give it an independent image buffer so a display bug
                        # cannot mutate the evidence that the recipe will classify and archive.
                        self._emit(
                            {
                                "kind": "acquired",
                                "frame": Frame(
                                    data=np.array(frame.data, copy=True),
                                    metadata=frame.metadata,
                                ),
                                "acquisition_index": acquisition_index,
                            }
                        )
            return
        if not isinstance(message, Compute):
            return
        if isinstance(reply, FrameObservation):
            self._emit(
                {
                    "kind": "classified",
                    "classes": [reply.klass],
                    "start_index": max(0, self._acquired_count - 1),
                }
            )
            return
        if message.label in (
            "classify terminal survey frames",
            "classify terminal two-sentinel frames",
        ):
            self._posterior = None
            self._graph = None
            self._model = None
            observations = getattr(reply, "observations", reply)
            classes = [
                observation.klass
                for observation in observations
                if isinstance(observation, FrameObservation)
            ]
            self._emit({"kind": "classified", "classes": classes, "start_index": 0})
            return
        if message.label == "build two-sentinel metal posterior":
            self._posterior = None
            self._graph = None
            self._model = None
            if isinstance(reply, SpatialMetalPosterior):
                self._emit(
                    {
                        "kind": "analysis_generation",
                        "generation": _RecipeAnalysisGeneration(posterior=reply),
                    }
                )
            return
        if message.label == "build spatial metal posterior":
            self._posterior = reply if isinstance(reply, SpatialMetalPosterior) else None
            return
        if message.label == "trace carrier boundary graph":
            self._graph = reply if isinstance(reply, BoundaryGraph) else None
            return
        if message.label == "interpret carrier topology":
            self._model = reply if isinstance(reply, CarrierBoundaryModel) else None
            return
        if message.label != "rank carrier boundary probes":
            return
        if not (
            self._posterior is not None
            and self._graph is not None
            and self._model is not None
            and isinstance(reply, BoundaryProbeRanking)
        ):
            return
        self._emit(
            {
                "kind": "analysis_generation",
                "generation": _RecipeAnalysisGeneration(
                    posterior=self._posterior,
                    graph=self._graph,
                    model=self._model,
                    ranking=reply,
                ),
            }
        )


class _SearchWorker(QThread):
    """Runs one search against its own twin, reporting stops as they happen."""

    stopped_at = Signal(dict)
    acquired = Signal(object)
    classified = Signal(object)
    analysis_generation = Signal(object)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, job: Any, delay_s: float) -> None:
        super().__init__()
        # A job is "run one rung, streaming events" — the lab builds it, so
        # the worker does not need to know which of the three it is driving.
        self._job = job
        self._delay_s = delay_s
        self._cancel_requested = threading.Event()
        self._was_cancelled = False

    def cancel(self) -> None:
        self._cancel_requested.set()

    @property
    def cancellation_requested(self) -> bool:
        """Whether the UI has asked this worker to stop at its next boundary."""
        return self._cancel_requested.is_set()

    @property
    def was_cancelled(self) -> bool:
        """Whether cancellation reached this worker or arrived as it finished."""
        return self._was_cancelled or self.cancellation_requested

    def run(self) -> None:
        def on_event(event: dict[str, Any]) -> None:
            if event["kind"] == "mark":
                if self.cancellation_requested:
                    raise _Cancelled
                self.stopped_at.emit(event)
                if self._cancel_requested.wait(self._delay_s):
                    raise _Cancelled
            elif event["kind"] == "acquired":
                # A synchronous frame can finish after Stop was pressed. It
                # really was acquired, so show it before the responder stops
                # at its following message boundary.
                self.acquired.emit(event["frame"])
            elif event["kind"] == "classified":
                classes = event.get("classes")
                if classes is None:
                    classes = [observation.klass for observation in event["observations"]]
                if "start_index" in event:
                    self.classified.emit(
                        {
                            "classes": classes,
                            "start_index": int(event["start_index"]),
                        }
                    )
                else:
                    self.classified.emit(classes)
            elif event["kind"] == "analysis_generation":
                self.analysis_generation.emit(event["generation"])

        try:
            outcome = self._job(on_event, self._cancel_requested.is_set)
        except (_Cancelled, SearchCancelled):
            self._was_cancelled = True
            return
        except Exception as exc:  # noqa: BLE001 - a lab must report, never vanish
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        if self.cancellation_requested:
            self._was_cancelled = True
            return
        self.completed.emit(outcome)


class _SweepWorker(QThread):
    """Scores every pattern over a population of parks, reporting progress."""

    progressed = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self, scenarios: list[Scenario], patterns: list[str], settings: dict[str, Any]
    ) -> None:
        super().__init__()
        self._scenarios = scenarios
        self._patterns = patterns
        self._settings = settings
        self._cancel_requested = threading.Event()
        self._was_cancelled = False
        self._done = 0
        self._total = len(scenarios) * len(patterns)

    def cancel(self) -> None:
        self._cancel_requested.set()

    @property
    def cancellation_requested(self) -> bool:
        """Whether the UI has asked this comparison sweep to stop."""
        return self._cancel_requested.is_set()

    @property
    def was_cancelled(self) -> bool:
        """Whether cancellation reached this worker or arrived as it finished."""
        return self._was_cancelled or self.cancellation_requested

    def run(self) -> None:
        def on_trial(_outcome: TrialOutcome) -> None:
            if self.cancellation_requested:
                raise _Cancelled
            self._done += 1
            self.progressed.emit(self._done, self._total)

        try:
            rows = sweep(
                self._scenarios,
                self._patterns,
                on_trial=on_trial,
                cancelled=self._cancel_requested.is_set,
                **self._settings,
            )
        except (_Cancelled, SearchCancelled):
            self._was_cancelled = True
            return
        except Exception as exc:  # noqa: BLE001 - a lab must report, never vanish
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        if self.cancellation_requested:
            self._was_cancelled = True
            return
        self.completed.emit(rows)


class _Cancelled(Exception):
    """Raised inside a worker's callback to abandon the run."""


class _CancellationView:
    """Event-compatible read-only view over a worker cancellation callback."""

    def __init__(self, cancelled: Any) -> None:
        self._cancelled = cancelled

    def is_set(self) -> bool:
        return bool(self._cancelled())


@dataclass(frozen=True)
class LabRunSpec:
    """One immutable, contract-bound description of an interactive Lab action.

    Every launchable survey rung has its own parameter model, but every
    visible scan control must reach each one that acquires a survey frame.
    This object is the conversion point from the UI's world and controls to
    recipe parameters; the underlay and execution both read the same world.
    """

    survey_contract: SurveyContract
    twin_config: TwinBackendConfig
    scenario: Scenario
    r2_strategy: Literal["two_sentinel", "dense_boundary_fallback"]
    pattern: str
    rays: int
    search_step_m: float
    search_total_frames: int
    map_step_m: float
    map_span_m: float
    map_total_frames: int

    def __post_init__(self) -> None:
        """Keep every launchable parent budget inside the displayed contract."""
        if self.r2_strategy not in ("two_sentinel", "dense_boundary_fallback"):
            raise ValueError(f"unknown R2 strategy {self.r2_strategy!r}")
        maximum = self.survey_contract.budget.maximum_total_frames
        budgets = {
            "edge": self.search_total_frames,
            "map": self.map_total_frames,
        }
        over_limit = [name for name, frames in budgets.items() if frames > maximum]
        if over_limit:
            names = ", ".join(over_limit)
            raise ValueError(f"{names} frame budget exceeds survey contract maximum {maximum}")

    def effective_twin_config(self) -> TwinBackendConfig:
        """Preserve configured world facts while applying deliberate UI controls."""
        return twin_config_for_scenario(self.scenario, self.twin_config)

    def edge_params(self) -> FindCarrierEdge.Params:
        defaults = FindCarrierEdge.Params()
        return FindCarrierEdge.Params(
            detector=self.scenario.detector,
            size_px=self.scenario.size_px,
            dwell_time_s=self.scenario.dwell_time_s,
            pattern=self.pattern,
            rays=self.rays,
            step_m=self.search_step_m,
            max_frames=self.search_total_frames,
            max_bisect=defaults.max_bisect,
            metal_appearance=self.scenario.metal_appearance,
        )

    def native_map_allocation(self) -> tuple[FindCarrierFrame.Params, int]:
        """Allocate the nested frame child and native mapper from visible controls.

        The mapper reserves one normal-reference pair, every requested sweep
        stop, and a final full-flank measurement for every non-overlapping
        tooth candidate.  This is intentionally conservative: a stage or
        contract clip can spend fewer frames, but no R2 run starts with a
        frame child that cannot leave that safe mapper reserve intact.
        """
        # Match the mapper's full requested-band count before launching its
        # nested frame child. Contract clipping can only shorten this band,
        # so it remains a second, recipe-owned gate after the frame exists.
        requested_band_stops = math.floor(2.0 * self.map_span_m / self.map_step_m) + 1
        if requested_band_stops < 3:
            raise ValueError(
                "R2 geometry requires at least three requested tooth-band samples; "
                f"span {self.map_span_m / _UM:.0f} um at "
                f"{self.map_step_m / _UM:.0f} um steps provides {requested_band_stops}"
            )

        # Round up only the reservation so binary representation at an exact
        # UI division cannot under-fund a legal mapper sweep.
        reserved_stops = math.ceil(2.0 * self.map_span_m / self.map_step_m) + 1
        final_flank_reserve = 2 * ((reserved_stops - 1) // 2)
        mapper_minimum = 2 + reserved_stops + final_flank_reserve
        minimum_frame_total = 8
        frame_capacity = self.map_total_frames - mapper_minimum
        if frame_capacity < minimum_frame_total:
            raise ValueError(
                "R2 frame budget of "
                f"{self.map_total_frames} cannot fund the requested frame-native map "
                f"(span {self.map_span_m / _UM:.0f} um at "
                f"{self.map_step_m / _UM:.0f} um steps); increase Frame budget or "
                "shorten Map sweep"
            )

        frame_total = min(FindCarrierFrame.Params().total_frames, frame_capacity)
        first_frames = frame_total // 2
        second_frames = frame_total - first_frames
        edge = self.edge_params()

        def child_params(max_frames: int) -> FindCarrierEdge.Params:
            return edge.model_copy(
                update={
                    "max_frames": max_frames,
                    "max_bisect": min(edge.max_bisect, max_frames - 2),
                }
            )

        frame = FindCarrierFrame.Params(
            first_edge=child_params(first_frames),
            second_edge=child_params(second_frames),
            total_frames=frame_total,
        )
        return frame, self.map_total_frames - frame_total

    def map_params(self) -> MapCarrierEdge.Params:
        """Build the frame-native R2 recipe parameters from this immutable spec."""
        defaults = MapCarrierEdge.Params()
        frame, mapper_frames = self.native_map_allocation()
        return MapCarrierEdge.Params(
            frame=frame,
            band_m=defaults.band_m,
            step_m=self.map_step_m,
            span_m=self.map_span_m,
            max_flank_bisect=defaults.max_flank_bisect,
            max_frames=mapper_frames,
            total_frames=self.map_total_frames,
        )

    def trace_params(self) -> TraceCarrierBoundary.Params:
        """Build active R2 from visible acquisition controls and one root budget."""
        total_frames = self.map_total_frames
        if total_frames < 8:
            raise ValueError("R2 active trace requires at least eight frames")
        defaults = TraceCarrierBoundary.Params()
        bootstrap_total = min(defaults.bootstrap.total_frames, total_frames)
        first_frames = bootstrap_total // 2
        second_frames = bootstrap_total - first_frames
        edge = self.edge_params()

        def child_params(max_frames: int) -> FindCarrierEdge.Params:
            return edge.model_copy(
                update={
                    "max_frames": max_frames,
                    "max_bisect": min(edge.max_bisect, max_frames - 2),
                }
            )

        bootstrap = defaults.bootstrap.model_copy(
            update={
                "first_edge": child_params(first_frames),
                "second_edge": child_params(second_frames),
                "total_frames": bootstrap_total,
            }
        )
        trace = defaults.trace.model_copy(
            update={
                "detector": self.scenario.detector,
                "size_px": self.scenario.size_px,
                "dwell_time_s": self.scenario.dwell_time_s,
                "metal_appearance": self.scenario.metal_appearance,
            }
        )
        return TraceCarrierBoundary.Params(
            bootstrap=bootstrap,
            trace=trace,
            analysis=defaults.analysis,
            total_frames=total_frames,
        )

    def two_sentinel_params(self) -> FindCarrierTeeth.Params:
        """Build sparse R2 from visible R1 settings and one root frame budget."""
        total_frames = self.map_total_frames
        if total_frames < 8:
            raise ValueError("R2 sparse search requires at least eight frames")
        defaults = FindCarrierTeeth.Params()
        edge_frames = min(defaults.edge.max_frames, total_frames - 2)
        edge = self.edge_params().model_copy(
            update={
                "max_frames": edge_frames,
                "max_bisect": min(defaults.edge.max_bisect, max(2, edge_frames - 2)),
            }
        )
        return defaults.model_copy(
            update={
                "edge": edge,
                "total_frames": total_frames,
            }
        )


@dataclass(frozen=True)
class _LabAction:
    """The exact UI state owned by one worker or comparison sweep."""

    spec: LabRunSpec
    rung: int
    delay_s: float
    trials: int


class SearchLabWindow(QMainWindow):
    """Pick a start, run the survey against the twin, and see what it did."""

    def __init__(
        self,
        dark: bool = False,
        survey_contract: SurveyContract | None = None,
        twin_config: TwinBackendConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if survey_contract is None:
            raise ValueError("Search Lab requires a survey contract")
        if twin_config is None:
            raise ValueError("Search Lab requires a half-grid twin configuration")
        if twin_config.sample != "half_grid":
            raise ValueError("Search Lab requires a twin configuration with sample: half_grid")
        if survey_contract.budget.default_total_frames < 4:
            raise ValueError("Search Lab requires a survey default budget of at least four frames")
        if survey_contract.budget.maximum_total_frames < 4:
            raise ValueError("Search Lab requires a survey maximum budget of at least four frames")
        super().__init__(parent)
        self.setWindowTitle("Search lab — digital twin")
        self.resize(1320, 840)
        self._dark = dark
        self._survey_contract = survey_contract
        self._twin_config = twin_config
        self._lab_storage = tempfile.TemporaryDirectory(prefix="autoacem-search-lab-")
        self._lab_archive_root = Path(self._lab_storage.name)
        self._lab_events = EventBus()
        self._lab_store = DataStore(self._lab_archive_root, events=self._lab_events)
        self._lab_storage_closed = False
        self._worker: _SearchWorker | None = None
        self._sweeper: _SweepWorker | None = None
        self._busy = False
        self._active_action: _LabAction | None = None
        self._map_span_carrier: str | None = None
        self._park_um: tuple[float, float] = (0.0, 0.0)
        self._automatic_park_um: tuple[float, float] | None = None
        self._park_mode = "manual"
        self._stops: list[tuple[float, float]] = []
        self._classes: list[FrameClass | None] = []
        # Stops that are not part of the walk: the flank rung's two level
        # references, taken deliberately off to one side. Drawn apart
        # because otherwise the walk appears to start somewhere unrelated
        # to any flank, which is exactly how it reads on the map.
        self._reference_stops: set[int] = set()
        self._stop_probe_roles: list[str | None] = []
        # Marks announce an intended target before the driver approves its
        # Move. A target becomes a plotted stop only when an acquired frame
        # confirms the move actually happened.
        self._pending_marks: list[tuple[float, float, bool, str | None]] = []
        self._frame_items: list[pg.ImageItem] = []
        self._evidence_frames: list[Frame] = []
        self._evidence_field: SpatialEvidenceField | None = None
        self._flood_posterior: SpatialMetalPosterior | None = None
        self._inference_domain: SpatialInferenceDomain | None = None
        self._boundary_graph: BoundaryGraph | None = None
        self._boundary_model: CarrierBoundaryModel | None = None
        self._boundary_probe_ranking: BoundaryProbeRanking | None = None
        self._boundary_analysis_error: str | None = None
        self._rendered_extent: tuple[float, float, float, float] | None = None
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(150)
        self._redraw_timer.timeout.connect(self._redraw_world)
        self._frame_span: tuple[float, float] | None = None  # shared display levels
        self._result_items: list[pg.GraphicsObject] = []
        # The last sparse R2 measurement whose geometry R3 may walk. Cleared
        # whenever the mounted world changes: a re-seated carrier invalidates
        # the measurement, never the other way around.
        self._teeth_handoff: RecipeResult | None = None

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_controls())
        # After the controls exist, because the world is whatever they say —
        # including the carrier picker, which defaults to the measured grid.
        self._sample = self._make_sample()
        self._sync_profile_map_span_default()
        self._set_automatic_park_for_rung(self._rung_combo.currentIndex())
        self._update_sweep_hints()
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self._build_map())
        right.addWidget(self._build_report())
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        # The bottom strip carries the two answers - what this run cost, and
        # how the patterns compare - so it gets enough height to show them
        # without scrolling. A report whose last line is cut off is the line
        # about teeth, which is the one worth reading.
        right.setSizes([620, 300])
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self._on_rung_changed()  # only the selected rung's numbers are live
        self._zoom_whole()  # the carrier is rendered to the view, so set it first
        self._redraw_world()
        self._draw_park()
        self.statusBar().showMessage(
            "Click the map to park the stage, then Run. The twin is the only "
            "instrument this window can reach."
        )

    # -- construction ------------------------------------------------------

    def _build_controls(self) -> QWidget:
        panel = QWidget()
        panel.setMaximumWidth(330)
        layout = QVBoxLayout(panel)

        world = QGroupBox("World")
        world_form = QFormLayout(world)
        self._carrier_combo = QComboBox()
        # The worlds that exist (twin_samples.grid_profile). The configured
        # world owns the initial selection; the measured grid is listed first
        # because it predicts a real grid, while the vendor stand-in stays
        # selectable for reproducing older numbers.
        self._carrier_combo.addItem("measured 10GM04", "measured-10gm04")
        self._carrier_combo.addItem("vendor stand-in (450 um pitch)", "vendor")
        self._carrier_combo.setCurrentIndex(self._carrier_combo.findData(self._twin_config.carrier))
        self._carrier_combo.setToolTip(
            "Which morphology is on the stage. The rungs still assume an "
            "evenly pitched grid that ends at its edge, and on the measured "
            "grid their failures are kept honest rather than patched — an "
            "anchor that lands on a real tooth is refused, and says so."
        )
        self._carrier_combo.currentIndexChanged.connect(self._on_world_changed)
        world_form.addRow("Carrier", self._carrier_combo)
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 2_147_483_647)
        self._seed_spin.setValue(self._twin_config.seed)
        self._seed_spin.valueChanged.connect(self._on_world_changed)
        world_form.addRow("Grid seed", self._seed_spin)
        self._lamella_spin = QSpinBox()
        self._lamella_spin.setRange(0, 4)
        self._lamella_spin.setValue(self._twin_config.lamella_count)
        self._lamella_spin.valueChanged.connect(self._on_world_changed)
        world_form.addRow("Lamellae", self._lamella_spin)
        self._rotation_spin = QDoubleSpinBox()
        # Full range, because a grid can be glued in any way up; the bound
        # matches config.carrier_rotation_rad, so the lab cannot ask for a
        # world the twin's own config would refuse.
        self._rotation_spin.setRange(-180.0, 180.0)
        self._rotation_spin.setDecimals(6)
        self._rotation_spin.setSingleStep(5.0)
        self._rotation_spin.setSuffix(" deg")
        self._rotation_spin.setToolTip(
            "How the grid is seated in its holder - the SPECIMEN rotation, "
            "which nobody controls. Not the scan rotation, which AutoACEM "
            "pins to 0."
        )
        self._rotation_spin.setValue(math.degrees(self._twin_config.carrier_rotation_rad))
        self._rotation_spin.valueChanged.connect(self._on_world_changed)
        world_form.addRow("Grid rotation", self._rotation_spin)
        self._park_label = QLabel()
        world_form.addRow("Park", self._park_label)
        self._contract_label = QLabel(self._survey_contract.revision)
        self._contract_label.setToolTip(
            "The immutable survey contract that bounds every Lab action."
        )
        world_form.addRow("Survey contract", self._contract_label)
        layout.addWidget(world)

        rung_box = QGroupBox("Rung")
        rung_form = QFormLayout(rung_box)
        self._rung_combo = QComboBox()
        # The rungs stay visibly separate. R2 is native to the provisional
        # carrier frame; R3 remains listed as a deliberately unavailable
        # next step rather than borrowing its predecessor's scalar geometry.
        self._rung_combo.addItems(["1 · find the edge", "2 · map the teeth", "3 · walk the flanks"])
        self._rung_combo.currentIndexChanged.connect(self._on_rung_selection_changed)
        rung_form.addRow(self._rung_combo)
        self._r2_strategy_combo = QComboBox()
        self._r2_strategy_combo.addItem("sparse two-sentinel (baseline)", "two_sentinel")
        self._r2_strategy_combo.addItem(
            "dense boundary fallback",
            "dense_boundary_fallback",
        )
        self._r2_strategy_combo.setToolTip(
            "Sparse two-sentinel search is the normal R2 policy. Dense boundary tracing "
            "is an explicit recovery tool for cases the sparse recipe hands off."
        )
        self._r2_strategy_combo.currentIndexChanged.connect(self._on_execution_context_changed)
        rung_form.addRow("R2 strategy", self._r2_strategy_combo)
        self._carry_label = QLabel("—")
        self._carry_label.setWordWrap(True)
        self._carry_label.setToolTip(
            "R2 keeps its result in a provisional carrier frame. Native R3 is not implemented."
        )
        rung_form.addRow("Native hand-off", self._carry_label)
        layout.addWidget(rung_box)

        search = QGroupBox("Search")
        search_form = QFormLayout(search)
        self._pattern_combo = QComboBox()
        self._pattern_combo.addItems(PATTERN_NAMES)
        self._pattern_combo.setCurrentText("ray_geometric")
        self._pattern_combo.currentIndexChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Pattern", self._pattern_combo)
        self._rays_spin = QSpinBox()
        self._rays_spin.setRange(3, 24)
        self._rays_spin.setValue(4)
        self._rays_spin.valueChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Rays", self._rays_spin)
        self._step_spin = QDoubleSpinBox()
        self._step_spin.setRange(5.0, 1000.0)
        self._step_spin.setValue(200.0)
        self._step_spin.setSuffix(" um")
        self._step_spin.setToolTip(
            "The star's innermost radius: this one buys reach, so it is large. "
            "It is not the map sweep's step, which buys resolution."
        )
        self._step_spin.valueChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Search step", self._step_spin)
        self._frames_spin = QSpinBox()
        self._frames_spin.setRange(4, min(400, self._survey_contract.budget.maximum_total_frames))
        # The visible default must be able to fund the two-anchor R2 child as
        # well as its mapper reserve. It remains bounded by the same contract
        # shown directly above the control.
        self._frames_spin.setValue(min(400, self._survey_contract.budget.maximum_total_frames))
        self._frames_spin.valueChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Frame budget", self._frames_spin)
        self._detector_combo = QComboBox()
        # DF-S is the edge finder: its metal/vacuum contrast is strong. The
        # others are here to make their failure visible, not to be used.
        self._detector_combo.addItems(["DF-S", "BF-S", "HAADF"])
        self._detector_combo.currentIndexChanged.connect(self._on_detector_changed)
        search_form.addRow("Detector", self._detector_combo)
        self._dwell_spin = QDoubleSpinBox()
        self._dwell_spin.setRange(0.1, 100.0)
        self._dwell_spin.setValue(1.0)
        self._dwell_spin.setSuffix(" us")
        self._dwell_spin.valueChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Dwell", self._dwell_spin)
        self._delay_spin = QSpinBox()
        self._delay_spin.setRange(0, 1000)
        self._delay_spin.setValue(120)
        self._delay_spin.setSuffix(" ms")
        self._delay_spin.setToolTip("Pause between stops so the walk is watchable")
        self._delay_spin.valueChanged.connect(self._on_execution_context_changed)
        search_form.addRow("Step delay", self._delay_spin)
        layout.addWidget(search)

        # Retained only so old saved Lab actions remain constructible while
        # active R2 no longer consumes a fixed step or span. Keeping the
        # retired controls hidden prevents them from looking like policy.
        self._sweep_box = QGroupBox("Retired fixed map sweep")
        sweep_form = QFormLayout(self._sweep_box)
        self._sweep_step_spin = QDoubleSpinBox()
        # The recipe's own bounds, so the form cannot propose what the plan
        # protocol would refuse on the way to the column.
        self._sweep_step_spin.setRange(5.0, 200.0)
        self._sweep_step_spin.setValue(50.0)
        self._sweep_step_spin.setSuffix(" um")
        self._sweep_step_spin.valueChanged.connect(self._on_execution_context_changed)
        sweep_form.addRow("Sweep step", self._sweep_step_spin)
        self._sweep_span_spin = QDoubleSpinBox()
        self._sweep_span_spin.setRange(50.0, 5000.0)
        # The profile-specific value is applied once its twin world exists.
        # Start from the native recipe default so creation is safe even while
        # the selector is being assembled.
        self._sweep_span_spin.setValue(MapCarrierEdge.Params().span_m / _UM)
        self._sweep_span_spin.setSuffix(" um")
        self._sweep_span_spin.valueChanged.connect(self._on_execution_context_changed)
        sweep_form.addRow("Span", self._sweep_span_spin)
        self._sweep_box.setVisible(False)
        layout.addWidget(self._sweep_box)

        view = QGroupBox("Map")
        view_form = QFormLayout(view)
        self._view_combo = QComboBox()
        # The drawn carrier is what we know; the frames are what the column
        # would actually have handed back. Keeping both available is the
        # point - the gap between them is the whole navigation problem.
        self._view_combo.addItems(
            [
                "Acquired frames over carrier",
                "Acquired frames only",
                "Carrier only",
                "Observed metal probability",
                "Observed boundary support",
                "Flood metal posterior",
                "Flood sampling confidence",
                _BOUNDARY_GRAPH_VIEW,
            ]
        )
        self._view_combo.currentIndexChanged.connect(self._apply_view)
        view_form.addRow(self._view_combo)
        zoom_row = QHBoxLayout()
        zoom_to_walk = QPushButton("Zoom to frames")
        zoom_to_walk.setToolTip(
            "A survey frame is 22.4 um on a 3 mm carrier — at full extent the "
            "frames are specks, which is the mission's actual difficulty"
        )
        zoom_to_walk.clicked.connect(self._zoom_to_frames)
        zoom_row.addWidget(zoom_to_walk)
        whole = QPushButton("Whole carrier")
        whole.clicked.connect(self._zoom_whole)
        zoom_row.addWidget(whole)
        zoom_holder = QWidget()
        zoom_holder.setLayout(zoom_row)
        view_form.addRow(zoom_holder)
        layout.addWidget(view)

        self._run_button = QPushButton("Run search")
        self._run_button.clicked.connect(self._on_run)
        layout.addWidget(self._run_button)
        self._stop_button = QPushButton("Stop")
        self._stop_button.clicked.connect(self._on_stop)
        self._stop_button.setEnabled(False)
        layout.addWidget(self._stop_button)

        compare = QGroupBox("Compare patterns")
        compare_form = QFormLayout(compare)
        self._trials_spin = QSpinBox()
        self._trials_spin.setRange(2, 200)
        self._trials_spin.setValue(16)
        self._trials_spin.valueChanged.connect(self._on_execution_context_changed)
        compare_form.addRow("Parks", self._trials_spin)
        self._compare_button = QPushButton("Run comparison")
        self._compare_button.clicked.connect(self._on_compare)
        compare_form.addRow(self._compare_button)
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        compare_form.addRow(self._progress)
        layout.addWidget(compare)

        layout.addStretch(1)
        return panel

    def _build_map(self) -> QWidget:
        colors = palette(self._dark)
        self._plot = pg.PlotWidget(background=colors.viewport)
        self._plot.setAspectLocked(True)
        # No `units=` kwarg: pyqtgraph would then apply its own SI prefix to
        # the tick values and label a 2000 um span "kum" - kilo-micrometres.
        # The axis is micrometres and says so.
        self._plot.setLabel("bottom", "stage x (um)")
        self._plot.setLabel("left", "stage y (um)")
        self._plot.showGrid(x=True, y=True, alpha=0.15)
        self._image = pg.ImageItem()
        self._plot.addItem(self._image)
        self._evidence_item = pg.ImageItem()
        self._evidence_item.setZValue(6)
        self._plot.addItem(self._evidence_item)
        self._evidence_item_attached = True
        self._flood_truth_outline = pg.PlotDataItem(
            pen=pg.mkPen("#8b8b8b", width=1, style=Qt.PenStyle.DashLine)
        )
        self._flood_truth_outline.setZValue(7)
        self._plot.addItem(self._flood_truth_outline)
        self._refresh_flood_truth_outline()
        self._flood_truth_outline.setVisible(False)

        arc_pens = {
            "confirmed": pg.mkPen("#3fb950", width=2, style=Qt.PenStyle.SolidLine),
            "hypothesized": pg.mkPen("#d99b24", width=2, style=Qt.PenStyle.DashLine),
            "frontier": pg.mkPen("#d93025", width=2, style=Qt.PenStyle.SolidLine),
            "domain_truncated": pg.mkPen("#8b8b8b", width=2, style=Qt.PenStyle.DotLine),
        }
        self._boundary_arc_items: dict[str, pg.PlotDataItem] = {}
        for status, pen in arc_pens.items():
            item = pg.PlotDataItem([], [], pen=pen, connect="finite")
            item.setZValue(8)
            item.setVisible(False)
            self._plot.addItem(item)
            self._boundary_arc_items[status] = item
        self._boundary_tooth_item = pg.PlotDataItem(
            [], [], pen=pg.mkPen("#e8c547", width=4), connect="finite"
        )
        self._boundary_tooth_item.setZValue(9)
        self._plot.addItem(self._boundary_tooth_item)
        self._boundary_tooth_root_item = pg.ScatterPlotItem(
            size=9,
            symbol="s",
            pen=pg.mkPen("#e8c547", width=2),
            brush=pg.mkBrush(None),
        )
        self._boundary_tooth_root_item.setZValue(9.25)
        self._plot.addItem(self._boundary_tooth_root_item)
        self._boundary_frontier_item = pg.ScatterPlotItem(
            size=9,
            symbol="t",
            pen=pg.mkPen("#d93025", width=2),
            brush=pg.mkBrush(None),
        )
        self._boundary_frontier_item.setZValue(9.25)
        self._plot.addItem(self._boundary_frontier_item)
        self._boundary_corner_item = pg.ScatterPlotItem(
            size=10,
            symbol="d",
            pen=pg.mkPen("#d048d0", width=2),
            brush=pg.mkBrush("#d048d080"),
        )
        self._boundary_corner_item.setZValue(9.25)
        self._plot.addItem(self._boundary_corner_item)
        self._boundary_probe_item = pg.ScatterPlotItem(
            size=16,
            symbol="o",
            pen=pg.mkPen("#00bcd4", width=3),
            brush=pg.mkBrush(None),
        )
        self._boundary_probe_item.setZValue(9.5)
        self._plot.addItem(self._boundary_probe_item)
        for item in self._boundary_overlay_items():
            item.setVisible(False)

        self._post_items: list[pg.GraphicsObject] = []
        # Z order is load-bearing: acquired frames are pasted at z=5, so every
        # marker has to sit above them or the run's own annotations disappear
        # under its data the moment the map fills in.
        self._path = self._plot.plot(
            [], [], pen=pg.mkPen("#9aa0a6", width=1, style=Qt.PenStyle.DashLine)
        )
        self._path.setZValue(10)
        self._stops_item = pg.ScatterPlotItem(size=11, pen=pg.mkPen("#00000060"))
        self._stops_item.setZValue(12)
        self._plot.addItem(self._stops_item)
        self._probe_role_item = pg.ScatterPlotItem()
        self._probe_role_item.setZValue(13)
        self._plot.addItem(self._probe_role_item)
        self._park_item = pg.ScatterPlotItem(
            size=18, symbol="x", pen=pg.mkPen("#d93025", width=3), brush=None
        )
        self._park_item.setZValue(15)
        self._plot.addItem(self._park_item)
        self._anchor_item = pg.ScatterPlotItem(
            size=22, symbol="star", pen=pg.mkPen("#111111", width=1), brush=pg.mkBrush("#3fb950")
        )
        self._anchor_item.setZValue(15)
        self._plot.addItem(self._anchor_item)
        self._sparse_fit_tangent_item = pg.PlotDataItem(
            [],
            [],
            pen=pg.mkPen("#00bcd4", width=3),
        )
        self._sparse_fit_tangent_item.setZValue(14)
        self._sparse_fit_tangent_item.setVisible(False)
        self._plot.addItem(self._sparse_fit_tangent_item)
        self._sparse_fit_anchor_item = pg.ScatterPlotItem(
            size=22,
            symbol="star",
            pen=pg.mkPen("#111111", width=1),
            brush=pg.mkBrush("#3fb950"),
        )
        self._sparse_fit_anchor_item.setZValue(15)
        self._sparse_fit_anchor_item.setVisible(False)
        self._plot.addItem(self._sparse_fit_anchor_item)
        # Reference rings: the carrier's nominal ruler and the actual
        # configuration-owned safety envelope. The latter is the same circle
        # the Lab passes to the twin runner, not a drawn approximation.
        self._reference_rings: list[tuple[float, pg.PlotDataItem]] = []
        theta = np.linspace(0.0, 2.0 * math.pi, 361)
        envelope = self._survey_contract.stage_envelope
        contract_diameter_um = 2.0 * envelope.radius_m / _UM
        for diameter_um, label in (
            (3000.0, "⌀ 3000 um"),
            (contract_diameter_um, f"⌀ {contract_diameter_um:.0f} um — survey envelope"),
        ):
            radius = diameter_um / 2.0
            ring = pg.PlotDataItem(
                envelope.center_x_m / _UM + radius * np.cos(theta),
                envelope.center_y_m / _UM + radius * np.sin(theta),
                pen=pg.mkPen("#c05be0", width=1, style=Qt.PenStyle.DotLine),
            )
            ring.setZValue(11)
            self._plot.addItem(ring)
            self._reference_rings.append((diameter_um, ring))
            # Tagged at 45 degrees: straight up puts the 3 mm label above
            # the whole-carrier view's top edge, where nobody reads it.
            tag = pg.TextItem(label, color="#c05be0", anchor=(0.0, 1.0))
            tag.setPos(
                envelope.center_x_m / _UM + radius * math.cos(math.pi / 4),
                envelope.center_y_m / _UM + radius * math.sin(math.pi / 4),
            )
            tag.setZValue(11)
            self._plot.addItem(tag)
        self._plot.scene().sigMouseClicked.connect(self._on_map_clicked)
        self._plot.getPlotItem().vb.sigRangeChanged.connect(self._on_view_range_changed)

        wrapper = QWidget()
        box = QVBoxLayout(wrapper)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self._plot)
        legend_tooltip = self._legend_tooltip()
        self._legend_labels: list[QLabel] = []
        for text in (self._class_legend_text(), self._overlay_legend_text()):
            legend = QLabel(text)
            legend.setTextFormat(Qt.TextFormat.RichText)
            legend.setWordWrap(False)
            legend.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Preferred,
            )
            legend.setToolTip(legend_tooltip)
            box.addWidget(legend)
            self._legend_labels.append(legend)
        return wrapper

    def _class_legend_text(self) -> str:
        return (
            f'<span style="color:{_CLASS_COLOR[FrameClass.VACUUM]}">&#9632;</span> V &nbsp;'
            f'<span style="color:{_CLASS_COLOR[FrameClass.BULK]}">&#9632;</span> M &nbsp;'
            f'<span style="color:{_CLASS_COLOR[FrameClass.THIN]}">&#9632;</span> T &nbsp;'
            f'<span style="color:{_CLASS_COLOR[FrameClass.EDGE]}">&#9632;</span> E &nbsp;'
            f'<span style="color:{_UNCLASSIFIED_COLOR}">&#9632;</span> ? &nbsp;&nbsp;'
            '<span style="color:#d93025">&#10005;</span> park &nbsp;'
            '<span style="color:#3fb950">&#9733;</span> anchor'
        )

    def _overlay_legend_text(self) -> str:
        return (
            'probes: <span style="color:#8b8b8b">&#9664;&#9654;</span> sentinel &nbsp;'
            '<span style="color:#00bcd4">&#9671;</span> scout &nbsp;'
            '<span style="color:#e8c547">&#9633;</span> measure &nbsp;'
            '<span style="color:#d93025">&#9675;</span> fallback &nbsp;&nbsp;'
            "truth: dashed teeth / walls / lamellae &nbsp;"
            '<span style="color:#8b8b8b">&#9645;</span> carrier reference'
        )

    def _legend_tooltip(self) -> str:
        return (
            "Classification fill: V vacuum, M bulk metal, T thin metal, E edge, ? "
            "unclassified. Grey seed-sentinel and purple pair-topology triangles, scout diamonds, "
            "measurement squares, and fallback rings show why each probe was acquired. The green "
            "star and cyan line "
            "are the sparse recipe's measured main-edge anchor and tangent. Truth outlines and "
            "the mounted carrier silhouette are display-only references, never an inference "
            "input; the posterior uses acquired frames only."
        )

    def _legend_text(self) -> str:
        """Return the two visible legend rows for compatibility and inspection."""
        return f"{self._class_legend_text()}<br>{self._overlay_legend_text()}"

    def _boundary_overlay_items(self) -> tuple[Any, ...]:
        """Return persistent semantic overlays in one visibility order."""
        return (
            *self._boundary_arc_items.values(),
            self._boundary_frontier_item,
            self._boundary_corner_item,
            self._boundary_tooth_item,
            self._boundary_tooth_root_item,
            self._boundary_probe_item,
        )

    def _set_boundary_overlay_visibility(self, visible: bool) -> None:
        """Show only populated arc layers; retain empty semantic markers in graph mode."""
        for item in self._boundary_arc_items.values():
            x_values, _y_values = item.getData()
            item.setVisible(visible and x_values is not None and len(x_values) > 0)
        for item in (
            self._boundary_frontier_item,
            self._boundary_corner_item,
            self._boundary_tooth_item,
            self._boundary_tooth_root_item,
            self._boundary_probe_item,
        ):
            item.setVisible(visible)

    def _clear_boundary_rendering(self) -> None:
        """Clear graph coordinates without detaching the fixed-category Qt items."""
        for item in self._boundary_arc_items.values():
            item.setData([], [])
        self._boundary_frontier_item.setData([], [])
        self._boundary_corner_item.setData([], [])
        self._boundary_tooth_item.setData([], [])
        self._boundary_tooth_root_item.setData([], [])
        self._boundary_probe_item.setData([], [])
        self._set_boundary_overlay_visibility(False)

    def _clear_sparse_fit_rendering(self) -> None:
        """Remove the measured sparse frame so another run cannot inherit it."""
        self._sparse_fit_anchor_item.setData([], [])
        self._sparse_fit_tangent_item.setData([], [])
        self._sparse_fit_anchor_item.setVisible(False)
        self._sparse_fit_tangent_item.setVisible(False)

    def _build_report(self) -> QWidget:
        wrapper = QWidget()
        box = QHBoxLayout(wrapper)
        self._report = QPlainTextEdit()
        self._report.setReadOnly(True)
        self._report.setMinimumHeight(170)
        self._report.setPlaceholderText("Run a search to see what it cost.")
        box.addWidget(self._report, 1)
        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["pattern", "hit", "frames", "p90", "travel mm", "saw a tooth", "saw a lamella"]
        )
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setMinimumHeight(170)
        self._table.verticalHeader().setVisible(False)
        box.addWidget(self._table, 1)
        return wrapper

    # -- world -------------------------------------------------------------

    def _on_execution_context_changed(self) -> None:
        """Drop outputs whose immutable action inputs no longer match the form.

        A map result is an observation from the old settings, not a live
        prediction for the new ones. There is no scalar R2-to-R3 hand-off to
        preserve: R3 stays unavailable until it can consume native geometry.
        """
        if self._busy:
            return
        self._clear_run()
        self._update_carry_label()

    def _on_detector_changed(self) -> None:
        """The map is a detector view, so changing detector redraws it.

        Worth watching in its own right: switch to BF-S and the carrier all
        but vanishes into its own noise, which is the 5%-contrast regime the
        search cannot work in.
        """
        if self._busy:
            return
        self._redraw_world()
        self._clear_run()

    def _rotation_rad(self) -> float:
        """How the carrier is seated. The spin is in degrees; everything else is SI."""
        return math.radians(self._rotation_spin.value())

    def _carrier_name(self) -> str:
        """The grid_profile name behind the combo's display text."""
        return self._carrier_combo.currentData()

    def _make_sample(self) -> HalfGridSample:
        """The world the controls describe, built the one way everything uses."""
        return HalfGridSample(
            seed=self._seed_spin.value(),
            lamella_count=self._lamella_spin.value(),
            rotation_rad=self._rotation_rad(),
            profile=grid_profile(self._carrier_name()),
            mount_offset_x_m=self._twin_config.mount_offset_x_m,
            mount_offset_y_m=self._twin_config.mount_offset_y_m,
        )

    def _profile_default_map_span_m(self) -> float:
        """Return the safe R2 sweep reach for the currently visible carrier profile.

        Profiles with end walls use the native mapper's conservative 850 um
        default, which avoids spending a long clipped sweep before the usable
        teeth. The legacy open vendor profile retains its established
        whole-grid coverage.
        """
        profile = grid_profile(self._carrier_name())
        if profile.wall_inner_x_m is not None:
            return MapCarrierEdge.Params().span_m
        return _OPEN_PROFILE_MAP_SPAN_M

    def _sync_profile_map_span_default(self) -> None:
        """Reset only when the profile changes, never when seating changes."""
        carrier = self._carrier_name()
        if carrier == self._map_span_carrier:
            return
        was_blocked = self._sweep_span_spin.blockSignals(True)
        try:
            self._sweep_span_spin.setValue(self._profile_default_map_span_m() / _UM)
        finally:
            self._sweep_span_spin.blockSignals(was_blocked)
        self._map_span_carrier = carrier

    def _set_automatic_park_for_rung(self, rung: int) -> None:
        """Choose one world-derived acquisition origin, independent of rung."""
        if rung not in (0, 1, 2):
            raise ValueError(f"unknown survey rung {rung}")
        self._park_um = self._derive_suggested_park_um()
        self._park_mode = "automatic vacuum default"
        self._automatic_park_um = self._park_um

    def _park_is_automatic(self) -> bool:
        """Whether the displayed coordinates still equal the automatic seed."""
        if self._automatic_park_um is None:
            return False
        return all(
            math.isclose(current, automatic, rel_tol=0.0, abs_tol=1e-9)
            for current, automatic in zip(self._park_um, self._automatic_park_um, strict=True)
        )

    def _sync_automatic_park_for_rung(self, rung: int) -> None:
        """Keep the current world's acquisition origin fixed across rung changes."""
        if rung not in (0, 1, 2):
            raise ValueError(f"unknown survey rung {rung}")
        if not self._park_is_automatic():
            self._automatic_park_um = None
            self._park_mode = "manual"
            self._draw_park()
            return
        self._draw_park()

    @property
    def suggested_park_um(self) -> tuple[float, float]:
        """Return the current profile-derived, contract-legal vacuum park."""
        return self._derive_suggested_park_um()

    def _park_decision(self, x_um: float, y_um: float) -> Any:
        """Resolve one candidate against the declared survey execution world."""
        travel_m = self._twin_config.stage_travel_m
        return MotionPolicy(self._survey_contract).decide(
            StagePosition(x=_um_to_m(x_um), y=_um_to_m(y_um)),
            relative=False,
            current=StagePosition(),
            axis_limits={
                "x": (-travel_m, travel_m),
                "y": (-travel_m, travel_m),
            },
        )

    def _contract_contains(self, x_um: float, y_um: float) -> bool:
        """Check a point against both the active contract and twin travel."""
        return self._park_decision(x_um, y_um).allowed

    def _park_refusal_text(self, x_um: float, y_um: float) -> str:
        """Name the bound that rejected an interactive parking request."""
        if self._park_decision(x_um, y_um).reason == "axis_limit":
            return "park refused — outside configured twin stage travel"
        return "park refused — outside the survey contract"

    def _sample_is_vacuum(self, x_um: float, y_um: float) -> bool:
        """Whether a complete survey field at the point is vacuum in the twin world."""
        half = _SURVEY_FOV_M / 2.0
        axis = np.array((-half, half))
        field = self._sample.render(_um_to_m(x_um) + axis, _um_to_m(y_um) + axis)
        return float(np.max(field)) < 0.15

    def _derive_suggested_park_um(self) -> tuple[float, float]:
        """Find the nearest legal full-field vacuum point off the flat-edge gap.

        The suggestion follows the profile's real chord under its current
        seating, tests both normals against the twin, and checks the same
        contract used for execution. It deliberately does not preserve a
        hidden stage coordinate when a carrier profile or rotation changes.
        """
        (x0, y0), (x1, y1) = self._sample.flat_edge_segment_m()
        midpoint = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        tangent_x, tangent_y = x1 - x0, y1 - y0
        tangent_length = math.hypot(tangent_x, tangent_y)
        if tangent_length == 0.0:
            raise RuntimeError("carrier profile has no flat-edge direction")
        normal_x, normal_y = -tangent_y / tangent_length, tangent_x / tangent_length
        # Start one full FOV beyond the edge so the suggested field cannot
        # merely straddle it. Then expand only as far as the contract permits.
        max_steps = max(1, int(self._survey_contract.stage_envelope.radius_m / _SURVEY_FOV_M))
        for step in range(1, max_steps + 1):
            distance = (step + 1) * _SURVEY_FOV_M
            for direction in (1.0, -1.0):
                x_um = (midpoint[0] + direction * distance * normal_x) / _UM
                y_um = (midpoint[1] + direction * distance * normal_y) / _UM
                if self._contract_contains(x_um, y_um) and self._sample_is_vacuum(x_um, y_um):
                    return (x_um, y_um)
        raise RuntimeError("no full-field vacuum park lies inside the survey contract")

    def _update_sweep_hints(self) -> None:
        """The sweep tooltips talk about the world on screen, not a remembered one.

        On the vendor stand-in every tooth is 60 um; on the measured grid the
        narrowest is 51 um and the outermost tooth edge sits 510 um out - both
        numbers an operator sizing a sweep needs, neither a constant.
        """
        posts = self._sample.profile.posts
        narrowest_um = min(2.0 * p.half_width_m for p in posts) / _UM
        self._sweep_step_spin.setToolTip(
            f"Stops along the post band. The narrowest tooth in this world is "
            f"{narrowest_um:.0f} um wide, so anything wider than that can walk "
            "straight past one."
        )
        outer_um = max(abs(p.x_center_m) + p.half_width_m for p in posts) / _UM
        walls = self._sample.wall_shapes
        wall_note = ""
        if walls:
            wall_um = self._sample.profile.wall_inner_x_m / _UM
            travel_um = self._twin_config.stage_travel_m / _UM
            wall_note = (
                f" — the end walls start at {wall_um:.0f} um, past the stage's "
                f"{travel_um:.0f} um travel, so a long sweep clips at the stage before it "
                "could mistake a wall for a tooth"
            )
        self._sweep_span_spin.setToolTip(
            "How far to sweep either side of the anchor. The outermost tooth "
            f"edge in this world is {outer_um:.0f} um from the centre{wall_note}."
        )

    def _on_world_changed(self) -> None:
        if self._busy:
            return
        # Park represents the combined mounting/beam-origin uncertainty supplied
        # by the operator.  Editing the hidden world (including its uncontrolled
        # rotation) must not turn that uncertainty into a geometry-derived move.
        self._sample = self._make_sample()
        self._set_teeth_handoff(None)
        self._sync_profile_map_span_default()
        self._update_carry_label()
        self._update_sweep_hints()
        self._redraw_world()
        self._draw_park()
        self._clear_run()
        self._on_rung_changed()

    def _redraw_world(self) -> None:
        """Draw the whole carrier as the selected detector would see it.

        Ground truth of the *geometry*, deliberately - the operator is
        choosing where to stand and the search cannot see this - but rendered
        through the same measured per-detector transfer the twin uses for
        real frames. So the map and the frames acquired onto it share one
        polarity: on DF-S both read vacuum bright and metal dark. Drawing the
        material instead (metal bright) put the underlay in contradiction
        with every frame pasted on it, which is unreadable at any zoom.
        """
        # Rendered over whatever is on screen, at a fixed pixel budget, so a
        # zoomed view resolves what a whole-carrier view cannot: the 12 um
        # label dots under each post are 2 px at full extent and unreadable,
        # and they are the carrier's strongest landmark.
        (x0, x1), (y0, y1) = self._plot.getPlotItem().vb.viewRange()
        span_x = max(x1 - x0, 1.0)
        span_y = max(y1 - y0, 1.0)
        rows = max(64, int(_MAP_COLS * span_y / span_x))
        xs = np.linspace(x0, x1, _MAP_COLS) * _UM
        ys = np.linspace(y0, y1, rows) * _UM
        ideal = self._sample.render(xs, ys)
        if self._twin_config.carrier_response == "measured":
            field = carrier_detector_signal(ideal, self._detector_combo.currentText())
        elif self._detector_combo.currentText() in ("BF-S", "DF-S"):
            field = 1.0 - ideal
        else:
            field = ideal
        self._rendered_extent = (x0, x1, y0, y1)
        # ImageItem takes (cols, rows); the render is (rows, cols) with rows
        # following +y, so one transpose puts it in the plot's frame.
        self._image.setImage(field.T, levels=(float(field.min()), float(field.max())))
        self._image.setRect(x0, y0, x1 - x0, y1 - y0)
        self._refresh_flood_truth_outline()

        for item in self._post_items:
            self._plot.removeItem(item)
        self._post_items = []
        for index, box in enumerate(self._sample.post_shapes):
            self._draw_truth(box, "#e8c547", Qt.PenStyle.DashLine)
            self._tag_truth(box, f"tooth {index + 1}", "#e8c547", 1.0, 0.7)
        # The end walls, on worlds that have them. Drawn and NAMED as ground
        # truth: they are metal the classifier will call BULK, they sit just
        # past the stage's travel, and no recipe has a term for them — an
        # operator reading frames near |x| = 1 mm needs to see what the
        # metal at the map's edge actually is.
        for box in self._sample.wall_shapes:
            self._draw_truth(box, "#e2703a", Qt.PenStyle.DashLine)
            self._tag_truth(box, "end wall", "#e2703a", 1.0, 0.7)
        # The windows themselves: small squares hanging off a post's SIDE
        # face, never its tip. Drawn as ground truth so "the run
        # reached a tooth" can never be mistaken for "the run found the
        # lamella on it" - the tooth is 60 x 190 um, the window a 16 um square
        # on one of its two flanks.
        for index, box in enumerate(self._sample.lamella_shapes):
            self._draw_truth(box, "#d048d0", Qt.PenStyle.SolidLine, z=8)
            self._tag_truth(box, f"lamella {index + 1}", "#d048d0", -1.0, 0.8)
        self._apply_view()

    def _refresh_flood_truth_outline(self) -> None:
        """Draw the mounted twin silhouette without touching inference state."""
        silhouette = np.asarray(self._sample.carrier_silhouette_m(), dtype=np.float64)
        self._flood_truth_outline.setData(silhouette[:, 0] / _UM, silhouette[:, 1] / _UM)

    def _draw_truth(
        self,
        box: OrientedBox,
        color: str,
        style: Qt.PenStyle,
        z: float | None = None,
    ) -> None:
        """Draw one ground-truth rectangle as the rectangle it actually is.

        The corners come from the sample, never from a bounding box: the hull
        of a seated 60 x 190 um post reaches 2.74x its own area, and an
        operator picking a park off this map has to see the metal, not a hull
        drawn around it.
        """
        corners = box.corners()
        loop = [*corners, corners[0]]
        outline = pg.PlotDataItem(
            [cx / _UM for cx, _cy in loop],
            [cy / _UM for _cx, cy in loop],
            pen=pg.mkPen(color, width=2, style=style),
        )
        if z is not None:
            outline.setZValue(z)
        self._plot.addItem(outline)
        self._post_items.append(outline)

    def _tag_truth(
        self, box: OrientedBox, text: str, color: str, outward: float, clear: float
    ) -> None:
        """Label one rectangle from the face the label belongs on.

        Position is the middle of that face in stage coordinates; the anchor
        is the same face expressed in screen terms, so the tag keeps its
        screen-space clearance at every zoom AND swings around the shape as
        the carrier is re-seated. A tag pinned 'above' would sit on top of a
        tooth the moment the grid goes in past 90 degrees.
        """
        dx, dy = -box.uy * outward, box.ux * outward
        tag = pg.TextItem(text, color=color, anchor=(0.5 - clear * dx, 0.5 + clear * dy))
        tag.setPos((box.cx + box.half_v * dx) / _UM, (box.cy + box.half_v * dy) / _UM)
        self._plot.addItem(tag)
        self._post_items.append(tag)

    def _on_view_range_changed(self) -> None:
        """Re-render the carrier when the view has moved off what was drawn.

        Debounced, and only when the visible range has actually left the
        rendered patch or changed scale - a pan of a few microns must not
        re-render on every mouse event.
        """
        if self._rendered_extent is None:
            self._redraw_timer.start()
            return
        (x0, x1), (y0, y1) = self._plot.getPlotItem().vb.viewRange()
        rx0, rx1, ry0, ry1 = self._rendered_extent
        scale = (x1 - x0) / max(rx1 - rx0, 1e-9)
        moved = x0 < rx0 or x1 > rx1 or y0 < ry0 or y1 > ry1
        if moved or not 0.6 < scale < 1.7:
            self._redraw_timer.start()

    def _on_acquired(self, frame: Frame) -> None:
        """Paste one acquired frame on the map, where the stage says it was.

        Each frame is its own image item at true scale rather than one big
        resampled canvas: a survey walk spans millimetres at 0.35 um/px, and
        a composite of that is hundreds of megabytes for a picture that is
        mostly empty. The frames really are specks on this carrier - that is
        the mission, not a drawing problem.
        """
        self._evidence_frames.append(frame)
        # Rebuilding the evidence field and flood posterior is O(frames x
        # domain) on the GUI thread. The recipe rungs (R2 sparse search, R3
        # flank walk) skip the per-frame rebuild — R2 publishes its own
        # posterior generations, R3 has no evidence view of its own — so only
        # the R1 trial path pays it, where it IS the display.
        if self._active_action is None or self._active_action.rung == 0:
            self._refresh_evidence()

        data = np.asarray(frame.data, dtype=np.float64)
        fov = float(frame.metadata.field_of_view_m) / _UM
        x = float(frame.metadata.stage.x or 0.0) / _UM
        y = float(frame.metadata.stage.y or 0.0) / _UM

        pending_index = next(
            (
                index
                for index, (
                    marked_x,
                    marked_y,
                    _is_reference,
                    _probe_role,
                ) in enumerate(self._pending_marks)
                if math.isclose(marked_x, x, abs_tol=1e-6)
                and math.isclose(marked_y, y, abs_tol=1e-6)
            ),
            None,
        )
        probe_role: str | None = None
        if pending_index is not None:
            _marked_x, _marked_y, is_reference, probe_role = self._pending_marks.pop(pending_index)
            if is_reference:
                self._reference_stops.add(len(self._stops))
        self._stops.append((x, y))
        self._stop_probe_roles.append(probe_role)
        self._refresh_stops()

        item = pg.ImageItem(data.T)
        item.setRect(x - fov / 2.0, y - fov / 2.0, fov, fov)
        item.setZValue(5)  # above the drawn carrier, below the markers
        self._plot.addItem(item)
        self._frame_items.append(item)

        # One set of levels across every frame, so the map reads as one image
        # instead of a patchwork of independently autoscaled tiles.
        low, high = float(data.min()), float(data.max())
        if self._frame_span is None:
            self._frame_span = (low, high)
        else:
            self._frame_span = (min(self._frame_span[0], low), max(self._frame_span[1], high))
        for existing in self._frame_items:
            existing.setLevels(self._frame_span)
        self._apply_view()

    def _refresh_evidence(self, terminal_status: str | None = None) -> None:
        """Rebuild the read-only field from every frame acquired by this action."""
        action = self._active_action
        if action is None:
            return
        polarity = action.spec.scenario.metal_appearance
        level_inputs = [
            -np.asarray(frame.data, dtype=np.float64)
            if polarity == "dark"
            else np.asarray(frame.data, dtype=np.float64)
            for frame in self._evidence_frames
        ]
        levels = estimate_levels(level_inputs)
        inputs = tuple(SpatialSurveyFrame(frame, polarity) for frame in self._evidence_frames)
        self._evidence_field = build_spatial_evidence_field(inputs, levels)
        envelope = action.spec.survey_contract.stage_envelope
        maximum_pixel_size_m = max(
            (float(frame.metadata.pixel_size_m) for frame in self._evidence_frames),
            default=0.0,
        )
        domain = SpatialInferenceDomain(
            center_x_m=envelope.center_x_m,
            center_y_m=envelope.center_y_m,
            radius_m=envelope.radius_m,
            cell_size_m=max(envelope.radius_m / 256.0, maximum_pixel_size_m),
        )
        flood = build_spatial_metal_posterior(
            inputs,
            levels,
            domain,
            SpatialFloodConfig(),
        )
        self._inference_domain = domain
        self._flood_posterior = flood
        try:
            graph = trace_boundary_graph(flood)
            cell_size_m = flood.cell_size_m
            topology_config = CarrierTopologyConfig(
                corner_scales_m=(2.0 * cell_size_m, 3.0 * cell_size_m, 4.0 * cell_size_m),
                line_offset_tolerance_m=1.5 * cell_size_m,
            )
            model = interpret_carrier_topology(
                graph,
                flood,
                topology_config,
            )
            if self._evidence_frames:
                last_metadata = self._evidence_frames[-1].metadata
                last_stage = last_metadata.stage
                if last_stage.x is None or last_stage.y is None:
                    raise ValueError("boundary probe ranking requires complete acquired stage XY")
                current_stage = StagePosition(x=float(last_stage.x), y=float(last_stage.y))
                probe_config = BoundaryProbeConfig(
                    field_of_view_m=float(last_metadata.field_of_view_m),
                    discovery_resolution_m=float(last_metadata.field_of_view_m),
                )
                ranking = rank_boundary_probes(
                    flood,
                    graph,
                    model,
                    domain,
                    current_stage,
                    probe_config,
                )
            else:
                ranking = None
        except Exception as exc:  # noqa: BLE001 - the Lab must retain and expose its posterior
            self._boundary_graph = None
            self._boundary_model = None
            self._boundary_probe_ranking = None
            self._boundary_analysis_error = f"{type(exc).__name__}: {exc}"
        else:
            # Publish one internally consistent generation or none of it.
            self._boundary_graph = graph
            self._boundary_model = model
            self._boundary_probe_ranking = ranking
            self._boundary_analysis_error = None
        self._render_evidence()
        evidence_status = (
            self._evidence_status(polarity)
            + "; "
            + self._flood_status(envelope.radius_m)
            + "; "
            + self._boundary_status()
        )
        prefix = f"{terminal_status} — " if terminal_status is not None else ""
        self.statusBar().showMessage(prefix + evidence_status)

    def _accept_recipe_generation(self, generation: _RecipeAnalysisGeneration) -> None:
        """Install one recipe generation and discard products it did not publish."""
        self._evidence_field = None
        self._flood_posterior = generation.posterior
        envelope = self._survey_contract.stage_envelope
        self._inference_domain = SpatialInferenceDomain(
            center_x_m=envelope.center_x_m,
            center_y_m=envelope.center_y_m,
            radius_m=envelope.radius_m,
            cell_size_m=generation.posterior.cell_size_m,
        )
        self._boundary_graph = generation.graph
        self._boundary_model = generation.model
        self._boundary_probe_ranking = generation.ranking
        self._boundary_analysis_error = None
        if generation.graph is None:
            self._clear_boundary_rendering()
        self._render_evidence()
        self._show_recipe_analysis_status()

    def _show_recipe_analysis_status(self, terminal_status: str | None = None) -> None:
        """Describe the currently installed recipe generation without rebuilding it."""
        action = self._active_action
        polarity = (
            action.spec.scenario.metal_appearance
            if action is not None
            else self._scenario(*self._park_um).metal_appearance
        )
        status = (
            self._evidence_status(polarity)
            + "; "
            + self._flood_status(self._survey_contract.stage_envelope.radius_m)
            + "; "
            + self._boundary_status()
        )
        prefix = f"{terminal_status} — " if terminal_status is not None else ""
        self.statusBar().showMessage(prefix + status)

    def _evidence_status(self, polarity: str) -> str:
        """Describe the evidence provenance without replacing a recipe report."""
        field = self._evidence_field
        if field is None:
            flood = self._flood_posterior
            if flood is not None:
                level_status = (
                    "unresolved"
                    if flood.levels is None
                    else f"locked [{flood.levels.vacuum:.4g}, {flood.levels.bulk:.4g}]"
                )
                return (
                    f"evidence: {flood.input_count} inputs; "
                    f"{len(flood.exclusions)} excluded; polarity {polarity}; "
                    f"levels {level_status}; cell size {flood.cell_size_m / _UM:.4g} um; "
                    "recipe posterior"
                )
            return (
                f"evidence: 0 inputs; 0 excluded; polarity {polarity}; "
                "levels unresolved; cell size 0 um"
            )
        reason_counts: dict[str, int] = {}
        for exclusion in field.exclusions:
            reason_counts[exclusion.reason] = reason_counts.get(exclusion.reason, 0) + 1
        reasons = ", ".join(
            f"{count} x {reason}" for reason, count in sorted(reason_counts.items())
        )
        exclusion_status = f"{len(field.exclusions)} excluded"
        if reasons:
            exclusion_status += f" ({reasons})"
        if field.levels is None:
            level_status = "unresolved"
        else:
            level_status = f"locked [{field.levels.vacuum:.4g}, {field.levels.bulk:.4g}]"
        return (
            f"evidence: {field.input_count} inputs; {exclusion_status}; polarity {polarity}; "
            f"levels {level_status}; cell size {field.cell_size_m / _UM:.4g} um"
        )

    def _flood_status(self, radius_m: float) -> str:
        """Describe the fixed flood domain and uncertainty provenance."""
        flood = self._flood_posterior
        if flood is None:
            return (
                f"flood radius {radius_m / _UM:.4g} um; length 0 um; prior 0.5; "
                "flood cell size 0 um; 0 inputs; 0 excluded; direct coverage 0%; "
                "mounted twin carrier reference is display-only, not an inference input; "
                "posterior uses acquired frames only"
            )
        domain_cells = int(np.count_nonzero(flood.domain_mask))
        directly_covered = int(np.count_nonzero(flood.direct_coverage[flood.domain_mask] > 0.0))
        direct_percentage = 100.0 * directly_covered / domain_cells if domain_cells else 0.0
        return (
            f"flood radius {radius_m / _UM:.4g} um; "
            f"length {flood.length_scale_m / _UM:.4g} um; prior 0.5; "
            f"flood cell size {flood.cell_size_m / _UM:.4g} um; "
            f"{flood.input_count} inputs; {len(flood.exclusions)} excluded; "
            f"direct coverage {direct_percentage:.3g}%; mounted twin carrier reference is "
            "display-only, not an inference input; posterior uses acquired frames only"
        )

    def _boundary_status(self) -> str:
        """Describe graph morphology and the bounded continuation policy."""
        graph = self._boundary_graph
        model = self._boundary_model
        ranking = self._boundary_probe_ranking
        if graph is None or model is None:
            if self._boundary_analysis_error is not None:
                return (
                    f"boundary analysis failed ({self._boundary_analysis_error}); "
                    "0 measured teeth; no continuation probe"
                )
            return "boundary graph unavailable; 0 measured teeth; no continuation probe"
        counts = {
            status: sum(arc.status == status for arc in graph.arcs)
            for status in self._boundary_arc_items
        }
        arc_status = "/".join(
            f"{status} {counts[status]}"
            for status in ("confirmed", "hypothesized", "frontier", "domain_truncated")
        )
        widths = ", ".join(f"{tooth.width_m / _UM:.1f}" for tooth in model.teeth)
        tooth_status = f"{len(model.teeth)} measured teeth"
        if widths:
            tooth_status += f" [{widths}] um"
        graph_state = "complete" if graph.complete else f"partial ({graph.incomplete_reason})"
        model_state = "complete" if model.complete else "partial"
        if ranking is None:
            probe_status = "no continuation probe"
        else:
            ranking_state = (
                "complete" if ranking.complete else f"partial ({ranking.incomplete_reason})"
            )
            next_reason = ranking.probes[0].reason if ranking.probes else "none"
            probe_status = (
                f"probes {ranking_state}; unresolved inradius <= "
                f"{ranking.unresolved_inradius_upper_bound_m / _UM:.1f} um; "
                f"next {next_reason}"
            )
        return (
            f"boundary arcs {arc_status}; corners {len(model.corners)}; {tooth_status}; "
            f"graph {graph_state} {graph.input_digest[:8]}/{graph.config_digest[:8]}; "
            f"model {model_state} {model.analysis_digest[:8]}; {probe_status}"
        )

    def _render_evidence(self) -> None:
        """Render the selected observed or fixed-domain flood product."""
        mode = self._view_combo.currentText()
        if mode == _BOUNDARY_GRAPH_VIEW:
            self._render_flood("Flood metal posterior")
            self._render_boundary_graph()
            return
        if mode in ("Flood metal posterior", "Flood sampling confidence"):
            self._render_flood(mode)
            return

        field = self._evidence_field
        if field is None or field.coverage.size == 0:
            self._render_recipe_direct_evidence(boundary_view=mode == "Observed boundary support")
            return
        if not self._evidence_item_attached:
            self._plot.addItem(self._evidence_item)
            self._evidence_item_attached = True

        rows, columns = field.coverage.shape
        rgba = np.zeros((rows, columns, 4), dtype=np.uint8)
        observed = field.coverage > 0
        boundary_view = self._view_combo.currentText() == "Observed boundary support"
        if not field.resolved:
            # Coverage is an observation even before empirical levels lock.
            # Neutral gray says only "measured here": it encodes neither
            # metal probability nor boundary support.
            rgba[..., :3] = np.where(observed[..., None], 128, 0).astype(np.uint8)
            rgba[..., 3] = np.where(observed, 150, 0).astype(np.uint8)
        elif boundary_view and field.boundary_strength is not None:
            mean_support = np.divide(
                field.boundary_strength,
                field.coverage,
                out=np.zeros_like(field.boundary_strength),
                where=observed,
            )
            strength = np.clip(mean_support, 0.0, 1.0)
            coherence = np.nan_to_num(field.orientation_coherence, nan=0.0)
            rgba[..., 0] = np.rint(255.0 * strength * (1.0 - coherence)).astype(np.uint8)
            rgba[..., 1] = np.rint(255.0 * strength * coherence).astype(np.uint8)
            rgba[..., 2] = np.rint(255.0 * strength).astype(np.uint8)
            rgba[..., 3] = np.where(observed, 235, 0).astype(np.uint8)
        elif not boundary_view and field.metal_probability is not None:
            probability = np.nan_to_num(field.metal_probability, nan=0.0)
            rgba[..., 0] = np.rint(255.0 * probability).astype(np.uint8)
            rgba[..., 1] = np.rint(200.0 * (1.0 - np.abs(2.0 * probability - 1.0))).astype(np.uint8)
            rgba[..., 2] = np.rint(255.0 * (1.0 - probability)).astype(np.uint8)
            rgba[..., 3] = np.where(observed, 235, 0).astype(np.uint8)

        self._evidence_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
        self._evidence_item.setRect(
            field.origin_x_m / _UM,
            field.origin_y_m / _UM,
            columns * field.cell_size_m / _UM,
            rows * field.cell_size_m / _UM,
        )

    def _render_recipe_direct_evidence(self, *, boundary_view: bool) -> None:
        """Render sparse direct products already carried by the recipe posterior."""
        flood = self._flood_posterior
        if flood is None or flood.domain_mask.size == 0:
            self._evidence_item.clear()
            return
        if not self._evidence_item_attached:
            self._plot.addItem(self._evidence_item)
            self._evidence_item_attached = True
        rows, columns = flood.domain_mask.shape
        rgba = np.zeros((rows, columns, 4), dtype=np.uint8)
        observed = flood.domain_mask & (flood.direct_coverage > 0.0)
        if not flood.resolved:
            rgba[..., :3] = np.where(observed[..., None], 128, 0).astype(np.uint8)
        elif boundary_view and flood.direct_boundary_strength is not None:
            strength = np.clip(
                np.nan_to_num(flood.direct_boundary_strength, nan=0.0),
                0.0,
                1.0,
            )
            rgba[..., 0] = np.rint(85.0 * strength).astype(np.uint8)
            rgba[..., 1] = np.rint(230.0 * strength).astype(np.uint8)
            rgba[..., 2] = np.rint(255.0 * strength).astype(np.uint8)
        elif flood.direct_metal_probability is not None:
            probability = np.nan_to_num(flood.direct_metal_probability, nan=0.5)
            rgb = _probability_blue_to_orange(probability)
            rgba[..., :3] = np.where(observed[..., None], np.rint(rgb), 0).astype(np.uint8)
        rgba[..., 3] = np.where(observed, 235, 0).astype(np.uint8)
        self._evidence_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
        self._evidence_item.setRect(
            flood.origin_x_m / _UM,
            flood.origin_y_m / _UM,
            columns * flood.cell_size_m / _UM,
            rows * flood.cell_size_m / _UM,
        )

    def _render_flood(self, mode: str) -> None:
        """Render one complete inference disk without leaking sparse-view alpha."""
        flood = self._flood_posterior
        if flood is None or flood.domain_mask.size == 0:
            self._evidence_item.clear()
            return
        if not self._evidence_item_attached:
            self._plot.addItem(self._evidence_item)
            self._evidence_item_attached = True

        rows, columns = flood.domain_mask.shape
        rgba = np.zeros((rows, columns, 4), dtype=np.uint8)
        if mode == "Flood metal posterior":
            probability = (
                np.full(flood.domain_mask.shape, 0.5)
                if flood.posterior_mean is None
                else np.nan_to_num(flood.posterior_mean, nan=0.5)
            )
            base_rgb = _probability_blue_to_orange(probability)
            confidence = np.clip(flood.classification_confidence, 0.0, 1.0)[..., None]
            rgb = (1.0 - confidence) * _FLOOD_NEUTRAL_RGB + confidence * base_rgb
        else:
            confidence = np.clip(flood.sampling_confidence, 0.0, 1.0)
            luminance = 40.0 + 190.0 * confidence
            rgb = np.repeat(luminance[..., None], 3, axis=2)
            direct = flood.direct_coverage > 0.0

        rgba[..., :3] = np.where(
            flood.domain_mask[..., None],
            np.rint(rgb),
            0,
        ).astype(np.uint8)
        if mode == "Flood sampling confidence":
            alpha = np.where(direct, 255, 215)
            rgba[..., 3] = np.where(flood.domain_mask, alpha, 0).astype(np.uint8)
        else:
            rgba[..., 3] = np.where(flood.domain_mask, 235, 0).astype(np.uint8)
        self._evidence_item.setImage(np.transpose(rgba, (1, 0, 2)), autoLevels=False)
        self._evidence_item.setRect(
            flood.origin_x_m / _UM,
            flood.origin_y_m / _UM,
            columns * flood.cell_size_m / _UM,
            rows * flood.cell_size_m / _UM,
        )

    def _render_boundary_graph(self) -> None:
        """Render public stage-space graph products without applying a seating transform."""
        graph = self._boundary_graph
        model = self._boundary_model
        ranking = self._boundary_probe_ranking
        if graph is None or model is None:
            self._clear_boundary_rendering()
            return

        for status, item in self._boundary_arc_items.items():
            x_values, y_values = _nan_separated_um(
                [arc.points_m for arc in graph.arcs if arc.status == status]
            )
            item.setData(x_values, y_values)

        frontier_positions = [
            vertex.position for vertex in graph.vertices if vertex.kind == "frontier"
        ]
        self._boundary_frontier_item.setData(
            [float(position.x) / _UM for position in frontier_positions],
            [float(position.y) / _UM for position in frontier_positions],
        )
        self._boundary_corner_item.setData(
            [float(corner.position.x) / _UM for corner in model.corners],
            [float(corner.position.y) / _UM for corner in model.corners],
        )

        tooth_paths = [
            points
            for tooth in model.teeth
            for points in (
                tooth.departure_flank_points_m,
                tooth.tip_points_m,
                tooth.return_flank_points_m,
            )
        ]
        tooth_x, tooth_y = _nan_separated_um(tooth_paths)
        self._boundary_tooth_item.setData(tooth_x, tooth_y)
        roots = [
            root for tooth in model.teeth for root in (tooth.departure_root, tooth.return_root)
        ]
        self._boundary_tooth_root_item.setData(
            [float(root.x) / _UM for root in roots],
            [float(root.y) / _UM for root in roots],
        )

        if ranking is None or not ranking.probes:
            self._boundary_probe_item.setData([], [])
        else:
            next_probe = ranking.probes[0].position
            self._boundary_probe_item.setData(
                [float(next_probe.x) / _UM],
                [float(next_probe.y) / _UM],
            )

    def _apply_view(self) -> None:
        """Show the drawn carrier, the acquired frames, or both."""
        mode = self._view_combo.currentIndex()
        mode_name = self._view_combo.currentText()
        evidence_view = mode_name in _EVIDENCE_VIEWS
        inference_view = mode_name in (
            "Flood metal posterior",
            "Flood sampling confidence",
            _BOUNDARY_GRAPH_VIEW,
        )
        graph_view = mode_name == _BOUNDARY_GRAPH_VIEW
        self._flood_truth_outline.setVisible(mode_name == "Flood metal posterior")
        self._set_boundary_overlay_visibility(graph_view)
        self._anchor_item.setVisible(not inference_view)
        for item in self._result_items:
            item.setVisible(not inference_view)
        if evidence_view:
            self._render_evidence()
            self._set_boundary_overlay_visibility(graph_view)
            if self._evidence_field is None:
                action = self._active_action
                polarity = (
                    action.spec.scenario.metal_appearance
                    if action is not None
                    else self._scenario(*self._park_um).metal_appearance
                )
                status = self._evidence_status(polarity)
                if inference_view:
                    status += "; " + self._flood_status(
                        self._survey_contract.stage_envelope.radius_m
                    )
                if graph_view:
                    status += "; " + self._boundary_status()
                self.statusBar().showMessage(status)
            self._image.setVisible(False)
            self._evidence_item.setVisible(True)
            for item in self._post_items:
                item.setVisible(False)
            for item in self._frame_items:
                item.setVisible(False)
            return

        self._set_boundary_overlay_visibility(False)
        self._image.setVisible(True)
        self._evidence_item.setVisible(False)
        for item in self._post_items:
            item.setVisible(True)
        show_frames = mode in (0, 1)
        if mode == 2 or not self._frame_items:
            # Nothing acquired yet: the operator is choosing where to stand,
            # and needs to see the carrier to do it.
            opacity = 0.85
        elif mode == 1:
            opacity = 0.0
        else:
            # Dimmed under the frames, so the frames stay the brightest thing
            # on screen while the carrier still gives them somewhere to sit.
            opacity = 0.30
        self._image.setOpacity(opacity)
        for item in self._frame_items:
            item.setVisible(show_frames)

    def _zoom_to_frames(self) -> None:
        if not self._stops:
            return
        xs = [x for x, _ in self._stops]
        ys = [y for _, y in self._stops]
        margin = max(60.0, 0.12 * max(max(xs) - min(xs), max(ys) - min(ys)))
        self._plot.setXRange(min(xs) - margin, max(xs) + margin)
        self._plot.setYRange(min(ys) - margin, max(ys) + margin)

    def _zoom_whole(self) -> None:
        self._plot.setXRange(-_VIEW_HALF_X_UM, _VIEW_HALF_X_UM)
        self._plot.setYRange(_VIEW_BOTTOM_UM, _VIEW_TOP_UM)

    def _on_map_clicked(self, event: Any) -> None:
        if self._busy or self._worker is not None or self._sweeper is not None:
            return
        point = self._plot.getPlotItem().vb.mapSceneToView(event.scenePos())
        candidate = (float(point.x()), float(point.y()))
        if not self._contract_contains(*candidate):
            self._report.setPlainText(self._park_refusal_text(*candidate))
            self.statusBar().showMessage(self._park_refusal_text(*candidate))
            return
        self._set_manual_park(candidate)

    def _set_manual_park(self, candidate: tuple[float, float]) -> None:
        """Record one visible operator-selected park for the current immutable world."""
        self._park_um = candidate
        self._automatic_park_um = None
        self._park_mode = "manual"
        self._draw_park()
        self._update_carry_label()
        self._clear_run()

    def _draw_park(self) -> None:
        if not self._park_is_automatic():
            self._automatic_park_um = None
            self._park_mode = "manual"
        x, y = self._park_um
        self._park_item.setData([x], [y])
        self._park_label.setText(f"({x:.0f}, {y:.0f}) um — {self._park_mode}")
        if self._park_mode == "R2 edge-gap default":
            self._park_label.setToolTip(
                "Automatic R2 seed on the flat-edge gap. A World change re-seeds it; click the "
                "map to keep a manual park in this World."
            )
        elif self._park_mode == "automatic vacuum default":
            self._park_label.setToolTip(
                "Automatic full-field vacuum park for edge-search comparison. "
                "A World change re-seeds it; click the map to keep a manual park in this World."
            )
        else:
            self._park_label.setToolTip(
                "Manual map park for this immutable World. Changing the carrier, seed, lamellae, "
                "or rotation re-seeds a legal automatic park."
            )

    # -- running -----------------------------------------------------------

    def _execution_controls(self) -> tuple[QWidget, ...]:
        """Widgets whose values are part of a worker or sweep action."""
        return (
            self._carrier_combo,
            self._seed_spin,
            self._lamella_spin,
            self._rotation_spin,
            self._rung_combo,
            self._r2_strategy_combo,
            self._pattern_combo,
            self._rays_spin,
            self._step_spin,
            self._frames_spin,
            self._detector_combo,
            self._dwell_spin,
            self._delay_spin,
            self._sweep_step_spin,
            self._sweep_span_spin,
            self._trials_spin,
        )

    def _restore_action_controls(self, action: _LabAction) -> None:
        """Put a flushed disabled editor back on the world its action used."""
        blocked = [(widget, widget.blockSignals(True)) for widget in self._execution_controls()]
        scenario = action.spec.scenario
        try:
            carrier_index = self._carrier_combo.findData(scenario.carrier)
            if carrier_index >= 0:
                self._carrier_combo.setCurrentIndex(carrier_index)
            self._seed_spin.setValue(scenario.seed)
            self._lamella_spin.setValue(scenario.lamella_count)
            self._rotation_spin.setValue(math.degrees(scenario.rotation_rad))
            self._rung_combo.setCurrentIndex(action.rung)
            strategy_index = self._r2_strategy_combo.findData(action.spec.r2_strategy)
            if strategy_index >= 0:
                self._r2_strategy_combo.setCurrentIndex(strategy_index)
            self._pattern_combo.setCurrentText(action.spec.pattern)
            self._rays_spin.setValue(action.spec.rays)
            self._step_spin.setValue(action.spec.search_step_m / _UM)
            self._frames_spin.setValue(action.spec.search_total_frames)
            self._detector_combo.setCurrentText(scenario.detector)
            self._dwell_spin.setValue(scenario.dwell_time_s / _US)
            self._delay_spin.setValue(round(action.delay_s * 1000.0))
            self._sweep_step_spin.setValue(action.spec.map_step_m / _UM)
            self._sweep_span_spin.setValue(action.spec.map_span_m / _UM)
            self._trials_spin.setValue(action.trials)
        finally:
            for widget, was_blocked in blocked:
                widget.blockSignals(was_blocked)

        # Restoring a finished action rebuilds the sample from that action's
        # own spec — the world its run (and any teeth measurement) was made
        # in. Only a real world edit (_on_world_changed) invalidates the
        # R2-to-R3 hand-off.
        self._sample = self._make_sample()
        self._map_span_carrier = self._carrier_name()
        self._park_um = (scenario.park_x_m / _UM, scenario.park_y_m / _UM)
        self._update_sweep_hints()
        self._redraw_world()
        self._draw_park()

    def _finish_action(self, action: _LabAction) -> None:
        """Invalidate queued signals before restoring the action's display state."""
        if self._active_action is not action:
            return
        self._active_action = None
        self._restore_action_controls(action)
        self._set_busy(False)

    def _settings(self, spec: LabRunSpec | None = None) -> dict[str, Any]:
        """Return sweep settings from the action snapshot, never live controls."""
        effective_spec = spec or self._run_spec(self._scenario(*self._park_um))
        return {
            "step_m": effective_spec.search_step_m,
            "max_frames": effective_spec.search_total_frames,
            "rays": effective_spec.rays,
            "survey_contract": effective_spec.survey_contract,
            "twin_config_template": effective_spec.twin_config,
        }

    def _scenario(self, park_x_um: float, park_y_um: float) -> Scenario:
        return Scenario(
            seed=self._seed_spin.value(),
            park_x_m=_um_to_m(park_x_um),
            park_y_m=_um_to_m(park_y_um),
            detector=self._detector_combo.currentText(),
            lamella_count=self._lamella_spin.value(),
            dwell_time_s=self._dwell_spin.value() * _US,
            rotation_rad=self._rotation_rad(),
            carrier=self._carrier_name(),
        )

    def _run_spec(self, scenario: Scenario) -> LabRunSpec:
        """Freeze the controls and world before deriving a rung's Params."""
        return LabRunSpec(
            survey_contract=self._survey_contract,
            twin_config=self._twin_config,
            scenario=scenario,
            r2_strategy=self._r2_strategy_combo.currentData(),
            pattern=self._pattern_combo.currentText(),
            rays=self._rays_spin.value(),
            search_step_m=_um_to_m(self._step_spin.value()),
            search_total_frames=self._frames_spin.value(),
            map_step_m=_um_to_m(self._sweep_step_spin.value()),
            map_span_m=_um_to_m(self._sweep_span_spin.value()),
            map_total_frames=self._frames_spin.value(),
        )

    def _capture_action(self) -> _LabAction:
        """Freeze every value that can affect a worker or comparison result."""
        scenario = self._scenario(*self._park_um)
        return _LabAction(
            spec=self._run_spec(scenario),
            rung=self._rung_combo.currentIndex(),
            delay_s=self._delay_spin.value() / 1000.0,
            trials=self._trials_spin.value(),
        )

    def rung_available(self, rung: int) -> bool:
        """Whether the selected carrier geometry has a valid implementation."""
        if rung not in (0, 1, 2):
            raise ValueError(f"unknown survey rung {rung}")
        return rung != 2 or self._teeth_handoff is not None

    def _rung_unavailable_reason(self, rung: int) -> str | None:
        """Return the one explicit reason a listed rung cannot launch."""
        if rung not in (0, 1, 2):
            raise ValueError(f"unknown survey rung {rung}")
        if rung == 2 and self._teeth_handoff is None:
            return _R3_UNAVAILABLE_REASON
        return None

    def _set_teeth_handoff(self, result: RecipeResult | None) -> None:
        """Adopt the freshest sparse R2 measurement as R3's walkable geometry.

        Only a completed run that published a fitted carrier line and at
        least one measured tooth can be walked; anything else clears the
        hand-off, because the latest measurement is authoritative.
        """
        usable = (
            result is not None
            and result.succeeded
            and result.summary.get("main_edge_fit") is not None
            and bool(result.summary.get("teeth"))
        )
        self._teeth_handoff = result if usable else None
        self._sync_rung_availability()
        self._update_carry_label()

    def _sync_rung_availability(self) -> None:
        """Make unsupported rungs visibly unavailable as well as unlaunchable."""
        model = self._rung_combo.model()
        item_for_row = getattr(model, "item", None)
        if item_for_row is None:
            return
        for rung in (1, 2):
            item = item_for_row(rung)
            if item is not None:
                item.setEnabled(self.rung_available(rung))

    def _clear_run(self) -> None:
        for item in self._frame_items:
            self._plot.removeItem(item)
        self._frame_items = []
        self._frame_span = None
        self._evidence_frames = []
        self._evidence_field = None
        self._flood_posterior = None
        self._inference_domain = None
        self._boundary_graph = None
        self._boundary_model = None
        self._boundary_probe_ranking = None
        self._boundary_analysis_error = None
        self._clear_boundary_rendering()
        self._clear_sparse_fit_rendering()
        self._evidence_item.clear()
        if self._evidence_item_attached:
            self._plot.removeItem(self._evidence_item)
            self._evidence_item_attached = False
        self._stops = []
        self._classes = []
        self._reference_stops = set()
        self._stop_probe_roles = []
        self._pending_marks = []
        self._stops_item.setData([], [])
        self._probe_role_item.setData([], [])
        self._path.setData([], [])
        self._anchor_item.setData([], [])
        for item in self._result_items:
            self._plot.removeItem(item)
        self._result_items = []
        self._report.clear()
        self._table.setRowCount(0)
        self._apply_view()

    def _on_rung_selection_changed(self) -> None:
        """Selecting another program invalidates its predecessor's visible result.

        R2 output is a particular native-frame observation, not a mutable
        input for a later scalar-axis program, so changing program clears its
        display rather than carrying any coordinates forward.
        """
        if self._busy:
            return
        self._sync_automatic_park_for_rung(self._rung_combo.currentIndex())
        self._clear_run()
        self._on_rung_changed()

    def _on_rung_changed(self) -> None:
        """Each rung owns its own numbers, and only shows the ones it uses.

        Both R2 strategies reuse the R1 acquisition controls. Their later
        probes are recipe-owned; retired fixed-sweep controls stay hidden and
        disabled.
        """
        if self._busy:
            return
        rung = self._rung_combo.currentIndex()
        self._sync_rung_availability()
        edge_controls = (
            self._pattern_combo,
            self._rays_spin,
            self._step_spin,
            self._frames_spin,
        )
        for widget in edge_controls:
            widget.setEnabled(rung in (0, 1) and self.rung_available(rung))
        self._r2_strategy_combo.setEnabled(rung == 1 and self.rung_available(rung))
        self._compare_button.setEnabled(rung == 0)
        for widget in (self._sweep_step_spin, self._sweep_span_spin):
            widget.setEnabled(False)
        self._run_button.setEnabled(
            self.rung_available(rung) and self._worker is None and self._sweeper is None
        )
        self._update_carry_label()

    def _update_carry_label(self) -> None:
        """Name the native hand-off boundary instead of retaining scalar coordinates."""
        rung = self._rung_combo.currentIndex()
        reason = self._rung_unavailable_reason(rung)
        if reason is not None:
            self._carry_label.setText(reason)
        elif rung == 1:
            if self._r2_strategy_combo.currentData() == "two_sentinel":
                self._carry_label.setText(
                    "R2 sparse search starts from the fixed visible Park and measures teeth"
                )
            else:
                self._carry_label.setText(
                    "R2 dense boundary fallback starts from the fixed visible Park"
                )
        elif rung == 2:
            self._carry_label.setText(
                "R3 walks the measured carrier line and tooth roots as-is; no scalar carry"
            )
        else:
            self._carry_label.setText("no R2-to-R3 scalar carry")

    def _job_for_rung(self, action: _LabAction) -> Any:
        """The run to perform, as a callable the worker can drive.

        Each rung is its own program. R2 runs one immutable sparse or dense
        recipe; neither accepts an old scalar edge result nor a Park-derived
        geometry correction.
        """
        rung = action.rung
        reason = self._rung_unavailable_reason(rung)
        if reason is not None:
            raise RuntimeError(reason)
        spec = action.spec
        scenario = spec.scenario
        if rung == 0:
            settings = {
                "step_m": spec.search_step_m,
                "max_frames": spec.search_total_frames,
                "rays": spec.rays,
                "survey_contract": spec.survey_contract,
                "twin_config": spec.effective_twin_config(),
            }
            return lambda on_event, cancelled: run_trial(
                scenario,
                spec.pattern,
                on_event=on_event,
                cancelled=cancelled,
                **settings,
            )
        if rung == 2:
            recipe: Recipe = InspectFlanks()
            params: Any = self._params_for_rung(2, spec)
        elif rung == 1:
            if spec.r2_strategy == "two_sentinel":
                recipe = FindCarrierTeeth()
                params = spec.two_sentinel_params()
            else:
                recipe = TraceCarrierBoundary()
                params = spec.trace_params()
        else:
            raise ValueError(f"unknown launchable survey rung {rung}")
        return lambda on_event, cancelled: self._run_r2_recipe(
            action,
            recipe,
            params,
            on_event=on_event,
            cancelled=cancelled,
        )

    def _run_r2_recipe(
        self,
        action: _LabAction,
        recipe: Recipe,
        params: Any,
        *,
        on_event: Any,
        cancelled: Any,
    ) -> RecipeResult:
        """Run one immutable R2 strategy through the engine against a fresh twin."""
        spec = action.spec
        scenario = spec.scenario
        twin = TwinMicroscope(
            spec.effective_twin_config(),
            survey_contract=spec.survey_contract,
        )
        try:
            twin.set_field_of_view(_SURVEY_FOV_M)
            twin.move_stage(scenario.park())
            engine = Engine(
                twin,
                self._lab_store,
                self._lab_events,
                survey_contract=spec.survey_contract,
            )
            return engine.run(
                recipe,
                params,
                stop=_CancellationView(cancelled),
                observe_step=_TraceStepEvents(on_event),
            )
        finally:
            twin.close()

    def _params_for_rung(self, rung: int, spec: LabRunSpec | None = None) -> Any:
        """The parameters a rung would be launched with, as its own object.

        Separated from :meth:`_job_for_rung` so what the lab is about to ask
        for is inspectable without running it. Rung 1 has no recipe of its
        own - it is scored by :func:`run_trial` from loose settings.
        """
        reason = self._rung_unavailable_reason(rung)
        if reason is not None:
            raise RuntimeError(reason)
        effective_spec = spec or self._run_spec(self._scenario(*self._park_um))
        if rung == 1:
            if effective_spec.r2_strategy == "two_sentinel":
                return effective_spec.two_sentinel_params()
            return effective_spec.trace_params()
        if rung == 2:
            summary = self._teeth_handoff.summary
            fit = summary["main_edge_fit"]
            return InspectFlanks.Params.model_validate(
                {
                    "carrier_line": {
                        "anchor": fit["anchor"],
                        "tangent": fit["tangent"],
                        "outward": fit["outward"],
                    },
                    "teeth": [
                        {
                            "departure_root": tooth["departure_root"],
                            "return_root": tooth["return_root"],
                        }
                        for tooth in summary["teeth"]
                    ],
                }
            )
        raise ValueError(f"rung {rung} is scored from settings, not a recipe Params")

    def _on_run(self) -> None:
        if self._busy:
            return
        if not self._contract_contains(*self._park_um):
            self._report.setPlainText(self._park_refusal_text(*self._park_um))
            self.statusBar().showMessage(self._park_refusal_text(*self._park_um))
            return
        reason = self._rung_unavailable_reason(self._rung_combo.currentIndex())
        if reason is not None:
            self._report.setPlainText(reason)
            return
        action = self._capture_action()
        try:
            job = self._job_for_rung(action)
        except (RuntimeError, ValueError) as not_ready:
            self._report.setPlainText(str(not_ready))
            return
        self._clear_run()
        self._report.setPlainText("running…")
        self._worker = _SearchWorker(
            job,
            action.delay_s,
        )
        self._active_action = action
        self._worker.stopped_at.connect(self._on_active_stop_acquired)
        self._worker.acquired.connect(self._on_active_acquired)
        self._worker.classified.connect(self._on_active_classified)
        self._worker.analysis_generation.connect(self._on_active_analysis_generation)
        self._worker.completed.connect(self._on_active_completed)
        self._worker.failed.connect(self._on_active_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._set_busy(True)
        self._worker.start()

    def _on_stop(self) -> None:
        for worker in (self._worker, self._sweeper):
            if worker is not None:
                worker.cancel()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            for widget in self._execution_controls():
                widget.setEnabled(False)
        else:
            for widget in self._execution_controls():
                widget.setEnabled(True)
            self._on_rung_changed()
        self._stop_button.setEnabled(busy)

    def _on_worker_finished(self) -> None:
        if self.sender() is not self._worker:
            return
        was_cancelled = self._worker.was_cancelled
        action = self._active_action
        self._worker = None
        if was_cancelled:
            self._report.setPlainText("stopped — partial search results remain on the map")
            if action is not None and action.rung == 1:
                self._show_recipe_analysis_status("stopped")
            else:
                self._refresh_evidence("stopped")
        if action is not None:
            self._finish_action(action)

    def _worker_signal_is_current(self) -> bool:
        return self._active_action is not None and self.sender() is self._worker

    def _on_active_stop_acquired(self, event: dict[str, Any]) -> None:
        if self._worker_signal_is_current():
            self._on_stop_acquired(event)

    def _on_active_acquired(self, frame: Any) -> None:
        if self._worker_signal_is_current():
            self._on_acquired(frame)

    def _on_active_classified(self, classes: object) -> None:
        if self._worker_signal_is_current():
            self._on_classified(classes)

    def _on_active_analysis_generation(self, generation: Any) -> None:
        if self._worker_signal_is_current() and isinstance(generation, _RecipeAnalysisGeneration):
            self._accept_recipe_generation(generation)

    def _on_active_completed(self, outcome: Any) -> None:
        if (
            self._worker_signal_is_current()
            and self._worker is not None
            and not self._worker.cancellation_requested
        ):
            self._on_completed(outcome)

    def _on_active_failed(self, message: str) -> None:
        if (
            self._worker_signal_is_current()
            and self._worker is not None
            and not self._worker.cancellation_requested
        ):
            self._on_failed(message)

    def _on_stop_acquired(self, event: dict[str, Any]) -> None:
        """Record a planned point until an acquired frame proves it happened."""
        fields = event.get("fields", {})
        if "x_m" not in fields or "y_m" not in fields:
            return
        self._pending_marks.append(
            (
                fields["x_m"] / _UM,
                fields["y_m"] / _UM,
                "reference" in str(event.get("label", "")),
                str(fields["probe_role"]) if fields.get("probe_role") is not None else None,
            )
        )
        self.statusBar().showMessage(f"{event['label']} stop {event['index']} — awaiting frame")

    def _on_classified(self, classes: object) -> None:
        # The plan either reclassifies the whole history or just the newest
        # frame; both arrive here, and the longer answer always wins.
        if isinstance(classes, dict):
            values = list(classes.get("classes", ()))
            start_index = int(classes.get("start_index", 0))
            required = max(len(self._stops), start_index + len(values))
            if len(self._classes) < required:
                self._classes.extend([None] * (required - len(self._classes)))
            self._classes[start_index : start_index + len(values)] = values
            self._refresh_stops()
            return
        values = list(classes) if isinstance(classes, list | tuple) else []
        if len(values) >= len(self._classes):
            self._classes = values
        else:
            self._classes.extend(values)
        self._refresh_stops()

    def _refresh_stops(self) -> None:
        if not self._stops:
            return
        xs = [x for x, _ in self._stops]
        ys = [y for _, y in self._stops]
        brushes = [
            pg.mkBrush(
                _CLASS_COLOR.get(self._classes[i], _UNCLASSIFIED_COLOR)
                if i < len(self._classes)
                else _UNCLASSIFIED_COLOR
            )
            for i in range(len(self._stops))
        ]
        # A reference is a deliberate detour, not a step of the walk: hollow,
        # and left out of the path so the walk's own shape stays readable.
        symbols = ["s" if i in self._reference_stops else "o" for i in range(len(xs))]
        for index in self._reference_stops:
            if index < len(brushes):
                brushes[index] = pg.mkBrush(None)
        self._stops_item.setData(xs, ys, brush=brushes, symbol=symbols)
        role_points = [
            (index, style)
            for index, role in enumerate(self._stop_probe_roles)
            if (style := self._probe_role_style(role)) is not None
        ]
        self._probe_role_item.setData(
            [xs[index] for index, _style in role_points],
            [ys[index] for index, _style in role_points],
            symbol=[style[0] for _index, style in role_points],
            size=[style[1] for _index, style in role_points],
            pen=[pg.mkPen(style[2], width=2) for _index, style in role_points],
            brush=[pg.mkBrush(None) for _index, _style in role_points],
        )
        walk = [i for i in range(len(xs)) if i not in self._reference_stops]
        self._path.setData([xs[i] for i in walk], [ys[i] for i in walk])

    @staticmethod
    def _probe_role_style(role: str | None) -> tuple[str, int, str] | None:
        """Return symbol, size, and outline colour for one sparse acquisition role."""
        if role == "sentinel_minus":
            return ("t", 17, "#8b8b8b")
        if role == "sentinel_plus":
            return ("t1", 17, "#8b8b8b")
        if role == "main_edge_topology_minus":
            return ("t", 17, "#7e57c2")
        if role == "main_edge_topology_plus":
            return ("t1", 17, "#7e57c2")
        if role in ("main_edge_scout", "interval_scout"):
            return ("d", 17, "#00bcd4")
        if role == "ambiguous_gap_confirmation":
            return ("o", 17, "#d048d0")
        if role is not None and "fallback" in role:
            return ("o", 19, "#d93025")
        if role in (
            "main_edge_candidate_inward",
            "main_edge_candidate_outward",
            "main_edge_candidate_bisection",
            "main_edge_root",
            "departure_flank",
            "return_flank",
            "tooth_tip",
            "tooth_tip_outer",
        ):
            return ("s", 17, "#e8c547")
        return None

    def _draw_sparse_fit(self, summary: dict[str, Any]) -> None:
        """Draw the observed main-edge fit over every view, including its posterior."""
        self._clear_sparse_fit_rendering()
        fit = summary.get("main_edge_fit")
        candidates = summary.get("main_edge_candidates")
        if not isinstance(fit, dict) or not isinstance(candidates, list):
            return
        try:
            anchor = StagePosition.model_validate(fit["anchor"])
            anchor_x_um, anchor_y_um = _position_um(anchor)
            raw_tangent = fit["tangent"]
            tangent_x, tangent_y = float(raw_tangent[0]), float(raw_tangent[1])
            tangent_norm = math.hypot(tangent_x, tangent_y)
            if not math.isfinite(tangent_norm) or tangent_norm <= 0.0:
                return
            tangent_x /= tangent_norm
            tangent_y /= tangent_norm
            candidate_indices = tuple(int(index) for index in fit["candidate_indices"])
            if len(candidate_indices) != 2:
                return
            support_positions = [
                StagePosition.model_validate(candidates[index]["position"])
                for index in candidate_indices
            ]
            support_um = [_position_um(position) for position in support_positions]
        except (IndexError, KeyError, TypeError, ValueError):
            return

        along_um = [
            (x_um - anchor_x_um) * tangent_x + (y_um - anchor_y_um) * tangent_y
            for x_um, y_um in support_um
        ]
        start_um, end_um = min(along_um), max(along_um)
        if not math.isfinite(start_um) or not math.isfinite(end_um) or end_um <= start_um:
            return
        self._sparse_fit_tangent_item.setData(
            [
                anchor_x_um + start_um * tangent_x,
                anchor_x_um + end_um * tangent_x,
            ],
            [
                anchor_y_um + start_um * tangent_y,
                anchor_y_um + end_um * tangent_y,
            ],
        )
        self._sparse_fit_anchor_item.setData([anchor_x_um], [anchor_y_um])
        self._sparse_fit_tangent_item.setVisible(True)
        self._sparse_fit_anchor_item.setVisible(True)

    def _on_completed(self, outcome: Any) -> None:
        if isinstance(outcome, TrialOutcome):
            self._clear_sparse_fit_rendering()
            if outcome.anchor_x_m is not None and outcome.anchor_y_m is not None:
                self._anchor_item.setData([outcome.anchor_x_m / _UM], [outcome.anchor_y_m / _UM])
            self._report.setPlainText(self._describe(outcome))
        elif isinstance(outcome, RecipeResult):
            if outcome.recipe == FindCarrierTeeth.name:
                self._draw_sparse_fit(outcome.summary)
            else:
                self._clear_sparse_fit_rendering()
            if outcome.recipe == InspectFlanks.name:
                lamella_score = self._score_r3_lamellae_against_mounted_truth(outcome.summary)
                self._report.setPlainText(
                    self._describe_flank_result(outcome, truth_score=lamella_score)
                )
            else:
                if (
                    outcome.recipe == FindCarrierTeeth.name
                    and outcome.summary.get("fallback_reason") is not None
                    and self._stops
                ):
                    self._stop_probe_roles[-1] = "fallback_handoff"
                    self._refresh_stops()
                if outcome.recipe == FindCarrierTeeth.name:
                    self._set_teeth_handoff(outcome)
                truth_score = self._score_r2_teeth_against_mounted_truth(outcome.summary)
                self._report.setPlainText(
                    self._describe_trace_result(outcome, truth_score=truth_score)
                )
        else:
            self._report.setPlainText(self._describe_rung(outcome))
            self._draw_rung_result(outcome)
        if isinstance(outcome, RecipeResult):
            self._show_recipe_analysis_status("done")
        else:
            self.statusBar().showMessage("done")
            self._refresh_evidence("done")

    def _describe_trace_result(
        self,
        result: RecipeResult,
        *,
        truth_score: tuple[int, int, int],
    ) -> str:
        """Summarise either R2 strategy without adding truth to recipe output."""
        summary = result.summary
        arc_counts = summary.get("arc_counts", {})
        teeth = summary.get("teeth", [])
        widths = ", ".join(f"{float(tooth['width_m']) / _UM:.1f}" for tooth in teeth)
        lines = [
            f"rung              {result.recipe}",
            f"frames            {summary.get('frames_used', 0)}",
            f"termination       {summary.get('termination', 'unknown')}",
            f"archive series    {len(result.data_keys)} in {self._lab_archive_root}",
        ]
        if result.recipe == FindCarrierTeeth.name:
            fit = summary.get("main_edge_fit")
            candidates = summary.get("main_edge_candidates")
            if isinstance(fit, dict) and isinstance(candidates, list):
                try:
                    left_index, right_index = (int(value) for value in fit["candidate_indices"])
                    left_x_um, left_y_um = _position_um(
                        StagePosition.model_validate(candidates[left_index]["position"])
                    )
                    right_x_um, right_y_um = _position_um(
                        StagePosition.model_validate(candidates[right_index]["position"])
                    )
                    pair_distance_um = math.hypot(
                        right_x_um - left_x_um,
                        right_y_um - left_y_um,
                    )
                    hypothesis = str(fit.get("hypothesis", "measured_pair"))
                    lines.append(
                        "main-edge proof   "
                        f"{hypothesis}; pair {pair_distance_um:.1f} um; "
                        "+190/-190 topology"
                    )
                except (IndexError, KeyError, TypeError, ValueError):
                    pass
            first_tooth = summary.get("first_tooth_frame")
            lines.append(
                "first tooth       "
                + ("none" if first_tooth is None else f"frame {int(first_tooth)}")
            )
            completed_from = summary.get("completed_from_m")
            completed_to = summary.get("completed_to_m")
            if completed_from is None or completed_to is None:
                span_text = "unresolved"
            else:
                start_um = float(completed_from) / _UM
                end_um = float(completed_to) / _UM
                span_text = f"{start_um:.1f} to {end_um:.1f} um ({end_um - start_um:.1f} um)"
            lines.append(f"completed span    {span_text}")
            fallback_reason = summary.get("fallback_reason")
            fallback_frames = int(summary.get("fallback_frames", 0))
            lines.append(
                "fallback          "
                + ("none" if fallback_reason is None else str(fallback_reason))
                + f" ({fallback_frames} frames)"
            )
        else:
            lines.append(
                "boundary arcs     "
                + ", ".join(
                    f"{status} {arc_counts.get(status, 0)}"
                    for status in (
                        "confirmed",
                        "hypothesized",
                        "frontier",
                        "domain_truncated",
                    )
                )
            )
        lines.append(f"teeth measured    {len(teeth)}" + (f" [{widths}] um" if widths else ""))
        matched, truth_total, false_positives = truth_score
        lines.append(
            f"truth match       {matched}/{truth_total}; false positives {false_positives}"
        )
        if result.data_keys:
            lines.append("data key          " + result.data_keys[0])
        return "\n".join(lines)

    def _score_r2_teeth_against_mounted_truth(
        self,
        summary: dict[str, Any],
    ) -> tuple[int, int, int]:
        """Match measured root midpoints to mounted post bases for Lab display only."""
        predictions: list[tuple[float, float]] = []
        for tooth in summary.get("teeth", []):
            try:
                departure = StagePosition.model_validate(tooth["departure_root"])
                returning = StagePosition.model_validate(tooth["return_root"])
                departure_x, departure_y = _position_um(departure)
                return_x, return_y = _position_um(returning)
            except (KeyError, TypeError, ValueError):
                continue
            predictions.append(
                ((departure_x + return_x) * _UM / 2.0, (departure_y + return_y) * _UM / 2.0)
            )

        candidates: list[tuple[float, int, int]] = []
        for prediction_index, (prediction_x, prediction_y) in enumerate(predictions):
            for truth_index, box in enumerate(self._sample.post_shapes):
                normal_x, normal_y = -box.uy, box.ux
                base_x = box.cx - box.half_v * normal_x
                base_y = box.cy - box.half_v * normal_y
                delta_x = prediction_x - base_x
                delta_y = prediction_y - base_y
                tangent_error = abs(delta_x * box.ux + delta_y * box.uy)
                normal_error = abs(delta_x * normal_x + delta_y * normal_y)
                if (
                    tangent_error <= box.half_u + _SURVEY_FOV_M
                    and normal_error <= 2.0 * _SURVEY_FOV_M
                ):
                    score = tangent_error + normal_error
                    candidates.append((score, prediction_index, truth_index))

        matched_predictions: set[int] = set()
        matched_truth: set[int] = set()
        for _score, prediction_index, truth_index in sorted(candidates):
            if prediction_index in matched_predictions or truth_index in matched_truth:
                continue
            matched_predictions.add(prediction_index)
            matched_truth.add(truth_index)
        matched = len(matched_predictions)
        return matched, len(self._sample.post_shapes), len(predictions) - matched

    def _describe_flank_result(
        self,
        result: RecipeResult,
        *,
        truth_score: tuple[int, int, int],
    ) -> str:
        """Summarise the R3 walk without adding truth to the recipe output."""
        summary = result.summary
        lamellae = summary.get("lamellae", [])
        lines = [
            f"rung              {result.recipe}",
            f"frames            {summary.get('frames_used', 0)}",
            f"termination       {summary.get('termination', 'unknown')}",
            f"archive series    {len(result.data_keys)} in {self._lab_archive_root}",
            f"teeth walked      {summary.get('posts_walked', 0)}",
            f"lamellae found    {len(lamellae)}"
            + f" ({len(summary.get('rejected', []))} candidates rejected)",
        ]
        for finding in lamellae:
            lines.append(
                f"  tooth {finding['tooth_index']} {finding['flank']}: "
                f"thin {finding['thin_ratio']:.1f}; "
                f"({finding['flank_x_m'] / _UM:.1f}, {finding['center_y_m'] / _UM:.1f}) um"
            )
        matched, truth_total, false_positives = truth_score
        lines.append(
            f"truth match       {matched}/{truth_total}; false positives {false_positives}"
        )
        if result.data_keys:
            lines.append("data key          " + result.data_keys[0])
        return "\n".join(lines)

    def _score_r3_lamellae_against_mounted_truth(
        self,
        summary: dict[str, Any],
    ) -> tuple[int, int, int]:
        """Match reported lamellae to mounted windows for Lab display only."""
        predictions: list[tuple[float, float]] = []
        for finding in summary.get("lamellae", []):
            try:
                predictions.append(
                    (float(finding["flank_x_m"]), float(finding["center_y_m"]))
                )
            except (KeyError, TypeError, ValueError):
                continue

        candidates: list[tuple[float, int, int]] = []
        for prediction_index, (prediction_x, prediction_y) in enumerate(predictions):
            for truth_index, box in enumerate(self._sample.lamella_shapes):
                distance = math.hypot(prediction_x - box.cx, prediction_y - box.cy)
                if distance <= _SURVEY_FOV_M:
                    candidates.append((distance, prediction_index, truth_index))

        matched_predictions: set[int] = set()
        matched_truth: set[int] = set()
        for _distance, prediction_index, truth_index in sorted(candidates):
            if prediction_index in matched_predictions or truth_index in matched_truth:
                continue
            matched_predictions.add(prediction_index)
            matched_truth.add(truth_index)
        matched = len(matched_predictions)
        return matched, len(self._sample.lamella_shapes), len(predictions) - matched

    def _describe_rung(self, run: RungRun) -> str:
        """What the native R2 mapper concluded, in its measured frame."""
        lines = [
            f"rung              {run.rung}",
            f"frames            {run.frames}",
            f"stage travel      {run.travel_m * 1e3:.2f} mm",
        ]
        if not run.succeeded:
            lines.append(f"outcome           gave up — {run.error}")
            return "\n".join(lines)
        summary = run.summary
        if run.rung == "map_carrier_edge":
            frame, teeth = _native_map_geometry(summary)
            pitch = summary.get("pitch_m")
            lines.append(f"teeth found       {summary['posts_found']}")
            lines.append(
                "pitch             "
                + ("not enough whole teeth" if pitch is None else f"{pitch / _UM:.1f} um")
            )
            lines.append(
                "carrier axes      "
                f"t=({frame.tangent_x:+.3f}, {frame.tangent_y:+.3f}), "
                f"n=({frame.outward_x:+.3f}, {frame.outward_y:+.3f})"
            )
            if summary.get("span_clipped_by_contract"):
                lines.append("note              the sweep was clipped by the survey contract")
            for index, tooth in enumerate(teeth):
                left_x, left_y = _position_um(tooth.left_flank.point)
                right_x, right_y = _position_um(tooth.right_flank.point)
                lines.append(
                    f"  tooth {index + 1}: flank span {tooth.width_m / _UM:6.1f} um "
                    f"[({left_x:.1f}, {left_y:.1f}) → ({right_x:.1f}, {right_y:.1f})]"
                    + ("   (truncated)" if tooth.truncated else "")
                )
        else:
            lines.append("outcome           no native renderer is available for this rung")
        return "\n".join(lines)

    def _draw_rung_result(self, run: RungRun) -> None:
        """Put the R2 frame and tooth geometry on the map in native 2-D form."""
        for item in self._result_items:
            self._plot.removeItem(item)
        self._result_items = []
        if not run.succeeded:
            return
        summary = run.summary
        if run.rung != "map_carrier_edge":
            return

        frame, teeth = _native_map_geometry(summary)

        def add_segment(
            start: StagePosition,
            end: StagePosition,
            *,
            color: str,
            width: int = 2,
            style: Qt.PenStyle = Qt.PenStyle.SolidLine,
            z: float = 12,
        ) -> None:
            start_x, start_y = _position_um(start)
            end_x, end_y = _position_um(end)
            line = pg.PlotDataItem(
                [start_x, end_x],
                [start_y, end_y],
                pen=pg.mkPen(color, width=width, style=style),
            )
            line.setZValue(z)
            self._plot.addItem(line)
            self._result_items.append(line)

        sweep_extent_m = max(
            _FRAME_AXIS_LENGTH_M,
            abs(float(summary.get("swept_from_along_m", 0.0))),
            abs(float(summary.get("swept_to_along_m", 0.0))),
        )
        add_segment(
            frame.stage_at(along_m=-sweep_extent_m, outward_m=0.0),
            frame.stage_at(along_m=sweep_extent_m, outward_m=0.0),
            color="#3fb950",
            width=2,
            style=Qt.PenStyle.DashLine,
            z=10,
        )
        origin = frame.origin
        tangent_tip = frame.stage_at(along_m=_FRAME_AXIS_LENGTH_M, outward_m=0.0)
        outward_tip = frame.stage_at(along_m=0.0, outward_m=_FRAME_AXIS_LENGTH_M)
        add_segment(origin, tangent_tip, color="#00bcd4", width=3, z=13)
        add_segment(origin, outward_tip, color="#e2703a", width=3, z=13)
        for text, tip, color in (("t", tangent_tip, "#00bcd4"), ("n", outward_tip, "#e2703a")):
            label = pg.TextItem(text, color=color, anchor=(0.5, 0.5))
            label.setPos(*_position_um(tip))
            label.setZValue(14)
            self._plot.addItem(label)
            self._result_items.append(label)

        if teeth:
            centres = pg.ScatterPlotItem(
                [float(tooth.center.x) / _UM for tooth in teeth],
                [float(tooth.center.y) / _UM for tooth in teeth],
                size=10,
                symbol="o",
                pen=pg.mkPen("#111111", width=1),
                brush=pg.mkBrush("#e8c547"),
            )
            centres.setZValue(14)
            self._plot.addItem(centres)
            self._result_items.append(centres)
        for tooth in teeth:
            add_segment(
                tooth.left_flank.point,
                tooth.right_flank.point,
                color="#e8c547",
                width=3,
                z=15,
            )
            tick_length_m = min(_SURVEY_FOV_M, tooth.width_m / 4.0)
            for flank in (tooth.left_flank, tooth.right_flank):
                tick_end = StagePosition(
                    x=float(flank.point.x) + tick_length_m * flank.direction_x,
                    y=float(flank.point.y) + tick_length_m * flank.direction_y,
                )
                add_segment(
                    flank.point,
                    tick_end,
                    color="#e8c547",
                    width=1,
                    style=Qt.PenStyle.DashLine,
                    z=15,
                )
        self._apply_view()

    def _describe(self, outcome: TrialOutcome) -> str:
        stops_m = [(x * _UM, y * _UM) for x, y in self._stops]
        teeth = posts_imaged(self._sample, stops_m, _SURVEY_FOV_M)
        windows = lamellae_imaged(self._sample, stops_m, _SURVEY_FOV_M)
        lines = [
            f"pattern           {outcome.pattern}",
            f"frames            {outcome.frames}",
            f"stage travel      {outcome.travel_m * 1e3:.2f} mm",
        ]
        if outcome.error:
            lines.append(f"outcome           gave up — {outcome.error}")
        elif not outcome.edge_found:
            lines.append("outcome           ran out of budget without anchoring")
        else:
            lines.append(
                f"anchor            ({outcome.anchor_x_m / _UM:.1f}, "
                f"{outcome.anchor_y_m / _UM:.1f}) um"
            )
            lines.append(
                "ground truth      "
                + (
                    "the anchor straddles metal and vacuum"
                    if outcome.straddles_truth
                    else "NOT on a boundary — the anchor is wrong"
                )
            )
        lines.append(
            "teeth imaged      "
            + (
                ", ".join(f"tooth {i + 1}" for i in teeth)
                if teeth
                else "none — this rung finds the edge, not the posts"
            )
        )
        lines.append(
            "lamellae imaged   "
            + (
                ", ".join(f"lamella {i + 1}" for i in windows)
                if windows
                else "none — a window hangs off a post flank; nothing looked there yet"
            )
        )
        return "\n".join(lines)

    def _on_failed(self, message: str) -> None:
        self._report.setPlainText(f"the run raised:\n{message}")
        if self._active_action is not None and self._active_action.rung == 1:
            self._show_recipe_analysis_status("failed")
        else:
            self.statusBar().showMessage("failed")
            self._refresh_evidence("failed")

    # -- comparison --------------------------------------------------------

    def _comparison_scenarios(self, trials: int, spec: LabRunSpec | None = None) -> list[Scenario]:
        """Build deterministic legal parks in the configured carrier's local frame.

        ``default_scenarios`` describes offsets from a flat edge at the
        origin.  The Lab instead projects those offsets onto this action's
        mounted and rotated edge, then applies the exact contract plus twin
        travel check used when a worker starts.  A comparison never quietly
        scores a park that its actual twin would refuse.
        """
        effective_spec = spec or self._run_spec(self._scenario(*self._park_um))
        world = effective_spec.scenario
        sample = HalfGridSample(
            seed=world.seed,
            lamella_count=world.lamella_count,
            rotation_rad=world.rotation_rad,
            profile=grid_profile(world.carrier),
            mount_offset_x_m=effective_spec.twin_config.mount_offset_x_m,
            mount_offset_y_m=effective_spec.twin_config.mount_offset_y_m,
        )
        (x0, y0), (x1, y1) = sample.flat_edge_segment_m()
        midpoint_x, midpoint_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        tangent_x, tangent_y = x1 - x0, y1 - y0
        tangent_length = math.hypot(tangent_x, tangent_y)
        if tangent_length == 0.0:
            raise RuntimeError("carrier profile has no flat-edge direction")
        tangent_x, tangent_y = tangent_x / tangent_length, tangent_y / tangent_length
        normal_x, normal_y = -tangent_y, tangent_x

        scenarios: list[Scenario] = []
        # Filtering must not shrink a requested paired population.  Draw a
        # deterministic over-sample, preserving the original comparison
        # distribution in the carrier's tangent/normal coordinates.
        candidates = default_scenarios(max(64, trials * 16), seed=world.seed)
        for candidate in candidates:
            park_x_m = midpoint_x + candidate.park_x_m * tangent_x + candidate.park_y_m * normal_x
            park_y_m = midpoint_y + candidate.park_x_m * tangent_y + candidate.park_y_m * normal_y
            if not self._contract_contains(park_x_m / _UM, park_y_m / _UM):
                continue
            scenarios.append(
                Scenario(
                    seed=candidate.seed,
                    park_x_m=park_x_m,
                    park_y_m=park_y_m,
                    detector=world.detector,
                    metal_appearance=world.metal_appearance,
                    lamella_count=world.lamella_count,
                    size_px=world.size_px,
                    dwell_time_s=world.dwell_time_s,
                    label=candidate.label,
                    rotation_rad=world.rotation_rad,
                    carrier=world.carrier,
                )
            )
            if len(scenarios) == trials:
                return scenarios
        raise ValueError(
            "configured survey contract and twin travel admit only "
            f"{len(scenarios)} legal comparison parks"
        )

    def _on_compare(self) -> None:
        if self._busy:
            return
        action = self._capture_action()
        try:
            scenarios = self._comparison_scenarios(action.trials, spec=action.spec)
        except ValueError as not_ready:
            self._report.setPlainText(str(not_ready))
            self.statusBar().showMessage(str(not_ready))
            return
        self._table.setRowCount(0)
        self._progress.setVisible(True)
        self._progress.setValue(0)
        self._sweeper = _SweepWorker(scenarios, list(PATTERN_NAMES), self._settings(action.spec))
        self._active_action = action
        self._sweeper.progressed.connect(self._on_active_sweep_progress)
        self._sweeper.completed.connect(self._on_active_sweep_done)
        self._sweeper.failed.connect(self._on_active_sweep_failed)
        self._sweeper.finished.connect(self._on_sweeper_finished)
        self._set_busy(True)
        self._sweeper.start()

    def _on_sweeper_finished(self) -> None:
        if self.sender() is not self._sweeper:
            return
        was_cancelled = self._sweeper.was_cancelled
        action = self._active_action
        self._sweeper = None
        self._progress.setVisible(False)
        if was_cancelled:
            self._report.setPlainText("stopped — comparison results are partial")
            self.statusBar().showMessage("stopped")
        if action is not None:
            self._finish_action(action)

    def _sweeper_signal_is_current(self) -> bool:
        return self._active_action is not None and self.sender() is self._sweeper

    def _on_active_sweep_progress(self, done: int, total: int) -> None:
        if self._sweeper_signal_is_current():
            self._on_sweep_progress(done, total)

    def _on_active_sweep_done(self, rows: dict[str, Any]) -> None:
        if (
            self._sweeper_signal_is_current()
            and self._sweeper is not None
            and not self._sweeper.cancellation_requested
        ):
            self._on_sweep_done(rows)

    def _on_active_sweep_failed(self, message: str) -> None:
        if (
            self._sweeper_signal_is_current()
            and self._sweeper is not None
            and not self._sweeper.cancellation_requested
        ):
            self._on_failed(message)

    def _on_sweep_progress(self, done: int, total: int) -> None:
        self._progress.setMaximum(total)
        self._progress.setValue(done)
        self.statusBar().showMessage(f"comparing patterns — {done}/{total} runs")

    def _on_sweep_done(self, rows: dict[str, Any]) -> None:
        self._table.setRowCount(len(rows))
        for row_index, (name, row) in enumerate(rows.items()):
            cells = [
                name,
                f"{row.hit_rate * 100:.0f}%",
                f"{row.median_frames:.0f}",
                f"{row.p90_frames:.0f}",
                f"{row.median_travel_mm:.2f}",
                f"{row.tooth_rate * 100:.0f}%",
                f"{row.lamella_rate * 100:.0f}%",
            ]
            for col, text in enumerate(cells):
                self._table.setItem(row_index, col, QTableWidgetItem(text))
        self._table.resizeColumnsToContents()
        self.statusBar().showMessage("comparison done")

    def closeEvent(self, event: Any) -> None:
        """Never leave a worker running behind a closed window."""
        still_running = False
        for worker in (self._worker, self._sweeper):
            if worker is not None:
                worker.cancel()
                still_running = not worker.wait(3000) or still_running
        if still_running:
            self.statusBar().showMessage("close deferred — stopping the active search")
            event.ignore()
            return
        if not self._lab_storage_closed:
            self._lab_storage.cleanup()
            self._lab_storage_closed = True
        super().closeEvent(event)


def open_search_lab(
    survey_contract: SurveyContract,
    twin_config: TwinBackendConfig,
    dark: bool = False,
    parent: QWidget | None = None,
) -> SearchLabWindow:
    """Build and show the lab as an independent top-level window."""
    window = SearchLabWindow(
        dark=dark,
        survey_contract=survey_contract,
        twin_config=twin_config,
        parent=parent,
    )
    window.setStyleSheet(parent.styleSheet() if parent is not None else "")
    window.show()
    return window


__all__ = ["LabRunSpec", "SearchLabWindow", "open_search_lab"]
