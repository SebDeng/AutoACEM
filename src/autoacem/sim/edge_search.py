"""Benchmark the carrier-edge search against the twin, many runs at a time.

What this measures, and why those three numbers
-----------------------------------------------
A search is worth changing only if the change survives more than one lucky
start, so every strategy is scored over a *population* of parked positions:

``hit rate``
    fraction of runs that anchored, and the anchor really does straddle the
    boundary. Straddling is checked against the noise-free sample, not
    against the classifier that made the claim - otherwise a classifier bug
    would score itself. This is robustness.
``frames``
    stops acquired, walk plus bisection. Frames are the currency: at survey
    dwell they are the run's whole cost, and the operator is standing there.
    This is efficiency.
``travel``
    total stage distance. A geometric walk buys its frame savings with
    longer moves, and on a real column a move is neither free nor exactly
    repeatable (seam residuals of a micron or two). Reporting it keeps
    the frame win honest rather than hiding a cost somewhere else.

How it runs
-----------
Trials drive the *real* recipe plan through a responder backed by a real
:class:`~autoacem.adapters.twin.TwinMicroscope` - same optics, same Poisson
noise, same measured per-detector response, same classifier. What is skipped
is the engine, the datastore and the event bus: a sweep acquires tens of
thousands of frames and nothing here needs them archived. The seam is
:func:`autoacem.plans.testing.run_scripted`, which is the point of that
module: plan logic is testable without a column, and here without a store.

So a result carries over to the column exactly as far as the twin's world
does - the geometry is the vendor's, the per-detector contrast is measured
(which is what makes the BF-S regime reproducible here at all), the noise is
Poisson at the real dose rate - but the stage is perfect, the grid is clean, and
there is no drift, contamination or scan rotation. Read the numbers as
*relative* strategy rankings, which is what they are for, and re-run the
comparison on a real grid before trusting an absolute.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ..adapters.twin import TwinMicroscope
from ..adapters.twin_samples import HalfGridSample, OrientedBox, grid_profile
from ..analysis import PATTERN_NAMES, FrameObservation
from ..config import TwinBackendConfig
from ..errors import AutoAcemError, SurveyExhausted, SurveySafetyViolation
from ..instrument.types import StagePosition
from ..plans.messages import (
    Acquire,
    Compute,
    Guard,
    GuardFailure,
    Mark,
    Move,
    Msg,
    Read,
    ReadStage,
    ReadStageLimits,
    ReadSurveyContract,
    Set,
    Stash,
    StashFrame,
)
from ..plans.testing import run_scripted
from ..recipes.find_carrier_edge import FindCarrierEdge
from ..survey_contract import MotionPolicy, SurveyContract

# Where an operator plausibly parks: they have centred the grid by eye, so
# the start is within a few hundred microns of the flat edge but on either
# side of it - sometimes in vacuum above, sometimes already on the metal.
# The half grid's flat edge is y = 0 and its metal fills y < 0.
PARK_RING_M = 600e-6
# The survey FOV ceiling the column enforces. Scenarios do
# not vary it: it is a hardware limit, not a tuning knob.
_SURVEY_FOV_M = 22.4e-6
# Ground truth: a window this wide around the claimed anchor must contain
# both populations for the anchor to count as on the boundary. One FOV is
# the honest test - it is what the operator would see standing there.
_STRADDLE_WINDOW_PX = 96
# Normalized sample levels (HalfGridSample renders vacuum ~0, bulk ~1).
_TRUTH_VACUUM_BELOW = 0.15
_TRUTH_METAL_ABOVE = 0.62
_TRUTH_SIDE_MIN = 0.02


@dataclass(frozen=True)
class Scenario:
    """One search problem: a world, a place to stand, and an optic."""

    seed: int
    park_x_m: float
    park_y_m: float
    detector: str = "DF-S"
    metal_appearance: str = "dark"
    lamella_count: int = 2
    size_px: int = 64
    dwell_time_s: float = 1e-6
    label: str = ""
    # How the carrier is seated. The grid is glued to a holder and the holder
    # goes in at whatever rotation it goes in at, so this is the world the
    # column actually presents; 0.0 is a grid seated square.
    rotation_rad: float = 0.0
    # WHICH carrier: a twin_samples.grid_profile name. "vendor" is the
    # even-pitch stand-in; "measured-10gm04" has the post positions and
    # widths measured on a real grid.
    carrier: str = "vendor"

    def park(self) -> StagePosition:
        return StagePosition(x=self.park_x_m, y=self.park_y_m)


class TrialTermination(str, Enum):
    """Structured terminal meaning for a twin survey attempt."""

    START_OUTSIDE_SURVEY_REGION = "start_outside_survey_region"
    SAFE_REGION_EXHAUSTED = "safe_region_exhausted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    SURVEY_ENVELOPE_REFUSED = "survey_envelope_refused"
    AXIS_LIMIT_REFUSED = "axis_limit_refused"
    EXECUTION_ERROR = "execution_error"


class SearchCancelled(RuntimeError):
    """A caller cancelled a twin survey before its next plan message ran."""


@dataclass(frozen=True)
class TrialOutcome:
    """What one run of one strategy cost, and whether it was actually right."""

    pattern: str
    scenario: Scenario
    edge_found: bool
    straddles_truth: bool
    frames: int
    travel_m: float
    anchor_x_m: float | None
    anchor_y_m: float | None
    flat_edge_error_m: float | None
    termination: TrialTermination | None = None
    error: str | None = None
    # Where every frame was taken, and which teeth they covered between them.
    stops: tuple[tuple[float, float], ...] = ()
    posts_imaged: tuple[int, ...] = ()
    lamellae_imaged: tuple[int, ...] = ()
    # Every stage move's (dx, dy), in order. ``travel_m`` is their summed
    # hypotenuse; the strategy lab's nonlinear cost law needs the components
    # (a move is priced by its longer axis), which the scalar cannot recover.
    moves: tuple[tuple[float, float], ...] = ()

    @property
    def hit(self) -> bool:
        """A hit is a claimed anchor that ground truth agrees with."""
        return self.edge_found and self.straddles_truth

    @property
    def reached_a_tooth(self) -> bool:
        """Whether the run actually imaged a post, not just found an edge."""
        return bool(self.posts_imaged)

    @property
    def reached_a_lamella(self) -> bool:
        """Whether the run imaged a window - the claim the mission is about."""
        return bool(self.lamellae_imaged)


@dataclass
class SweepRow:
    """One strategy's scoreboard over a population of scenarios."""

    pattern: str
    trials: int
    hits: int
    frames: list[int] = field(default_factory=list)
    travel_m: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    tooth_runs: int = 0  # runs that imaged at least one post
    lamella_runs: int = 0  # runs that imaged at least one window

    @property
    def hit_rate(self) -> float:
        return self.hits / self.trials if self.trials else 0.0

    @property
    def median_frames(self) -> float:
        return statistics.median(self.frames) if self.frames else math.nan

    @property
    def mean_frames(self) -> float:
        return statistics.fmean(self.frames) if self.frames else math.nan

    @property
    def p90_frames(self) -> float:
        """The slow tail is what the operator remembers."""
        if not self.frames:
            return math.nan
        ordered = sorted(self.frames)
        return float(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))])

    @property
    def tooth_rate(self) -> float:
        """Fraction of runs that imaged a tooth, not merely found an edge."""
        return self.tooth_runs / self.trials if self.trials else 0.0

    @property
    def lamella_rate(self) -> float:
        """Fraction of runs that imaged a window - the mission's own metric."""
        return self.lamella_runs / self.trials if self.trials else 0.0

    @property
    def median_travel_mm(self) -> float:
        return statistics.median(self.travel_m) * 1e3 if self.travel_m else math.nan


def _resolve_contract_mode(
    survey_contract: SurveyContract | None, legacy_unbounded: bool
) -> MotionPolicy | None:
    if survey_contract is not None and legacy_unbounded:
        raise ValueError("survey_contract and legacy_unbounded are mutually exclusive")
    if survey_contract is None and not legacy_unbounded:
        raise ValueError(
            "a survey contract is required; pass legacy_unbounded=True only to "
            "reproduce historical non-operational measurements"
        )
    return None if survey_contract is None else MotionPolicy(survey_contract)


def _raise_if_cancelled(cancelled: Callable[[], bool] | None) -> None:
    """Refuse the next effect at the same message boundary as the real driver."""
    if cancelled is not None and cancelled():
        raise SearchCancelled("search cancelled at plan message boundary")


def twin_responder(
    twin: TwinMicroscope,
    *,
    tally: dict[str, Any],
    on_event: Callable[[dict[str, Any]], None] | None = None,
    survey_contract: SurveyContract | None = None,
    legacy_unbounded: bool = False,
    acquisition_budget: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Any:
    """Answer plan messages from a real twin, counting frames and travel.

    Faithful to :class:`~autoacem.plans.driver.PlanDriver` for every message
    this recipe uses; the archive-side messages return a stand-in key,
    because a sweep has no store and wants none.

    A normal responder receives the same immutable survey contract as the
    production driver. Historical unbounded measurements require the explicit
    ``legacy_unbounded`` opt-out.

    ``on_event`` taps the run as it happens, for a live view. It is a
    read-only observer of messages the plan was already sending - a ``Mark``
    says where the next stop is, an ``Acquire`` hands back the frame that was
    taken there, and a ``Compute`` that returns observations is the plan
    classifying what it just saw. Watching those three is enough to animate a
    search, and to rebuild the map the operator would have seen, without the
    recipe knowing anyone is looking - which is the point: the lab must not
    become a second code path through the plan. ``cancelled`` is checked
    immediately before every message is executed, so a stop never permits a
    later move or acquisition; an acquisition already in flight still returns
    its frame before the following message sees the stop.
    """

    policy = _resolve_contract_mode(survey_contract, legacy_unbounded)

    def respond(msg: Msg) -> Any:
        _raise_if_cancelled(cancelled)
        if isinstance(msg, Read):
            if msg.axis.kind == "fov":
                return float(twin.get_field_of_view())
            if msg.axis.kind == "defocus":
                return float(twin.get_defocus())
            return float(getattr(twin.get_stage(), str(msg.axis.name)))
        if isinstance(msg, ReadStage):
            return twin.get_stage()
        if isinstance(msg, ReadStageLimits):
            # The harness answers for the same twin the driver would, so a
            # plan that clips to travel clips identically here.
            return twin.get_stage_limits()
        if isinstance(msg, ReadSurveyContract):
            return survey_contract
        if isinstance(msg, Move):
            before = twin.get_stage()
            if policy is not None:
                decision = policy.decide(
                    msg.position,
                    relative=msg.relative,
                    current=before,
                    axis_limits=twin.get_stage_limits(),
                )
                if not decision.allowed:
                    raise SurveySafetyViolation(decision)
            twin.move_stage(msg.position, relative=msg.relative)
            after = twin.get_stage()
            dx = (after.x or 0.0) - (before.x or 0.0)
            dy = (after.y or 0.0) - (before.y or 0.0)
            tally["travel_m"] += math.hypot(dx, dy)
            tally.setdefault("moves", []).append((dx, dy))
            return None
        if isinstance(msg, Acquire):
            if acquisition_budget is not None and tally["frames"] >= acquisition_budget:
                raise SurveyExhausted(
                    f"survey acquisition budget exhausted after {tally['frames']} stops"
                )
            tally["frames"] += 1
            frames = twin.acquire_stem_frames(msg.settings, list(msg.detectors))
            if on_event is not None and frames:
                # The frame itself, so a watcher can build the map the
                # operator would actually see - real counts on the real
                # detector, at the stage position its own metadata records.
                on_event({"kind": "acquired", "frame": frames[0]})
            return frames
        if isinstance(msg, (Stash, StashFrame)):
            return f"sim-{msg.prefix}"
        if isinstance(msg, Compute):
            out = msg.fn(*msg.args, **dict(msg.kwargs))
            if on_event is not None:
                observations = _as_observations(out)
                if observations is not None:
                    on_event({"kind": "classified", "observations": observations})
            return out
        if isinstance(msg, Guard):
            if msg.failed:
                raise GuardFailure(msg.message)
            return None
        if isinstance(msg, Mark):
            if on_event is not None:
                on_event(
                    {
                        "kind": "mark",
                        "label": msg.label,
                        "index": msg.index,
                        "fields": dict(msg.fields),
                    }
                )
            return None
        if isinstance(msg, Set):
            return None
        return None

    return respond


def _shapes_touched(
    shapes: Sequence[OrientedBox],
    positions: Sequence[tuple[float, float]],
    fov_m: float,
) -> list[int]:
    """Indices of the rectangles any frame's field of view actually overlapped.

    Separating-axis, not interval overlap: a frame square and a rectangle are
    both convex, so four candidate axes decide it — the square's two and the
    rectangle's two. Interval overlap would be testing the rectangle's
    axis-aligned hull, which on a seated carrier is up to 2.74x its area and
    would credit frames that touched nothing.
    """
    half = fov_m / 2.0
    touched: list[int] = []
    for index, shape in enumerate(shapes):
        box_points = shape.corners()
        for x, y in positions:
            square = (
                (x - half, y - half),
                (x + half, y - half),
                (x + half, y + half),
                (x - half, y + half),
            )
            axes = ((1.0, 0.0), (0.0, 1.0), (shape.ux, shape.uy), (-shape.uy, shape.ux))
            separated = False
            for ax, ay in axes:
                box_proj = [px * ax + py * ay for px, py in box_points]
                sq_proj = [px * ax + py * ay for px, py in square]
                if max(box_proj) < min(sq_proj) or max(sq_proj) < min(box_proj):
                    separated = True
                    break
            if not separated:
                touched.append(index)
                break
    return touched


def posts_imaged(
    sample: HalfGridSample, positions: Sequence[tuple[float, float]], fov_m: float
) -> list[int]:
    """Indices of the posts any frame's field of view actually covered.

    The teeth are what the survey is ultimately hunting, and "found the
    boundary" is not the same claim as "imaged a tooth" - a run can anchor on
    the flat edge and never see one. Scoring them apart is what stops the
    first rung from looking finished when it is not.
    """
    return _shapes_touched(sample.post_shapes, positions, fov_m)


def lamellae_imaged(
    sample: HalfGridSample, positions: Sequence[tuple[float, float]], fov_m: float
) -> list[int]:
    """Indices of the lamella windows any frame actually covered.

    The third and strictest claim, and the only one the mission is really
    about. A window hangs off a post's *flank*, so imaging a
    tooth does not imply imaging its lamella: the tooth is 60 x 190 um and
    the window is a 16 um square on one of its two side faces.
    """
    return _shapes_touched(sample.lamella_shapes, positions, fov_m)


def _as_observations(value: Any) -> list[FrameObservation] | None:
    """The observations in a Compute result, if that is what it returned.

    The plan classifies either the whole history (a list) or just the newest
    frame (one observation); both are interesting to a watcher, and nothing
    else the recipe computes looks like this.
    """
    if isinstance(value, FrameObservation):
        return [value]
    if isinstance(value, list) and value and isinstance(value[0], FrameObservation):
        return list(value)
    return None


def _straddles_truth(sample: HalfGridSample, x_m: float, y_m: float, fov_m: float) -> bool:
    """Does a noise-free FOV window at (x, y) contain both metal and vacuum?

    The independent check on the recipe's claim: rendered from the sample
    directly, so neither the detector polarity nor the classifier's
    thresholds get a vote.
    """
    half = fov_m / 2.0
    axis = np.linspace(-half, half, _STRADDLE_WINDOW_PX)
    field_ = sample.render(x_m + axis, y_m + axis)
    vacuum_fraction = float((field_ < _TRUTH_VACUUM_BELOW).mean())
    metal_fraction = float((field_ > _TRUTH_METAL_ABOVE).mean())
    return vacuum_fraction >= _TRUTH_SIDE_MIN and metal_fraction >= _TRUTH_SIDE_MIN


def _flat_edge_error(
    x_m: float,
    y_m: float,
    rotation_rad: float,
    edge_offset_m: float = 0.0,
    mount_offset_x_m: float = 0.0,
    mount_offset_y_m: float = 0.0,
) -> float:
    """Perpendicular distance from a claimed anchor to the true flat edge.

    The edge's unit normal is (-sin, cos) and the error is
    ``|(p - mount_offset) . n + chord_offset|``.
    ``edge_offset_m`` is the carrier profile's chord offset: relative to the
    declared stage-frame mount translation, a measured world's edge line
    sits that far along the negative carrier normal at every seating. The
    vendor stand-in's chord offset is zero, and a zero mount translation puts
    its edge through the origin, which is where the shorter formula came
    from. abs(y) — what this used to report before rotation support — is
    the distance to the line y = 0, which the carrier does not generally
    lie on: for an anchor actually sitting on a turned edge, abs(y) equals
    abs(x * tan(theta)) and grows with how far the anchor sits along the
    edge — never the anchoring error at all.
    """
    return abs(
        -(x_m - mount_offset_x_m) * math.sin(rotation_rad)
        + (y_m - mount_offset_y_m) * math.cos(rotation_rad)
        + edge_offset_m
    )


@dataclass(frozen=True)
class RungRun:
    """One rung's run: what it cost, where it went, and what it concluded."""

    rung: str
    succeeded: bool
    summary: dict[str, Any]
    stops: tuple[tuple[float, float], ...]
    frames: int
    travel_m: float
    termination: TrialTermination | None = None
    error: str | None = None


def _safety_termination(failed: SurveySafetyViolation) -> TrialTermination:
    if failed.decision.reason == "axis_limit":
        return TrialTermination.AXIS_LIMIT_REFUSED
    return TrialTermination.SURVEY_ENVELOPE_REFUSED


def _summary_termination(summary: dict[str, Any]) -> TrialTermination | None:
    return {
        "budget_exhausted": TrialTermination.BUDGET_EXHAUSTED,
        "bisection_limit": TrialTermination.BUDGET_EXHAUSTED,
        "safe_region_exhausted": TrialTermination.SAFE_REGION_EXHAUSTED,
    }.get(summary.get("termination"))


def _park_is_legal(twin: TwinMicroscope, policy: MotionPolicy | None, park: StagePosition) -> bool:
    if policy is None:
        return True
    return policy.decide(
        park,
        relative=False,
        current=twin.get_stage(),
        axis_limits=twin.get_stage_limits(),
    ).allowed


def _effective_twin_config(
    scenario: Scenario, twin_config: TwinBackendConfig | None
) -> TwinBackendConfig:
    effective = (
        TwinBackendConfig(
            seed=scenario.seed,
            sample="half_grid",
            lamella_count=scenario.lamella_count,
            carrier_rotation_rad=scenario.rotation_rad,
            carrier=scenario.carrier,
            time_scale=0.0,
            # The search's numbers (SEARCH-STRATEGY.md) were measured at a current that does not
            # fall: the cold FEG's fall (DESIGN §3.46) is no part of a search problem.
            models={"cold_feg": False},
        )
        if twin_config is None
        else twin_config
    )
    if not (
        effective.sample == "half_grid"
        and effective.seed == scenario.seed
        and effective.lamella_count == scenario.lamella_count
        and effective.carrier_rotation_rad == scenario.rotation_rad
        and effective.carrier == scenario.carrier
    ):
        raise ValueError("twin_config must describe the exact Scenario half-grid world")
    return effective


def twin_config_for_scenario(scenario: Scenario, template: TwinBackendConfig) -> TwinBackendConfig:
    """Bind one comparison scenario to a configured half-grid twin world.

    A sweep deliberately changes the scenario-owned carrier facts (seed,
    lamella placement, seating, and profile), while all other configuration
    facts remain fixed: detector response, mounted offset, stage travel,
    holder, and timing.  Re-validating the merged model keeps an invalid
    scenario from quietly becoming an execution world.
    """
    if template.sample != "half_grid":
        raise ValueError("twin_config_template must use sample: half_grid")
    return TwinBackendConfig.model_validate(
        template.model_dump()
        | {
            "seed": scenario.seed,
            "sample": "half_grid",
            "lamella_count": scenario.lamella_count,
            "carrier_rotation_rad": scenario.rotation_rad,
            "carrier": scenario.carrier,
        }
    )


def run_rung(
    scenario: Scenario,
    recipe: Any,
    params: Any,
    *,
    fov_m: float = _SURVEY_FOV_M,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    survey_contract: SurveyContract | None = None,
    legacy_unbounded: bool = False,
    twin_config: TwinBackendConfig | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> RungRun:
    """Drive any survey rung against its own twin, streaming as it goes.

    The three rungs are separate programs, so this does not chain them - it
    runs the one it is handed. What it standardises is everything around the
    run: a fresh twin, the park, the frame and travel tally, and the event
    tap. That is what lets one viewer watch all three without knowing which
    it is looking at, since every rung reports its stops the same way (a
    ``Mark`` carrying x_m/y_m) whatever it is doing with them. ``cancelled``
    follows the responder's pre-message boundary and preserves any frame that
    completed before the stop was requested.
    """
    policy = _resolve_contract_mode(survey_contract, legacy_unbounded)
    budget = recipe.acquisition_budget(params)
    if (
        survey_contract is not None
        and budget is not None
        and budget > survey_contract.budget.maximum_total_frames
    ):
        raise ValueError(
            f"rung budget {budget} exceeds contract maximum "
            f"{survey_contract.budget.maximum_total_frames}"
        )
    effective_twin = _effective_twin_config(scenario, twin_config)
    twin = TwinMicroscope(effective_twin, survey_contract=survey_contract)
    tally: dict[str, Any] = {"frames": 0, "travel_m": 0.0}
    stops: list[tuple[float, float]] = []

    def observe(event: dict[str, Any]) -> None:
        if event["kind"] == "acquired":
            stage = event["frame"].metadata.stage
            if stage.x is not None and stage.y is not None:
                stops.append((float(stage.x), float(stage.y)))
        if on_event is not None:
            on_event(event)

    try:
        _raise_if_cancelled(cancelled)
        twin.set_field_of_view(fov_m)
        _raise_if_cancelled(cancelled)
        if not _park_is_legal(twin, policy, scenario.park()):
            return RungRun(
                rung=recipe.name,
                succeeded=False,
                summary={},
                stops=(),
                frames=0,
                travel_m=0.0,
                termination=TrialTermination.START_OUTSIDE_SURVEY_REGION,
                error="initial park is outside the permitted survey region",
            )
        _raise_if_cancelled(cancelled)
        twin.move_stage(scenario.park())
        tally["travel_m"] = 0.0  # parking is the operator's move, not the rung's
        try:
            _messages, summary = run_scripted(
                recipe.plan(params),
                twin_responder(
                    twin,
                    tally=tally,
                    on_event=observe,
                    survey_contract=survey_contract,
                    legacy_unbounded=legacy_unbounded,
                    acquisition_budget=budget,
                    cancelled=cancelled,
                ),
            )
        except SurveyExhausted as failed:
            return RungRun(
                rung=recipe.name,
                succeeded=False,
                summary={},
                stops=tuple(stops),
                frames=tally["frames"],
                travel_m=tally["travel_m"],
                termination=TrialTermination.BUDGET_EXHAUSTED,
                error=str(failed),
            )
        except SurveySafetyViolation as failed:
            return RungRun(
                rung=recipe.name,
                succeeded=False,
                summary={},
                stops=tuple(stops),
                frames=tally["frames"],
                travel_m=tally["travel_m"],
                termination=_safety_termination(failed),
                error=str(failed),
            )
        except AutoAcemError as failed:
            return RungRun(
                rung=recipe.name,
                succeeded=False,
                summary={},
                stops=tuple(stops),
                frames=tally["frames"],
                travel_m=tally["travel_m"],
                termination=TrialTermination.EXECUTION_ERROR,
                error=str(failed),
            )
        return RungRun(
            rung=recipe.name,
            succeeded=True,
            summary=dict(summary),
            stops=tuple(stops),
            frames=tally["frames"],
            travel_m=tally["travel_m"],
            termination=_summary_termination(summary),
        )
    except AutoAcemError as failed:
        return RungRun(
            rung=recipe.name,
            succeeded=False,
            summary={},
            stops=tuple(stops),
            frames=tally["frames"],
            travel_m=tally["travel_m"],
            termination=TrialTermination.EXECUTION_ERROR,
            error=str(failed),
        )
    finally:
        twin.close()


def run_trial(
    scenario: Scenario,
    pattern: str,
    *,
    step_m: float = 200e-6,
    max_frames: int = 80,
    max_bisect: int = 12,
    rays: int = 4,
    fov_m: float = _SURVEY_FOV_M,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    survey_contract: SurveyContract | None = None,
    legacy_unbounded: bool = False,
    twin_config: TwinBackendConfig | None = None,
    cancelled: Callable[[], bool] | None = None,
    plan_factory: Callable[[], Generator[Msg, Any, dict[str, Any]]] | None = None,
) -> TrialOutcome:
    """Run one strategy against one scenario and score it against truth.

    Normal trials require the configuration-owned survey contract. Historical
    unbounded numbers remain reproducible only through ``legacy_unbounded``.

    ``plan_factory`` is the strategy lab's seat at this table: when given,
    its generator runs instead of ``FindCarrierEdge`` — same twin, same
    contract guard, same budget, same truth scoring — so a candidate that is
    not a shipped pattern is measured by exactly the machinery the shipped
    patterns are. The generator must return the recipe's summary contract:
    ``edge_found``, ``anchor_x_m``, ``anchor_y_m``, optional ``termination``.
    ``pattern`` then merely labels the outcome; the step/ray/bisect knobs are
    ignored, and ``max_frames`` still caps acquisitions.
    """
    policy = _resolve_contract_mode(survey_contract, legacy_unbounded)
    if survey_contract is not None and max_frames > survey_contract.budget.maximum_total_frames:
        raise ValueError(
            f"trial budget {max_frames} exceeds contract maximum "
            f"{survey_contract.budget.maximum_total_frames}"
        )
    effective_twin = _effective_twin_config(scenario, twin_config)
    twin = TwinMicroscope(effective_twin, survey_contract=survey_contract)
    truth_sample = HalfGridSample(
        seed=effective_twin.seed,
        lamella_count=effective_twin.lamella_count,
        rotation_rad=effective_twin.carrier_rotation_rad,
        profile=grid_profile(effective_twin.carrier),
        mount_offset_x_m=effective_twin.mount_offset_x_m,
        mount_offset_y_m=effective_twin.mount_offset_y_m,
    )
    tally: dict[str, Any] = {"frames": 0, "travel_m": 0.0}
    stops: list[tuple[float, float]] = []

    def observe(event: dict[str, Any]) -> None:
        if event["kind"] == "acquired":
            stage = event["frame"].metadata.stage
            if stage.x is not None and stage.y is not None:
                stops.append((float(stage.x), float(stage.y)))
        if on_event is not None:
            on_event(event)

    try:
        _raise_if_cancelled(cancelled)
        twin.set_field_of_view(fov_m)
        _raise_if_cancelled(cancelled)
        if not _park_is_legal(twin, policy, scenario.park()):
            return TrialOutcome(
                pattern=pattern,
                scenario=scenario,
                edge_found=False,
                straddles_truth=False,
                frames=0,
                travel_m=0.0,
                anchor_x_m=None,
                anchor_y_m=None,
                flat_edge_error_m=None,
                termination=TrialTermination.START_OUTSIDE_SURVEY_REGION,
                error="initial park is outside the permitted survey region",
            )
        _raise_if_cancelled(cancelled)
        twin.move_stage(scenario.park())
        tally["travel_m"] = 0.0  # parking is the operator's move, not the search's
        if plan_factory is not None:
            plan = plan_factory()
        else:
            recipe = FindCarrierEdge()
            plan = recipe.plan(
                recipe.Params(
                    detector=scenario.detector,
                    metal_appearance=scenario.metal_appearance,
                    pattern=pattern,
                    rays=rays,
                    step_m=step_m,
                    max_frames=max_frames,
                    max_bisect=max_bisect,
                    size_px=scenario.size_px,
                    dwell_time_s=scenario.dwell_time_s,
                )
            )
        try:
            _messages, summary = run_scripted(
                plan,
                twin_responder(
                    twin,
                    tally=tally,
                    on_event=observe,
                    survey_contract=survey_contract,
                    legacy_unbounded=legacy_unbounded,
                    acquisition_budget=max_frames,
                    cancelled=cancelled,
                ),
            )
        # A run out of reach and a run out of travel are both failed trials:
        # one exhausted its budget, the other was refused, and neither has an
        # anchor to score. SurveySafetyViolation reaches here intact - the responder
        # raises inside run_scripted's frame, not the plan's, so the recipe
        # never sees it and cannot swallow it.
        except (SurveyExhausted, SurveySafetyViolation) as failed:
            termination = (
                _safety_termination(failed)
                if isinstance(failed, SurveySafetyViolation)
                else TrialTermination.BUDGET_EXHAUSTED
            )
            return TrialOutcome(
                pattern=pattern,
                scenario=scenario,
                edge_found=False,
                straddles_truth=False,
                frames=tally["frames"],
                travel_m=tally["travel_m"],
                anchor_x_m=None,
                anchor_y_m=None,
                flat_edge_error_m=None,
                termination=termination,
                error=str(failed),
                stops=tuple(stops),
                posts_imaged=tuple(posts_imaged(truth_sample, stops, fov_m)),
                lamellae_imaged=tuple(lamellae_imaged(truth_sample, stops, fov_m)),
                moves=tuple(tally.get("moves", ())),
            )
        except AutoAcemError as failed:
            return TrialOutcome(
                pattern=pattern,
                scenario=scenario,
                edge_found=False,
                straddles_truth=False,
                frames=tally["frames"],
                travel_m=tally["travel_m"],
                anchor_x_m=None,
                anchor_y_m=None,
                flat_edge_error_m=None,
                termination=TrialTermination.EXECUTION_ERROR,
                error=str(failed),
                stops=tuple(stops),
                posts_imaged=tuple(posts_imaged(truth_sample, stops, fov_m)),
                lamellae_imaged=tuple(lamellae_imaged(truth_sample, stops, fov_m)),
                moves=tuple(tally.get("moves", ())),
            )
        anchor_x = summary["anchor_x_m"]
        anchor_y = summary["anchor_y_m"]
        edge_found = bool(summary["edge_found"])
        # FindCarrierEdge always reports a numeric anchor; a lab candidate
        # that gives up without one reports None, which cannot be scored
        # against truth and must not pretend to be a position.
        has_anchor = anchor_x is not None and anchor_y is not None
        return TrialOutcome(
            pattern=pattern,
            scenario=scenario,
            edge_found=edge_found,
            straddles_truth=has_anchor
            and _straddles_truth(truth_sample, anchor_x, anchor_y, fov_m),
            frames=tally["frames"],
            travel_m=tally["travel_m"],
            anchor_x_m=anchor_x,
            anchor_y_m=anchor_y,
            flat_edge_error_m=_flat_edge_error(
                anchor_x,
                anchor_y,
                scenario.rotation_rad,
                grid_profile(scenario.carrier).chord_offset_m,
                effective_twin.mount_offset_x_m,
                effective_twin.mount_offset_y_m,
            )
            if has_anchor
            else None,
            termination=_summary_termination(summary) if not edge_found else None,
            stops=tuple(stops),
            posts_imaged=tuple(posts_imaged(truth_sample, stops, fov_m)),
            lamellae_imaged=tuple(lamellae_imaged(truth_sample, stops, fov_m)),
            moves=tuple(tally.get("moves", ())),
        )
    except AutoAcemError as failed:
        return TrialOutcome(
            pattern=pattern,
            scenario=scenario,
            edge_found=False,
            straddles_truth=False,
            frames=tally["frames"],
            travel_m=tally["travel_m"],
            anchor_x_m=None,
            anchor_y_m=None,
            flat_edge_error_m=None,
            termination=TrialTermination.EXECUTION_ERROR,
            error=str(failed),
            stops=tuple(stops),
            moves=tuple(tally.get("moves", ())),
        )
    finally:
        twin.close()


def default_scenarios(
    count: int,
    *,
    seed: int = 20260819,
    detector: str = "DF-S",
    size_px: int = 64,
) -> list[Scenario]:
    """A population of plausible parks: both sides of the edge, mixed offsets.

    Deterministic in ``seed`` so two strategies are always compared on
    exactly the same problems - a paired comparison, not two samples.
    """
    rng = np.random.default_rng(seed)
    scenarios: list[Scenario] = []
    for index in range(count):
        # Uniform in a box around the flat edge, biased to vacuum the way an
        # operator is: they park looking at nothing and hunt for the grid.
        park_x = float(rng.uniform(-PARK_RING_M, PARK_RING_M))
        park_y = float(rng.uniform(-PARK_RING_M / 3.0, PARK_RING_M))
        scenarios.append(
            Scenario(
                seed=int(rng.integers(0, 10_000)),
                park_x_m=park_x,
                park_y_m=park_y,
                detector=detector,
                lamella_count=int(rng.integers(0, 5)),
                size_px=size_px,
                label=f"park{index:03d}",
            )
        )
    return scenarios


def sweep(
    scenarios: Sequence[Scenario],
    patterns: Sequence[str] = PATTERN_NAMES,
    *,
    step_m: float = 200e-6,
    max_frames: int = 80,
    max_bisect: int = 12,
    rays: int = 4,
    on_trial: Any = None,
    survey_contract: SurveyContract | None = None,
    legacy_unbounded: bool = False,
    twin_config_template: TwinBackendConfig | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, SweepRow]:
    """Score every pattern over every scenario. Paired: same problems, all.

    The same survey contract is passed to every paired trial. Historical
    unbounded sweeps must name that provenance explicitly.
    """
    _resolve_contract_mode(survey_contract, legacy_unbounded)
    if twin_config_template is not None and twin_config_template.sample != "half_grid":
        raise ValueError("twin_config_template must use sample: half_grid")
    if survey_contract is not None and max_frames > survey_contract.budget.maximum_total_frames:
        raise ValueError(
            f"sweep budget {max_frames} exceeds contract maximum "
            f"{survey_contract.budget.maximum_total_frames}"
        )
    rows = {name: SweepRow(pattern=name, trials=0, hits=0) for name in patterns}
    for scenario in scenarios:
        for name in patterns:
            _raise_if_cancelled(cancelled)
            twin_config = (
                twin_config_for_scenario(scenario, twin_config_template)
                if twin_config_template is not None
                else None
            )
            outcome = run_trial(
                scenario,
                name,
                step_m=step_m,
                max_frames=max_frames,
                max_bisect=max_bisect,
                rays=rays,
                survey_contract=survey_contract,
                legacy_unbounded=legacy_unbounded,
                twin_config=twin_config,
                cancelled=cancelled,
            )
            _raise_if_cancelled(cancelled)
            row = rows[name]
            row.trials += 1
            if outcome.reached_a_tooth:
                row.tooth_runs += 1
            if outcome.reached_a_lamella:
                row.lamella_runs += 1
            if outcome.hit:
                row.hits += 1
                row.frames.append(outcome.frames)
                row.travel_m.append(outcome.travel_m)
            elif outcome.error:
                row.errors.append(outcome.error)
            else:
                row.errors.append("anchored off the boundary")
            if on_trial is not None:
                on_trial(outcome)
    return rows


def format_table(rows: dict[str, SweepRow]) -> Iterator[str]:
    """Render a sweep as fixed-width lines; frames counted over hits only."""
    yield (
        f"{'pattern':<16}{'hit rate':>10}{'frames med':>12}{'p90':>7}"
        f"{'travel mm':>12}{'saw a tooth':>13}{'saw a lamella':>15}"
    )
    yield "-" * 85
    for row in rows.values():
        yield (
            f"{row.pattern:<16}"
            f"{row.hit_rate * 100:>9.0f}%"
            f"{row.median_frames:>12.0f}"
            f"{row.p90_frames:>7.0f}"
            f"{row.median_travel_mm:>12.2f}"
            f"{row.tooth_rate * 100:>12.0f}%"
            f"{row.lamella_rate * 100:>14.0f}%"
        )


__all__ = [
    "PARK_RING_M",
    "RungRun",
    "Scenario",
    "SearchCancelled",
    "SweepRow",
    "TrialOutcome",
    "TrialTermination",
    "default_scenarios",
    "format_table",
    "lamellae_imaged",
    "posts_imaged",
    "run_rung",
    "run_trial",
    "sweep",
    "twin_config_for_scenario",
    "twin_responder",
]
