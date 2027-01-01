"""Find the carrier's edge: the first rung of the lamella survey.

The STEM FOV ceiling (~22.4 um) against a millimetre-scale half grid means
the survey navigates by landmarks instead of mapping. This
recipe is the bootstrap landmark: starting wherever the operator parked, it
walks a search pattern outward acquiring one small frame per stop, learns
the run's vacuum and bulk levels from the frames themselves, and closes in
on the carrier's metal/vacuum boundary by bisection. It returns a
stage-coordinate anchor on the edge and the direction the metal lies in -
the inputs the edge-following and post-identification rungs build on.

**The walk is a parameter, not a decision baked in here.** Which pattern
reaches the boundary cheapest depends on the carrier's shape, and the
patterns live in :mod:`autoacem.analysis.search` where
:mod:`autoacem.sim.edge_search` benchmarks them against the twin without a
column. The default is a four-ray star on a doubling radius: on a lift-out
half grid the carrier is a half-plane, so metal is absorbing along any
outward ray and the radius can double without stepping over anything.
Measured over 28 parked positions within 1.4 mm of the edge, all three
patterns anchored every time, but at the shipped settings the frame cost was
12 (star) against 24 (spiral) at the median. The decisive difference is
reach, not speed: 80 frames at a 120 um step buy the spiral 360 um along an
axis, and past that it does not merely cost more, it stops working at all
(0/16 at 700 um out, where the star was 16/16). See docs/DESIGN.md 3.6.

Set ``pattern="ray"`` on a mesh grid, where bars alternate with holes and a
doubling jump can clear a whole bar, or ``pattern="spiral"`` to reproduce
the original dense walk.

Frame budget is the currency: a hit typically costs a few pattern stops plus
~6 bisection frames, all at survey dwell. Every frame is archived
(purpose="survey"): searches are exactly the telemetry the observation plane
wants to keep (DESIGN §3.1).

**Detector is not a free choice here.** Only DF-S carries enough contrast to
search at survey dwell. On the twin, under its per-detector response, BF-S
anchored 0/24 at 1, 5 and 10 us and only reached 22/24 at 20 us - twenty times
the dose - while DF-S was 24/24 at 1 us and HAADF never anchored at all. If a
run must use BF-S, raise ``dwell_time_s`` first: it will not merely be slow, it
will fail.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field, field_validator

from ..analysis import (
    CarrierLevels,
    FrameClass,
    FrameObservation,
    PendingSurveyFrame,
    classify_frame,
    estimate_levels,
)
from ..analysis.search import PATTERN_NAMES, Probe, make_pattern
from ..errors import RecipeError, SurveyExhausted
from ..instrument.types import Frame, OpticalMode, StagePosition
from ..plans import (
    Acquire,
    Axis,
    Compute,
    Mark,
    Move,
    Plan,
    Read,
    ReadStage,
    ReadStageLimits,
    ReadSurveyContract,
    ScanParams,
    StashFrame,
    Stopped,
)
from ..survey_contract import MotionPolicy
from .engine import Recipe

_KEY_PREFIX = "edge-search"
# Bisection stops once the straddling interval is this fraction of the FOV:
# the midpoint is then at most ~0.4 FOV from the boundary, so the frame there
# contains it.
_BISECT_STOP_FOV_FRACTION = 0.75


@dataclass(frozen=True)
class _RetainedSurveyFrame:
    """One exact acquired frame, its append receipt, and interpretation inputs."""

    pending: PendingSurveyFrame
    metal_appearance: Literal["bright", "dark"]
    direction_sigma_rad: float | None


@dataclass(frozen=True)
class _FindCarrierEdgePlanResult:
    """Private parent-plan handoff kept behind the scalar public summary."""

    summary: Mapping[str, Any]
    retained: tuple[_RetainedSurveyFrame, ...]
    levels: CarrierLevels | None
    anchor_retained_index: int | None = None
    anchor_observation: FrameObservation | None = None


def _classify_all(frames: list[np.ndarray], levels: CarrierLevels) -> list[FrameObservation]:
    return [classify_frame(data, levels) for data in frames]


class FindCarrierEdge(Recipe):
    """Walk a search pattern outward, classify frames, and anchor the edge."""

    name: ClassVar[str] = "find_carrier_edge"
    title: ClassVar[str] = "Find the carrier edge"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Search outward from the start, classify each frame, and anchor the "
        "carrier's metal/vacuum boundary."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(ScanParams):
        # DF-S with dark metal is the default: at the 22.4 um survey geometry
        # DF-S gives ~4:1 vacuum/grid contrast (vacuum bright, grid dark),
        # while BF-S is nearly blind (~5%) and HAADF sees only thin rims. HAADF
        # remains right for THIN features once on a post.
        detector: str = "DF-S"
        # How the search walks outward. See analysis.search for the geometry
        # argument and sim.edge_search for the measurements behind the default.
        # Validated against analysis.search's registry rather than a Literal
        # written out here: a candidate that is registered has to be runnable
        # by the recipe that runs it, with no further wiring.
        pattern: str = "ray_geometric"
        # Directions in the star (ignored by the spiral). More rays buy the
        # certainty that one points at the target, and pay for it in stops
        # per radius - which is reach, since the budget is fixed. Four is the
        # measured optimum for a half-plane target; raise it on a mesh grid.
        rays: int = Field(default=4, ge=3, le=24)
        # The pattern's innermost radius (spiral: its grid step). 200 um is
        # the measured balance: coarse enough that the star's first radii are
        # not spent inside one FOV of the start, fine enough that the walk
        # still resolves the carrier rather than jumping across it. On a
        # regular mesh grid pick a step below the bar pitch (60-80 um for 200
        # mesh) - there the target is a bar, not a half-plane.
        step_m: float = Field(
            default=200e-6,
            ge=5e-6,
            le=1e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        max_frames: int = Field(default=80, ge=4, le=400)
        # Rounds of bisection after the walk straddles the boundary. A
        # geometric walk hands over a gap of one radius, so the rounds needed
        # are log2(reach / FOV) - 12 covers a millimetre at the survey FOV.
        max_bisect: int = Field(default=12, ge=2, le=24)
        # How the carrier metal reads on the chosen detector: "dark" matches
        # the DF-S default above; switch to "bright" for HAADF work on thin
        # samples.
        metal_appearance: Literal["bright", "dark"] = "dark"

        @field_validator("pattern")
        @classmethod
        def _known_pattern(cls, value: str) -> str:
            if value not in PATTERN_NAMES:
                raise ValueError(
                    f"unknown search pattern {value!r}; known: {', '.join(PATTERN_NAMES)}"
                )
            return value

    def plan(self, params: FindCarrierEdge.Params) -> Plan[dict[str, Any]]:
        """Run R1 while keeping raw evidence behind the public result boundary."""
        result = yield from self._plan_with_retained_frames(
            params,
            restore_origin=True,
        )
        return dict(result.summary)

    def _plan_with_retained_frames(
        self,
        params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
        skip_illegal_probes: bool = False,
        return_exhausted: bool = False,
    ) -> Plan[_FindCarrierEdgePlanResult]:
        """Run R1 and privately retain exact frames with driver append receipts."""
        fov = yield Read(axis=Axis.fov())
        origin: StagePosition = yield ReadStage()
        origin_x = origin.x if origin.x is not None else 0.0
        origin_y = origin.y if origin.y is not None else 0.0
        settings = params.scan_settings()
        walk_budget = max(0, params.max_frames - params.max_bisect)
        pattern = make_pattern(
            params.pattern,
            step_m=params.step_m,
            max_frames=walk_budget,
            rays=params.rays,
        )

        def ingest(frame: Any) -> np.ndarray:
            """Frame pixels with metal normalized to bright, per params."""
            data = np.asarray(frame.data, dtype=np.float64)
            # Negation makes dark-metal signals (DF-S on a thick grid) look
            # like the bright-metal case to the classifier: metal is max
            # either way, so classes and directions come out right.
            return -data if params.metal_appearance == "dark" else data

        positions: list[tuple[float, float]] = []
        frames: list[np.ndarray] = []
        levels: CarrierLevels | None = None
        observations: list[FrameObservation] = []
        retained: list[_RetainedSurveyFrame] = []
        walk_frames = 0
        bisection_frames = 0
        refused_proposals = 0
        motion_policy: MotionPolicy | None = None
        stage_limits: Mapping[str, tuple[float, float]] = {}
        if skip_illegal_probes:
            contract = yield ReadSurveyContract()
            if contract is None:
                raise RecipeError("a survey contract is required to rank legal R1 probes")
            stage_limits = yield ReadStageLimits()
            motion_policy = MotionPolicy(contract)

        def retain(frame: Frame, *, purpose: str) -> Plan[None]:
            receipt = yield StashFrame(
                prefix=_KEY_PREFIX,
                frame=frame,
                return_frame_ref=True,
            )
            retained.append(
                _RetainedSurveyFrame(
                    pending=PendingSurveyFrame(
                        frame=frame,
                        frame_ref=receipt,
                        purpose=purpose,
                    ),
                    metal_appearance=params.metal_appearance,
                    direction_sigma_rad=direction_sigma_rad,
                )
            )

        def summarize(
            anchor: tuple[float, float],
            observation: FrameObservation | None,
            *,
            edge_found: bool,
            termination: str,
        ) -> dict[str, Any]:
            direction = observation.metal_direction if observation else None
            total_frames = walk_frames + bisection_frames
            return {
                "edge_found": edge_found,
                "anchor_x_m": anchor[0],
                "anchor_y_m": anchor[1],
                "metal_dx": direction[0] if direction else None,
                "metal_dy": direction[1] if direction else None,
                "vacuum_level": levels.vacuum if levels else None,
                "bulk_level": levels.bulk if levels else None,
                # Compatibility for MapCarrierEdge and existing result readers.
                "frames_used": total_frames,
                "walk_frames": walk_frames,
                "bisection_frames": bisection_frames,
                "total_frames": total_frames,
                "unused_frames": params.max_frames - total_frames,
                "termination": termination,
                "pattern": params.pattern,
                "key": _KEY_PREFIX,
            }

        try:
            pair: tuple[int, int] | None = None  # indices of (vacuum, bulk) frames
            probes: list[Probe] = []
            previous_levels: CarrierLevels | None = None
            while True:
                offset = pattern.next_offset(probes)
                if offset is None:
                    break
                dx, dy = offset
                x = origin_x + dx
                y = origin_y + dy
                if motion_policy is not None:
                    decision = motion_policy.decide(
                        StagePosition(x=x, y=y),
                        relative=False,
                        current=origin,
                        axis_limits=stage_limits,
                    )
                    if not decision.allowed:
                        refused_proposals += 1
                        continue
                yield Mark(
                    label="search",
                    index=walk_frames + 1,
                    total=walk_budget,
                    fields={"x_m": x, "y_m": y},
                )
                if (dx, dy) != (0.0, 0.0):
                    yield Move(position=StagePosition(x=x, y=y))
                got = yield Acquire(
                    settings=settings, detectors=(params.detector,), purpose="survey"
                )
                walk_frames += 1
                yield from retain(got[0], purpose="edge_search_walk")
                data = ingest(got[0])
                positions.append((x, y))
                frames.append(data)
                probes.append(Probe(dx=dx, dy=dy))

                levels = yield Compute(
                    label="estimate carrier levels", fn=estimate_levels, args=(list(frames),)
                )
                if levels is None:
                    continue
                # Classification is a pure function of (frame, levels), so the
                # whole history only needs redoing when the levels themselves
                # moved - otherwise the newest frame is the only new work.
                # Same answers, without the quadratic.
                if levels != previous_levels:
                    observations = yield Compute(
                        label="classify search frames",
                        fn=_classify_all,
                        args=(list(frames), levels),
                    )
                else:
                    latest = yield Compute(
                        label="classify search frame",
                        fn=classify_frame,
                        args=(frames[-1], levels),
                    )
                    observations = [*observations, latest]
                previous_levels = levels
                probes = [
                    Probe(dx=px - origin_x, dy=py - origin_y, observation=observation)
                    for (px, py), observation in zip(positions, observations, strict=True)
                ]
                # An EDGE frame is only believed once the run has actually
                # stood in vacuum. Levels are relative, so a search that
                # starts on the carrier and has never left it will happily
                # lock onto an intra-metal contrast - a label dot against
                # bulk Cu is 0.45 vs 1.0 - and report a metal/vacuum boundary
                # that does not exist. Measured on the twin: parked at
                # (-439, -32) um, on the grid body, the search anchored on a
                # post's label dot after two frames, confidently and wrongly.
                # Standing in vacuum once is what makes the vacuum level mean
                # vacuum. Costs nothing when the operator parks off the
                # carrier, which is the normal case; when they park on it,
                # the walk simply keeps going until it leaves.
                seen_vacuum = any(o.klass is FrameClass.VACUUM for o in observations)
                edge_index = next(
                    (i for i, o in enumerate(observations) if o.klass is FrameClass.EDGE),
                    None,
                )
                if edge_index is not None and seen_vacuum:
                    if not 0 <= edge_index < len(retained):
                        raise RecipeError("the edge anchor index is outside retained survey frames")
                    if restore_origin:
                        yield Move(position=origin)
                    return _FindCarrierEdgePlanResult(
                        summary=summarize(
                            positions[edge_index],
                            observations[edge_index],
                            edge_found=True,
                            termination="edge_found",
                        ),
                        retained=tuple(retained),
                        levels=levels,
                        anchor_retained_index=edge_index,
                        anchor_observation=observations[edge_index],
                    )
                pair = _nearest_opposite_pair(positions, observations)
                if pair is not None:
                    break
            if levels is None or pair is None:
                if walk_frames == 0:
                    if restore_origin:
                        yield Move(position=origin)
                    return _FindCarrierEdgePlanResult(
                        summary=summarize(
                            (origin_x, origin_y),
                            None,
                            edge_found=False,
                            termination="budget_exhausted",
                        ),
                        retained=tuple(retained),
                        levels=levels,
                        anchor_retained_index=None,
                        anchor_observation=None,
                    )
                if return_exhausted:
                    if restore_origin:
                        yield Move(position=origin)
                    return _FindCarrierEdgePlanResult(
                        summary=summarize(
                            (origin_x, origin_y),
                            None,
                            edge_found=False,
                            termination=(
                                "survey_envelope_exhausted"
                                if refused_proposals
                                else "search_exhausted"
                            ),
                        ),
                        retained=tuple(retained),
                        levels=levels,
                        anchor_retained_index=None,
                        anchor_observation=None,
                    )
                raise SurveyExhausted(
                    f"no carrier boundary within ~{pattern.reach_m() * 1e6:.0f} um of the "
                    f"start ({len(frames)} frames, {params.pattern} pattern at "
                    f"{params.step_m * 1e6:.0f} um steps) - park closer to the grid and rerun"
                )

            # Bisect the straddling segment down to sub-FOV, classifying the
            # midpoint frame each round. THIN counts as the carrier side: a
            # suspended window is carrier material.
            vacuum_pos = positions[pair[0]]
            metal_pos = positions[pair[1]]
            anchor = vacuum_pos
            observation: FrameObservation | None = None
            termination = "bisection_limit"
            while (
                bisection_frames < params.max_bisect
                and walk_frames + bisection_frames < params.max_frames
            ):
                gap = float(np.hypot(metal_pos[0] - vacuum_pos[0], metal_pos[1] - vacuum_pos[1]))
                if gap <= _BISECT_STOP_FOV_FRACTION * fov:
                    termination = "converged"
                    break
                mid = ((vacuum_pos[0] + metal_pos[0]) / 2, (vacuum_pos[1] + metal_pos[1]) / 2)
                yield Mark(
                    label="bisect",
                    index=bisection_frames + 1,
                    total=params.max_bisect,
                    fields={"x_m": mid[0], "y_m": mid[1], "gap_m": gap},
                )
                yield Move(position=StagePosition(x=mid[0], y=mid[1]))
                got = yield Acquire(
                    settings=settings, detectors=(params.detector,), purpose="survey"
                )
                bisection_frames += 1
                yield from retain(got[0], purpose="edge_search_bisection")
                frames.append(ingest(got[0]))
                positions.append(mid)
                observation = yield Compute(
                    label="classify bisection frame",
                    fn=classify_frame,
                    args=(frames[-1], levels),
                )
                if observation.klass is FrameClass.EDGE:
                    anchor = mid
                    termination = "edge_found"
                    break
                if observation.klass is FrameClass.VACUUM:
                    vacuum_pos = mid
                else:  # BULK and THIN are both the carrier side
                    metal_pos = mid
                anchor = mid
            edge_found = observation is not None and observation.klass is FrameClass.EDGE
            if not edge_found and walk_frames + bisection_frames >= params.max_frames:
                termination = "budget_exhausted"
            anchor_retained_index = len(retained) - 1 if edge_found else None
            if anchor_retained_index is not None and not 0 <= anchor_retained_index < len(retained):
                raise RecipeError("the edge anchor index is outside retained survey frames")
            if restore_origin:
                yield Move(position=origin)
            return _FindCarrierEdgePlanResult(
                summary=summarize(
                    anchor,
                    observation if edge_found else None,
                    edge_found=edge_found,
                    termination=termination,
                ),
                retained=tuple(retained),
                levels=levels,
                anchor_retained_index=anchor_retained_index,
                anchor_observation=observation if edge_found else None,
            )
        except Stopped:
            # The archive is the driver's problem; the stage is this plan's.
            if restore_origin:
                yield Move(position=origin)
            raise

    def acquisition_budget(self, params: FindCarrierEdge.Params) -> int | None:
        return params.max_frames


def _nearest_opposite_pair(
    positions: list[tuple[float, float]], observations: list[FrameObservation]
) -> tuple[int, int] | None:
    """Indices of the closest (VACUUM, BULK) frame pair, if both classes exist."""
    vacuum_indices = [i for i, o in enumerate(observations) if o.klass is FrameClass.VACUUM]
    bulk_indices = [i for i, o in enumerate(observations) if o.klass is FrameClass.BULK]
    if not vacuum_indices or not bulk_indices:
        return None
    best: tuple[int, int] | None = None
    best_gap = float("inf")
    for vi in vacuum_indices:
        for bi in bulk_indices:
            gap = float(
                np.hypot(positions[bi][0] - positions[vi][0], positions[bi][1] - positions[vi][1])
            )
            if gap < best_gap:
                best_gap = gap
                best = (vi, bi)
    return best


__all__ = ["PATTERN_NAMES", "FindCarrierEdge"]
