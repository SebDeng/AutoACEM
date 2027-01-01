"""Map carrier teeth in a provisional, two-anchor carrier frame.

The second survey rung deliberately composes :class:`FindCarrierFrame`.  It
does not turn one boundary point into stage-x/stage-y geometry: the resulting
frame remains provisional, while its measured tangent and outward normal are
sufficient to sweep a tooth band and locate its flanks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..analysis import (
    CarrierFrame,
    CarrierLevels,
    FlankLine,
    FrameClass,
    ToothObservation,
    classify_frame,
    estimate_levels,
    oriented_boundary_offset,
)
from ..errors import RecipeError
from ..instrument.types import OpticalMode, StagePosition
from ..plans import (
    Acquire,
    Axis,
    Compute,
    Mark,
    Move,
    Plan,
    Read,
    ReadStageLimits,
    ReadSurveyContract,
    Scope,
    StashFrame,
    Stopped,
)
from ..survey_contract import MotionPolicy
from .engine import Recipe
from .find_carrier_frame import FindCarrierFrame

_KEY_PREFIX = "edge-map"
_PARK_SCOPE_LABEL = "map-carrier-edge park"
_PARK_SCOPE_AXES = (Axis.stage("x", restore="step"), Axis.stage("y", restore="step"))
_FLANK_STOP_FOV_FRACTION = 0.75
_GAP_MULTIPLE_TOLERANCE = 0.15
_MIN_MAPPER_FRAMES = 5


class MapCarrierEdge(Recipe):
    """Sweep a measured tooth band and return two-dimensional tooth geometry."""

    name: ClassVar[str] = "map_carrier_edge"
    title: ClassVar[str] = "Map the carrier edge"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Find a provisional carrier frame, then map teeth and flanks in its measured axes."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(BaseModel):
        """The two-anchor handoff and all mapper-owned frame allocations."""

        model_config = ConfigDict(extra="forbid")

        #: A whole two-anchor workflow, never a scalar/single-edge handoff.
        frame: FindCarrierFrame.Params = Field(default_factory=FindCarrierFrame.Params)
        #: Signed distance from the measured edge into the post band.
        band_m: float = Field(
            default=95e-6,
            gt=0.0,
            le=500e-6,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Distance between samples along the measured carrier tangent.
        step_m: float = Field(
            default=50e-6,
            ge=5e-6,
            le=200e-6,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Requested distance from the frame origin in both tangent directions.
        span_m: float = Field(
            default=850e-6,
            gt=0.0,
            le=5e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Maximum bisection probes per flank before image-space localization.
        max_flank_bisect: int = Field(default=4, ge=0, le=10)
        #: References, sweep, bisections, and final flank measurements together.
        max_frames: int = Field(default=120, ge=_MIN_MAPPER_FRAMES, le=400)
        #: Driver budget shared with the nested two-anchor child workflow.
        total_frames: int = Field(default=400, ge=_MIN_MAPPER_FRAMES, le=400)

        @model_validator(mode="before")
        @classmethod
        def _reject_axis_aligned_handoffs(cls, value: object) -> object:
            """Do not silently reinterpret an old R1 payload as a native map."""
            if isinstance(value, dict):
                legacy = {
                    "edge",
                    "anchor_x_m",
                    "anchor_y_m",
                    "band_y_m",
                    "post_centers_m",
                }.intersection(value)
                if legacy:
                    names = ", ".join(sorted(legacy))
                    raise ValueError(
                        "MapCarrierEdge requires a two-anchor carrier frame; "
                        f"axis-aligned handoff fields are not accepted ({names})"
                    )
            return value

        @model_validator(mode="after")
        def _allocated_children_fit_the_parent(self) -> MapCarrierEdge.Params:
            if self.frame.total_frames + self.max_frames > self.total_frames:
                raise ValueError(
                    "frame.total_frames plus mapper max_frames must not exceed total_frames"
                )
            first = self.frame.first_edge
            second = self.frame.second_edge
            if (
                first.detector != second.detector
                or first.metal_appearance != second.metal_appearance
                or first.size_px != second.size_px
                or first.dwell_time_s != second.dwell_time_s
            ):
                raise ValueError(
                    "the two frame edge searches must agree on detector, appearance, and scan settings"
                )
            return self

    def plan(self, params: MapCarrierEdge.Params) -> Plan[dict[str, Any]]:
        """Compose the two-anchor search, then move only through its frame."""
        yield Scope(action="open", label=_PARK_SCOPE_LABEL, touches=_PARK_SCOPE_AXES)
        try:
            frame_summary = yield from FindCarrierFrame().plan(params.frame)
            try:
                frame = CarrierFrame.model_validate(frame_summary["carrier_frame"])
            except (KeyError, ValueError) as exc:
                raise RecipeError(
                    "the two-anchor search did not return a valid provisional carrier frame"
                ) from exc
            child_frames = _frame_count(frame_summary, name="carrier frame")
            if child_frames > params.frame.total_frames:
                raise RecipeError("the carrier-frame child exceeded its declared frame allocation")

            fov_m = _finite_positive((yield Read(axis=Axis.fov())), name="current field of view")
            contract = yield ReadSurveyContract()
            stage_limits = yield ReadStageLimits()
            if contract is None:
                raise RecipeError("a survey contract is required to map a carrier frame")
            policy = MotionPolicy(contract)
            edge_params = params.frame.first_edge
            settings = edge_params.scan_settings()
            detector = edge_params.detector
            dark_metal = edge_params.metal_appearance == "dark"

            # Resolve and validate every normal reference before the mapper
            # emits its first Move.  The driver repeats this policy check at
            # execution time, but a recipe-owned preflight keeps an invalid
            # band from spending a reference dose before failing closed.
            band_origin = frame.stage_at(along_m=0.0, outward_m=params.band_m)
            outer_reference_position = band_origin
            inner_reference_position = frame.stage_at(
                along_m=0.0,
                outward_m=-params.band_m,
            )

            def require_legal_mapper_position(
                position: StagePosition, *, label: str
            ) -> StagePosition:
                if position.x is None or position.y is None:
                    raise RecipeError(f"{label} has incomplete XY stage coordinates")
                decision = policy.decide(
                    position,
                    relative=False,
                    current=position,
                    axis_limits=stage_limits,
                )
                if not decision.allowed:
                    raise RecipeError(
                        f"{label} is outside the configured survey contract or stage travel "
                        f"({decision.reason}); mapper emitted no move"
                    )
                return decision.target

            require_legal_mapper_position(
                outer_reference_position,
                label="outward normal reference",
            )
            require_legal_mapper_position(
                inner_reference_position,
                label="inward normal reference",
            )
            require_legal_mapper_position(band_origin, label="carrier-band origin")

            mapper_frames = 0
            evidence: list[dict[str, Any]] = []

            def ingest(raw: Any) -> np.ndarray:
                data = np.asarray(raw.data, dtype=np.float64)
                return -data if dark_metal else data

            def remaining_mapper_frames() -> int:
                return params.max_frames - mapper_frames

            def acquire_at(
                position: StagePosition, *, purpose: str
            ) -> Plan[tuple[np.ndarray, str]]:
                """Budget-gate a frame before its two-axis move and archive it."""
                nonlocal mapper_frames
                position = require_legal_mapper_position(
                    position,
                    label=f"mapper {purpose} position",
                )
                if remaining_mapper_frames() <= 0:
                    raise RecipeError(
                        "the mapper frame allocation is exhausted before a safe flank measurement; "
                        "raise max_frames or shorten span_m"
                    )
                yield Move(position=position)
                got = yield Acquire(settings=settings, detectors=(detector,), purpose="survey")
                key = yield StashFrame(prefix=_KEY_PREFIX, frame=got[0])
                mapper_frames += 1
                evidence_id = f"{_KEY_PREFIX}:{mapper_frames}"
                evidence.append(
                    {
                        "evidence_id": evidence_id,
                        "series_key": key,
                        "purpose": purpose,
                        "position": position.model_dump(mode="json"),
                        "field_of_view_m": fov_m,
                        "detector": detector,
                        "size_px": settings.size_px,
                        "dwell_time_s": settings.dwell_time_s,
                    }
                )
                return ingest(got[0]), evidence_id

            # Contract clipping operates on a diagonal stage segment.  Convert the
            # returned points back to native coordinates before any later Move.
            requested_start = frame.stage_at(along_m=-params.span_m, outward_m=params.band_m)
            requested_end = frame.stage_at(along_m=params.span_m, outward_m=params.band_m)
            clipped_start = policy.clip_to_legal_segment(
                requested_start,
                toward=band_origin,
                axis_limits=stage_limits,
            )
            clipped_end = policy.clip_to_legal_segment(
                requested_end,
                toward=band_origin,
                axis_limits=stage_limits,
            )
            if clipped_start is None or clipped_end is None:
                raise RecipeError(
                    "the mapped carrier band is outside the configured safe survey region"
                )
            start_along, start_outward = frame.coordinates_of(clipped_start)
            end_along, end_outward = frame.coordinates_of(clipped_end)
            if (
                abs(start_outward - params.band_m) > 1e-12
                or abs(end_outward - params.band_m) > 1e-12
            ):
                raise RecipeError("contract clipping did not preserve the requested carrier band")
            if end_along <= start_along:
                raise RecipeError(
                    "the legal carrier-frame band has no tangent span to sweep; re-park within it"
                )
            span_clipped = not (
                math.isclose(start_along, -params.span_m, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(end_along, params.span_m, rel_tol=0.0, abs_tol=1e-12)
            )

            requested_stops = math.floor((end_along - start_along) / params.step_m) + 1
            if requested_stops < 3:
                raise RecipeError(
                    "the legal carrier-frame band has fewer than three tooth-band samples; "
                    "shorten step_m or re-park within it"
                )
            mandatory_flank_frames_reserved = _mandatory_flank_frames(requested_stops)
            required_mapper_frames = 2 + requested_stops + mandatory_flank_frames_reserved
            if params.max_frames < required_mapper_frames:
                raise RecipeError(
                    "the mapper frame allocation cannot fund the legal band sweep and mandatory "
                    "flank localization; raise max_frames or shorten span_m"
                )
            stops = requested_stops

            # Two normal samples establish levels while preserving the measured
            # two-anchor direction; this mapper never estimates a replacement normal.
            outer_reference, _ = yield from acquire_at(
                outer_reference_position,
                purpose="outward_reference",
            )
            inner_reference, _ = yield from acquire_at(
                inner_reference_position,
                purpose="inward_reference",
            )
            levels = yield Compute(
                label="estimate carrier levels",
                fn=estimate_levels,
                args=([outer_reference, inner_reference],),
            )
            if levels is None:
                raise RecipeError(
                    "the measured carrier-frame normal did not yield both metal and vacuum "
                    "reference evidence"
                )

            sweep_alongs: list[float] = []
            sweep_observations: list[Any] = []
            sweep_evidence: list[str] = []
            for index in range(stops):
                along_m = start_along + index * params.step_m
                yield Mark(
                    label="carrier-frame edge map",
                    index=index + 1,
                    total=stops,
                    fields={"along_m": along_m, "outward_m": params.band_m},
                )
                data, evidence_id = yield from acquire_at(
                    frame.stage_at(along_m=along_m, outward_m=params.band_m),
                    purpose="tooth_band_sweep",
                )
                observation = yield Compute(
                    label="classify tooth-band frame",
                    fn=classify_frame,
                    args=(data, levels),
                )
                sweep_alongs.append(along_m)
                sweep_observations.append(observation)
                sweep_evidence.append(evidence_id)

            classes = [item.klass for item in sweep_observations]
            tooth_runs = _post_runs(classes)
            if FrameClass.VACUUM not in classes:
                raise RecipeError(
                    "the mapped carrier band contains no gap evidence; it may be inside bulk metal"
                )
            if not tooth_runs:
                raise RecipeError(
                    "the mapped carrier band contains no tooth evidence; it may be above the posts"
                )

            # The preflight reserves enough final flank images for the maximum
            # alternating tooth/gap pattern.  Now that the sweep has evidence,
            # release only the unused part of that conservative allowance to
            # optional bisections; final 2-D flank measurements stay funded.
            remaining_final_flank_frames = _mandatory_flank_frames_for_runs(
                tooth_runs,
                stops=len(sweep_alongs),
            )

            def reserve_final_flank_frame() -> None:
                nonlocal remaining_final_flank_frames
                if remaining_final_flank_frames <= 0:
                    raise RecipeError("the mapper attempted an unreserved final flank measurement")
                remaining_final_flank_frames -= 1

            teeth: list[ToothObservation] = []
            for run_start, run_end in tooth_runs:
                truncated = run_start == 0 or run_end == len(sweep_alongs) - 1
                run_evidence = list(sweep_evidence[run_start : run_end + 1])
                if truncated:
                    # A span end supplies no outer vacuum witness.  Retain a
                    # conservative frame-width interval and mark it truncated.
                    left = frame.stage_at(
                        along_m=sweep_alongs[run_start] - fov_m / 2.0,
                        outward_m=params.band_m,
                    )
                    right = frame.stage_at(
                        along_m=sweep_alongs[run_end] + fov_m / 2.0,
                        outward_m=params.band_m,
                    )
                else:
                    left, left_evidence = yield from self._pin_flank(
                        frame=frame,
                        vacuum_along_m=sweep_alongs[run_start - 1],
                        metal_along_m=sweep_alongs[run_start],
                        outward_m=params.band_m,
                        fov_m=fov_m,
                        levels=levels,
                        max_bisect=params.max_flank_bisect,
                        remaining_frames=remaining_mapper_frames,
                        reserved_final_frames=lambda: remaining_final_flank_frames,
                        reserve_final_frame=reserve_final_flank_frame,
                        acquire_at=acquire_at,
                    )
                    right, right_evidence = yield from self._pin_flank(
                        frame=frame,
                        vacuum_along_m=sweep_alongs[run_end + 1],
                        metal_along_m=sweep_alongs[run_end],
                        outward_m=params.band_m,
                        fov_m=fov_m,
                        levels=levels,
                        max_bisect=params.max_flank_bisect,
                        remaining_frames=remaining_mapper_frames,
                        reserved_final_frames=lambda: remaining_final_flank_frames,
                        reserve_final_frame=reserve_final_flank_frame,
                        acquire_at=acquire_at,
                    )
                    run_evidence.extend((*left_evidence, *right_evidence))
                teeth.append(
                    _tooth_observation(
                        left=left,
                        right=right,
                        outward_x=frame.outward_x,
                        outward_y=frame.outward_y,
                        truncated=truncated,
                        evidence_ids=tuple(run_evidence),
                    )
                )

            whole_teeth = [tooth for tooth in teeth if not tooth.truncated]
            centres_along = [frame.coordinates_of(tooth.center)[0] for tooth in whole_teeth]
            gaps = [right - left for left, right in pairwise(centres_along)]
            _guard_spacing_evidence(
                gaps=gaps,
                widths=[tooth.width_m for tooth in whole_teeth],
                step_m=params.step_m,
            )

            total_frames = child_frames + mapper_frames
            if total_frames > params.total_frames:
                raise RecipeError("the carrier-frame map exceeded the shared total frame budget")
            summary = {
                "carrier_frame": frame.model_dump(mode="json"),
                "provisional": True,
                "frame_evidence": {
                    "first_edge": frame_summary["first_edge"],
                    "second_edge": frame_summary["second_edge"],
                },
                "map_evidence": evidence,
                "tooth_observations": [tooth.model_dump(mode="json") for tooth in teeth],
                "posts_found": len(teeth),
                "whole_post_centers_along_m": centres_along,
                "pitch_m": float(np.median(gaps)) if gaps else None,
                "pitch_samples": len(gaps),
                "band_outward_m": params.band_m,
                "swept_from_along_m": start_along,
                "swept_to_along_m": end_along,
                "span_clipped_by_contract": span_clipped,
                "sweep_stops": len(sweep_alongs),
                "frames_used": total_frames,
                "total_frames": total_frames,
                "unused_frames": params.total_frames - total_frames,
                "frame_frames": child_frames,
                "map_frames": mapper_frames,
                "frame_frame_allocation": params.frame.total_frames,
                "mapper_frame_allocation": params.max_frames,
                "mandatory_flank_frames_reserved": mandatory_flank_frames_reserved,
                "mandatory_flank_frames_used": _mandatory_flank_frames_for_runs(
                    tooth_runs,
                    stops=len(sweep_alongs),
                ),
                "total_frame_budget": params.total_frames,
                "flank_bisection_allocation_per_flank": params.max_flank_bisect,
                "key": _KEY_PREFIX,
                "keys": [_KEY_PREFIX],
            }
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            return summary
        except Stopped:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise
        except Exception:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise

    def acquisition_budget(self, params: MapCarrierEdge.Params) -> int | None:
        return params.total_frames

    def _pin_flank(
        self,
        *,
        frame: CarrierFrame,
        vacuum_along_m: float,
        metal_along_m: float,
        outward_m: float,
        fov_m: float,
        levels: CarrierLevels,
        max_bisect: int,
        remaining_frames: Callable[[], int],
        reserved_final_frames: Callable[[], int],
        reserve_final_frame: Callable[[], None],
        acquire_at: Any,
    ) -> Plan[tuple[StagePosition, tuple[str, ...]]]:
        """Bisect in the frame tangent, then correct inside the final frame."""
        evidence_ids: list[str] = []
        rounds = min(max_bisect, max(0, remaining_frames() - reserved_final_frames()))
        for _ in range(rounds):
            if abs(metal_along_m - vacuum_along_m) <= _FLANK_STOP_FOV_FRACTION * fov_m:
                break
            midpoint = (vacuum_along_m + metal_along_m) / 2.0
            data, evidence_id = yield from acquire_at(
                frame.stage_at(along_m=midpoint, outward_m=outward_m),
                purpose="flank_bisection",
            )
            evidence_ids.append(evidence_id)
            observation = yield Compute(
                label="classify flank probe",
                fn=classify_frame,
                args=(data, levels),
            )
            if observation.klass is FrameClass.VACUUM:
                vacuum_along_m = midpoint
            else:
                metal_along_m = midpoint
        reserve_final_frame()
        data, evidence_id = yield from acquire_at(
            frame.stage_at(along_m=metal_along_m, outward_m=outward_m),
            purpose="flank_measurement",
        )
        evidence_ids.append(evidence_id)
        offset = yield Compute(
            label="locate flank in carrier tangent",
            fn=oriented_boundary_offset,
            args=(data, levels),
            kwargs={"across": (frame.tangent_x, frame.tangent_y)},
        )
        along_m = (
            metal_along_m + float(offset) * fov_m
            if offset is not None
            else (vacuum_along_m + metal_along_m) / 2.0
        )
        return frame.stage_at(along_m=along_m, outward_m=outward_m), tuple(evidence_ids)


def _tooth_observation(
    *,
    left: StagePosition,
    right: StagePosition,
    outward_x: float,
    outward_y: float,
    truncated: bool,
    evidence_ids: tuple[str, ...],
) -> ToothObservation:
    """Build the immutable two-dimensional tooth contract from flank points."""
    if left.x is None or left.y is None or right.x is None or right.y is None:
        raise RecipeError("carrier-frame flank localization returned an incomplete stage point")
    width_m = math.hypot(float(right.x) - float(left.x), float(right.y) - float(left.y))
    if width_m <= 0.0:
        raise RecipeError("carrier-frame tooth support did not span two distinct flank points")
    return ToothObservation(
        center=StagePosition(
            x=(float(left.x) + float(right.x)) / 2.0,
            y=(float(left.y) + float(right.y)) / 2.0,
        ),
        left_flank=FlankLine(point=left, direction_x=outward_x, direction_y=outward_y),
        right_flank=FlankLine(point=right, direction_x=outward_x, direction_y=outward_y),
        width_m=width_m,
        truncated=truncated,
        evidence_ids=evidence_ids,
    )


def _mandatory_flank_frames(stops: int) -> int:
    """Reserve final images for the densest legal tooth/gap alternation."""
    return 2 * max(0, (stops - 1) // 2)


def _mandatory_flank_frames_for_runs(
    tooth_runs: list[tuple[int, int]],
    *,
    stops: int,
) -> int:
    """Return final flank images needed by the observed fully bounded teeth."""
    return 2 * sum(run_start > 0 and run_end < stops - 1 for run_start, run_end in tooth_runs)


def _post_runs(classes: list[FrameClass]) -> list[tuple[int, int]]:
    """Return contiguous tooth-support runs; vacuum is the only gap class."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, klass in enumerate(classes):
        if klass is not FrameClass.VACUUM and start is None:
            start = index
        elif klass is FrameClass.VACUUM and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(classes) - 1))
    return runs


def _guard_spacing_evidence(*, gaps: list[float], widths: list[float], step_m: float) -> None:
    """Reject a pitch which the acquired tooth/gap support cannot establish."""
    if widths and step_m > min(widths):
        raise RecipeError(
            "the carrier-frame sweep step is wider than the narrowest mapped tooth, so it can "
            "miss a tooth; lower step_m or shorten span_m"
        )
    if len(gaps) < 2:
        return
    smallest = min(gaps)
    if smallest <= 0.0:
        raise RecipeError("carrier-frame tooth centres are not ordered along the measured tangent")
    for gap in gaps:
        multiple = gap / smallest
        if round(multiple) >= 2 and abs(multiple - round(multiple)) <= _GAP_MULTIPLE_TOLERANCE:
            raise RecipeError(
                "the carrier-frame map has a tooth-spacing multiple consistent with a missed tooth; "
                "lower step_m or resweep a shorter span"
            )


def _finite_positive(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"{name} is unavailable") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise RecipeError(f"{name} must be finite and positive")
    return result


def _frame_count(summary: dict[str, Any], *, name: str) -> int:
    value = summary.get("total_frames")
    if isinstance(value, bool):
        raise RecipeError(f"{name} total_frames must be a non-negative integer")
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"{name} did not report total_frames") from exc
    if count < 0 or count != value:
        raise RecipeError(f"{name} total_frames must be a non-negative integer")
    return count


__all__ = ["MapCarrierEdge"]
