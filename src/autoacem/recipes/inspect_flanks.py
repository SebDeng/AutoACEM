"""Walk a post's flanks and find the lamella welded to one of them.

The survey's third rung, and **deliberately a separate program from the two
before it**. `map_carrier_edge` hands over post centres and a flank width;
this takes those as parameters rather than composing the map, so the hunt can
be re-run, re-parameterised and debugged against one post without paying for
an edge search each time. Chaining them into one workflow is a later
decision, and an easy one to make once both halves are trustworthy alone.

**What it looks for, and why three criteria rather than one.** A lamella is
a cut slab welded to a tooth's side face — 2-5 µm along the flank, reaching
~10 µm out, thin enough to see through. So the silhouette
of a flank carrying one is a *narrow square bump on an otherwise straight
line*, and each of those words is a separate test that a different kind of
false positive fails:

* **reach and extent** — read from the per-row contour, not from a frame
  average, because a 3 µm feature in a 22.4 µm frame is a tenth of the rows
  and averaging divides it away (`analysis.flank_contour`);
* **square corners** — a cut slab leaves the flank within a row or two,
  while contamination, a weld splash or a torn edge ramps out over many;
* **thinness** — the strip outboard of the *bulk* silhouette is vacuum on a
  bare flank and window where one hangs, and on a thin-sensitive detector
  those differ by an order of magnitude.

**Both detectors ride the same scan.** The column reads several STEM
signals at once, so the confirming channel costs no extra
frame and no extra dose: every stop acquires DF-S for the silhouette and
HAADF for the thinness test, from one pass of the same electrons. There is
no version of this that is cheaper by using only one.

Frame budget: a flank is 190 µm of a 22.4 µm field, so ~10 stops walk one,
~20 a whole tooth. The overlap is not decoration — a 3 µm window straddling
a frame boundary would otherwise be two half-bumps, each too short to accept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from ..analysis import (
    CarrierLevels,
    FlankBump,
    estimate_levels,
    find_flank_bumps,
    flank_contour,
    ledge_brightness,
    outboard_brightness,
)
from ..analysis.carrier import _BULK_ABOVE, _VACUUM_BELOW
from ..errors import RecipeError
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
from .find_carrier_teeth import _is_verified_zero_scan_rotation

_KEY_PREFIX = "flank-walk"


class FlankReading(BaseModel):
    """One accepted candidate, and every number it was accepted on."""

    post_center_x_m: float
    flank_x_m: float
    outward: float
    center_y_m: float
    along_m: float
    reach_m: float
    rise_rows: int
    fall_rows: int
    squareness: float
    thin_ratio: float
    confirmed_thin: bool
    #: Which measured tooth and which of its flanks, when the walk was given
    #: the sparse recipe's geometry. ``None`` on the legacy stage-axis walk.
    tooth_index: int | None = None
    flank: Literal["departure", "return"] | None = None


@dataclass(frozen=True)
class _WalkStop:
    """One planned acquisition: where to stand and how to read what it sees."""

    position: StagePosition
    outward: float
    post_center_x_m: float
    tooth_index: int | None
    flank: Literal["departure", "return"] | None


def _unit(vector: tuple[float, float]) -> tuple[float, float]:
    length = math.hypot(*vector)
    return (vector[0] / length, vector[1] / length)


def _require_zero_scan_rotation(frames: list[Frame], where: str) -> None:
    """The measured carrier geometry is expressed at zero scan rotation.

    A rotated scan would silently shear every contour against the walk's
    stage-coordinate lines, so the native walk verifies each frame's own
    metadata the way the sparse R2 recipe does.
    """
    for frame in frames:
        if not _is_verified_zero_scan_rotation(frame.metadata.scan_rotation_rad):
            raise RecipeError(f"{where}: frame scan rotation is not verified zero")


def _read_flank_frame(
    df_s: np.ndarray,
    haadf: np.ndarray,
    levels: CarrierLevels,
    outward: float,
    min_reach_fraction: float,
    min_rows: int,
    seating_slope: float = 0.0,
) -> list[dict[str, Any]]:
    """Everything one stop has to say, computed in a single Compute step.

    Kept as one pure function rather than four plan messages because these
    are four views of the same two arrays; splitting them would put the
    arrays on the plan protocol four times over for no gain in testability.

    ``seating_slope`` is |tan| of the measured carrier seating angle. A
    tilted window's outboard reach leans ``reach x slope`` rows past the
    silhouette bump the contour detects, so those rows would land in the
    vacuum reference and drag the thin ratio down. The guard band excises
    them from the reference on both sides; at zero slope it excises nothing.
    """
    outer = flank_contour(df_s, levels, level=_VACUUM_BELOW)
    bulk = flank_contour(df_s, levels, level=_BULK_ABOVE)
    bumps: list[FlankBump] = find_flank_bumps(
        outer,
        outward=outward,
        min_reach_fraction=min_reach_fraction,
        min_rows=min_rows,
    )
    rows = df_s.shape[0]
    span = max(df_s.shape[1] - 1, 1)
    readings: list[dict[str, Any]] = []
    for bump in bumps:
        # The window is read where the silhouette says thin material stands —
        # between the two contours — so the answer does not dilute with the
        # share of vacuum a tilted frame happens to hold beyond it.
        inside = ledge_brightness(
            haadf,
            outer,
            bulk,
            outward=outward,
            first_row=bump.first_row,
            last_row=bump.last_row,
        )
        # The vacuum strip, everywhere the bump is not: the same flank, the
        # same dose, the same frame. The comparison needs no calibration.
        guard_rows = int(np.ceil(bump.reach_fraction * span * seating_slope))
        elsewhere = [
            outboard_brightness(
                haadf,
                bulk,
                outward=outward,
                first_row=0,
                last_row=max(bump.first_row - 1 - guard_rows, 0),
            ),
            outboard_brightness(
                haadf,
                bulk,
                outward=outward,
                first_row=min(bump.last_row + 1 + guard_rows, rows - 1),
                last_row=rows - 1,
            ),
        ]
        reference = float(np.mean([value for value in elsewhere if value > 0.0] or [0.0]))
        readings.append(
            {
                "first_row": bump.first_row,
                "last_row": bump.last_row,
                "along_fraction": bump.along_fraction,
                "reach_fraction": bump.reach_fraction,
                "rise_rows": bump.rise_rows,
                "fall_rows": bump.fall_rows,
                "squareness": bump.squareness,
                "row_center_fraction": (bump.first_row + bump.last_row) / 2.0 / max(rows - 1, 1)
                - 0.5,
                "thin_ratio": inside / max(reference, 1.0),
            }
        )
    return readings


#: The per-row contour reads a flank that is mostly vertical in the frame,
#: which holds while the measured carrier tangent stays within 30° of the
#: stage x axis — comfortably past any observed seating angle.
_MAX_SEATING_RAD = math.radians(30.0)


def _require_planar(position: StagePosition, name: str) -> StagePosition:
    if position.x is None or position.y is None:
        raise ValueError(f"{name} must carry both stage x and y")
    return position


def _require_direction(vector: tuple[float, float], name: str) -> tuple[float, float]:
    if not all(math.isfinite(component) for component in vector) or math.hypot(*vector) == 0.0:
        raise ValueError(f"{name} must be a finite, non-zero direction")
    return vector


class CarrierLineInput(BaseModel):
    """The main-edge line the sparse R2 recipe measured (`main_edge_fit`)."""

    anchor: StagePosition
    tangent: tuple[float, float]
    outward: tuple[float, float]

    @model_validator(mode="after")
    def _line_is_walkable(self) -> CarrierLineInput:
        _require_planar(self.anchor, "carrier_line.anchor")
        _require_direction(self.tangent, "carrier_line.tangent")
        _require_direction(self.outward, "carrier_line.outward")
        tangent_x, tangent_y = self.tangent
        seating = abs(math.atan2(tangent_y, tangent_x))
        seating = min(seating, math.pi - seating)
        if seating > _MAX_SEATING_RAD:
            raise ValueError(
                f"measured carrier tangent sits {math.degrees(seating):.0f}° from the "
                "stage x axis; the per-row silhouette supports at most 30°"
            )
        return self


class ToothRootsInput(BaseModel):
    """One measured tooth's two flank roots, as the sparse recipe published them."""

    departure_root: StagePosition
    return_root: StagePosition

    @model_validator(mode="after")
    def _roots_are_planar(self) -> ToothRootsInput:
        _require_planar(self.departure_root, "departure_root")
        _require_planar(self.return_root, "return_root")
        return self


class InspectFlanks(Recipe):
    """Walk a post's two flanks and report every lamella-shaped bump."""

    name: ClassVar[str] = "inspect_flanks"
    title: ClassVar[str] = "Inspect post flanks"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Walk the side faces of a post looking for the square, thin bump a "
        "welded lamella makes on its silhouette."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(ScanParams):
        @model_validator(mode="before")
        @classmethod
        def _reject_frame_native_map_payload(cls, value: object) -> object:
            """Do not discard R2 geometry and quietly walk legacy stage axes."""
            if isinstance(value, dict) and {"carrier_frame", "tooth_observations"}.intersection(
                value
            ):
                raise ValueError(
                    "a carrier-frame map payload is not a rotation-native InspectFlanks "
                    "input; pass the sparse recipe's carrier_line and teeth instead"
                )
            return value

        #: The silhouette detector. DF-S is the only one with grid/vacuum
        #: contrast on this carrier.
        detector: str = "DF-S"
        #: The thinness detector, read out on the same scan at no extra dose.
        #: HAADF sees vacuum and 25 µm of Cu as equally dark and only thin
        #: material as bright, which is exactly the question being asked.
        confirm_detector: str = "HAADF"
        #: 128 px over the survey field is 175 nm per pixel: a 2 µm window is
        #: then 11 rows, enough to be a run rather than a couple of samples.
        size_px: int = 128
        #: Which posts to walk. Empty means "the one the stage is parked on".
        post_centers_m: list[float] = Field(default_factory=list)
        #: Half the post's measured width — `map_carrier_edge` reports it.
        flank_half_width_m: float = Field(
            default=42e-6,
            gt=0.0,
            le=500e-6,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: One measured half-width for each mapped post.  Empty preserves the
        #: legacy single-width interface for a manually selected post.
        flank_half_widths_m: list[float] = Field(default_factory=list)
        #: Stage y of the carrier's flat edge; the walk is measured from it.
        edge_y_m: float = Field(default=0.0, json_schema_extra={"unit": "m", "scale": "um"})
        #: The stretch of flank to walk, above the flat edge. The vendor's
        #: posts are 190 µm tall; a weld anywhere on that face is in scope.
        walk_from_m: float = Field(
            default=0.0,
            ge=0.0,
            le=1e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        walk_to_m: float = Field(
            default=190e-6,
            gt=0.0,
            le=1e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Overlap between stops, as a fraction of the field of view. Not
        #: decoration: a 3 µm window on a frame boundary would otherwise be
        #: two half-bumps, each too short to accept.
        overlap: float = Field(default=0.15, ge=0.0, le=0.5)
        #: How far out a bump must reach to be a candidate, as a fraction of
        #: the field. The floor is the boundary's own softness (~0.5 µm on the
        #: twin), so this sits well above it.
        min_reach: float = Field(default=0.06, gt=0.0, le=0.5)
        #: How many consecutive rows a bump must hold. Contiguity is the
        #: noise rejection: a stray row is a shot-noise crossing.
        min_rows: int = Field(default=3, ge=2, le=64)
        #: How much brighter than bare vacuum the outboard strip must read on
        #: the confirming detector before a bump counts as thin material.
        min_thin_ratio: float = Field(default=3.0, ge=1.0, le=100.0)
        #: How far past the walk to take the two reference frames. Far enough
        #: to be unambiguously vacuum above and bulk below, close enough to
        #: stay on the same carrier.
        reference_offset_m: float = Field(
            default=200e-6,
            gt=0.0,
            le=2e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Top-level budget shared by reference scans and both flank walks.
        total_frames: int = Field(default=120, ge=2, le=400)
        #: The carrier line the sparse R2 recipe measured (`find_carrier_teeth`
        #: summary `main_edge_fit`). With it, walks follow the measured outward
        #: normal instead of the stage y axis, at whatever angle the grid is
        #: seated. Mutually exclusive with the stage-axis scalars above.
        carrier_line: CarrierLineInput | None = None
        #: The measured teeth from the same run; each root defines one flank
        #: line to walk. Required with, and only with, ``carrier_line``.
        teeth: list[ToothRootsInput] = Field(default_factory=list)

        @field_validator("flank_half_widths_m")
        @classmethod
        def _flank_widths_are_in_recipe_bounds(cls, widths: list[float]) -> list[float]:
            if any(not math.isfinite(width) or width <= 0.0 or width > 500e-6 for width in widths):
                raise ValueError("each flank half-width must be finite and between 0 and 500 um")
            return widths

        @model_validator(mode="after")
        def _flank_widths_match_post_centers(self) -> InspectFlanks.Params:
            if self.flank_half_widths_m and len(self.flank_half_widths_m) != len(
                self.post_centers_m
            ):
                raise ValueError("flank_half_widths_m requires one width per post center")
            return self

        @model_validator(mode="after")
        def _native_geometry_is_whole_and_exclusive(self) -> InspectFlanks.Params:
            if self.carrier_line is not None and not self.teeth:
                raise ValueError("carrier_line requires the measured teeth to walk")
            if self.teeth and self.carrier_line is None:
                raise ValueError("measured teeth require their carrier_line")
            if self.carrier_line is not None and (
                self.post_centers_m
                or self.flank_half_widths_m
                or "edge_y_m" in self.model_fields_set
            ):
                raise ValueError(
                    "walk either the measured carrier geometry or the legacy "
                    "stage-axis scalars, not both"
                )
            return self

    def plan(self, params: InspectFlanks.Params) -> Plan[dict[str, Any]]:
        fov = yield Read(axis=Axis.fov())
        contract = yield ReadSurveyContract()
        origin: StagePosition = yield ReadStage()
        centers = list(params.post_centers_m)
        if not centers:
            centers = [origin.x if origin.x is not None else 0.0]
        flank_half_widths = (
            list(params.flank_half_widths_m)
            if params.flank_half_widths_m
            else [params.flank_half_width_m] * len(centers)
        )
        if params.walk_to_m <= params.walk_from_m:
            raise RecipeError("walk_to_m must be above walk_from_m — nothing to walk")

        settings = params.scan_settings()
        detectors = (params.detector, params.confirm_detector)
        step = max(fov * (1.0 - params.overlap), fov * 0.25)
        stops_per_flank = int(np.ceil((params.walk_to_m - params.walk_from_m) / step)) + 1

        findings: list[FlankReading] = []
        stops = 0

        try:
            # -- two reference frames, deliberately ------------------------
            #
            # A flank walk cannot bootstrap its own levels, and this is not
            # obvious until it fails silently. ``estimate_levels`` trusts a
            # span only when it beats the QUIETEST frame's spread, because
            # structure inflates a spread and never deflates it - so it needs
            # one uniform frame to witness the noise floor. Every frame on a
            # flank straddles the boundary, so every spread is the full span
            # and the lock never fires: the first version of this rung walked
            # 66 stops, computed levels 66 times, got None every time, and
            # reported "no candidates" with total confidence.
            #
            # The edge search does not have this problem because it crosses
            # open vacuum and deep metal on its way. This rung has to go and
            # look on purpose. Two frames out of ~60 is not a cost worth
            # optimising away.
            # Both references have to be somewhere the stage can actually go,
            # or the run dies on its second move for a reason that has nothing
            # to do with lamellae.
            travel = yield ReadStageLimits()
            policy = None if contract is None else MotionPolicy(contract)

            def clip_y(x: float, target_y: float) -> float | None:
                low_y, high_y = travel.get("y", (-float("inf"), float("inf")))
                if policy is None:
                    return min(max(target_y, low_y), high_y)
                clipped = policy.clip_to_legal_segment(
                    StagePosition(x=x, y=target_y),
                    toward=StagePosition(x=x, y=params.edge_y_m),
                    axis_limits=travel,
                )
                return None if clipped is None else float(clipped.y)

            def target_is_legal(x: float, y: float) -> bool:
                if policy is None:
                    low_x, high_x = travel.get("x", (-float("inf"), float("inf")))
                    low_y, high_y = travel.get("y", (-float("inf"), float("inf")))
                    return low_x <= x <= high_x and low_y <= y <= high_y
                return policy.decide(
                    StagePosition(x=x, y=y),
                    relative=False,
                    current=origin,
                    axis_limits=travel,
                ).allowed

            if params.carrier_line is not None:
                # The measured line places the references: vacuum past the walk
                # along the measured normal, bulk the same distance inboard.
                anchor = params.carrier_line.anchor
                normal_x, normal_y = _unit(params.carrier_line.outward)
                reference_stops: list[tuple[str, StagePosition]] = []
                for label, along_m in (
                    ("vacuum reference", params.walk_to_m + params.reference_offset_m),
                    ("bulk reference", -params.reference_offset_m),
                ):
                    target = StagePosition(
                        x=anchor.x + along_m * normal_x,
                        y=anchor.y + along_m * normal_y,
                    )
                    if policy is None:
                        low_x, high_x = travel.get("x", (-float("inf"), float("inf")))
                        low_y, high_y = travel.get("y", (-float("inf"), float("inf")))
                        clipped: StagePosition | None = StagePosition(
                            x=min(max(target.x, low_x), high_x),
                            y=min(max(target.y, low_y), high_y),
                        )
                    else:
                        clipped = policy.clip_to_legal_segment(
                            target, toward=anchor, axis_limits=travel
                        )
                    if clipped is None:
                        raise RecipeError(
                            "the reference line lies outside the configured safe survey region"
                        )
                    reference_stops.append((label, clipped))
            else:
                reference_x = centers[0]
                above = clip_y(
                    reference_x,
                    params.edge_y_m + params.walk_to_m + params.reference_offset_m,
                )
                below = clip_y(reference_x, params.edge_y_m - params.reference_offset_m)
                if above is None or below is None:
                    raise RecipeError(
                        "the reference line lies outside the configured safe survey region"
                    )
                reference_stops = [
                    ("vacuum reference", StagePosition(x=reference_x, y=above)),
                    ("bulk reference", StagePosition(x=reference_x, y=below)),
                ]
            references: list[np.ndarray] = []
            for label, reference_position in reference_stops:
                yield Mark(
                    label=label,
                    index=len(references) + 1,
                    total=2,
                    fields={"x_m": reference_position.x, "y_m": reference_position.y},
                )
                yield Move(position=reference_position)
                got = yield Acquire(settings=settings, detectors=detectors, purpose="survey")
                if params.carrier_line is not None:
                    _require_zero_scan_rotation(got, label)
                yield StashFrame(prefix=_KEY_PREFIX, frame=got[0])
                references.append(-np.asarray(got[0].data, dtype=np.float64))
            levels: CarrierLevels | None = yield Compute(
                label="estimate carrier levels", fn=estimate_levels, args=(references,)
            )
            if levels is None:
                raise RecipeError(
                    "no metal/vacuum contrast between the reference frames "
                    f"{params.reference_offset_m * 1e6:.0f} um above and below the "
                    "walk - check edge_y_m, or the detector cannot see this carrier"
                )

            targets: list[_WalkStop] = []
            seating_slope = 0.0
            if params.carrier_line is not None:
                tangent_x, tangent_y = _unit(params.carrier_line.tangent)
                seating_slope = abs(tangent_y / tangent_x)
                for tooth_index, tooth in enumerate(params.teeth):
                    tooth_center_x = (tooth.departure_root.x + tooth.return_root.x) / 2.0
                    for flank_label, root, gap_sign in (
                        ("departure", tooth.departure_root, -1.0),
                        ("return", tooth.return_root, 1.0),
                    ):
                        # The gap side of this flank is along ∓tangent; its
                        # frame-x sign is the contour's outward, and the 30°
                        # seating bound keeps that projection away from zero.
                        outward = 1.0 if gap_sign * tangent_x > 0.0 else -1.0
                        for index in range(stops_per_flank):
                            along_m = min(params.walk_from_m + index * step, params.walk_to_m)
                            position = StagePosition(
                                x=root.x + along_m * normal_x,
                                y=root.y + along_m * normal_y,
                            )
                            if target_is_legal(position.x, position.y):
                                targets.append(
                                    _WalkStop(
                                        position,
                                        outward,
                                        tooth_center_x,
                                        tooth_index,
                                        flank_label,
                                    )
                                )
            else:
                for center, flank_half_width_m in zip(centers, flank_half_widths, strict=True):
                    for outward in (-1.0, 1.0):
                        flank_x = center + outward * flank_half_width_m
                        for index in range(stops_per_flank):
                            y = params.edge_y_m + min(
                                params.walk_from_m + index * step, params.walk_to_m
                            )
                            if target_is_legal(flank_x, y):
                                targets.append(
                                    _WalkStop(
                                        StagePosition(x=flank_x, y=y), outward, center, None, None
                                    )
                                )

            total = len(targets)
            walk_budget = params.total_frames - len(references)
            budget_exhausted = len(targets) > walk_budget
            for walk_stop in targets[:walk_budget]:
                stops += 1
                yield Mark(
                    label="flank walk",
                    index=stops,
                    total=total,
                    fields={"x_m": walk_stop.position.x, "y_m": walk_stop.position.y},
                )
                yield Move(position=walk_stop.position)
                got = yield Acquire(settings=settings, detectors=detectors, purpose="survey")
                if params.carrier_line is not None:
                    _require_zero_scan_rotation(got, "flank walk")
                yield StashFrame(prefix=_KEY_PREFIX, frame=got[0])
                # DF-S reads metal dark; the analysis is
                # written against bright metal, so negate once here.
                silhouette = -np.asarray(got[0].data, dtype=np.float64)
                confirm = np.asarray(got[1].data, dtype=np.float64)
                readings = yield Compute(
                    label="read the flank",
                    fn=_read_flank_frame,
                    args=(
                        silhouette,
                        confirm,
                        levels,
                        walk_stop.outward,
                        params.min_reach,
                        params.min_rows,
                        seating_slope,
                    ),
                )
                for reading in readings:
                    findings.append(
                        FlankReading(
                            post_center_x_m=walk_stop.post_center_x_m,
                            flank_x_m=walk_stop.position.x,
                            outward=walk_stop.outward,
                            center_y_m=walk_stop.position.y
                            + reading["row_center_fraction"] * fov,
                            along_m=reading["along_fraction"] * fov,
                            reach_m=reading["reach_fraction"] * fov,
                            rise_rows=reading["rise_rows"],
                            fall_rows=reading["fall_rows"],
                            squareness=reading["squareness"],
                            thin_ratio=reading["thin_ratio"],
                            confirmed_thin=(reading["thin_ratio"] >= params.min_thin_ratio),
                            tooth_index=walk_stop.tooth_index,
                            flank=walk_stop.flank,
                        )
                    )

            yield Move(position=origin)
            confirmed = [f for f in findings if f.confirmed_thin]
            reference_frames = len(references)
            total_frames = stops + reference_frames
            return {
                "candidates": len(findings),
                "lamellae_found": len(confirmed),
                "lamellae": [f.model_dump() for f in confirmed],
                "rejected": [f.model_dump() for f in findings if not f.confirmed_thin],
                "posts_walked": (
                    len(params.teeth) if params.carrier_line is not None else len(centers)
                ),
                "stops": stops,
                "frames_used": total_frames,
                "walk_frames": stops,
                "reference_frames": reference_frames,
                "total_frames": total_frames,
                "unused_frames": params.total_frames - total_frames,
                "total_frame_budget": params.total_frames,
                "walk_frame_allocation": walk_budget,
                "termination": (
                    "budget_exhausted"
                    if budget_exhausted
                    else "safe_region_exhausted"
                    if not targets
                    else "completed"
                ),
                "vacuum_level": levels.vacuum,
                "bulk_level": levels.bulk,
                "key": _KEY_PREFIX,
                "keys": [_KEY_PREFIX],
            }
        except Stopped:
            yield Move(position=origin)
            raise

    def acquisition_budget(self, params: InspectFlanks.Params) -> int | None:
        return params.total_frames


__all__ = ["FlankReading", "InspectFlanks"]
