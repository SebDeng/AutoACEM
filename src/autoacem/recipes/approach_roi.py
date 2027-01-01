"""Low-dose ROI approach: survey, find a region, walk it under the mark, pin the probe beside it.

The automatable part of the pre-imaging protocol in Supplementary Fig. 11 of
the MAPbI3 edge paper (Nature 2025, doi:10.1038/s41586-025-09693-6,
supplementary information, printed page 10), which keeps the pre-imaging
dose near 0.1 e/A^2:

1. *Locate the ROI at low magnification* (~5 kx): one survey scan at
   ``survey.field_of_view_m``, and a region picked on it — found
   (:func:`autoacem.analysis.roi.find_rois`) or named by the operator.
2. *Zoom to ~40 kx and shift the region under the annotation*: the stage
   carries the region most of the way, then a closed loop at
   ``working.field_of_view_m`` re-images, finds where the view landed on the
   survey, and corrects —
   through the beam-shift deflectors while the total shift stays within
   ``fine_reach_m`` (100 nm by default), through the stage beyond it.
   ``target_u``/``target_v`` is the annotation: the point of the working frame
   the higher-magnification scan really zooms into, which the paper finds with
   a contamination mark because the scan does not zoom into the centre.
3. *Blank*, then *place a static probe out of the region*: the probe is parked
   ``pin.distance_m`` from the region's point and held there for ``pin.hold_s`` while
   the operator focuses and stigmates on the Ronchigram, and the beam is
   blanked again.

What stays manual, by design: making the contamination
mark and reading the annotation off it, the Ronchigram focus and stigmation,
and the 4D-STEM acquisition itself. The run ends with the column where the
operator needs it — the stage, the beam shift and the working field of view
are KEPT, and so is the blanked beam, on a stop as well as on success.

Honest limits:

* Every correction is measured on a fresh working-field scan, so the region is
  scanned at the working magnification ``1 + corrections`` times — the same
  exposure the manual protocol spends shifting it under the annotation, and
  the reason ``working`` defaults to a short dwell.
* The stage is commanded in the image frame rotated by the frame's
  ``extra.scan_to_stage_rotation_rad`` (0.0 until the column is calibrated).
  The loop re-measures after every move, so an
  uncalibrated angle costs iterations, not accuracy.
* On a real column the probe is held by region scans, and the beam shift only
  re-centres the scan with ``region_scan_recentre: true`` in the site's
  config. Between two hold chunks the
  generator releases the probe for its ~1.3 s set-up.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..analysis.roi import RoiCandidate, find_rois, locate_view
from ..instrument.types import BeamShift, OpticalMode, StagePosition
from ..plans import (
    BEAM_SHIFT_KEEP_AXES,
    STAGE_KEEP_AXES,
    Acquire,
    Axis,
    Blank,
    Compute,
    FrameGeometry,
    Guard,
    Mark,
    Move,
    Park,
    Plan,
    Reach,
    ReadBeam,
    ReadBlanker,
    ScanParams,
    Set,
    Shift,
    SizePx,
    StashFrame,
    acquire_and_stash,
)
from ..plans.messages import Earn
from .engine import Recipe

FOV = {"unit": "m", "scale": "um"}
NM = {"unit": "m", "scale": "nm"}


class SurveyScan(ScanParams):
    """The low-magnification scan the region is found on (~5 kx)."""

    size_px: SizePx = 512
    field_of_view_m: float = Field(default=10e-6, gt=0.0, json_schema_extra=FOV)


class WorkingScan(ScanParams):
    """The ~40 kx scan the region is walked under the annotation on."""

    size_px: SizePx = 256
    field_of_view_m: float = Field(default=1.25e-6, gt=0.0, json_schema_extra=FOV)


class RoiChoice(BaseModel):
    """How the region is chosen on the survey."""

    #: ``auto`` takes the ``pick``-th largest blob; ``point`` takes the survey
    #: fraction ``(point_u, point_v)`` the operator names.
    mode: Literal["auto", "point"] = "auto"
    point_u: float = Field(default=0.0, ge=-0.5, le=0.5)
    point_v: float = Field(default=0.0, ge=-0.5, le=0.5)
    #: A flake on thin carbon is bright in HAADF; a hole is dark.
    polarity: Literal["bright", "dark"] = "bright"
    #: Fraction of the survey's robust range; None is Otsu.
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    min_area_m2: float = Field(default=1e-14, ge=0.0, json_schema_extra={"unit": "m^2"})
    max_area_m2: float = Field(default=1e-11, gt=0.0, json_schema_extra={"unit": "m^2"})
    #: Blobs closer than this frame fraction to the survey edge are dropped.
    edge_margin: float = Field(default=0.05, ge=0.0, lt=0.5)
    #: 0 is the largest candidate.
    pick: int = Field(default=0, ge=0, le=100)


class PinProbe(BaseModel):
    """Where the static probe goes beside the region, and for how long."""

    enabled: bool = True
    #: From the region's point to the probe. The point is where the 4D-STEM
    #: scan will be centred, so this must clear half that scan's field plus
    #: whatever margin the sample's beam sensitivity asks for.
    distance_m: float = Field(default=200e-9, gt=0.0, json_schema_extra=NM)
    #: Direction from the region to the probe, degrees from +x towards +y.
    direction_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    #: Seconds the probe is held for the Ronchigram. 0 positions it and holds
    #: nothing.
    hold_s: float = Field(default=30.0, ge=0.0, le=600.0, json_schema_extra={"unit": "s"})
    #: One park per chunk; a stop lands between chunks.
    chunk_s: float = Field(default=4.0, gt=0.0, le=60.0, json_schema_extra={"unit": "s"})


class ApproachRoi(Recipe):
    """Survey, find a region, walk it under the annotation, pin the probe beside it."""

    name: ClassVar[str] = "approach_roi"
    title: ClassVar[str] = "Low-dose ROI approach"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Survey at low magnification, find a region, centre it under the annotation "
        "at working magnification, blank, and hold a static probe beside it."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    # The whole point of the run is to leave the column here.
    keep_on_success: ClassVar[frozenset[str]] = frozenset(
        {"stage", "beam_shift", "field_of_view_m", "is_beam_blanked"}
    )

    class Params(BaseModel):
        survey: SurveyScan = Field(default_factory=SurveyScan)
        working: WorkingScan = Field(default_factory=WorkingScan)
        roi: RoiChoice = Field(default_factory=RoiChoice)
        #: The annotation: where on the working frame the region should land,
        #: as a frame fraction. (0, 0) is the centre.
        target_u: float = Field(default=0.0, ge=-0.45, le=0.45)
        target_v: float = Field(default=0.0, ge=-0.45, le=0.45)
        #: Done when the region is this close to the annotation.
        tolerance_m: float = Field(default=10e-9, gt=0.0, json_schema_extra=NM)
        #: Corrections after the first working view.
        max_corrections: int = Field(default=4, ge=0, le=20)
        #: The most the beam shift may move the frame from where the run
        #: found it; anything larger goes to the stage. 0 uses the stage
        #: alone — required on the column until ``region_scan_recentre`` is
        #: switched on, or the first fine correction is refused mid-run.
        fine_reach_m: float = Field(default=100e-9, ge=0.0, json_schema_extra=NM)
        #: A match weaker than this is "the region was lost".
        min_match: float = Field(default=0.3, gt=0.0, lt=1.0)
        pin: PinProbe = Field(default_factory=PinProbe)

        @model_validator(mode="after")
        def _working_is_inside_the_survey(self) -> ApproachRoi.Params:
            if self.working.field_of_view_m >= self.survey.field_of_view_m:
                raise ValueError(
                    "the working field of view must be smaller than the survey's: the "
                    "working view is found again on the survey"
                )
            return self

    def acquisition_budget(self, params: BaseModel) -> int | None:
        p = self.Params.model_validate(params)
        # One survey and one working view per correction plus the first. The
        # pin's parks are not acquisitions to the driver.
        return 2 + p.max_corrections

    def exposure_budget_s(self, params: BaseModel) -> float | None:
        p = self.Params.model_validate(params)
        return p.pin.hold_s if p.pin.enabled else None

    def plan(self, params: ApproachRoi.Params) -> Plan[dict[str, Any]]:
        baseline = yield ReadBeam()

        # -- 1. survey and choose -------------------------------------------
        # A survey needs beam. An operator often arrives with the beam
        # blanked (the last step of this very protocol leaves it so); the
        # engine puts the blanker back if the run fails, and the run blanks
        # it itself once the region is under the annotation.
        if (yield ReadBlanker()):
            yield Blank(False)
        yield Set(Axis.fov(), params.survey.field_of_view_m)
        survey_frames, survey_key = yield from acquire_and_stash(
            settings=params.survey.scan_settings(),
            detector=params.survey.detector,
            prefix="roi-survey",
        )
        survey = survey_frames[0]
        survey_fov = FrameGeometry.of(survey.metadata).field_of_view_m
        if survey.metadata.extra.get("dry_run"):
            # A preview has no pixels, so no region: the outline stops at the
            # survey rather than failing on a region a real scan would find.
            return {"preview": True, "survey_key": survey_key}

        if params.roi.mode == "point":
            roi = RoiCandidate(
                x_m=params.roi.point_u * survey_fov,
                y_m=params.roi.point_v * survey_fov,
                area_m2=0.0,
                radius_m=0.0,
                contrast=0.0,
            )
            candidates = [roi]
        else:
            candidates = yield Compute(
                label="find ROI candidates",
                fn=find_rois,
                args=(survey.data, survey_fov),
                kwargs={
                    "polarity": params.roi.polarity,
                    "threshold": params.roi.threshold,
                    "min_area_m2": params.roi.min_area_m2,
                    "max_area_m2": params.roi.max_area_m2,
                    "edge_margin": params.roi.edge_margin,
                },
            )
            yield Guard(
                failed=len(candidates) <= params.roi.pick,
                message=(
                    f"ROI: the survey holds {len(candidates)} candidate(s), so there is no "
                    f"candidate {params.roi.pick}. Widen the area window, change the "
                    "polarity or threshold, or name the point (roi.mode = point)."
                ),
            )
            roi = candidates[params.roi.pick]
        yield Mark(
            label="ROI chosen",
            fields={
                "mode": params.roi.mode,
                "candidates": len(candidates),
                "x_m": roi.x_m,
                "y_m": roi.y_m,
                "radius_m": roi.radius_m,
            },
        )

        # -- 2. walk it under the annotation ---------------------------------
        # Positions are specimen metres from where the run found the frame
        # centred; the frame's centre is where the stage and the shift put it.
        working_fov = params.working.field_of_view_m
        target = np.array([params.target_u * working_fov, params.target_v * working_fov])
        roi_pos = np.array([roi.x_m, roi.y_m])
        wanted_centre = roi_pos - target
        rotation = float(survey.metadata.extra.get("scan_to_stage_rotation_rad", 0.0))
        shift_offset = np.zeros(2)  # beam shift from the run's baseline
        fine_reach = Reach(
            max_radius_m=params.fine_reach_m,
            reason="the beam shift re-centres the scan within fine_reach_m; larger moves "
            "go to the stage",
        )

        def correct(step: np.ndarray) -> Plan[str]:
            nonlocal shift_offset
            proposed = shift_offset + step
            if params.fine_reach_m > 0.0 and float(np.hypot(*proposed)) <= params.fine_reach_m:
                yield Shift(
                    shift=BeamShift(x=float(proposed[0]), y=float(proposed[1])),
                    relative=True,
                    reach=fine_reach,
                )
                shift_offset = proposed
                return "beam_shift"
            c, s = math.cos(rotation), math.sin(rotation)
            stage_step = (c * step[0] - s * step[1], s * step[0] + c * step[1])
            yield Move(
                position=StagePosition(x=float(stage_step[0]), y=float(stage_step[1])),
                relative=True,
            )
            return "stage"

        first = yield from correct(wanted_centre)
        yield Mark(
            label="coarse move",
            fields={
                "actuator": first,
                "dx_m": float(wanted_centre[0]),
                "dy_m": float(wanted_centre[1]),
            },
        )
        yield Set(Axis.fov(), working_fov)

        history: list[dict[str, Any]] = []
        converged = False
        centre = wanted_centre
        for index in range(params.max_corrections + 1):
            frames = yield Acquire(
                settings=params.working.scan_settings(),
                detectors=(params.working.detector,),
                purpose="probe",
            )
            view = frames[0]
            yield StashFrame(prefix="roi-approach", frame=view)
            view_fov = FrameGeometry.of(view.metadata).field_of_view_m
            # On the survey: the one match that cannot alias, because the
            # survey holds the whole neighbourhood. Good to a fraction of a
            # SURVEY pixel.
            match = yield Compute(
                label="locate the working view on the survey",
                fn=locate_view,
                args=(survey.data, survey_fov, view.data, view_fov),
            )
            yield Guard(
                failed=match.score < params.min_match,
                message=(
                    f"ROI approach: the working view matched the survey at only "
                    f"{match.score:.2f} (min_match {params.min_match}), so where the "
                    "region is can no longer be told. The stage may have moved further "
                    "than asked, or the survey's field of view is not what the frame says."
                ),
            )
            # Survey coordinates throughout: the region itself is only known
            # on the survey, so a finer same-magnification registration would
            # add precision to the view's position and none to the region's.
            centre = np.array([match.x_m, match.y_m])
            residual = wanted_centre - centre
            error_m = float(np.hypot(*residual))
            record: dict[str, Any] = {
                "view": index,
                "score": float(match.score),
                "centre_x_m": float(centre[0]),
                "centre_y_m": float(centre[1]),
                "error_m": error_m,
            }
            history.append(record)
            yield Mark(
                label="ROI approach",
                index=index + 1,
                total=params.max_corrections + 1,
                fields=record,
            )
            if error_m <= params.tolerance_m:
                converged = True
                break
            if index == params.max_corrections:
                break
            record["actuator"] = yield from correct(residual)

        yield Earn(axes=(*STAGE_KEEP_AXES, *BEAM_SHIFT_KEEP_AXES, Axis.fov(restore="keep")))
        yield Blank(True)
        yield Earn(axes=(Axis.blanker(restore="keep"),))

        # Where the region is in the frame the column now holds.
        roi_in_frame = roi_pos - centre
        summary: dict[str, Any] = {
            "survey_key": survey_key,
            "roi": {
                "mode": params.roi.mode,
                "candidates": len(candidates),
                "x_m": roi.x_m,
                "y_m": roi.y_m,
                "radius_m": roi.radius_m,
                "area_m2": roi.area_m2,
            },
            "converged": converged,
            "error_m": history[-1]["error_m"],
            "views": len(history),
            "history": history,
            "roi_in_frame_m": [float(roi_in_frame[0]), float(roi_in_frame[1])],
            "beam_shift_m": [
                float(baseline.x + shift_offset[0]),
                float(baseline.y + shift_offset[1]),
            ],
            "field_of_view_m": working_fov,
            "blanked": True,
        }

        # -- 3. pin the probe beside it --------------------------------------
        if not params.pin.enabled:
            return summary
        angle = math.radians(params.pin.direction_deg)
        pin = roi_in_frame + params.pin.distance_m * np.array([math.cos(angle), math.sin(angle)])
        u, v = pin / working_fov
        summary["pin"] = {
            "x_m": float(pin[0]),
            "y_m": float(pin[1]),
            "u": float(u),
            "v": float(v),
            "held_s": 0.0,
        }
        if max(abs(u), abs(v)) > 0.45:
            summary["pin"]["skipped"] = (
                f"the pin point ({u:+.2f}, {v:+.2f}) of the working frame is off the field; "
                "lower pin.distance_m or turn pin.direction_deg"
            )
            yield Mark(label="pin skipped", fields={"u": float(u), "v": float(v)})
            return summary
        park_at = BeamShift(x=float(shift_offset[0] + pin[0]), y=float(shift_offset[1] + pin[1]))
        pin_reach = Reach(
            max_radius_m=params.fine_reach_m + working_fov,
            max_dwell_s=params.pin.chunk_s,
            reason="the pin stays inside the working field",
        )
        # Move under the blanker, then open it for the hold (DESIGN §3.12:
        # the blanker is the dose switch and it is explicit).
        yield Park(shift=park_at, dwell_s=0.0, relative=True, reach=pin_reach)
        held = 0.0
        if params.pin.hold_s > 0.0:
            yield Blank(False)
            chunks = math.ceil(params.pin.hold_s / params.pin.chunk_s - 1e-9)
            for chunk in range(chunks):
                dwell = min(params.pin.chunk_s, params.pin.hold_s - held)
                yield Mark(label="pin: hold for the Ronchigram", index=chunk + 1, total=chunks)
                yield Park(shift=park_at, dwell_s=dwell, relative=True, reach=pin_reach)
                held += dwell
                summary["pin"]["held_s"] = held
            yield Blank(True)
        return summary


__all__ = ["ApproachRoi", "PinProbe", "RoiChoice", "SurveyScan", "WorkingScan"]
