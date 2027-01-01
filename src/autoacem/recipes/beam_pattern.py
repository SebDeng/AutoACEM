"""Beam patterning: image, expose shapes with the parked probe, image again.

The FIB workflow brought to STEM atomic engineering (DESIGN §3.12). A FIB
operator takes an image, draws patterns on it, runs them, and images again
to see what the ion beam did. Here the STEM probe is the tool: parked at a
series of atom sites, walked along a route, or rastered over a patch, then
witnessed by a second image. Every cycle is exactly that — expose, then
image — and the run returns the before/after keys with a change metric,
so the operator (or the loop that will one day close around this) can see
whether the pattern took.

Four things are the driver's, not this recipe's, and are why it fits in one
screen: every park is refused before the deflectors move if it would land
off the reference frame (the :class:`Reach` derived from the frame the
pattern was authored on); the total beam time is capped by
``exposure_budget_s``; a stop lands before the next park, never after it;
and the probe is unparked on every exit path.

What the run *executes* is not the shapes but the ``Programme`` they compile
to (``autoacem.engineering.compile_programme``): an ordered list
of passes, each either a **scan** — an axis-aligned region handed to the scan
generator as a sub-rectangle of the raster, at the run's own field of view,
which is faster and gentler than parking pixel by pixel and returns a
picture of the damage as it happens — or **parks**, the stops the driver
walks for points, paths and regions turned off the frame axes. ``schedule``
decides the order: finish each shape, or give every shape one pass in turn.

Shapes come as a list — a FIB job is several patterns run in order — each
with its own dwell, pitch and passes (``autoacem.engineering.ShapeParams``).
The reference frame is either **stored** (``reference``: the frame the
shapes were drawn on in the console, read back with ``Fetch`` and never
re-acquired unless ``reacquire_reference`` says so) or **acquired** here
(no ``reference``: scripts and agents). In both cases the shapes compile on
that frame's own metadata, the run works at its field of view, and each
cycle ends with a witness frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..engineering import RecordSchedule, ShapeParams, compile_programme
from ..errors import RecipeError
from ..instrument.types import (
    Frame,
    OpticalMode,
    ScanRegion,
    ScanSettings,
    TimingOverheads,
)
from ..plans import (
    Acquire,
    Axis,
    Fetch,
    FrameGeometry,
    Mark,
    Plan,
    Reach,
    ScanParams,
    Set,
    Stash,
    StashFrame,
    Stream,
    expose,
    read_beam_baseline,
)
from .engine import Recipe

#: A park may reach this much past the frame's half width, so a rectangle
#: whose last pitch falls exactly on the edge is not refused by rounding.
_REACH_MARGIN = 1.001
#: A stored reference must be the frame the params were authored on: its own
#: field of view and the params' must agree to this relative tolerance.
_FOV_TOLERANCE = 1e-3
#: A run prices itself in beam time alone: the plan holds no microscope
#: handle, and the console adds the column's own ``timing_overheads()`` when
#: it shows the estimate. On the twin the two are the same number.
_NO_OVERHEADS = TimingOverheads()


def _fraction_changed(before: np.ndarray, after: np.ndarray) -> float:
    """Mean absolute change between two frames, relative to the first's mean.

    A single number for "did the pattern take": 0 for identical frames, of
    order the removed fraction times the pattern's area fraction for a hole.
    Shot noise puts a floor under it, which the run reports alongside.
    """
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    scale = float(a.mean()) or 1.0
    return float(np.abs(b - a).mean() / scale)


def _scans_in_place(shape: ShapeParams, frame: FrameGeometry) -> bool:
    """Whether the scan generator draws this shape, rather than the driver parking it.

    The programme's own rule (``engineering._passes_of``), asked of the
    geometry alone: a region that lies on the frame axes is a sub-rectangle
    of the raster, everything else is a list of stops. A region too
    incomplete to have a geometry at all draws nothing either way.
    """
    if shape.kind != "region":
        return False
    try:
        return shape.region_geometry(frame).is_axis_aligned
    except ValueError:
        return False


def _refuse_what_will_not_run(shapes: Sequence[ShapeParams], frame: FrameGeometry) -> None:
    """Refuse the whole run for a shape the programme would drop or the column reject.

    ``compile_programme`` skips a shape it cannot build and says so in the
    log — right for a console preview of a record still being dragged out,
    wrong for a run, which would then expose *some* of what the operator
    asked for and report success. So every shape is put through the same
    compiler here, before the first pass, and the first one that will not
    build refuses the run by number. A region scanned in place is checked
    against the scan settings it will be run with instead: a box turned off
    the frame, an impossible pitch or a dwell past the generator's limit
    belongs in a refusal, not in a crash between two exposures.
    """
    for n, shape in enumerate(shapes, start=1):
        try:
            if shape.kind == "region" and shape.region_geometry(frame).is_axis_aligned:
                # Built and thrown away: constructing the settings IS the
                # check, and it is the very call the compiler makes — so the
                # console's warning and this refusal are one sentence.
                shape.scan_settings(frame)
                continue
            # One pass is the whole test: the repeats are copies of it.
            shape.model_copy(update={"passes": 1}).compile(frame)
        except (ValueError, RecipeError) as exc:
            raise RecipeError(f"shape {n}: {exc}") from exc


class ReferenceParams(BaseModel):
    """A stored frame: series key and frame index (``observation.FrameRef`` minus the shape)."""

    key: str
    index: int = Field(default=0, ge=0)


class BeamPattern(Recipe):
    """Beam patterning: image, expose shapes with the parked probe, image again."""

    name: ClassVar[str] = "beam_pattern"
    title: ClassVar[str] = "Beam patterning"
    category: ClassVar[str] = "engineer"
    summary: ClassVar[str] = (
        "Expose shapes drawn on a reference frame with the parked probe, and image again "
        "to witness the change."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(ScanParams):
        #: The stored frame the shapes were drawn on; None acquires one here.
        #: With a stored reference the witness is scanned at the reference's
        #: own size, whatever ``size_px`` says: a before/after pair is only
        #: readable if it compares pixel for pixel. ``dwell_time_s`` and
        #: ``detector`` do follow the caller when the caller set them.
        reference: ReferenceParams | None = None
        #: The shapes, run in the order given, each with its own exposure.
        #: A literal default, not a factory: the JSON schema then carries one
        #: shape, which is what the Run dock renders the field from.
        shapes: list[ShapeParams] = Field(default=[ShapeParams()], min_length=1)
        #: Finish each shape before starting the next, or give every shape
        #: one pass in turn — which spreads a cycle's dose over the whole
        #: job instead of driving one shape to completion first.
        schedule: RecordSchedule = "sequential"
        #: Expose-then-image repeats. Each cycle archives its witness frame.
        cycles: int = Field(default=1, ge=1, le=100)
        #: The reference frame's field of view: the compile scale of the run.
        #: With a stored reference it must agree with the frame's own metadata.
        field_of_view_m: float = Field(
            default=2e-8, gt=0.0, json_schema_extra={"unit": "m", "scale": "nm"}
        )
        #: Hard cap on parked beam time for the whole run, enforced by the
        #: driver before each park. The worst case the shapes can ask for is
        #: derived from the parameters; this caps it further.
        max_exposure_s: float = Field(default=60.0, gt=0.0, json_schema_extra={"unit": "s"})
        #: The FIB's "blank between patterns": blank the flight to each pass's
        #: first stop and the release after its last.
        blank_between: bool = True
        #: With a stored reference, also acquire a fresh frame of the starting
        #: state (archived as pattern-reference); the compile still uses the
        #: stored frame's geometry.
        reacquire_reference: bool = False

        @model_validator(mode="before")
        @classmethod
        def _reject_legacy_and_blank_reference(cls, data: Any) -> Any:
            if isinstance(data, dict):
                if "pattern" in data:
                    # One shape used to be `pattern`. Ignoring the retired name
                    # would validate, run, and park the beam at the default
                    # shape's (0, 0) — a site nobody drew. Refuse it by name.
                    raise ValueError("beam_pattern takes `shapes`, not `pattern`")
                # The Run dock renders the reference group with an empty key when
                # the operator typed nothing; that means "acquire one", not "fetch ''".
                ref = data.get("reference")
                if isinstance(ref, dict) and not str(ref.get("key", "")).strip():
                    data = {**data, "reference": None}
            return data

    def exposure_budget_s(self, params: BaseModel) -> float | None:
        """The tighter of the shapes' own worst case and the operator's cap.

        Only parked time is budgeted, which is what the driver meters: an
        axis-aligned region contributes nothing because the scan generator,
        not the driver, drives it — a turned one contributes every pixel.
        """
        p = self.Params.model_validate(params)
        worst = sum(s.worst_case_exposure_s(p.field_of_view_m) for s in p.shapes) * p.cycles
        return min(worst, p.max_exposure_s) if worst > 0.0 else p.max_exposure_s

    def acquisition_budget(self, params: BaseModel) -> int | None:
        p = self.Params.model_validate(params)
        scans = p.cycles  # one witness per cycle
        if p.reference is None or p.reacquire_reference:
            scans += 1
        # Every pass of a region that lies on the frame axes is one
        # acquisition. Asked of the geometry, not of a compiled programme:
        # the answer is the same and it does not build a turned region's
        # park grid — which the budget would then throw away.
        frame = FrameGeometry(field_of_view_m=p.field_of_view_m)
        return scans + p.cycles * sum(s.passes for s in p.shapes if _scans_in_place(s, frame))

    def plan(self, params: BeamPattern.Params) -> Plan[dict[str, Any]]:
        # Refuses on a backend without beam control before anything else.
        baseline = yield from read_beam_baseline()
        fields_set = params.model_fields_set
        reference_key: str | None = None

        if params.reference is not None:
            stored: list[Frame] = yield Fetch(
                key=params.reference.key, index=params.reference.index
            )
            reference = stored[0]
            geometry = FrameGeometry.of(reference.metadata)
            if (
                abs(geometry.field_of_view_m - params.field_of_view_m)
                > _FOV_TOLERANCE * params.field_of_view_m
            ):
                raise RecipeError(
                    "the stored reference frame has a field of view of "
                    f"{geometry.field_of_view_m * 1e9:.2f} nm; the parameters say "
                    f"{params.field_of_view_m * 1e9:.2f} nm — refused, the shapes were "
                    "drawn on that frame"
                )
            # The witness is compared with this frame pixel for pixel, so its
            # size is the frame's, never the caller's: the Run dock submits
            # every field, and its 256 px default against a 64 px reference
            # used to crash the change metric after the exposure. Dwell and
            # detector are free to differ — a slower witness is legitimate.
            size_px = int(reference.data.shape[0])
            dwell_s = (
                params.dwell_time_s
                if "dwell_time_s" in fields_set
                else float(reference.metadata.dwell_time_s)
            )
            detector = (
                params.detector if "detector" in fields_set else str(reference.metadata.detector)
            )
            settings = ScanSettings(size_px=size_px, dwell_time_s=dwell_s)
            yield Set(axis=Axis.fov(), value=geometry.field_of_view_m)
            if params.reacquire_reference:
                yield Mark(label="reference image", index=1, total=1)
                fresh: list[Frame] = yield Acquire(
                    settings=settings, detectors=(detector,), purpose="witness"
                )
                reference_key = yield Stash(prefix="pattern-reference", frames=fresh)
        else:
            settings = params.scan_settings()
            detector = params.detector
            yield Set(axis=Axis.fov(), value=params.field_of_view_m)
            yield Mark(label="reference image", index=1, total=1)
            acquired: list[Frame] = yield Acquire(
                settings=settings, detectors=(detector,), purpose="witness"
            )
            reference_key = yield Stash(prefix="pattern-reference", frames=acquired)
            reference = acquired[0]
            geometry = FrameGeometry.of(reference.metadata)

        # Nothing is exposed until every shape is known to run: a programme
        # missing one of five shapes is not a smaller job, it is the wrong one.
        _refuse_what_will_not_run(params.shapes, geometry)
        # One cycle's passes, compiled once. The geometry does not change
        # between cycles, and a turned region's grid is expensive enough
        # that rebuilding it per cycle would be felt on the console.
        programme = compile_programme(
            params.shapes,
            geometry,
            schedule=params.schedule,
            cycles=1,
            overheads=_NO_OVERHEADS,
        )
        # A pass names its shape by the id the programme labelled it with,
        # which for a bare ``ShapeParams`` is its position in the list.
        position_of = {
            getattr(shape, "shape_id", str(index)): index
            for index, shape in enumerate(params.shapes)
        }

        radius = geometry.half_width_m * 2**0.5 * _REACH_MARGIN
        witness_keys: list[str] = []
        region_keys: list[str] = []
        changes: list[float] = []
        exposed_s = 0.0
        stops = 0
        total = len(params.shapes)
        for cycle in range(params.cycles):
            yield Mark(label="pattern cycle", index=cycle + 1, total=params.cycles)
            # One series per region shape per cycle: every pass of it appends
            # to the same key, so the series *is* the damage as it developed.
            series: dict[str, str] = {}
            for one in programme.passes:
                at = position_of[one.shape_id]
                n = at + 1
                shape = params.shapes[at]
                if one.mode == "scan" and one.region is not None:
                    left, top, width, height = one.region
                    yield Mark(
                        label=f"scan {one.kind} {n}/{total} pass {one.index}/{one.total}",
                        index=one.index,
                        total=one.total,
                    )
                    got: list[Frame] = yield Acquire(
                        settings=ScanSettings(
                            size_px=one.size_px,
                            dwell_time_s=one.dwell_s,
                            region=ScanRegion(left=left, top=top, width=width, height=height),
                        ),
                        detectors=(detector,),
                        purpose="series",
                    )
                    prefix = f"pattern-region-{cycle + 1}-{n}"
                    series[prefix] = yield StashFrame(prefix=prefix, frame=got[0])
                    exposed_s += one.seconds
                else:
                    done = yield from expose(
                        Stream(stops=one.stops, kind=one.kind, passes=1),
                        label=f"expose {one.kind} {n}/{total} pass {one.index}/{one.total}",
                        blank_between=params.blank_between,
                        reach=Reach(
                            max_radius_m=radius,
                            max_dwell_s=shape.dwell_s,
                            reason=(
                                "every park must land on the reference frame it was drawn on"
                            ),
                        ),
                    )
                    stops += done.stops
                    exposed_s += done.exposed_s
            region_keys.extend(series.values())
            yield Mark(label="witness image", index=cycle + 1, total=params.cycles)
            witness: list[Frame] = yield Acquire(
                settings=settings, detectors=(detector,), purpose="witness"
            )
            witness_keys.append((yield Stash(prefix="pattern-witness", frames=witness)))
            changes.append(_fraction_changed(reference.data, witness[0].data))

        # Every field of the estimate is additive and every cycle runs the
        # same passes, so the whole run is one cycle times the cycles.
        #
        # The wall-clock fields are deliberately NOT archived. A plan holds no
        # microscope handle, so they were priced at zero overheads whatever the
        # backend was — true on the twin, an understatement on the column, and
        # nothing in a stored RunOutcome would say which. What the run did is
        # recorded; what it would have taken on some other column is the
        # console's to compute, from the live `Microscope.timing_overheads()`.
        priced = asdict(programme.estimate)
        estimate = {
            key: priced[key] * params.cycles for key in ("stops", "pixels_scanned", "beam_s")
        }
        return {
            "kind": ", ".join(s.kind for s in params.shapes),
            "shapes": total,
            "schedule": params.schedule,
            "cycles": params.cycles,
            "stops": stops,
            "exposed_s": exposed_s,
            "field_of_view_m": geometry.field_of_view_m,
            "baseline_shift_m": [baseline.x, baseline.y],
            "reference": None if params.reference is None else params.reference.model_dump(),
            "reference_key": reference_key,
            "witness_keys": witness_keys,
            "region_keys": region_keys,
            "change_per_cycle": changes,
            "change": changes[-1] if changes else 0.0,
            "keys": [k for k in [reference_key] if k] + region_keys + witness_keys,
            # What one cycle ran, in order — the estimate below is the whole
            # run, so the two are read at different scales and say so.
            "programme_cycles": 1,
            "programme": [
                {
                    "shape": position_of[one.shape_id] + 1,
                    "kind": one.kind,
                    "mode": one.mode,
                    "index": one.index,
                    "total": one.total,
                    "seconds": one.seconds,
                }
                for one in programme.passes
            ],
            "estimate": estimate,
        }


__all__ = ["BeamPattern", "ReferenceParams"]
