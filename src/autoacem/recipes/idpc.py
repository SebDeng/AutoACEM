"""iDPC from the Panther: one scan through all sixteen segments, integrated.

DESIGN §3.22. The column's two segmented detectors are the Panther —
``BF-S`` and ``DF-S``, four quadrants in each of two rings —
and a recipe reaches a segment by writing its name, so the scan itself is one
``Acquire`` of sixteen names (DESIGN §3.15: no new message). Everything this
recipe adds is what a column needs that the twin did not:

* **A dark reference.** Every segment reads its own electronic baseline on a
  blanked beam — thousands of counts, a different level on each — and
  :func:`~autoacem.analysis.dpc.dpc_components`
  divides by the ring's total, so a baseline left in both shrinks the field
  and makes its size follow the local intensity. The run blanks, scans a
  small frame at the SAME dwell and subtracts each segment's mean.
* **The orientation, read off the data.** The quadrants' azimuth origin and
  their numbering sense are unknown until they are measured, and the angle
  between the detector and the raster also moves with the scan rotation.
  :func:`~autoacem.analysis.dpc.orient_dpc` turns the field until it is
  curl-free (a gradient has no curl), picks the numbering sense that allows
  that, and takes the half-turn under which the potential reads as bright peaks
  — each decision with a standard error, and each one that the data cannot carry
  falls back to the declared detector table and says so.
* **Detectors that are in.** BF-S and DF-S are inserted once at the start
  if they are out — every detector may be in at once, at the cost of
  shadowing — and the engine's snapshot retracts
  whatever the run found retracted.
* **A beam that is on.** A blanked beam at the start is opened for the lit
  scan and blanked again the moment the scan ends; the engine's snapshot would
  re-blank it at the end of the run anyway, but a beam nobody needs should not
  wait for the bookkeeping. A lit scan of exact zeros — nothing recorded at all
  — is a :class:`~autoacem.plans.Guard` failure, not a zero image called a
  success. A WEAK one is not: at a low dose the per-pixel signal sits far under
  the electronics' noise while the lattice is still there in the power spectrum,
  so weak signal, and a dark scan that measured no baseline,
  are warnings in the summary (``warnings``) and the images are still made.

The run stores three series, in the order the console reads them: the
sixteen lit segments first (the raw data, a genuine observation), the dark
frames, and last the derived images — iDPC, dDPC, the field's two components
in the scan's frame, and each ring's dark-subtracted sum — so the iDPC is
what opens on screen and the segments open beside it.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..analysis.dpc import SegmentedDpc, dpc_from_segments
from ..config import ACEM_DETECTORS, DetectorGeometry
from ..data.panther import (
    DARK_PREFIX,
    IDPC_PREFIX,
    SEGMENTS_PREFIX,
    RingChoice,
    declared_floors,
    derived_frames,
    finite,
    mark_dark,
    orientation_record,
    reduction_warnings,
    source_metadata,
)
from ..instrument.types import Frame, OpticalMode, ScanSettings
from ..plans import (
    Acquire,
    Blank,
    Compute,
    DwellSeconds,
    Guard,
    Mark,
    Plan,
    ReadBlanker,
    SizePx,
    Stash,
    insert_detectors,
)
from .engine import Recipe

#: The Panther, as the detector table declares it: the two segmented
#: detectors, never HAADF's one ``Single`` segment.
_PANTHER = ("BF-S", "DF-S")


def _panther_geometry() -> tuple[DetectorGeometry, ...]:
    return tuple(g for g in ACEM_DETECTORS if g.name in _PANTHER)


def _segment_names(geometry: tuple[DetectorGeometry, ...]) -> tuple[str, ...]:
    return tuple(name for table in geometry for name in table.segment_names())


def _by_name(names: tuple[str, ...], frames: list[Frame]) -> dict[str, np.ndarray]:
    """Pixels by the name they were ASKED for: ``Acquire`` keeps the request's order."""
    return {name: frame.data for name, frame in zip(names, frames, strict=True)}


class Idpc(Recipe):
    """iDPC from the Panther: one scan through all sixteen segments, integrated."""

    name: ClassVar[str] = "idpc"
    title: ClassVar[str] = "iDPC (Panther segments)"
    category: ClassVar[str] = "acquire"
    summary: ClassVar[str] = (
        "Scan once through all sixteen Panther segments, subtract a dark frame, "
        "and integrate the chosen ring into an iDPC image."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        size_px: SizePx = 256
        dwell_time_s: DwellSeconds = 2e-6
        #: Which rings are integrated. ``DF-S`` is both of DF-S's rings as
        #: one quadrant detector, the same choice as Velox's "DPC DF". Its
        #: band in the detector table, 10.13-51.71 mrad at 140 mm, straddles a
        #: 30 mrad disc's edge, so a disc shift moves signal between its
        #: quadrants. ``BF-S`` (0-9.81 mrad) lies wholly inside that disc: it
        #: barely sees a shift and is blind below ``aperture - ring edge`` in
        #: spatial frequency (DESIGN §3.15). A single ring is a choice for the
        #: same reason, and its edges are stand-ins.
        #: ``All`` is all sixteen segments weighted by their sectors'
        #: centroids — the segmented estimate of the whole pattern's centre of
        #: mass. On a real column it is experimental: BF-S and DF-S are two
        #: scans, and the ring split it weighs by is a stand-in.
        ring: RingChoice = "DF-S"
        #: The integration's high-pass corner in cycles across the frame:
        #: 1.0 suppresses only the bowl the 1/k^2 integration would draw, 0
        #: integrates raw.
        high_pass_cycles: float = Field(default=1.0, ge=0.0, le=64.0)
        #: Blank and scan a small frame at the same dwell for each segment's
        #: baseline. Off only when the baseline is known to be zero.
        dark_frame: bool = True
        dark_size_px: SizePx = 64
        #: ``auto`` reads the detector-to-scan angle, the numbering sense and
        #: the sign off this scan; ``manual`` applies the two below as given.
        orientation: Literal["auto", "manual"] = "auto"
        rotation_rad: float = Field(
            default=0.0,
            ge=-math.pi,
            le=math.pi,
            json_schema_extra={"unit": "rad", "scale": "deg"},
        )
        flip: bool = False

    def acquisition_budget(self, params: BaseModel) -> int | None:
        assert isinstance(params, Idpc.Params)
        return 2 if params.dark_frame else 1

    def plan(self, params: Idpc.Params) -> Plan[dict[str, Any]]:
        geometry = _panther_geometry()
        names = _segment_names(geometry)
        steps = 3 if params.dark_frame else 2

        # Both Panther detectors in for the whole run, once: left to the
        # acquisition, the column inserts a retracted detector per call and
        # the adapter pulls it out again, so the dark and the lit scan would
        # pay the move twice. The engine's snapshot puts them back.
        detectors_found = yield from insert_detectors(_PANTHER)
        was_blanked = yield ReadBlanker()
        dark: list[Frame] | None = None
        if params.dark_frame:
            yield Mark(label="dark reference, beam blanked", index=1, total=steps)
            if not was_blanked:
                yield Blank(blanked=True)
            dark = yield Acquire(
                settings=ScanSettings(
                    size_px=params.dark_size_px, dwell_time_s=params.dwell_time_s
                ),
                detectors=names,
                purpose="probe",
            )
        if params.dark_frame or was_blanked:
            yield Blank(blanked=False)
        yield Mark(label="scan all sixteen segments", index=steps - 1, total=steps)
        lit = yield Acquire(
            settings=ScanSettings(size_px=params.size_px, dwell_time_s=params.dwell_time_s),
            detectors=names,
            purpose="series",
        )
        if was_blanked:
            yield Blank(blanked=True)

        segments_key = yield Stash(prefix=SEGMENTS_PREFIX, frames=lit)
        dark_key = None
        if dark is not None:
            # Each dark frame names its lit series, so a rebuild — here or on
            # another machine — pairs them without guessing (data/panther.py).
            dark_key = yield Stash(prefix=DARK_PREFIX, frames=mark_dark(dark, segments_key))
        if lit[0].metadata.extra.get("dry_run"):
            # A preview has zeros for pixels: the reduction below would decide
            # the orientation of nothing, and the beam check would refuse it.
            return {
                "segments_key": segments_key,
                "dark_key": dark_key,
                "detectors_found": detectors_found,
            }

        source = source_metadata(list(names), lit, params.ring)
        pixel_size_m = source.pixel_size_m
        high_pass = params.high_pass_cycles * 2.0 * math.pi / (pixel_size_m * params.size_px)
        yield Mark(label=f"integrate iDPC on {params.ring}", index=steps, total=steps)
        reduced: SegmentedDpc = yield Compute(
            label="idpc",
            fn=dpc_from_segments,
            args=(_by_name(names, lit), geometry, params.ring, pixel_size_m),
            kwargs={
                "high_pass_rad_per_m": high_pass,
                "dark": _by_name(names, dark) if dark is not None else None,
                "rotation_rad": params.rotation_rad if params.orientation == "manual" else None,
                "flip": params.flip if params.orientation == "manual" else None,
                "declared_floors": declared_floors(list(names), lit),
            },
        )
        # Refused only when the scan recorded nothing. A mean comparison
        # cannot tell a weak beam from none here: the dark and the lit frames
        # are two scans whose baselines differ by several counts, so a
        # per-pixel bar refuses runs that do carry a lattice. Weak signal is
        # a warning instead (reduction_warnings).
        yield Guard(
            failed=not any(np.any(frame.data) for frame in lit),
            message=(
                f"the Panther's sixteen segments read exact zeros: no beam reached the "
                f"detector, or the scan recorded nothing. Check the column valves and the "
                f"blanker, and that the pattern sits on the Panther. The raw segments are "
                f"saved as {segments_key}."
            ),
        )
        derived = yield Compute(
            label="derived frames",
            fn=derived_frames,
            args=(reduced, source),
            kwargs={
                "ring": params.ring,
                "high_pass_rad_per_m": high_pass,
                "dark_subtracted": dark is not None and not reduced.dark_all_zero,
                "segments_key": segments_key,
                "dark_key": dark_key,
            },
        )
        slug = params.ring.lower().replace("/", "-")
        idpc_key = yield Stash(prefix=f"{IDPC_PREFIX}-{slug}", frames=derived, observe=False)
        return {
            "idpc_key": idpc_key,
            "segments_key": segments_key,
            "dark_key": dark_key,
            "rings": list(reduced.rings),
            "orientation": orientation_record(reduced),
            "scan_rotation_rad": source.scan_rotation_rad,
            "dark_levels": reduced.dark_levels,
            "ring_signal": reduced.ring_signal,
            "beam_signal": reduced.beam_signal,
            "signal_to_dark": finite(reduced.signal_to_dark),
            "baseline_unmeasured": reduced.baseline_unmeasured,
            "warnings": reduction_warnings(reduced, segments_key),
            "high_pass_rad_per_m": high_pass,
            "beam_was_blanked": was_blanked,
            "detectors_found": detectors_found,
        }


__all__ = ["Idpc"]
