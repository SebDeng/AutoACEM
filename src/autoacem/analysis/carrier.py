"""Per-frame carrier classification: what is this 22 µm frame standing on?

The STEM FOV ceiling is ~22.4 µm while a half grid's searchable strip is
~2 x 1 mm, so the lamella survey cannot afford to map — it navigates. The
primitive is this module: one small HAADF frame is classified as VACUUM / BULK /
THIN / EDGE, and an EDGE frame also says which way the metal lies. Geometry —
following the flat edge, predicting post positions from pitch, reading a post's
dot label — belongs to the plans that consume these observations, not here.

Levels are empirical, not assumed: HAADF counts for vacuum and bulk depend on
detector gain/offset (a real detector's dark level is not zero), so
classification is always relative to a :class:`CarrierLevels` estimated from
frames the search itself acquired.

Numpy only, pure functions: these run inside ``Compute`` plan steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

# Normalized-intensity band edges (0 = vacuum level, 1 = bulk level). The thin
# band is wide on purpose: lamella windows (~0.35 on the twin), etched label
# dots (~0.45) and support ridge (~0.72 → bulk band) all have to land on the
# right side of these lines under noise.
_VACUUM_BELOW = 0.15
_BULK_ABOVE = 0.62
# Class-decision fractions.
_BULK_FRAME_MIN = 0.90  # this much bulk → the frame is standing on metal
_VACUUM_FRAME_MIN = 0.95  # this much vacuum → the frame is off the carrier
_EDGE_SIDE_MIN = 0.05  # both classes at least this present → a boundary frame
# Thin decides once it is the majority: a frame on a lamella weld carries a
# bulk minority (the post flank the window is welded to) and no vacuum, and
# must still read THIN — the twin's weld zone caught the earlier
# no-bulk-allowed rule.
_THIN_FRAME_MIN = 0.50
# A levels estimate is trusted when the pixel spread across frames exceeds
# what noise alone produces WITHIN frames. Relative-contrast thresholds are
# the wrong yardstick: a genuine BF-S edge can have only about 5% contrast on
# a baseline of thousands of counts (5x its noise), and a 50%-of-magnitude
# rule never locks on it.
_NOISE_LOCK_FACTOR = 3.0  # span must exceed this multiple of the quietest IQR
# Rotated profiles are sampled in batches so a valid high-resolution scan never
# materializes an entire resampling grid beside its input frame.
_ORIENTED_PROFILE_MAX_CELLS = 65_536


class FrameClass(Enum):
    """What a single survey frame is standing on."""

    VACUUM = "vacuum"
    BULK = "bulk"
    THIN = "thin"
    EDGE = "edge"


@dataclass(frozen=True)
class CarrierLevels:
    """Empirical HAADF levels for this run: what vacuum and bulk read as."""

    vacuum: float
    bulk: float

    def normalize(self, data: np.ndarray) -> np.ndarray:
        span = max(self.bulk - self.vacuum, 1e-12)
        return (np.asarray(data, dtype=np.float64) - self.vacuum) / span


@dataclass(frozen=True)
class FrameObservation:
    """One frame's classification plus the evidence it rests on.

    ``metal_direction`` is set for EDGE frames only: a unit vector from the
    frame center toward the bulk centroid, in scan-frame axes (+x = columns
    rightward, +y = rows downward-in-array = +y in twin world coordinates).
    Converting it to a stage direction assumes scan axes are aligned with
    stage axes — true on the twin; on a real column the scan rotation has to be
    calibrated first.
    """

    klass: FrameClass
    vacuum_fraction: float
    bulk_fraction: float
    thin_fraction: float
    mean: float
    metal_direction: tuple[float, float] | None = None


def estimate_levels(frames: Sequence[np.ndarray]) -> CarrierLevels | None:
    """Levels from the frames seen so far; None until real contrast exists.

    Pixel percentiles, not frame means: a single boundary frame carries both
    populations, and a search that only ever grazes the carrier (edge and
    vacuum frames, no pure-metal stop) still yields true levels. The lock is
    noise-relative and sign-agnostic: the span from the darkest 5th percentile
    to the brightest 95th across frames must exceed a multiple of the
    QUIETEST frame's IQR. The quietest frame is the honest noise witness —
    structure can only inflate an IQR, never deflate it, and a median is
    fooled by a two-frame run whose edge frame dominates it. One population plus
    noise cannot fake the span, and a real low-contrast signal (BF-S at ~5%) is
    not refused for being faint.
    """
    if not frames:
        return None
    lows: list[float] = []
    highs: list[float] = []
    iqrs: list[float] = []
    for data in frames:
        p05, p25, p75, p95 = np.percentile(np.asarray(data, dtype=np.float64), (5, 25, 75, 95))
        lows.append(float(p05))
        highs.append(float(p95))
        iqrs.append(float(p75 - p25))
    vacuum = min(lows)
    bulk = max(highs)
    noise = min(iqrs)
    span = bulk - vacuum
    if span <= 0.0 or span < _NOISE_LOCK_FACTOR * max(noise, 1e-12):
        return None
    return CarrierLevels(vacuum=vacuum, bulk=bulk)


def classify_frame(data: np.ndarray, levels: CarrierLevels) -> FrameObservation:
    """Classify one frame against the run's empirical levels."""
    t = levels.normalize(data)
    vacuum_mask = t < _VACUUM_BELOW
    bulk_mask = t > _BULK_ABOVE
    f_vacuum = float(vacuum_mask.mean())
    f_bulk = float(bulk_mask.mean())
    f_thin = float(1.0 - f_vacuum - f_bulk)
    mean = float(np.asarray(data, dtype=np.float64).mean())

    if f_bulk >= _BULK_FRAME_MIN:
        klass = FrameClass.BULK
    elif f_vacuum >= _VACUUM_FRAME_MIN:
        klass = FrameClass.VACUUM
    elif f_thin >= _THIN_FRAME_MIN:
        klass = FrameClass.THIN
    elif f_bulk >= _EDGE_SIDE_MIN and f_vacuum >= _EDGE_SIDE_MIN:
        klass = FrameClass.EDGE
    elif f_bulk > f_vacuum:
        klass = FrameClass.BULK
    else:
        klass = FrameClass.VACUUM

    direction: tuple[float, float] | None = None
    if klass is FrameClass.EDGE and bulk_mask.any():
        rows, cols = np.nonzero(bulk_mask)
        n_rows, n_cols = bulk_mask.shape
        dy = float(rows.mean()) / max(n_rows - 1, 1) - 0.5
        dx = float(cols.mean()) / max(n_cols - 1, 1) - 0.5
        norm = float(np.hypot(dx, dy))
        if norm > 1e-9:
            direction = (dx / norm, dy / norm)
    return FrameObservation(
        klass=klass,
        vacuum_fraction=f_vacuum,
        bulk_fraction=f_bulk,
        thin_fraction=f_thin,
        mean=mean,
        metal_direction=direction,
    )


def boundary_offset(
    data: np.ndarray, levels: CarrierLevels, *, along: str = "x"
) -> float | None:
    """Where inside a frame the metal/vacuum boundary lies, or None.

    Returned as a fraction of the frame's extent measured from its centre, so
    ``-0.5`` is the leading edge and ``+0.5`` the trailing one; multiply by
    the field of view to get metres and add the frame's stage position.

    Why this exists: knowing *which* stop first saw metal locates a boundary
    only to the stop spacing, and bisecting to sub-FOV still leaves half a
    frame of ambiguity — the frame either contains metal or it does not, and
    a 22.4 um frame is 11 um of doubt either way. The boundary is *inside*
    one of those frames, and the profile across it says where. That matters
    for a post flank specifically, because the flank is what a lamella hangs
    from: a rung that has to revisit one wants it to a micron, not to a
    field of view.

    The profile is averaged along the boundary, which is what makes this
    robust at survey dose: a flank is a straight line hundreds of pixels
    long, so averaging down it beats the per-pixel Poisson noise by that
    square root before any threshold is applied.
    """
    t = levels.normalize(data)
    # Average *along* the boundary to find where it sits across it.
    profile = t.mean(axis=0) if along == "x" else t.mean(axis=1)
    metal = profile > 0.5
    if metal.all() or not metal.any():
        return None  # no boundary in this frame - it is all one thing
    crossings = np.flatnonzero(np.diff(metal.astype(np.int8)) != 0)
    if crossings.size == 0:
        return None
    span = max(profile.size - 1, 1)
    # The crossing nearest the frame centre: a frame straddling one flank has
    # exactly one, and a frame narrow enough to catch two has the near one as
    # the flank it was sent to measure.
    index = int(crossings[np.argmin(np.abs(crossings - span / 2.0))])
    low, high = float(profile[index]), float(profile[index + 1])
    # Linear interpolation onto the half level, guarding a flat pair.
    frac = 0.0 if high == low else (0.5 - low) / (high - low)
    return float((index + frac) / span - 0.5)


def _sample_oriented_profile_chunk(
    image: np.ndarray,
    levels: CarrierLevels,
    positions_chunk: np.ndarray,
    transverse: np.ndarray,
    direction: np.ndarray,
    perpendicular: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one bounded, perpendicular-averaged oriented-profile chunk.

    ``positions_chunk`` has already been limited by
    :data:`_ORIENTED_PROFILE_MAX_CELLS`; its product with ``transverse.size``
    is the two-dimensional interpolation footprint for this call.
    """
    rows, cols = image.shape
    across_grid = positions_chunk[:, None]
    transverse_grid = transverse[None, :]
    x = across_grid * direction[0] + transverse_grid * perpendicular[0]
    y = across_grid * direction[1] + transverse_grid * perpendicular[1]
    supported = (x >= -0.5) & (x <= 0.5) & (y >= -0.5) & (y <= 0.5)

    columns = np.clip((x + 0.5) * (cols - 1), 0.0, cols - 1)
    image_rows = np.clip((y + 0.5) * (rows - 1), 0.0, rows - 1)
    left = np.floor(columns).astype(int)
    right = np.minimum(left + 1, cols - 1)
    top = np.floor(image_rows).astype(int)
    bottom = np.minimum(top + 1, rows - 1)
    column_fraction = columns - left
    row_fraction = image_rows - top
    top_values = image[top, left] * (1.0 - column_fraction) + image[top, right] * (
        column_fraction
    )
    bottom_values = image[bottom, left] * (1.0 - column_fraction) + image[bottom, right] * (
        column_fraction
    )
    samples = top_values * (1.0 - row_fraction) + bottom_values * row_fraction
    samples = (samples - levels.vacuum) / max(levels.bulk - levels.vacuum, 1e-12)
    support_counts = supported.sum(axis=1)
    profile = np.divide(
        np.where(supported, samples, 0.0).sum(axis=1),
        support_counts,
        out=np.full(positions_chunk.size, np.nan, dtype=np.float64),
        where=support_counts > 0,
    )
    return profile, support_counts > 0


def oriented_boundary_offset(
    data: np.ndarray,
    levels: CarrierLevels,
    *,
    across: tuple[float, float],
) -> float | None:
    """Locate a straight boundary along a supplied scan-frame direction.

    ``across`` is a finite, unit vector in image coordinates: x grows with
    columns to the right and y grows with rows downward.  The result is the
    signed crossing position in image/FOV fractions along that direction, so
    multiplying it by the FOV gives the displacement from the frame centre.

    Positive axis directions deliberately delegate to :func:`boundary_offset`,
    preserving its established behavior bit-for-bit; their negative partners
    mirror that result. For every other direction, the image is resampled
    along ``across`` and each profile sample averages its valid points along
    the perpendicular. The function never infers or normalizes a direction:
    callers must provide the scan-to-carrier geometry explicitly.
    """
    try:
        direction = np.asarray(across, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("across must be a finite unit vector") from exc
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise ValueError("across must be a finite unit vector")
    if not np.isclose(float(np.linalg.norm(direction)), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("across must be a finite unit vector")

    # These keep existing axis-aligned callers exactly on the mature code
    # path, including its threshold and interpolation details.
    if np.array_equal(direction, (1.0, 0.0)):
        return boundary_offset(data, levels, along="x")
    if np.array_equal(direction, (0.0, 1.0)):
        return boundary_offset(data, levels, along="y")
    if np.array_equal(direction, (-1.0, 0.0)):
        offset = boundary_offset(data, levels, along="x")
        return None if offset is None else -offset
    if np.array_equal(direction, (0.0, -1.0)):
        offset = boundary_offset(data, levels, along="y")
        return None if offset is None else -offset

    image = np.asarray(data)
    if image.ndim != 2:
        raise ValueError("data must be a two-dimensional image")
    rows, cols = image.shape
    if rows == 0 or cols == 0:
        return None

    # FOV-normalized coordinates keep the returned number in carrier-frame
    # units: an offset of 0.1 is 0.1 FOV along ``across`` regardless of its
    # angle. A regular cross-section grid never substitutes a sparse numeric
    # projection bin for absent image support: each supported sample averages
    # along the perpendicular direction before deciding on a threshold. Work
    # through the grid in bounded batches, rather than materializing a rotated
    # image-sized mesh beside the frame.
    perpendicular = np.array((-direction[1], direction[0]))
    extent = 0.5 * float(np.abs(direction).sum())
    across_samples = max(
        2,
        int(np.ceil(abs(direction[0]) * (cols - 1) + abs(direction[1]) * (rows - 1)))
        + 1,
    )
    perpendicular_samples = max(
        2,
        int(
            np.ceil(
                abs(perpendicular[0]) * (cols - 1)
                + abs(perpendicular[1]) * (rows - 1)
            )
        )
        + 1,
    )
    positions = np.linspace(-extent, extent, across_samples, dtype=np.float64)
    transverse = np.linspace(-extent, extent, perpendicular_samples, dtype=np.float64)
    profile = np.full(across_samples, np.nan, dtype=np.float64)
    profile_support = np.zeros(across_samples, dtype=bool)
    cross_sections_per_chunk = max(1, _ORIENTED_PROFILE_MAX_CELLS // perpendicular_samples)
    for first in range(0, across_samples, cross_sections_per_chunk):
        last = min(first + cross_sections_per_chunk, across_samples)
        chunk_profile, chunk_support = _sample_oriented_profile_chunk(
            image,
            levels,
            positions[first:last],
            transverse,
            direction,
            perpendicular,
        )
        profile[first:last] = chunk_profile
        profile_support[first:last] = chunk_support
    positions = positions[profile_support]
    profile = profile[profile_support]
    if profile.size < 2:
        return None

    metal = profile > 0.5
    valid_pair = np.isfinite(profile[:-1]) & np.isfinite(profile[1:])
    crossings = np.flatnonzero(valid_pair & (metal[:-1] != metal[1:]))
    if crossings.size == 0:
        return None

    low = profile[crossings]
    high = profile[crossings + 1]
    fractions = (0.5 - low) / (high - low)
    locations = positions[crossings] + fractions * (positions[crossings + 1] - positions[crossings])
    return float(locations[np.argmin(np.abs(locations))])


@dataclass(frozen=True)
class FlankBump:
    """A stretch of a flank that steps outward — a lamella-shaped excursion.

    Rows are frame rows; ``along_fraction`` and ``reach_fraction`` are
    fractions of the frame's extent, so the caller multiplies by the field of
    view to get metres.
    """

    first_row: int
    last_row: int
    along_fraction: float  # how much of the frame the bump spans, along the flank
    reach_fraction: float  # how far it steps out from the flank, at its furthest
    # How abruptly the silhouette turns out of the flank and back into it,
    # in rows. A lift-out is a cut slab: its corners are square, so the
    # contour steps out within a row or two. Anything that eases out over
    # many rows is a taper, a burr or a contamination blob, not a lamella.
    rise_rows: int
    fall_rows: int

    @property
    def squareness(self) -> float:
        """Bump length divided by the rows its two corners take, roughly.

        Large means square corners on a long bump - a cut slab. Near 1 means
        the "bump" is all ramp and no top.
        """
        corners = max(self.rise_rows + self.fall_rows, 1)
        return (self.last_row - self.first_row + 1) / corners


def flank_contour(
    data: np.ndarray,
    levels: CarrierLevels,
    *,
    along: str = "y",
    level: float = 0.5,
) -> np.ndarray:
    """The boundary's position in every row — the silhouette, not its average.

    Returns one offset per row (or column), as a fraction of the frame from
    its centre, ``nan`` where that row has no boundary in it at all.

    This is the primitive that :func:`boundary_offset` deliberately is not.
    Averaging along a boundary is right when the boundary is straight and the
    question is *where*; it is exactly wrong when the question is *is there a
    feature on it*, because a feature small enough to matter gets divided by
    the frame. A lamella is 2-5 um along a flank: in a
    22.4 um frame that is a tenth of the rows, so a 10 um step out survives
    averaging as barely a micron — while in the contour it is a run of half a
    dozen rows displaced by nearly half the frame, which is not a threshold
    question at all.

    The frame carries its own reference, which is what makes this robust
    without calibration: the straight part of the flank in the same frame is
    the baseline the bump is measured against.

    ``level`` is which contour to trace, and it is not a tuning knob - it
    picks the question. At :data:`_VACUUM_BELOW` the contour is the outline
    of *anything present*, window included; at :data:`_BULK_ABOVE` it is the
    outline of *bulk metal only*. Measured on the twin, a window sits at 0.26
    of the vacuum-to-bulk span, so the halfway default traces straight past a
    lamella as though it were vacuum.
    """
    t = levels.normalize(data)
    if along == "x":
        t = t.T
    metal = t > level
    rows, cols = metal.shape
    span = max(cols - 1, 1)
    out = np.full(rows, np.nan)
    centre = span / 2.0
    for row in range(rows):
        line = metal[row]
        if line.all() or not line.any():
            continue
        crossings = np.flatnonzero(np.diff(line.astype(np.int8)) != 0)
        if crossings.size == 0:
            continue
        index = int(crossings[np.argmin(np.abs(crossings - centre))])
        low, high = float(t[row, index]), float(t[row, index + 1])
        frac = 0.0 if high == low else (level - low) / (high - low)
        out[row] = (index + frac) / span - 0.5
    return out


def thin_ledge(
    data: np.ndarray, levels: CarrierLevels, *, outward: float, along: str = "y"
) -> np.ndarray:
    """Per-row width of material that is present but is not bulk.

    The single-frame discriminator for a lamella, and the reason two contours
    beat one. Trace the outline of everything present and the outline of bulk
    metal alone: on a bare flank they lie on top of each other, and where a
    window hangs off the flank the first steps out and the second does not.
    The gap between them *is* the window, measured in fractions of the frame.

    A burr of bulk metal on the same flank moves both contours together and
    leaves no gap, so this separates "something sticks out" from "something
    THIN sticks out" without a second detector or a second frame. HAADF still
    confirms it far more strongly; this is what makes the
    DF-S frame the survey already has worth reading first.
    """
    outer = flank_contour(data, levels, along=along, level=_VACUUM_BELOW)
    bulk = flank_contour(data, levels, along=along, level=_BULK_ABOVE)
    return (outer - bulk) * outward


def _corner_rows(
    displaced: np.ndarray, edge_row: int, direction: int, peak: float
) -> int:
    """Rows the contour takes to cross most of the step at one bump edge.

    Counted outward from the bump into the flank beside it: a square corner
    is over in a row or two, a taper takes many. Measured against the bump's
    own peak so it needs no absolute scale.
    """
    if peak <= 0:
        return 0
    low, high = 0.1 * peak, 0.9 * peak
    rows = 0
    index = edge_row
    while 0 <= index < len(displaced) and rows < len(displaced):
        value = displaced[index]
        if not np.isfinite(value) or value <= low:
            break
        if value >= high:
            # Still on the top of the bump: the corner has not started.
            index += direction
            rows = 0
            continue
        rows += 1
        index += direction
    return rows


def outboard_brightness(
    frame: np.ndarray,
    bulk_contour: np.ndarray,
    *,
    outward: float,
    first_row: int | None = None,
    last_row: int | None = None,
) -> float:
    """Mean signal in the strip outboard of the bulk silhouette.

    The region past the post's own metal: vacuum on a bare flank, window
    where one hangs. Restricting it to a bump's rows and comparing against
    the rest of the frame is what turns "something sticks out" into "and it
    is thin", because on a thin-sensitive detector the two regions differ by
    an order of magnitude while both are in the same frame at the same dose.

    Returns 0.0 when the strip is empty — a flank filling the frame, or a
    bulk contour that could not be traced.
    """
    rows, cols = frame.shape
    span = max(cols - 1, 1)
    lo = 0 if first_row is None else max(0, first_row)
    hi = rows - 1 if last_row is None else min(rows - 1, last_row)
    values: list[float] = []
    for row in range(lo, hi + 1):
        edge = bulk_contour[row]
        if not np.isfinite(edge):
            continue
        column = (edge + 0.5) * span
        strip = frame[row, int(np.ceil(column)) :] if outward > 0 else (
            frame[row, : int(np.floor(column)) + 1]
        )
        if strip.size:
            values.append(float(strip.mean()))
    return float(np.mean(values)) if values else 0.0


def ledge_brightness(
    frame: np.ndarray,
    outer_contour: np.ndarray,
    bulk_contour: np.ndarray,
    *,
    outward: float,
    first_row: int | None = None,
    last_row: int | None = None,
) -> float:
    """Mean signal between the bulk silhouette and the outline of everything.

    :func:`outboard_brightness` averages from the bulk contour to the frame
    edge, so its answer mixes the window with however much vacuum the frame
    happens to hold beyond it — a mixture that changes with seating angle,
    because a tilted window covers a different share of each row's strip.
    This reads the frame's own answer to "where does thin material stand":
    the ledge between the two contours, row by row. Both contours tilt with
    the mount together, so the measure does not.

    Rows where the contours coincide (a bare flank) or cannot be traced
    contribute nothing; returns 0.0 when no row has a ledge at all.
    """
    rows, cols = frame.shape
    span = max(cols - 1, 1)
    lo = 0 if first_row is None else max(0, first_row)
    hi = rows - 1 if last_row is None else min(rows - 1, last_row)
    values: list[float] = []
    for row in range(lo, hi + 1):
        outer = outer_contour[row]
        bulk = bulk_contour[row]
        if not (np.isfinite(outer) and np.isfinite(bulk)):
            continue
        bulk_column = (bulk + 0.5) * span
        outer_column = (outer + 0.5) * span
        if outward > 0:
            start, stop = int(np.ceil(bulk_column)), int(np.floor(outer_column)) + 1
        else:
            start, stop = int(np.ceil(outer_column)), int(np.floor(bulk_column)) + 1
        strip = frame[row, max(start, 0) : max(stop, 0)]
        if strip.size:
            values.append(float(strip.mean()))
    return float(np.mean(values)) if values else 0.0


def find_flank_bumps(
    contour: np.ndarray,
    *,
    outward: float = 1.0,
    min_reach_fraction: float = 0.06,
    min_rows: int = 3,
) -> list[FlankBump]:
    """Runs of rows where the contour steps outward from its own baseline.

    ``outward`` is +1 when vacuum lies at increasing coordinate and -1 when
    it lies the other way, so the search only ever accepts excursions in the
    direction a cantilever could physically stick out.

    Contiguity is the noise rejection: a single displaced row is a bad pixel
    or a shot-noise crossing, while a lamella is unbroken for as many rows as
    it is microns tall. The baseline is a robust line (Theil–Sen), not a
    constant: a seated carrier tilts every flank in the frame, and at 13°
    the drift across a frame is four times the bump threshold. The straight
    part of the flank sets its own slope and offset — even when a bump
    occupies a fifth of the frame — so a bump is an excursion from the
    flank's line, never from an axis the mount does not respect.
    """
    finite = np.isfinite(contour)
    if finite.sum() < max(min_rows * 2, 4):
        return []
    rows_finite = np.flatnonzero(finite)
    values = contour[rows_finite]
    first, second = np.triu_indices(len(rows_finite), k=1)
    slopes = (values[second] - values[first]) / (rows_finite[second] - rows_finite[first])
    slope = float(np.median(slopes))
    intercept = float(np.median(values - slope * rows_finite))
    baseline = slope * np.arange(len(contour)) + intercept
    displaced = (contour - baseline) * outward
    hit = finite & (displaced > min_reach_fraction)

    bumps: list[FlankBump] = []
    start: int | None = None
    for row in range(len(contour) + 1):
        on = bool(hit[row]) if row < len(contour) else False
        if on and start is None:
            start = row
        elif not on and start is not None:
            if row - start >= min_rows:
                segment = displaced[start:row]
                peak = float(np.nanmax(segment))
                bumps.append(
                    FlankBump(
                        first_row=start,
                        last_row=row - 1,
                        along_fraction=(row - start) / len(contour),
                        reach_fraction=peak,
                        rise_rows=_corner_rows(displaced, start, -1, peak),
                        fall_rows=_corner_rows(displaced, row - 1, +1, peak),
                    )
                )
            start = None
    return bumps


__all__ = [
    "CarrierLevels",
    "FlankBump",
    "FrameClass",
    "FrameObservation",
    "boundary_offset",
    "classify_frame",
    "estimate_levels",
    "find_flank_bumps",
    "flank_contour",
    "ledge_brightness",
    "oriented_boundary_offset",
    "outboard_brightness",
    "thin_ledge",
]
