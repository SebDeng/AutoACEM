"""Composite frames assembled from acquired frames.

Composition is a plan-level concern: ``montage`` is reachable as a step, and the step forces
``observe=False`` so a synthesized composite can never be mis-banked as a
genuine (state, image) observation.

Series are archived as multi-frame keys and paged through in the console;
only genuinely composite images earn a baked frame. Today that is the
atlas ``montage`` — one stitched map the console shows first (recipes
archive it as their LAST data key).
"""

from __future__ import annotations

import numpy as np

from ..instrument.types import Frame, FrameMetadata, utc_now


def _composite_metadata(source: FrameMetadata, kind: str, count: int, fov_m: float) -> FrameMetadata:
    return FrameMetadata(
        acquired_at=utc_now(),
        detector=source.detector,
        optical_mode=source.optical_mode,
        field_of_view_m=fov_m,
        pixel_size_m=source.pixel_size_m,
        defocus_m=source.defocus_m,
        dwell_time_s=source.dwell_time_s,
        stage=source.stage,
        is_beam_blanked=source.is_beam_blanked,
        extra={**source.extra, "composite": kind, "frames": count},
    )


def montage(tiles: list[tuple[int, int, Frame]], *, rows: int, cols: int, overlap: float) -> Frame:
    """Paste (row, col, frame) tiles into one map using the exact grid geometry.

    Stage positions are commanded, not measured, so plain pasting is correct
    here; cross-correlation refinement belongs to the analysis plane later.
    """
    if not tiles:
        raise ValueError("montage needs at least one tile")
    size = tiles[0][2].data.shape[0]
    step = max(1, round(size * (1.0 - overlap)))
    height = step * (rows - 1) + size
    width = step * (cols - 1) + size
    canvas = np.zeros((height, width), dtype=tiles[0][2].data.dtype)
    for row, col, frame in tiles:
        y, x = row * step, col * step
        canvas[y : y + size, x : x + size] = frame.data
    source = tiles[0][2].metadata
    fov_m = width * source.pixel_size_m
    return Frame(data=canvas, metadata=_composite_metadata(source, "montage", len(tiles), fov_m))


__all__ = ["montage"]
