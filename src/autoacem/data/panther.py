"""The Panther's sixteen segments as stored data: find them, rebuild iDPC, export.

The ``idpc`` workflow stores what the column gave — the sixteen raw segment
frames, and the dark frames beside them — and reconstructs once, at the run
(DESIGN §3.22). This module is everything after: the same reconstruction
again, from the store, with another ring, high-pass corner or orientation —
through the console's *Reconstruct iDPC…* verb, or wherever the session folder
is carried through ``autoacem idpc`` — and an ``.npz`` export that holds the raw segments
with their metadata, for a pipeline that is not this one. Qt-free: the console and the CLI
are two doors onto it.

The raw segments are the record. A reconstruction is derived and can always be
made again; which is why the workflow stores the segments before it reduces,
and why the store is never the only place a reduction's settings live — every
derived frame carries them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..analysis.dpc import ALL_RINGS, SegmentedDpc, dpc_from_segments
from ..config import ACEM_DETECTORS, DetectorGeometry
from ..instrument.types import Frame, FrameMetadata
from .store import DataStore

SEGMENTS_PREFIX = "panther-segments"
DARK_PREFIX = "panther-dark"
IDPC_PREFIX = "idpc"

#: The ring choices a reduction offers; ``All`` is every Panther segment as one
#: centre-of-mass estimate (DESIGN §3.22).
RingChoice = Literal["BF-S", "BF-S/Inner", "BF-S/Outer", "DF-S", "DF-S/Inner", "DF-S/Outer", "All"]

#: How far before a segment scan an unlinked dark scan may sit and still be
#: taken for its own. Only sets stored before the link existed need it: the
#: workflow's dark scan runs seconds before its lit one.
_DARK_WINDOW_S = 120.0


class ReductionParams(BaseModel):
    """What a reconstruction of stored segments may choose, in SI."""

    #: DF-S by default, as the ``idpc`` workflow: the measured detector that
    #: straddles the disc edge (``recipes/idpc.py`` says why).
    ring: RingChoice = "DF-S"
    #: The integration's high-pass corner in cycles across the frame.
    high_pass_cycles: float = Field(default=1.0, ge=0.0, le=64.0)
    #: ``auto`` reads the angle, sense and sign off the data; ``manual`` applies
    #: the two below as given.
    orientation: Literal["auto", "manual"] = "auto"
    rotation_rad: float = Field(
        default=0.0, ge=-math.pi, le=math.pi, json_schema_extra={"unit": "rad", "scale": "deg"}
    )
    flip: bool = False


def is_segments_key(key: str) -> bool:
    return key.startswith(SEGMENTS_PREFIX + "-")


def finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def orientation_record(reduced: SegmentedDpc) -> dict[str, Any]:
    """The orientation as plain values, an infinite significance stored as None."""
    return {
        key: finite(value) if isinstance(value, float) else value
        for key, value in reduced.orientation.record().items()
    }


#: Under this many dark-frame spreads a PIXEL, a reduction warns that the
#: images may show little in real space — and still makes them. Three is the
#: usual bar for "not noise", but a low ratio does not mean there is no
#: lattice, so it is a warning and not a refusal.
LOW_SIGNAL_TO_DARK = 3.0


def reduction_warnings(reduced: SegmentedDpc, segments_key: str | None = None) -> list[str]:
    """What a reader of these images must know before trusting them, as sentences."""
    where = f" The raw segments are {segments_key}." if segments_key else ""
    out: list[str] = []
    if reduced.baseline_unmeasured:
        out.append(
            "The dark frames read exact zeros while every lit segment sits above zero, so "
            "the electronic baseline was not measured and none was subtracted: the DPC field "
            "is shrunk by it, and signal_to_dark is unset. Rebuild with a dark series from "
            "the same session (autoacem idpc --dark), or re-acquire." + where
        )
    if reduced.signal_to_dark is not None and reduced.signal_to_dark < LOW_SIGNAL_TO_DARK:
        out.append(
            f"Low signal: the lit segments read {reduced.signal_to_dark:.1f} dark-frame "
            "spreads a pixel above their dark level. The images may show little in real "
            "space while the lattice still shows in their power spectrum; more current at a "
            "shorter dwell buys more per pixel than a longer dwell at the same dose." + where
        )
    return out


def source_metadata(names: list[str], frames: list[Frame], ring: str) -> FrameMetadata:
    """The frame whose metadata the images carry: the first segment the reduction reads."""
    prefix = "BF-S" if ring == ALL_RINGS else ring
    return next(
        frame.metadata for name, frame in zip(names, frames, strict=True) if name.startswith(prefix)
    )


def declared_floors(names: list[str], frames: list[Frame]) -> dict[str, float]:
    """The readout floor each segment's source says it added, by segment name.

    The twin stamps it on every segment frame
    (``extra["segment"]["readout_floor_counts"]``). A frame that declares
    none — the column's, through AutoScript — is left out, and the reduction
    guesses that segment's floor from its pixels (``dpc_from_segments``).
    """
    floors: dict[str, float] = {}
    for name, frame in zip(names, frames, strict=True):
        segment = frame.metadata.extra.get("segment")
        if isinstance(segment, dict) and "readout_floor_counts" in segment:
            floors[name] = float(segment["readout_floor_counts"])
    return floors


def mark_dark(frames: list[Frame], segments_key: str) -> list[Frame]:
    """The dark frames, each naming the lit series it belongs to."""
    return [
        Frame(
            data=frame.data,
            metadata=frame.metadata.model_copy(
                update={"extra": {**frame.metadata.extra, "segments_key": segments_key}}
            ),
        )
        for frame in frames
    ]


def derived_frames(
    reduced: SegmentedDpc,
    source: FrameMetadata,
    *,
    ring: str,
    high_pass_rad_per_m: float,
    dark_subtracted: bool,
    segments_key: str | None = None,
    dark_key: str | None = None,
    rebuilt: bool = False,
) -> list[Frame]:
    """The reduction as float32 frames that carry how they were made.

    The metadata is the lit scan's own — where the column was is where these
    pixels came from — with the detector renamed to what the image IS and the
    per-segment record the twin adds replaced by the reduction's: rings,
    orientation with its errors, corner, whether the dark came out, and the
    keys of the raw series it was made from.
    """
    record = {
        "derived": "idpc",
        "rings": list(reduced.rings),
        "orientation": orientation_record(reduced),
        "high_pass_rad_per_m": high_pass_rad_per_m,
        "dark_subtracted": dark_subtracted,
        "segments_key": segments_key,
        "dark_key": dark_key,
        "rebuilt": rebuilt,
    }
    base = {
        k: v for k, v in source.extra.items() if k not in ("segment", "segments_summed", "dark_key")
    }
    images: list[tuple[str, np.ndarray]] = [
        (f"iDPC {ring}", reduced.idpc),
        (f"dDPC {ring}", reduced.ddpc),
        (f"DPC-x {ring}", reduced.dpc_x),
        (f"DPC-y {ring}", reduced.dpc_y),
    ]
    images += [(f"{name} sum", image) for name, image in reduced.ring_sums.items()]
    return [
        Frame(
            data=np.asarray(image, dtype=np.float32),
            metadata=source.model_copy(
                update={
                    "detector": name,
                    "collection_angles_rad": None,
                    "extra": {**base, **record, "image": name},
                }
            ),
        )
        for name, image in images
    ]


def segment_keys(store: DataStore) -> list[str]:
    """Every stored segment series, oldest first (the keys carry their time)."""
    return sorted(k for k in store.list_keys() if is_segments_key(k))


def find_dark(store: DataStore, segments_key: str) -> tuple[str | None, str]:
    """``(dark key, how it was found)``: ``recorded``, ``by time`` or ``none``.

    ``recorded`` is the dark series whose frames name these segments — every
    set the workflow stores now. Older sets carry no link, so
    the nearest dark scan acquired up to two minutes BEFORE the segments is
    taken, and said to be a guess.
    """
    darks = sorted(k for k in store.list_keys() if k.startswith(DARK_PREFIX + "-"))
    firsts = {key: store.read_frames(key, 0)[0].metadata for key in darks}
    for key, meta in firsts.items():
        if meta.extra.get("segments_key") == segments_key:
            return key, "recorded"
    lit_at = store.read_frames(segments_key, 0)[0].metadata.acquired_at
    best: tuple[str, float] | None = None
    for key, meta in firsts.items():
        if meta.extra.get("segments_key") is not None:
            continue  # recorded for another set
        gap = (lit_at - meta.acquired_at).total_seconds()
        if 0.0 <= gap <= _DARK_WINDOW_S and (best is None or gap < best[1]):
            best = (key, gap)
    return (best[0], "by time") if best is not None else (None, "none")


@dataclass(frozen=True)
class Rebuild:
    """One reconstruction of stored segments, and where it went."""

    segments_key: str
    dark_key: str | None
    #: ``recorded``, ``by time``, ``none`` or ``given``.
    dark_match: str
    reduced: SegmentedDpc
    frames: list[Frame]
    #: The derived series in the store, or ``None`` when it was not saved.
    key: str | None
    high_pass_rad_per_m: float


def rebuild_idpc(
    store: DataStore,
    segments_key: str,
    params: ReductionParams | None = None,
    *,
    dark: str | None | Literal["auto"] = "auto",
    save: bool = True,
    geometries: tuple[DetectorGeometry, ...] = ACEM_DETECTORS,
) -> Rebuild:
    """Reconstruct iDPC from a stored segment series, and store the images beside it.

    ``dark`` is ``"auto"`` (:func:`find_dark`), a dark series' key, or ``None``
    for no dark subtraction. ``geometries`` is the detector table the reduction
    reads — the shipped one by default, which is the point of rebuilding once
    the column's radii and sense are measured.
    """
    params = params or ReductionParams()
    frames = store.read_frames(segments_key)
    names = [frame.metadata.detector for frame in frames]
    lit = {name: frame.data for name, frame in zip(names, frames, strict=True)}
    if dark == "auto":
        dark_key, match = find_dark(store, segments_key)
    elif dark is None:
        dark_key, match = None, "none"
    else:
        dark_key, match = dark, "given"
    dark_frames = None
    if dark_key is not None:
        dark_frames = {f.metadata.detector: f.data for f in store.read_frames(dark_key)}
    source = source_metadata(names, frames, params.ring)
    width = frames[0].data.shape[1]
    high_pass = params.high_pass_cycles * 2.0 * math.pi / (source.pixel_size_m * width)
    manual = params.orientation == "manual"
    reduced = dpc_from_segments(
        lit,
        geometries,
        params.ring,
        source.pixel_size_m,
        high_pass_rad_per_m=high_pass,
        dark=dark_frames,
        rotation_rad=params.rotation_rad if manual else None,
        flip=params.flip if manual else None,
        declared_floors=declared_floors(names, frames),
    )
    derived = derived_frames(
        reduced,
        source,
        ring=params.ring,
        high_pass_rad_per_m=high_pass,
        dark_subtracted=dark_frames is not None and not reduced.dark_all_zero,
        segments_key=segments_key,
        dark_key=dark_key,
        rebuilt=True,
    )
    key = None
    if save:
        slug = params.ring.lower().replace("/", "-")
        key = store.put_frames(f"{IDPC_PREFIX}-{slug}", derived, archival=True)
    return Rebuild(
        segments_key=segments_key,
        dark_key=dark_key,
        dark_match=match,
        reduced=reduced,
        frames=derived,
        key=key,
        high_pass_rad_per_m=high_pass,
    )


def export_npz(store: DataStore, rebuild: Rebuild, path: Path) -> Path:
    """One ``.npz`` that stands on its own: raw segments, darks, images, metadata.

    ``segments`` is the raw ``(16, ny, nx)`` stack in ``segment_names`` order,
    as the column gave it; ``dark`` the dark stack when there was one; the
    images are float64; ``metadata`` is one JSON string holding every raw
    frame's metadata and the reduction's record — enough to rebuild in any
    pipeline without AutoACEM.
    """
    raw = store.read_frames(rebuild.segments_key)
    arrays: dict[str, Any] = {
        "segments": np.stack([f.data for f in raw]),
        "segment_names": np.asarray([f.metadata.detector for f in raw]),
        "idpc": rebuild.reduced.idpc,
        "ddpc": rebuild.reduced.ddpc,
        "dpc_x": rebuild.reduced.dpc_x,
        "dpc_y": rebuild.reduced.dpc_y,
    }
    for name, image in rebuild.reduced.ring_sums.items():
        arrays[f"sum_{name.replace('/', '_').replace('-', '')}"] = image
    dark_meta = None
    if rebuild.dark_key is not None:
        dark = store.read_frames(rebuild.dark_key)
        arrays["dark"] = np.stack([f.data for f in dark])
        dark_meta = [json.loads(f.metadata.model_dump_json()) for f in dark]
    metadata = {
        "segments_key": rebuild.segments_key,
        "dark_key": rebuild.dark_key,
        "dark_match": rebuild.dark_match,
        "rings": list(rebuild.reduced.rings),
        "orientation": orientation_record(rebuild.reduced),
        "high_pass_rad_per_m": rebuild.high_pass_rad_per_m,
        "dark_levels": rebuild.reduced.dark_levels,
        "segments": [json.loads(f.metadata.model_dump_json()) for f in raw],
        "dark": dark_meta,
    }
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    path = Path(path)
    np.savez_compressed(path, **arrays)
    return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")


__all__ = [
    "DARK_PREFIX",
    "IDPC_PREFIX",
    "LOW_SIGNAL_TO_DARK",
    "SEGMENTS_PREFIX",
    "Rebuild",
    "ReductionParams",
    "RingChoice",
    "declared_floors",
    "derived_frames",
    "export_npz",
    "find_dark",
    "finite",
    "is_segments_key",
    "mark_dark",
    "orientation_record",
    "rebuild_idpc",
    "reduction_warnings",
    "segment_keys",
    "source_metadata",
]
