"""The paired-dataset schema: one record per (state, image) observation.

The record deliberately reuses ``FrameMetadata`` as its state label — the
snapshot that already travels with every acquired frame IS the pair label,
so the schema cannot drift from what adapters actually report. The
controls' settings ride in ``state.extra["aberrations"]`` where the backend
provides them (twin, hybrid); on the twin the probe that drew the image, the
corrector's hold included, is the twin's truth (DESIGN §3.42).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ..instrument.types import Frame, FrameMetadata, InstrumentInfo, utc_now

#: Bump when a record's shape changes incompatibly; readers key on it.
SCHEMA_VERSION = 1


class ObservationSource(BaseModel):
    """Where an observation came from.

    ``kind`` currently is always ``"recipe"``; ``"manual"`` (vendor-UI
    operation observed through the takeover seam) and ``"external"`` arrive
    with later planes, so readers must tolerate unknown kinds.

    ``purpose`` is why the frame was acquired — "probe", "series", "witness",
    "reconnaissance", "survey" — carried through from the plan's ``Acquire``.
    Without it a 48-probe tuning walk banks 48 pairs a reader cannot tell
    apart from the one witness frame that concluded it. Optional, so records
    written before it existed still validate.
    """

    model_config = ConfigDict(frozen=True)

    kind: str = "recipe"
    recipe: str | None = None
    purpose: str | None = None


class FrameRef(BaseModel):
    """Pointer to a stored frame; resolve with ``observation.load_frame``.

    ``archival=False`` keys live in the ephemeral RAM tier and may be gone —
    the state label still counts (e.g. for command-response statistics), the
    image side of the pair is then simply absent.
    """

    model_config = ConfigDict(frozen=True)

    key: str
    index: int
    archival: bool
    shape: tuple[int, ...]
    dtype: str


class ObservationSession(BaseModel):
    """The work session a record was banked in (DESIGN §3.11).

    The bank stays central — it is the living twin's training data — so the
    record itself must say whose experiment it came from. ``None`` on records
    banked from the scratch session and on every record written before
    sessions existed.
    """

    model_config = ConfigDict(frozen=True)

    session_id: str
    name: str
    operator: str


class ObservationRecord(BaseModel):
    """One banked (state, image) pair."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = SCHEMA_VERSION
    recorded_at: datetime = Field(default_factory=utc_now)
    instrument: InstrumentInfo
    source: ObservationSource
    state: FrameMetadata
    frame: FrameRef
    session: ObservationSession | None = None


def records_for_frames(
    frames: list[Frame],
    *,
    key: str,
    archival: bool,
    instrument: InstrumentInfo,
    source: ObservationSource,
    start_index: int = 0,
    session: ObservationSession | None = None,
) -> list[ObservationRecord]:
    """One record per stored frame, indices matching the DataStore layout.

    ``start_index`` exists for streamed series, where frames are banked one at
    a time as they arrive: the reference has to name the frame's position in
    the finished file, not its position in this call.
    """
    return [
        ObservationRecord(
            instrument=instrument,
            source=source,
            state=frame.metadata,
            frame=FrameRef(
                key=key,
                index=start_index + index,
                archival=archival,
                shape=tuple(frame.data.shape),
                dtype=str(frame.data.dtype),
            ),
            session=session,
        )
        for index, frame in enumerate(frames)
    ]


__all__ = [
    "SCHEMA_VERSION",
    "FrameRef",
    "ObservationRecord",
    "ObservationSession",
    "ObservationSource",
    "records_for_frames",
]
