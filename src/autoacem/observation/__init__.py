"""The observation plane — passive harvesting of (state, image) pairs.

Every frame a recipe stores is banked as one ``ObservationRecord``: the full
instrument state at acquisition time (the pair label — ``FrameMetadata``,
corrector state included), a reference to the stored frame, and the source
that produced it. The bank is the dataset substrate of the living twin
(DESIGN §3.3): pairs calibrate and train the twin toward this column.

Harvesting is strictly read-only and failure-isolated: it must never
perturb, slow, or fail a run.
"""

from .log import ObservationLog, iter_observations, load_frame
from .records import (
    FrameRef,
    ObservationRecord,
    ObservationSession,
    ObservationSource,
    records_for_frames,
)

__all__ = [
    "FrameRef",
    "ObservationLog",
    "ObservationRecord",
    "ObservationSession",
    "ObservationSource",
    "iter_observations",
    "load_frame",
    "records_for_frames",
]
