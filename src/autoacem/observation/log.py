"""Append-only JSONL bank of observation records, size-rotated.

Layout under the data root::

    observations/
      observations.jsonl               # live file, rotated at max_bytes
      observations-<stamp>-<seq>.jsonl # rotated banks, never rewritten

Rotation keeps every bank (the archive is the point — DESIGN §4.0 bounds
RAM and the live file, disk history is deliberate); the disk-space watchdog
remains a scheduled item. A bounded in-RAM tail serves "recent" queries
(e.g. the HTTP endpoint) without ever re-reading the files.

Durability rules, in order of importance: a batch handed to ``record`` is
never dropped (rotation refusals — e.g. Windows denying the rename while a
reader holds the live file open — defer the rotation, not the write); a
torn final line from an interrupted append is quarantined by a leading
newline on the next write, so it can cost at most itself; readers skip and
log malformed lines instead of poisoning the bank.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from .records import ObservationRecord

if TYPE_CHECKING:
    from ..data.store import DataStore
    from ..instrument.types import Frame

logger = logging.getLogger(__name__)

_LIVE_NAME = "observations.jsonl"
_DEFAULT_MAX_BYTES = 32 * 1024 * 1024
_DEFAULT_TAIL = 256


def _count_lines(path: Path) -> int:
    """Raw line count (a torn, unterminated final line counts as one)."""
    count = 0
    last = b"\n"
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            count += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        count += 1
    return count


class ObservationLog:
    """Thread-safe writer over the observation bank of one data root."""

    def __init__(
        self,
        root: Path,
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        tail_size: int = _DEFAULT_TAIL,
    ) -> None:
        self._dir = Path(root) / "observations"
        self._path = self._dir / _LIVE_NAME
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._tail: deque[ObservationRecord] = deque(maxlen=tail_size)
        self._total = 0
        # Continue an existing bank across restarts: `total` is a raw line
        # count over every bank (fast — no JSON parsing), and the tail is
        # re-parsed from the newest rotated bank plus the live file only, so
        # startup cost stays bounded by ~2x max_bytes regardless of history.
        if self._dir.is_dir():
            rotated = sorted(self._dir.glob("observations-*.jsonl"))
            live = [self._path] if self._path.is_file() else []
            for path in [*rotated, *live]:
                self._total += _count_lines(path)
            for path in [*rotated[-1:], *live]:
                for record in _iter_file(path):
                    self._tail.append(record)

    @property
    def total(self) -> int:
        """Records banked under the data root (all rotations included)."""
        with self._lock:
            return self._total

    def recent(self, limit: int) -> list[ObservationRecord]:
        """The newest ``limit`` records, oldest first, from the RAM tail."""
        if limit <= 0:
            return []
        with self._lock:
            records = list(self._tail)
        return records[-limit:]

    def record(self, records: Iterable[ObservationRecord]) -> None:
        """Append records to the live file, rotating it at the size cap."""
        batch = list(records)
        if not batch:
            return
        data = "".join(r.model_dump_json() + "\n" for r in batch).encode("utf-8")
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            if self._path.is_file() and self._path.stat().st_size >= self._max_bytes:
                try:
                    self._rotate_locked()
                except OSError:
                    # Windows refuses to rename a file a reader holds open (no
                    # FILE_SHARE_DELETE). Keep appending and retry the
                    # rotation on the next batch — never drop the write.
                    logger.warning("observation bank rotation deferred: live file busy")
            with self._path.open("a+b") as fh:
                fh.seek(0, 2)
                if fh.tell() > 0:
                    # Torn-final-line repair: quarantine any partial line left
                    # by an interrupted append behind its own newline.
                    fh.seek(-1, 2)
                    if fh.read(1) != b"\n":
                        fh.write(b"\n")
                fh.write(data)
            self._tail.extend(batch)
            self._total += len(batch)

    def _rotate_locked(self) -> None:
        # The zero-padded sequence keeps same-second rotations in lexical =
        # chronological order for the reader (a 32 MB bank per rotation makes
        # more than a few per second physically impossible).
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        seq = 0
        while True:
            target = self._dir / f"observations-{stamp}-{seq:03d}.jsonl"
            if not target.exists():
                break
            seq += 1
        self._path.rename(target)


def _iter_file(path: Path) -> Iterator[ObservationRecord]:
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield ObservationRecord.model_validate_json(line)
            except ValidationError:
                # A malformed line must not poison the whole bank for readers.
                logger.warning("skipping malformed observation %s:%d", path, lineno)


def iter_observations(root: Path) -> Iterator[ObservationRecord]:
    """Every banked record under a data root, oldest bank first.

    Rotated banks sort by filename (stamp + sequence = chronological); the
    live file comes last. Banks that appear while iterating (a concurrent
    rotation) are picked up before the live file is read; a rotation in the
    final window merely defers those records to the next call — the on-disk
    bank is never lossy.
    """
    directory = Path(root) / "observations"
    if not directory.is_dir():
        return
    seen: set[str] = set()
    while True:
        fresh = sorted(
            p for p in directory.glob("observations-*.jsonl") if p.name not in seen
        )
        if not fresh:
            break
        for path in fresh:
            seen.add(path.name)
            yield from _iter_file(path)
    live = directory / _LIVE_NAME
    if live.is_file():
        yield from _iter_file(live)


def load_frame(record: ObservationRecord, datastore: DataStore) -> Frame | None:
    """Resolve a record's image side; ``None`` when the frames are gone
    (ephemeral keys evicted from the RAM tier — the state label still counts)."""
    try:
        frames = datastore.get_frames(record.frame.key)
    except KeyError:
        return None
    if not (0 <= record.frame.index < len(frames)):
        return None
    return frames[record.frame.index]


__all__ = ["ObservationLog", "iter_observations", "load_frame"]
