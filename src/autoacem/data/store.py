"""Two-tier frame storage: streaming archival HDF5 plus an ephemeral RAM cache.

Archival tier: one HDF5 file per key under ``root/acquisitions``, holding the
whole series in a single chunked, **resizable** dataset (``frames``) with a
parallel variable-length string dataset (``frame_metadata``). Frames are
appended one at a time, so peak memory is one frame no matter how long the
series: stacked in memory, a 256x256 4D-STEM scan would peak at many gigabytes.

Ephemeral tier: an in-RAM OrderedDict with LRU-style eviction of the oldest
keys, for high-churn intermediate data (e.g. autofocus probe frames).

Reads are symmetric with writes: ``read_frames`` streams selected frames and
``read_array`` hands a numpy-style selection straight to HDF5, so a preview
touches only the chunks it needs (a partial read, which an agent interface
needs too).

Datasets are stored uncompressed on purpose: the acquisition path is
latency-sensitive and the platform must not compete with GMS for CPU
(DESIGN §4.1 rule 4).

Layout compatibility: files of an early version store one dataset per
frame (``frame_000``, ``frame_001``, ...). Both layouts are readable; only
the series layout is written.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import h5py
import numpy as np

from ..errors import DataStoreError
from ..events import EventBus
from ..instrument.types import Frame, FrameMetadata
from ..observation.records import FrameRef

logger = logging.getLogger(__name__)

_LEGACY_FRAME_RE = re.compile(r"^frame_(\d+)$")

_FRAMES_DATASET = "frames"
_METADATA_DATASET = "frame_metadata"
_LAYOUT_ATTR = "layout"
_SERIES_LAYOUT = "series/1"
_COMPLETE_ATTR = "complete"
#: Root attributes the store owns. A reader trusts them to say what the file
#: IS — which layout to parse it as, and whether the acquisition finished — so
#: no caller-supplied attribute may carry either name. ``complete`` would
#: self-heal on close; ``layout`` would not, and a file mislabelled there is
#: unreadable by the very code that wrote it.
_RESERVED_ATTRS = frozenset({_LAYOUT_ATTR, _COMPLETE_ATTR})

# One chunk spans whole rows of a single frame, sized near this target so that
# large diffraction frames do not force multi-MB reads for a small preview.
_TARGET_CHUNK_BYTES = 4 << 20

_VLEN_STR = h5py.special_dtype(vlen=str)

# Keys are `<prefix>-<stamp>-<hex6>`; the relocation search below globs by
# key, so anything that is not a plain key is refused before it reaches rglob.
_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _chunk_shape(frame_shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Chunk covering one frame, trimmed in rows to stay near the byte target."""
    if not frame_shape:
        return (1,)
    rows, *rest = frame_shape
    per_row = itemsize * int(np.prod(rest)) if rest else itemsize
    rows_per_chunk = rows if per_row <= 0 else max(1, min(rows, _TARGET_CHUNK_BYTES // per_row))
    return (1, rows_per_chunk, *rest)


@dataclass(frozen=True)
class SeriesInfo:
    """What a series holds, without reading a single pixel."""

    key: str
    count: int
    frame_shape: tuple[int, ...]
    dtype: str
    archival: bool
    complete: bool


def _frame_digest(data: np.ndarray, metadata_json: str) -> bytes:
    """Hash exactly the pixels and canonical metadata accepted by the writer."""
    digest = hashlib.sha256()
    digest.update(b"shape\0")
    digest.update(str(tuple(data.shape)).encode("ascii"))
    digest.update(b"\0dtype\0")
    digest.update(str(data.dtype).encode("ascii"))
    digest.update(b"\0pixels\0")
    digest.update(data.tobytes(order="C"))
    digest.update(b"\0metadata\0")
    digest.update(metadata_json.encode("utf-8"))
    return digest.digest()


class SeriesWriter:
    """Append-only writer for one archival series. Use as a context manager.

    Not thread-safe: a writer belongs to the one executor that opened it
    (the single-owner run scheduler guarantees this for recipes).

    On an exception the partial series is kept and flagged ``complete=False``
    — 40 of 100 tiles is worth more than nothing — so readers can tell a
    finished acquisition from an interrupted one.
    """

    def __init__(
        self, store: DataStore, key: str, path: Path, attrs: Mapping[str, str] | None = None
    ) -> None:
        self._store = store
        self._key = key
        self._path = path
        self._count = 0
        self._frame_shape: tuple[int, ...] | None = None
        self._dtype: np.dtype | None = None
        self._closed = False
        # "x": refuse to clobber if the key somehow already exists on disk.
        self._file = h5py.File(path, "x")
        # Session identity rides in the file itself (DESIGN §3.11): a
        # series found anywhere can say which experiment it belongs to.
        for name, value in (attrs or {}).items():
            self._file.attrs[name] = value
        # The store's own markers go last, so that neither today's caller nor
        # a future reserved name can be shadowed by an attribute passed in.
        # ``open_series`` refuses these keys outright; this ordering is the
        # belt to that pair of braces.
        self._file.attrs[_LAYOUT_ATTR] = _SERIES_LAYOUT
        self._file.attrs[_COMPLETE_ATTR] = False

    # -- properties ---------------------------------------------------------

    @property
    def key(self) -> str:
        """The key this series is stored under; valid before the first append."""
        return self._key

    @property
    def count(self) -> int:
        """Frames appended so far."""
        return self._count

    # -- writing ------------------------------------------------------------

    def _append_archival_frame(self, frame: Frame) -> tuple[int, np.ndarray, str, bytes]:
        """Append one frame and return the exact facts written to the archive."""
        if self._closed:
            raise DataStoreError(f"series {self._key!r} is already closed")
        data = np.asarray(frame.data)
        if self._frame_shape is None:
            self._create_datasets(data)
        elif data.shape != self._frame_shape:
            raise DataStoreError(
                f"series {self._key!r} holds frames of shape {self._frame_shape}; "
                f"frame {self._count} has shape {data.shape}. Store differently "
                "shaped products (e.g. a stitched map) under their own key."
            )
        elif data.dtype != self._dtype:
            raise DataStoreError(
                f"series {self._key!r} holds {self._dtype} frames; "
                f"frame {self._count} is {data.dtype}"
            )

        index = self._count
        metadata_json = frame.metadata.model_dump_json()
        frame_digest = _frame_digest(data, metadata_json)
        frames = self._file[_FRAMES_DATASET]
        metadata = self._file[_METADATA_DATASET]
        frames.resize(index + 1, axis=0)
        metadata.resize(index + 1, axis=0)
        frames[index] = data
        metadata[index] = metadata_json
        self._count = index + 1
        return index, data, metadata_json, frame_digest

    def _create_datasets(self, first: np.ndarray) -> None:
        self._frame_shape = first.shape
        self._dtype = first.dtype
        self._file.create_dataset(
            _FRAMES_DATASET,
            shape=(0, *first.shape),
            maxshape=(None, *first.shape),
            chunks=_chunk_shape(first.shape, first.dtype.itemsize),
            dtype=first.dtype,
        )
        self._file.create_dataset(
            _METADATA_DATASET,
            shape=(0,),
            maxshape=(None,),
            chunks=(64,),
            dtype=_VLEN_STR,
        )

    # -- lifecycle ----------------------------------------------------------

    def close(self, *, complete: bool = True) -> None:
        """Flush and close. Idempotent; emits ``data.stored`` exactly once."""
        if self._closed:
            return
        self._closed = True
        try:
            self._file.attrs[_COMPLETE_ATTR] = complete
        finally:
            self._file.close()
        self._store._emit_stored(self._key, self._count, archival=True, complete=complete)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close(complete=exc_type is None)


def _bind_archival_receipt_protocol() -> None:
    """Bind a process-local signer and verifier to the real append boundary."""
    signing_key = secrets.token_bytes(32)

    class _ArchivalAppendReceipt:
        """Opaque signed facts from one successful archival append."""

        __slots__ = ("__frame_digest", "__frame_identity", "__frame_ref", "__signature")

        def __new__(cls, *args: object, **kwargs: object):
            raise TypeError("archival receipts are created only by SeriesWriter.append")

        @property
        def frame_ref(self) -> FrameRef:
            """Expose the public reference for read-only caller compatibility."""
            return self.__frame_ref

        @property
        def key(self) -> str:
            return self.frame_ref.key

        @property
        def index(self) -> int:
            return self.frame_ref.index

        @property
        def archival(self) -> bool:
            return self.frame_ref.archival

        @property
        def shape(self) -> tuple[int, ...]:
            return self.frame_ref.shape

        @property
        def dtype(self) -> str:
            return self.frame_ref.dtype

    def payload(
        frame_ref: FrameRef,
        frame_digest: bytes,
        frame_identity: int,
        receipt_identity: int,
    ) -> bytes:
        """Canonical HMAC payload without delimiter ambiguity."""
        parts = (
            frame_ref.model_dump_json().encode("utf-8"),
            frame_digest,
            str(frame_identity).encode("ascii"),
            str(receipt_identity).encode("ascii"),
        )
        return b"autoacem.archival-receipt/v1\0" + b"".join(
            len(part).to_bytes(8, "big") + part for part in parts
        )

    def sign(
        frame_ref: FrameRef,
        frame_digest: bytes,
        frame_identity: int,
        receipt_identity: int,
    ) -> bytes:
        return hmac.new(
            signing_key,
            payload(frame_ref, frame_digest, frame_identity, receipt_identity),
            hashlib.sha256,
        ).digest()

    def append(
        writer: SeriesWriter,
        frame: Frame,
        *,
        return_receipt: bool = False,
    ) -> object | None:
        index, data, _metadata_json, frame_digest = writer._append_archival_frame(frame)
        if not return_receipt:
            return None

        receipt = object.__new__(_ArchivalAppendReceipt)
        frame_ref = FrameRef(
            key=writer.key,
            index=index,
            archival=True,
            shape=tuple(data.shape),
            dtype=str(data.dtype),
        )
        frame_identity = id(frame)
        receipt_identity = id(receipt)
        signature = sign(frame_ref, frame_digest, frame_identity, receipt_identity)
        object.__setattr__(receipt, "_ArchivalAppendReceipt__frame_ref", frame_ref)
        object.__setattr__(receipt, "_ArchivalAppendReceipt__frame_identity", frame_identity)
        object.__setattr__(receipt, "_ArchivalAppendReceipt__frame_digest", frame_digest)
        object.__setattr__(receipt, "_ArchivalAppendReceipt__signature", signature)
        return receipt

    def verify(receipt: object, frame: Frame) -> FrameRef | None:
        """Verify a signed append receipt without trusting receipt callbacks."""
        if type(receipt) is not _ArchivalAppendReceipt:
            return None
        try:
            frame_ref = object.__getattribute__(receipt, "_ArchivalAppendReceipt__frame_ref")
            frame_identity = object.__getattribute__(
                receipt, "_ArchivalAppendReceipt__frame_identity"
            )
            frame_digest = object.__getattribute__(receipt, "_ArchivalAppendReceipt__frame_digest")
            signature = object.__getattribute__(receipt, "_ArchivalAppendReceipt__signature")
        except AttributeError:
            return None
        if (
            not isinstance(frame_ref, FrameRef)
            or not isinstance(frame_identity, int)
            or not isinstance(frame_digest, bytes)
            or not isinstance(signature, bytes)
            or frame_identity != id(frame)
        ):
            return None
        actual_digest = _frame_digest(np.asarray(frame.data), frame.metadata.model_dump_json())
        if not hmac.compare_digest(frame_digest, actual_digest):
            return None
        expected_signature = sign(frame_ref, frame_digest, frame_identity, id(receipt))
        if not hmac.compare_digest(signature, expected_signature):
            return None
        return frame_ref

    # Bind after the class exists so the signing key and hidden receipt type
    # remain closure-captured by the sole post-append path, rather than becoming
    # a module-level signer or arbitrary-reference receipt factory.
    SeriesWriter.append = append
    SeriesWriter._verify_archival_append_receipt = staticmethod(verify)


_bind_archival_receipt_protocol()
del _bind_archival_receipt_protocol


class DataStore:
    """Key-addressed store for series of acquired frames."""

    def __init__(
        self,
        root: Path,
        events: EventBus | None = None,
        ephemeral_capacity: int = 64,
        attrs: Mapping[str, str] | None = None,
    ) -> None:
        self._root = Path(root)
        self._events = events
        self._ephemeral_capacity = ephemeral_capacity
        self._attrs = {str(k): str(v) for k, v in (attrs or {}).items()}
        self._ephemeral: OrderedDict[str, list[Frame]] = OrderedDict()
        self._relocated: dict[str, Path] = {}
        self._searched: set[str] = set()
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        """Where this store's files live — the folder a disk check asks about."""
        return self._root

    # -- internals ----------------------------------------------------------

    @property
    def _acquisitions_dir(self) -> Path:
        return self._root / "acquisitions"

    def _archival_path(self, key: str) -> Path:
        return self._acquisitions_dir / f"{key}.h5"

    def _locate(self, key: str) -> Path | None:
        """Where a key's series file is: the canonical path, else a bounded search.

        Identity lives in the filename, not the location: a file moved
        elsewhere under the root (someone tidying inside the hidden tree) is
        still that key. One ``rglob`` per miss, cached; the notice names both
        paths so the move is visible rather than silently healed. A key
        whose search turned up nothing is never searched again in this
        process — layout restore probes evicted ephemeral keys, so a miss
        must cost one rglob per key, not one per read.

        ``DataStore`` is shared, not single-owner (``service.py`` hands one
        instance to both FastAPI's request threads and a daemon worker
        thread), so ``_relocated``/``_searched`` are only ever read or
        written under ``self._lock``, same as ``_ephemeral`` elsewhere in
        this class. The walk itself runs outside the lock — a key searched
        concurrently by two threads may rglob twice, which is cheap and
        harmless, but the class's shared caches must never be touched
        unlocked. ``self._lock`` is non-reentrant: callers must not already
        hold it when they reach here (``exists`` and ``_ephemeral_frames``
        release it first).
        """
        path = self._archival_path(key)
        if path.is_file():
            return path
        with self._lock:
            cached = self._relocated.get(key)
            already_searched = key in self._searched
        if cached is not None and cached.is_file():
            return cached
        if already_searched:
            return None
        if not _KEY_RE.match(key) or not self._root.is_dir():
            return None
        found_path = next(
            (found for found in self._root.rglob(f"{key}.h5") if found.is_file()), None
        )
        if found_path is not None:
            logger.warning(
                "datastore: series %s found at %s (expected %s)", key, found_path, path
            )
            with self._lock:
                self._relocated[key] = found_path
            return found_path
        with self._lock:
            self._searched.add(key)
        return None

    def series_path(self, key: str) -> Path | None:
        """The file an archival series lives in, or ``None`` (ephemeral or unknown)."""
        return self._locate(key)

    def file_attrs(self, key: str) -> dict[str, str]:
        """String root attributes of an archival series file (session stamps, layout)."""
        path = self._locate(key)
        if path is None:
            raise KeyError(f"no frames stored under key: {key}")
        with h5py.File(path, "r") as fh:
            return {
                name: _as_text(value)
                for name, value in fh.attrs.items()
                if isinstance(value, (str, bytes))
            }

    def _new_key(self, key_prefix: str) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        while True:
            key = f"{key_prefix}-{stamp}-{secrets.token_hex(3)}"
            with self._lock:
                in_ephemeral = key in self._ephemeral
            if not in_ephemeral and not self._archival_path(key).is_file():
                return key

    def _emit_stored(self, key: str, frames: int, *, archival: bool, complete: bool) -> None:
        if self._events is None:
            return
        self._events.emit(
            source="datastore",
            kind="data.stored",
            payload={
                "key": key,
                "frames": frames,
                "archival": archival,
                "complete": complete,
            },
        )

    def _ephemeral_frames(self, key: str) -> list[Frame] | None:
        with self._lock:
            held = self._ephemeral.get(key)
            return list(held) if held is not None else None

    # -- writing ------------------------------------------------------------

    def open_series(
        self, key_prefix: str, *, attrs: Mapping[str, str] | None = None
    ) -> SeriesWriter:
        """Open a streaming archival series; append frames, then close.

        The single archival write path. Peak memory is one frame, so an
        EMPAD-class 4D-STEM series is bounded by its chunk, not its total
        size. The key is available immediately as ``writer.key``.

        ``attrs`` are per-series root attributes merged over the session's
        own — the scan shape of a 4D dataset, say, which the frames cannot
        carry between them and a reader needs before it touches a pixel.
        The store's own markers (:data:`_RESERVED_ATTRS`) are refused rather
        than silently dropped: a caller that thinks it is labelling its
        dataset must not be told it succeeded in relabelling the file.
        """
        self._acquisitions_dir.mkdir(parents=True, exist_ok=True)
        merged = dict(self._attrs)
        if attrs:
            for name, value in attrs.items():
                if str(name) in _RESERVED_ATTRS:
                    raise ValueError(
                        f"attribute {str(name)!r} is reserved by the store; "
                        f"reserved names are {sorted(_RESERVED_ATTRS)}"
                    )
                merged[str(name)] = str(value)
        key = self._new_key(key_prefix)
        return SeriesWriter(self, key, self._archival_path(key), attrs=merged)

    def put_frames(self, key_prefix: str, frames: list[Frame], *, archival: bool = True) -> str:
        """Store an already-materialised list of frames; return its fresh key.

        The convenience path for small sets, implemented on top of
        ``open_series`` so archival writes have one implementation.
        """
        if archival:
            with self.open_series(key_prefix) as writer:
                for frame in frames:
                    writer.append(frame)
                return writer.key
        key = self._new_key(key_prefix)
        with self._lock:
            self._ephemeral[key] = list(frames)
            while len(self._ephemeral) > self._ephemeral_capacity:
                self._ephemeral.popitem(last=False)
        self._emit_stored(key, len(frames), archival=False, complete=True)
        return key

    def put_artifact(self, key_prefix: str, suffix: str, payload: bytes) -> str:
        """Store a non-frame artifact beside the h5 series; return its key.

        The survey-map SVG is the customer: a synthesized render belongs with
        the run's archives, but it is not a frame series, so it lives as a
        key-named sidecar file that frame-key listings never see.
        """
        key = self._new_key(key_prefix)
        self._acquisitions_dir.mkdir(parents=True, exist_ok=True)
        (self._acquisitions_dir / f"{key}.{suffix}").write_bytes(payload)
        return key

    # -- reading ------------------------------------------------------------

    def get_frames(self, key: str) -> list[Frame]:
        """Retrieve every frame under a key. Ephemeral tier is checked first."""
        return self.read_frames(key)

    def read_frames(self, key: str, sel: int | slice | Sequence[int] | None = None) -> list[Frame]:
        """Retrieve selected frames, reading only the chunks they occupy.

        ``sel`` selects along the frame axis: an index, a slice, or a
        sequence of indices. ``None`` (default) means every frame.
        """
        held = self._ephemeral_frames(key)
        if held is not None:
            return [held[i] for i in _resolve_selection(sel, len(held))]

        path = self._locate(key)
        if path is None:
            raise KeyError(f"no frames stored under key: {key}")
        with h5py.File(path, "r") as fh:
            if _FRAMES_DATASET in fh:
                frames = fh[_FRAMES_DATASET]
                metadata = fh[_METADATA_DATASET]
                return [
                    Frame(
                        data=frames[i],
                        metadata=FrameMetadata.model_validate_json(_as_text(metadata[i])),
                    )
                    for i in _resolve_selection(sel, len(frames))
                ]
            legacy = _legacy_frames(fh)
            return [
                Frame(
                    data=fh[name][()],
                    metadata=FrameMetadata.model_validate_json(
                        _as_text(fh[name].attrs["metadata"])
                    ),
                )
                for name in (legacy[i] for i in _resolve_selection(sel, len(legacy)))
            ]

    def read_array(self, key: str, sel: Any = ...) -> np.ndarray:
        """Read a numpy-style selection of the raw ``(n, *frame_shape)`` stack.

        The selection goes straight to HDF5, so a preview
        (``store.read_array(key, np.s_[0, :8, :8])``) reads only the chunks it
        touches instead of the series. This is what lets an agent inspect an
        array it could never hold.
        """
        held = self._ephemeral_frames(key)
        if held is not None:
            return np.asarray([frame.data for frame in held])[sel]

        path = self._locate(key)
        if path is None:
            raise KeyError(f"no frames stored under key: {key}")
        with h5py.File(path, "r") as fh:
            if _FRAMES_DATASET in fh:
                return fh[_FRAMES_DATASET][sel]
            legacy = _legacy_frames(fh)
            return np.asarray([fh[name][()] for name in legacy])[sel]

    def describe_series(self, key: str) -> SeriesInfo:
        """Shape, dtype and frame count of a series, without reading pixels."""
        held = self._ephemeral_frames(key)
        if held is not None:
            first = np.asarray(held[0].data) if held else None
            return SeriesInfo(
                key=key,
                count=len(held),
                frame_shape=tuple(first.shape) if first is not None else (),
                dtype=str(first.dtype) if first is not None else "",
                archival=False,
                complete=True,
            )

        path = self._locate(key)
        if path is None:
            raise KeyError(f"no frames stored under key: {key}")
        with h5py.File(path, "r") as fh:
            complete = bool(fh.attrs.get(_COMPLETE_ATTR, True))
            if _FRAMES_DATASET in fh:
                frames = fh[_FRAMES_DATASET]
                return SeriesInfo(
                    key=key,
                    count=len(frames),
                    frame_shape=tuple(frames.shape[1:]),
                    dtype=str(frames.dtype),
                    archival=True,
                    complete=complete,
                )
            legacy = _legacy_frames(fh)
            first = fh[legacy[0]] if legacy else None
            return SeriesInfo(
                key=key,
                count=len(legacy),
                frame_shape=tuple(first.shape) if first is not None else (),
                dtype=str(first.dtype) if first is not None else "",
                archival=True,
                complete=complete,
            )

    # -- listing ------------------------------------------------------------

    def exists(self, key: str) -> bool:
        with self._lock:
            if key in self._ephemeral:
                return True
        return self._locate(key) is not None

    def list_keys(self, *, archival_only: bool = False) -> list[str]:
        """All archival keys plus ephemeral keys currently held in RAM.

        ``archival_only=True`` lists just the disk tier — the user-facing
        results; ephemeral probe frames (autofocus/stigmate intermediates)
        stay out of galleries and API listings that ask for it.
        """
        keys = set()
        if self._acquisitions_dir.is_dir():
            keys.update(p.stem for p in self._acquisitions_dir.glob("*.h5"))
        if not archival_only:
            with self._lock:
                keys.update(self._ephemeral)
        return sorted(keys)


def _as_text(value: Any) -> str:
    """HDF5 hands back str or bytes depending on how the string was written."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _legacy_frames(fh: h5py.File) -> list[str]:
    """Dataset names of an early one-dataset-per-frame file, in order."""
    found: list[tuple[int, str]] = []
    for name in fh:
        match = _LEGACY_FRAME_RE.match(name)
        if match is not None:
            found.append((int(match.group(1)), name))
    found.sort()
    return [name for _, name in found]


def _resolve_selection(sel: int | slice | Sequence[int] | None, count: int) -> list[int]:
    """Normalise a frame selection to a list of concrete indices."""
    if sel is None:
        return list(range(count))
    if isinstance(sel, slice):
        return list(range(*sel.indices(count)))
    if isinstance(sel, (int, np.integer)):
        index = int(sel)
        resolved = index + count if index < 0 else index
        if not 0 <= resolved < count:
            raise IndexError(f"frame index {index} out of range for {count} frames")
        return [resolved]
    if isinstance(sel, Iterable):
        return [_resolve_selection(int(item), count)[0] for item in sel]
    raise TypeError(f"unsupported frame selection: {sel!r}")


__all__ = ["DataStore", "SeriesInfo", "SeriesWriter"]
