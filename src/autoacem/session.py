"""Work sessions: one experiment, one folder, one ``.acem`` door.

A session is the container for one experiment (DESIGN §3.11). The folder may
live anywhere — a network share, a USB drive — and shows exactly one file,
the ``.acem`` manifest that double-clicks into the console. Everything the
platform writes goes under the hidden ``.autoacem/`` tree beside it::

    MySession/
      MySession.acem            the door: identity, the single truth
      .autoacem/acquisitions/   DataStore, one HDF5 file per series
      .autoacem/positions.json  PositionStore, bounded
      .autoacem/engineering/    EngineeringStore, one JSON per atomic-engineering record
      .autoacem/layout.json     console tiling layout
      .autoacem/logs/           this session's event stream, append-only
      .autoacem/figures/

Two standing rules keep a long session fast and movable: nothing that grows with the experiment is
ever rewritten whole (manifest, layout and positions stay O(1); series are one file each;
logs append), and identity lives in the artifacts (every series file carries
the session id in its root attributes; layout and positions reference keys,
never paths), so the folder and the door can be renamed or moved freely.

The scratch session is the site data root with the pre-session layout, used
when no session is chosen — the developer and test-suite contract.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from . import __version__
from .data.store import DataStore
from .engineering import EngineeringStore
from .errors import SessionError
from .events import EventBus, JsonlSink
from .instrument.types import utc_now
from .observation.records import ObservationSession
from .positions import PositionStore

if TYPE_CHECKING:
    from .config import SampleSpec

logger = logging.getLogger(__name__)

DOOR_SUFFIX = ".acem"
INTERNAL_DIR = ".autoacem"
FORMAT = "autoacem-session"
FORMAT_VERSION = 1
LAYOUT_NAME = "layout.json"
LEGACY_LAYOUT_NAME = "session.json"
RECENTS_NAME = "recent-sessions.json"
RECENTS_CAP = 20

ATTR_SESSION_ID = "session_id"
ATTR_OPERATOR = "operator"
ATTR_SESSION_NAME = "session_name"

_UNSAFE_IN_FILENAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_FILE_ATTRIBUTE_HIDDEN = 0x02


class SessionManifest(BaseModel):
    """The content of a ``.acem`` door — identity only, never data."""

    model_config = ConfigDict(frozen=True)

    format: Literal["autoacem-session"] = FORMAT
    format_version: int = FORMAT_VERSION
    session_id: str
    name: str
    operator: str
    sample: str = ""
    #: The twin sample last loaded on the stage during this session, as the
    #: SampleSpec that built it (provenance: what the pixels were rendered
    #: from). None on a session that never switched, and on every session
    #: driving a real column. Written by Session.record_twin_sample.
    twin_sample: dict[str, Any] | None = None
    notes: str = ""
    site: str
    created_at: datetime
    autoacem_version: str


@contextmanager
def _filesystem(action: Literal["create", "open", "write"], folder: Path) -> Iterator[None]:
    """Turn a refused write into the one error every entry point already handles.

    Sessions live wherever the user put them — a share that went offline, a
    read-only USB stick, a folder someone else owns. A raw ``OSError``
    escapes the CLI's ``except AutoAcemError``, the chooser's error label and
    the console's front door alike, so an offline share would be a traceback (or,
    under ``pythonw``, nothing at all) instead of a sentence.
    """
    try:
        yield
    except OSError as exc:
        raise SessionError(f"cannot {action} session at {folder}: {exc}") from exc


def door_stem(name: str) -> str:
    """A filename-safe stem for a session name; never empty."""
    stem = _UNSAFE_IN_FILENAMES.sub(" ", name)
    stem = re.sub(r"\s+", " ", stem).strip().rstrip(".").strip()
    return stem or "session"


def find_door(folder: Path) -> Path | None:
    """The folder's one ``.acem`` file, ``None`` when absent; two is an error."""
    doors = sorted(p for p in Path(folder).glob(f"*{DOOR_SUFFIX}") if p.is_file())
    if len(doors) > 1:
        names = ", ".join(p.name for p in doors)
        raise SessionError(
            f"{folder} holds {len(doors)} .acem files ({names}); a session has exactly one"
        )
    return doors[0] if doors else None


def read_manifest(door: Path) -> SessionManifest:
    try:
        raw = json.loads(Path(door).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot read session file {door}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise SessionError(f"{door} is not an AutoACEM session file")
    version = raw.get("format_version")
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise SessionError(
            f"{door} was written by a newer AutoACEM (session format {version}); "
            f"this build reads formats up to {FORMAT_VERSION}"
        )
    try:
        return SessionManifest.model_validate(raw)
    except ValidationError as exc:
        raise SessionError(f"session file {door} failed validation:\n{exc}") from exc


def write_manifest(door: Path, manifest: SessionManifest) -> None:
    """Atomic and compact: a temp file beside the door, then replace.

    The temp name is dot-prefixed and carries the pid *and* the thread id: the
    folder shows one file, and no two writers of the same door can land on the
    same temp file (which would replace the door with a half-written one).
    The thread half is not theoretical — the service records a twin sample
    from FastAPI's request threadpool, so two doors can be written at once
    inside one process.
    """
    door = Path(door)
    door.parent.mkdir(parents=True, exist_ok=True)
    tmp = door.with_name(f".{door.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(manifest.model_dump_json(), encoding="utf-8")
    tmp.replace(door)


def hide_path(path: Path) -> bool:
    """Hide a path from the user's file browser; best effort, never raises.

    The leading dot hides it on macOS and Linux. Windows ignores the dot and
    needs the HIDDEN attribute; a share that refuses it leaves the folder
    visible, which is not a failure.
    """
    if sys.platform != "win32":
        return Path(path).name.startswith(".")
    import ctypes

    try:
        return bool(ctypes.windll.kernel32.SetFileAttributesW(str(path), _FILE_ATTRIBUTE_HIDDEN))
    except Exception:  # noqa: BLE001 — a refused attribute must never stop a session
        return False


def is_hidden(path: Path) -> bool:
    if sys.platform != "win32":
        return Path(path).name.startswith(".")
    import ctypes

    try:
        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
    except Exception:  # noqa: BLE001
        return False
    return attrs != -1 and bool(attrs & _FILE_ATTRIBUTE_HIDDEN)


class RecentSession(BaseModel):
    """One line of the machine's recent list — a pointer, never a truth."""

    model_config = ConfigDict(frozen=True)

    door: Path
    name: str
    operator: str
    last_opened: datetime


class RecentSessions:
    """Recently opened doors on this machine: bounded, rewritten, disposable.

    Lives under the site data root (not in QSettings) so the CLI and the
    console share it. Losing it costs nothing — the sessions are wherever
    the user put them; this only shortens the way back.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def load(self) -> list[RecentSession]:
        if not self._path.is_file():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            entries = [RecentSession.model_validate(item) for item in raw]
        except (OSError, ValueError, TypeError, ValidationError):
            logger.warning("recent sessions list unreadable, starting empty: %s", self._path)
            return []
        entries.sort(key=lambda entry: entry.last_opened, reverse=True)
        return entries[:RECENTS_CAP]

    def touch(self, session: Session) -> None:
        if session.manifest is None or session.door is None:
            return
        door = session.door.resolve()
        kept = [entry for entry in self.load() if entry.door.resolve() != door]
        kept.insert(
            0,
            RecentSession(
                door=door,
                name=session.manifest.name,
                operator=session.manifest.operator,
                last_opened=utc_now(),
            ),
        )
        self._write(kept[:RECENTS_CAP])

    def forget(self, door: Path) -> None:
        target = Path(door).resolve()
        self._write([entry for entry in self.load() if entry.door.resolve() != target])

    def _write(self, entries: list[RecentSession]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(
            json.dumps([entry.model_dump(mode="json") for entry in entries]), encoding="utf-8"
        )
        tmp.replace(self._path)


class Session:
    """One experiment's stores, bound to one folder. Build via the classmethods."""

    def __init__(
        self,
        *,
        folder: Path,
        internal: Path,
        door: Path | None,
        manifest: SessionManifest | None,
        events: EventBus | None,
        central_root: Path | None,
    ) -> None:
        self.folder = Path(folder)
        self.internal = Path(internal)
        self.door = door
        self.manifest = manifest
        self._events = events
        self._closed = False
        self._unsubscribe: list = []
        with _filesystem("open", self.folder):
            self.internal.mkdir(parents=True, exist_ok=True)
            if events is not None:
                self._unsubscribe.append(
                    events.subscribe(JsonlSink(self.internal / "logs" / "events.jsonl"))
                )
                central = Path(central_root).resolve() if central_root is not None else None
                if central is not None and central != self.internal.resolve():
                    # The central log keeps seeing every session; session.opened /
                    # session.closed attribute the interval.
                    self._unsubscribe.append(
                        events.subscribe(JsonlSink(central / "logs" / "events.jsonl"))
                    )
        self.datastore = DataStore(self.internal, events=events, attrs=self.attribution())
        self._positions: PositionStore | None = None
        self._engineering: EngineeringStore | None = None
        self._emit("session.opened")

    # -- construction ---------------------------------------------------------

    @classmethod
    def scratch(cls, root: Path, *, events: EventBus | None = None) -> Session:
        """The site data root with the pre-session layout; unattributed."""
        root = Path(root)
        return cls(
            folder=root, internal=root, door=None, manifest=None, events=events, central_root=None
        )

    @classmethod
    def create(
        cls,
        folder: Path,
        *,
        name: str,
        operator: str,
        sample: str = "",
        notes: str = "",
        site: str,
        events: EventBus | None = None,
        central_root: Path | None = None,
    ) -> Session:
        folder = Path(folder)
        if not name.strip():
            raise SessionError("a session needs a name")
        if not operator.strip():
            raise SessionError("a session needs an operator")
        if folder.exists() and not folder.is_dir():
            raise SessionError(f"{folder} exists and is not a directory; a session needs a folder")
        if folder.exists() and any(folder.iterdir()):
            raise SessionError(
                f"{folder} exists and is not empty; a new session needs its own folder"
            )
        internal = folder / INTERNAL_DIR
        with _filesystem("create", folder):
            folder.mkdir(parents=True, exist_ok=True)
            internal.mkdir(exist_ok=True)
        if not hide_path(internal):
            logger.warning("session: %s could not be hidden (the filesystem refused)", internal)
        manifest = SessionManifest(
            session_id=uuid.uuid4().hex,
            name=name.strip(),
            operator=operator.strip(),
            sample=sample,
            notes=notes,
            site=site,
            created_at=utc_now(),
            autoacem_version=__version__,
        )
        door = folder / f"{door_stem(manifest.name)}{DOOR_SUFFIX}"
        with _filesystem("create", folder):
            write_manifest(door, manifest)
        return cls(
            folder=folder,
            internal=internal,
            door=door,
            manifest=manifest,
            events=events,
            central_root=central_root,
        )

    @classmethod
    def resolve(cls, path: Path | str) -> Path:
        """The door behind a ``.acem`` path or a session folder."""
        path = Path(path).expanduser()
        if path.is_dir():
            door = find_door(path)
            if door is None:
                hint = (
                    " (an .autoacem tree is present: `autoacem session repair` rewrites the door)"
                    if (path / INTERNAL_DIR).is_dir()
                    else ""
                )
                raise SessionError(f"{path} has no .acem file{hint}")
            return door
        if path.suffix.lower() == DOOR_SUFFIX and path.is_file():
            find_door(path.parent)  # the one-door rule holds however the session was named
            return path
        if not path.exists():
            raise SessionError(f"no such session: {path}")
        raise SessionError(f"not a session: {path} (expected a .acem file or a session folder)")

    @classmethod
    def peek(cls, path: Path | str) -> SessionManifest:
        """Validate and read a session's manifest without opening its stores."""
        return read_manifest(cls.resolve(path))

    @classmethod
    def open(
        cls,
        path: Path | str,
        *,
        events: EventBus | None = None,
        central_root: Path | None = None,
    ) -> Session:
        door = cls.resolve(path)
        manifest = read_manifest(door)
        internal = door.parent / INTERNAL_DIR
        if not internal.is_dir():
            with _filesystem("open", door.parent):
                internal.mkdir()
            if not hide_path(internal):
                logger.warning("session: %s could not be hidden (the filesystem refused)", internal)
        return cls(
            folder=door.parent,
            internal=internal,
            door=door,
            manifest=manifest,
            events=events,
            central_root=central_root,
        )

    @classmethod
    def repair(cls, folder: Path | str, *, site: str) -> Path:
        """Rewrite a missing door from the identity the series files carry."""
        folder = Path(folder)
        if find_door(folder) is not None:
            raise SessionError(f"{folder} already has a door; nothing to repair")
        store = DataStore(folder / INTERNAL_DIR)
        stamps: dict[str, dict[str, str]] = {}
        for key in store.list_keys(archival_only=True):
            attrs = store.file_attrs(key)
            if ATTR_SESSION_ID in attrs:
                stamps.setdefault(attrs[ATTR_SESSION_ID], attrs)
        if not stamps:
            raise SessionError(f"{folder}: no stamped series to repair from")
        if len(stamps) > 1:
            ids = ", ".join(sorted(stamps))
            raise SessionError(
                f"{folder}: series disagree about their session ({ids}); refusing to guess"
            )
        ((session_id, attrs),) = stamps.items()
        manifest = SessionManifest(
            session_id=session_id,
            name=attrs.get(ATTR_SESSION_NAME, folder.name),
            operator=attrs.get(ATTR_OPERATOR, "unknown"),
            notes=f"door repaired from series stamps {utc_now().isoformat()}",
            site=site,
            created_at=utc_now(),
            autoacem_version=__version__,
        )
        door = folder / f"{door_stem(manifest.name)}{DOOR_SUFFIX}"
        write_manifest(door, manifest)
        return door

    # -- identity -------------------------------------------------------------

    @property
    def is_scratch(self) -> bool:
        return self.manifest is None

    @property
    def session_id(self) -> str | None:
        return None if self.manifest is None else self.manifest.session_id

    @property
    def name(self) -> str:
        return "scratch" if self.manifest is None else self.manifest.name

    @property
    def operator(self) -> str:
        return "" if self.manifest is None else self.manifest.operator

    def attribution(self) -> dict[str, str]:
        """Root attributes for every series file; empty for scratch."""
        if self.manifest is None:
            return {}
        return {
            ATTR_SESSION_ID: self.manifest.session_id,
            ATTR_OPERATOR: self.manifest.operator,
            ATTR_SESSION_NAME: self.manifest.name,
        }

    def observation_ref(self) -> ObservationSession | None:
        if self.manifest is None:
            return None
        return ObservationSession(
            session_id=self.manifest.session_id,
            name=self.manifest.name,
            operator=self.manifest.operator,
        )

    def describe(self) -> dict[str, str] | None:
        """What the health endpoint and the status bar say; ``None`` for scratch."""
        if self.manifest is None:
            return None
        return {
            "id": self.manifest.session_id,
            "name": self.manifest.name,
            "operator": self.manifest.operator,
            "folder": str(self.folder),
        }

    def record_twin_sample(self, spec: SampleSpec) -> None:
        """Write the twin sample now on the stage into the door (provenance).

        The manifest is the door's content and is immutable in memory, so this
        writes a new one. A scratch session has no door and records nothing.
        """
        if self.door is None or self.manifest is None:
            return
        manifest = self.manifest.model_copy(update={"twin_sample": spec.model_dump(mode="json")})
        with _filesystem("write", self.folder):
            write_manifest(self.door, manifest)
        self.manifest = manifest

    # -- stores ---------------------------------------------------------------

    @property
    def positions(self) -> PositionStore:
        if self._positions is None:
            self._positions = PositionStore(self.internal / "positions.json")
        return self._positions

    @property
    def engineering(self) -> EngineeringStore:
        if self._engineering is None:
            self._engineering = EngineeringStore(self.internal / "engineering")
        return self._engineering

    @property
    def layout_path(self) -> Path:
        return self.internal / LAYOUT_NAME

    @property
    def legacy_layout_path(self) -> Path:
        return self.internal / LEGACY_LAYOUT_NAME

    @property
    def figures_dir(self) -> Path:
        return self.internal / "figures"

    @property
    def compute_dir(self) -> Path:
        """The compute plane's ledger: one folder per task, no index."""
        return self.internal / "compute"

    @property
    def compute_id(self) -> str:
        """What names this session's folder on the cluster.

        A session's own id; a scratch root is keyed by a digest of its path,
        so the same scratch root always maps to the same remote folder.
        """
        if self.manifest is not None:
            return self.manifest.session_id
        import hashlib

        digest = hashlib.sha1(str(self.folder.resolve()).encode("utf-8")).hexdigest()[:12]
        return f"scratch-{digest}"

    # -- lifetime -------------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._emit("session.closed")
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        self._unsubscribe.clear()

    def _emit(self, kind: str) -> None:
        if self._events is None:
            return
        payload: dict[str, object] = {"folder": str(self.folder), "scratch": self.is_scratch}
        if self.manifest is not None and self.door is not None:
            payload.update(
                session_id=self.manifest.session_id,
                name=self.manifest.name,
                operator=self.manifest.operator,
                door=str(self.door),
            )
        self._events.emit("session", kind, payload)


__all__ = [
    "ATTR_OPERATOR",
    "ATTR_SESSION_ID",
    "ATTR_SESSION_NAME",
    "DOOR_SUFFIX",
    "FORMAT",
    "FORMAT_VERSION",
    "INTERNAL_DIR",
    "LAYOUT_NAME",
    "LEGACY_LAYOUT_NAME",
    "RECENTS_CAP",
    "RECENTS_NAME",
    "RecentSession",
    "RecentSessions",
    "Session",
    "SessionManifest",
    "door_stem",
    "find_door",
    "hide_path",
    "is_hidden",
    "read_manifest",
    "write_manifest",
]
