"""The twin's version, a world's fingerprint, frozen releases and held-out seeds (DESIGN §3.39).

A benchmark scores an agent against the twin's truth, so a score means something only next to the
twin and the world it was earned in. A benchmark pins the twin's version, so its scores compare only
within one version. Three pieces:

- **The twin's fingerprint**: a SHA-256 over the source of everything that decides what the twin
  renders and how it behaves: every ``autoacem/adapters/twin*.py`` and the few modules beside them
  it is made of (``TWIN_MODULES``), and the whole of ``autoacem_optics`` and ``autoacem_scene``,
  their data tables included. Line
  endings are normalised, so a Windows checkout and a Mac one agree. Any edit to any of them
  changes it; nothing else does.
- **A world's fingerprint**: a SHA-256 over a twin backend config, every value resolved
  (defaults included), less what does not change the world (``LOCAL_FIELDS``: where a cache
  lives, how fast wall time is paced), with a structure file named by its content rather than
  its path (``CONTENT_FIELDS``). Two YAML files that build the same world agree.
- **A frozen release**: a name, the twin's fingerprint and the fingerprints of the worlds it
  holds, written once (``freeze``) and checked before scoring (``check``). A release does not
  copy the code; the code is the repository's at the commit that froze it, and the fingerprint
  says whether the code running now is that code.

**Held-out seeds.** An agent may read this repository, so a seed a benchmark scores on must not be
in it. A held-out seed is drawn from a salt kept outside the repository (``AUTOACEM_HELDOUT_SALT``
or a file under ``configs/local/``, which git ignores), an item's name and an instance number; a
release records only the salt's SHA-256, so anyone holding the salt can show which it was and
nobody without it can find the seeds. Held-out seeds lie in ``[2**31, 2**32)`` and the seeds of
tests, configs and examples below ``2**31``, so the two never meet; the twin itself does not
know which kind it was given: it cannot tell a benchmark from any other run.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..config import TwinBackendConfig

#: The twin's modules beside ``autoacem/adapters/twin*.py``, relative to the ``autoacem`` package:
#: the wave kernel's renderer, the GUI's twin, the TEM optics, and the stand-in CEOS gateway.
TWIN_MODULES = (
    "adapters/wave_renderer.py",
    "adapters/gui_twin.py",
    "adapters/tem_optics.py",
    "corrector/fake.py",
)
#: The packages whose every file is the twin's physics.
TWIN_PACKAGES = ("autoacem_optics", "autoacem_scene")
#: Files a package carries that are not its physics.
_SKIPPED_SUFFIXES = (".pyc", ".pyo", ".md")
_TEXT_SUFFIXES = (".py", ".json", ".yaml", ".yml", ".csv", ".txt", ".toml", ".cif")
#: Backend fields that do not change the world: where the S-matrix cache lives, and how fast
#: the twin's clock is paced against the wall (its physics runs on its own clock).
LOCAL_FIELDS = frozenset({"smatrix_cache_dir", "time_scale"})
#: Backend fields that name a file the world is built from: its content counts, not its path.
CONTENT_FIELDS = frozenset({"sample_path"})
#: A lamella's tables, which may name a crystal from a CIF file (DESIGN §3.40).
TABLE_FIELDS = ("kikuchi_table", "rocking_table", "columns_table")

#: Seeds below this are public (tests, configs, examples); held-out seeds lie in
#: ``[HELD_OUT_BASE, 2 * HELD_OUT_BASE)``.
HELD_OUT_BASE = 2**31
#: Where a held-out salt is looked for when ``AUTOACEM_HELDOUT_SALT`` is not set.
SALT_ENV = "AUTOACEM_HELDOUT_SALT"
SALT_FILE = Path("configs/local/heldout-salt")
#: How many hex digits of a fingerprint a truth or a log line shows.
SHORT = 16


def _adapters_dir() -> Path:
    return Path(__file__).resolve().parent


def twin_files() -> list[tuple[str, Path]]:
    """Every file the twin's fingerprint covers, as (stable name, path), sorted by name."""
    import autoacem_scene

    import autoacem_optics

    here = _adapters_dir()
    files = [(f"autoacem/adapters/{p.name}", p) for p in sorted(here.glob("twin*.py"))]
    files += [(f"autoacem/{name}", here.parent / name) for name in TWIN_MODULES]
    for package in (autoacem_optics, autoacem_scene):
        root = Path(str(package.__file__)).resolve().parent
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix in _SKIPPED_SUFFIXES or "__pycache__" in p.parts:
                continue
            files.append((f"{package.__name__}/{p.relative_to(root).as_posix()}", p))
    return sorted(files)


def _content(path: Path) -> bytes:
    data = path.read_bytes()
    return data.replace(b"\r\n", b"\n") if path.suffix in _TEXT_SUFFIXES else data


@lru_cache(maxsize=1)
def twin_fingerprint() -> str:
    """SHA-256 (hex) of the twin's source and tables (``twin_files``), line endings normalised."""
    digest = hashlib.sha256()
    for name, path in twin_files():
        body = _content(path)
        digest.update(f"{name}\0{len(body)}\0".encode())
        digest.update(body)
    return digest.hexdigest()


def world_values(backend: TwinBackendConfig) -> dict[str, Any]:
    """The world a backend config builds, as plain values: every field resolved, defaults
    included, less ``LOCAL_FIELDS``, and each of ``CONTENT_FIELDS`` as its file's SHA-256."""
    values = backend.model_dump(mode="json")
    for key in CONTENT_FIELDS:
        path = getattr(backend, key, None)
        if path is not None:
            path = Path(path).expanduser()
            values[key] = {"sha256": hashlib.sha256(_content(path)).hexdigest()} if path.is_file() else {"missing": path.name}
    lamella = values.get("lamella")
    if isinstance(lamella, dict):
        for key in TABLE_FIELDS:
            if isinstance(lamella.get(key), str):
                lamella[key] = _table_value(lamella[key])
    return {k: v for k, v in values.items() if k not in LOCAL_FIELDS}


def _table_value(name: str) -> str | dict[str, Any]:
    """A lamella's table as the world has it: a shipped file or a shipped crystal by name (the
    twin's fingerprint covers both); a crystal from a CIF file by that file's content."""
    from autoacem_optics.wave import cif, tables

    if name.endswith(".npz"):
        return name
    crystal, zone = tables.parse_spec(name)
    if crystal in cif.names():
        return name
    path = Path(crystal).expanduser()
    if not path.is_file():
        return {"missing": path.name, "zone": list(zone)}
    return {"cif_sha256": hashlib.sha256(_content(path)).hexdigest(), "zone": list(zone)}


def world_fingerprint(backend: TwinBackendConfig) -> str:
    """SHA-256 (hex) of ``world_values``, as canonical JSON."""
    text = json.dumps(world_values(backend), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def environment() -> dict[str, str]:
    """What else a number can depend on: the package, the interpreter, NumPy, the machine."""
    return {
        "autoacem": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": f"{sys.platform}-{platform.machine()}",
    }


def provenance(backend: TwinBackendConfig, start: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The head of every truth: which twin, which world, which seed, which start."""
    return {
        "twin": twin_fingerprint()[:SHORT],
        "world": world_fingerprint(backend)[:SHORT],
        "seed": int(backend.seed),
        "start": None if start is None else dict(start),
        **environment(),
    }


# -- held-out seeds ---------------------------------------------------------------------------


def is_held_out(seed: int) -> bool:
    """Whether ``seed`` lies in the held-out range."""
    return HELD_OUT_BASE <= int(seed) < 2 * HELD_OUT_BASE


def held_out_seed(salt: str, item: str, n: int) -> int:
    """The ``n``-th held-out seed of benchmark item ``item`` under ``salt``, in the held-out range."""
    if not salt:
        raise ValueError("a held-out seed needs a salt, and the salt must not be empty")
    if n < 0:
        raise ValueError(f"an instance number is not negative: {n}")
    digest = hashlib.sha256(f"{salt}\0{item}\0{n}".encode()).digest()
    return HELD_OUT_BASE + int.from_bytes(digest[:8], "big") % HELD_OUT_BASE


def salt_commitment(salt: str) -> str:
    """SHA-256 (hex) of the salt: what a release records instead of the salt."""
    return hashlib.sha256(salt.encode()).hexdigest()


def find_salt(root: Path | None = None) -> str | None:
    """The held-out salt: ``AUTOACEM_HELDOUT_SALT``, else ``configs/local/heldout-salt`` under
    ``root`` (the working directory by default), else ``None``."""
    salt = os.environ.get(SALT_ENV, "").strip()
    if salt:
        return salt
    path = (root or Path.cwd()) / SALT_FILE
    if path.is_file():
        return path.read_text(encoding="utf-8").strip() or None
    return None


# -- frozen releases --------------------------------------------------------------------------


@dataclass(frozen=True)
class Release:
    """A frozen release: the twin and the worlds a benchmark may be scored in."""

    name: str
    twin: str
    #: World name (a config's stem, say) -> its full fingerprint.
    worlds: dict[str, str]
    #: SHA-256 of the held-out salt; ``None``: this release scores on public seeds only.
    salt_sha256: str | None
    frozen_at: str
    environment: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> Release:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**raw)


def freeze(name: str, worlds: Mapping[str, TwinBackendConfig], salt: str | None = None) -> Release:
    """Freeze a release of the twin as it is now, holding ``worlds``."""
    if not worlds:
        raise ValueError("a release holds at least one world")
    return Release(
        name=name,
        twin=twin_fingerprint(),
        worlds={key: world_fingerprint(backend) for key, backend in sorted(worlds.items())},
        salt_sha256=None if salt is None else salt_commitment(salt),
        frozen_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        environment=environment(),
    )


def check(
    release: Release,
    worlds: Mapping[str, TwinBackendConfig] | None = None,
    salt: str | None = None,
) -> tuple[list[str], list[str]]:
    """Whether the twin running now, and ``worlds``, are ``release``'s. Returns (problems,
    notes): any problem means a score here does not compare with the release's; a note (a
    different NumPy or machine) is worth saying beside a score but does not void it."""
    problems: list[str] = []
    if twin_fingerprint() != release.twin:
        problems.append(
            f"the twin is not release {release.name}'s: {twin_fingerprint()[:SHORT]} "
            f"here, {release.twin[:SHORT]} frozen"
        )
    for key, backend in sorted((worlds or {}).items()):
        frozen = release.worlds.get(key)
        here = world_fingerprint(backend)
        if frozen is None:
            problems.append(f"world {key!r} is not in release {release.name}")
        elif here != frozen:
            problems.append(f"world {key!r} differs from release {release.name}'s: {here[:SHORT]} here, {frozen[:SHORT]} frozen")
    if salt is not None and release.salt_sha256 != salt_commitment(salt):
        problems.append(f"the held-out salt is not release {release.name}'s")
    notes = [
        f"{key} is {value} here, {release.environment.get(key)} when frozen"
        for key, value in environment().items()
        if key != "autoacem" and release.environment.get(key) not in (None, value)
    ]
    return problems, notes


__all__ = [
    "CONTENT_FIELDS",
    "HELD_OUT_BASE",
    "LOCAL_FIELDS",
    "TWIN_MODULES",
    "TWIN_PACKAGES",
    "Release",
    "check",
    "environment",
    "find_salt",
    "freeze",
    "held_out_seed",
    "is_held_out",
    "provenance",
    "salt_commitment",
    "twin_files",
    "twin_fingerprint",
    "world_fingerprint",
    "world_values",
]
