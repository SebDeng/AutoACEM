"""The twin's version, a world's fingerprint, frozen releases and held-out seeds (DESIGN §3.39)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from autoacem.adapters import twin_release as rel
from autoacem.config import TwinBackendConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "configs" / "twin-trial.yaml"

#: Modules the twin imports that decide nothing about what it renders: package doors, types,
#: errors, events, the config's schema (whose values a world's fingerprint covers) and what it
#: needs, the survey contract, the GUI adapter whose errors the GUI twin raises, and the CEOS
#: client and gateway whose replies the stand-in gateway answers in.
_NOT_PHYSICS = (
    "autoacem",
    "autoacem.adapters",
    "autoacem.adapters.ceos_rpc",
    "autoacem.adapters.gui",
    "autoacem.compute",
    "autoacem.compute.config",
    "autoacem.config",
    "autoacem.corrector",
    "autoacem.corrector.client",
    "autoacem.errors",
    "autoacem.events",
    "autoacem.survey_contract",
)
#: The instrument's interface and types; ``autoacem.physics`` is the compatibility alias of
#: ``autoacem_optics``, which the fingerprint covers whole.
_NOT_PHYSICS_PREFIXES = ("autoacem.instrument", "autoacem.physics")
_LOADED = """
import importlib, json, pathlib, sys
from autoacem.adapters import twin_release as rel
for name, _ in rel.twin_files():
    if name.startswith("autoacem/") and name.endswith(".py"):
        importlib.import_module(name.removesuffix(".py").replace("/", "."))
print(json.dumps(sorted(n for n, m in sys.modules.items() if n.startswith("autoacem.") and getattr(m, "__file__", None))))
"""


def test_the_fingerprint_covers_every_module_the_twin_loads() -> None:
    """A module the twin imports either is in the fingerprint or decides nothing it renders: a
    new physics module outside ``twin*.py`` and the two packages fails here until it is added
    to ``TWIN_MODULES``. In a fresh interpreter, so other tests' imports do not count."""
    out = subprocess.run([sys.executable, "-c", _LOADED], capture_output=True, text=True, check=True)
    covered = {name.removesuffix(".py").replace("/", ".") for name, _ in rel.twin_files()}
    missing = [
        name
        for name in json.loads(out.stdout)
        if name not in covered and name not in _NOT_PHYSICS and not name.startswith(_NOT_PHYSICS_PREFIXES)
    ]
    assert missing == [], f"the twin loads modules its fingerprint does not cover: {missing}"
    prefixes = ("autoacem/adapters/", "autoacem/corrector/", "autoacem_optics/", "autoacem_scene/")
    assert all(name.startswith(prefixes) for name, _ in rel.twin_files())


def test_the_fingerprint_is_stable_and_ignores_line_endings(tmp_path: Path, monkeypatch) -> None:
    first = rel.twin_fingerprint()
    assert len(first) == 64 and first == rel.twin_fingerprint()
    name, path = next((n, p) for n, p in rel.twin_files() if n.endswith(".py"))
    crlf = tmp_path / Path(name).name
    crlf.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert rel._content(crlf) == rel._content(path)


def test_the_fingerprint_changes_when_the_twin_does(monkeypatch) -> None:
    files = rel.twin_files()
    real = rel._content
    target = files[len(files) // 2][1]
    monkeypatch.setattr(rel, "_content", lambda p: real(p) + (b"#" if p == target else b""))
    rel.twin_fingerprint.cache_clear()
    try:
        changed = rel.twin_fingerprint()
    finally:
        monkeypatch.undo()
        rel.twin_fingerprint.cache_clear()
    assert changed != rel.twin_fingerprint()


def test_a_worlds_fingerprint_is_its_values_not_its_file(tmp_path: Path) -> None:
    trial = load_config(TRIAL).backend
    raw = yaml.safe_load(TRIAL.read_text(encoding="utf-8"))
    # the same world, written with a default spelled out, the keys reordered and a local path
    raw["backend"] = {"ht_v": raw["backend"].pop("ht_v"), **raw["backend"], "smatrix_cache_dir": str(tmp_path)}
    raw["backend"]["time_scale"] = 1.0
    raw["backend"]["particle_count"] = TwinBackendConfig().particle_count
    same = tmp_path / "same.yaml"
    same.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert rel.world_fingerprint(load_config(same).backend) == rel.world_fingerprint(trial)
    other = trial.model_copy(update={"seed": trial.seed + 1})
    assert rel.world_fingerprint(other) != rel.world_fingerprint(trial)


def test_a_path_in_the_config_is_never_fingerprinted_as_a_path() -> None:
    """A path in the backend config is a machine's, not the world's: a new one must be named in
    ``LOCAL_FIELDS`` or ``CONTENT_FIELDS``, or the same world fingerprints differently on two
    machines."""
    paths = {
        name
        for name, info in TwinBackendConfig.model_fields.items()
        if "Path" in str(info.annotation)
    }
    assert paths <= rel.LOCAL_FIELDS | rel.CONTENT_FIELDS
    assert rel.LOCAL_FIELDS | rel.CONTENT_FIELDS <= set(TwinBackendConfig.model_fields)


def test_a_structure_file_counts_by_its_content(tmp_path: Path) -> None:
    a, b = tmp_path / "a" / "cell.xyz", tmp_path / "b" / "cell.xyz"
    for path in (a, b):
        path.parent.mkdir()
        path.write_text("1\nLattice=\"5 0 0 0 5 0 0 0 5\" Properties=species:S:1:pos:R:3\nSi 0 0 0\n")
    first = TwinBackendConfig(sample_path=a)
    assert rel.world_fingerprint(first) == rel.world_fingerprint(TwinBackendConfig(sample_path=b))
    b.write_text(b.read_text().replace("Si", "Ge"))
    assert rel.world_fingerprint(first) != rel.world_fingerprint(TwinBackendConfig(sample_path=b))


def test_held_out_seeds_never_meet_public_ones() -> None:
    seeds = [rel.held_out_seed("salt", item, n) for item in ("zone", "tune", "focus") for n in range(200)]
    assert all(rel.is_held_out(s) for s in seeds)
    assert len(set(seeds)) == len(seeds)
    assert rel.held_out_seed("salt", "zone", 3) == rel.held_out_seed("salt", "zone", 3)
    assert rel.held_out_seed("salt", "zone", 3) != rel.held_out_seed("other", "zone", 3)
    with pytest.raises(ValueError):
        rel.held_out_seed("", "zone", 0)


def test_no_config_in_the_repository_uses_a_held_out_seed() -> None:
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        backend = raw.get("backend") or {}
        seed = backend.get("seed", 0) if isinstance(backend, dict) else 0
        assert not rel.is_held_out(seed), path.name


def test_the_salt_comes_from_outside_the_repository(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(rel.SALT_ENV, raising=False)
    assert rel.find_salt(tmp_path) is None
    (tmp_path / "configs" / "local").mkdir(parents=True)
    (tmp_path / rel.SALT_FILE).write_text("from-a-file\n", encoding="utf-8")
    assert rel.find_salt(tmp_path) == "from-a-file"
    monkeypatch.setenv(rel.SALT_ENV, "from-the-env")
    assert rel.find_salt(tmp_path) == "from-the-env"
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "configs/local" in ignored


def test_a_release_freezes_and_checks(tmp_path: Path) -> None:
    trial = load_config(TRIAL).backend
    release = rel.freeze("release-test", {"trial": trial}, salt="s3cret")
    path = release.save(tmp_path / "release-test.json")
    assert "s3cret" not in path.read_text(encoding="utf-8")
    loaded = rel.Release.load(path)
    assert loaded == release
    assert rel.check(loaded, {"trial": trial}, salt="s3cret") == ([], [])

    problems, _ = rel.check(loaded, {"trial": trial.model_copy(update={"ht_v": 80e3})}, salt="wrong")
    assert len(problems) == 2 and "differs" in problems[0] and "salt" in problems[1]
    problems, _ = rel.check(loaded, {"other": trial})
    assert problems == ["world 'other' is not in release release-test"]
    stale = rel.Release(**{**loaded.to_dict(), "twin": "0" * 64})
    assert "the twin is not release release-test's" in rel.check(stale)[0][0]


def test_provenance_heads_the_truth() -> None:
    trial = load_config(TRIAL).backend
    head = rel.provenance(trial, {"seed": 7})
    assert head["twin"] == rel.twin_fingerprint()[: rel.SHORT]
    assert head["world"] == rel.world_fingerprint(trial)[: rel.SHORT]
    assert head["seed"] == trial.seed and head["start"] == {"seed": 7}
    assert {"autoacem", "python", "numpy", "platform"} <= set(head)


def test_the_command_line_freezes_and_checks(tmp_path: Path, capsys, monkeypatch) -> None:
    from autoacem.cli import main

    monkeypatch.delenv(rel.SALT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert main(["twin", "fingerprint", str(TRIAL)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["twin"] == rel.twin_fingerprint()
    assert printed["worlds"] == {"twin-trial": rel.world_fingerprint(load_config(TRIAL).backend)}
    out = tmp_path / "release-cli.json"
    assert main(["twin", "freeze", "release-cli", str(TRIAL), "--out", str(out)]) == 0
    assert "public seeds only" in capsys.readouterr().out
    assert main(["twin", "check", str(out), str(TRIAL)]) == 0
    assert "this is release release-cli" in capsys.readouterr().out
    other = tmp_path / "other.yaml"
    raw = yaml.safe_load(TRIAL.read_text(encoding="utf-8"))
    raw["backend"]["seed"] = 43
    other.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["twin", "check", str(out), str(other)]) == 1
    assert "NOT release-cli: world 'other' is not in release release-cli" in capsys.readouterr().out
