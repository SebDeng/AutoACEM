"""Compatibility between the standalone optics package and AutoACEM imports."""

from __future__ import annotations

import importlib
import pickle


def test_legacy_imports_are_canonical_module_aliases() -> None:
    legacy_aberrations = importlib.import_module("autoacem.physics.aberrations")
    canonical = importlib.import_module("autoacem_optics")
    canonical_aberrations = importlib.import_module("autoacem_optics.aberrations")

    assert importlib.import_module("autoacem.physics") is canonical
    assert legacy_aberrations is canonical_aberrations
    assert importlib.import_module("autoacem.physics").aberrations is canonical.aberrations


def test_legacy_aberrations_pickle_lookup_and_round_trip() -> None:
    canonical = importlib.import_module("autoacem_optics")
    legacy_aberrations = importlib.import_module("autoacem.physics.aberrations")

    # Protocol 0 makes the historical module/class lookup explicit. This is
    # the smallest fixture representing an old pickle's global reference.
    old_global = b"cautoacem.physics.aberrations\nAberrations\n."
    assert pickle.loads(old_global) is canonical.Aberrations

    value = legacy_aberrations.Aberrations(c1_m=12e-9, a1_m=3e-9 - 4e-9j)
    assert pickle.loads(pickle.dumps(value)) == value


def test_patching_a_legacy_private_cache_changes_the_canonical_module(
    monkeypatch,
) -> None:
    canonical_cache = importlib.import_module("autoacem_optics.wave.cache")
    legacy_cache = importlib.import_module("autoacem.physics.wave.cache")

    assert legacy_cache is canonical_cache
    monkeypatch.setattr(legacy_cache, "_CACHE_VERSION", 917)
    assert canonical_cache._CACHE_VERSION == 917
