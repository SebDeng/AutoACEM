"""Where a test's pins hold: bytes on the platform that recorded them, the cross-platform
contract everywhere.

A view's drawn spec and draws, its instance tree (ids, parents, classes) and its
visibility verdicts are the same on every platform; its floats (amounts, expected
electrons, instance weights and float attributes) differ by roundings, and its counts by a
quantisation step in a few pixels. So a digest of bytes is compared only where it was
recorded: where ``autoacem_scene.platform_info()["key"]`` is ``RECORDED_KEY``, which names
everything that can change a view's bits (the macOS version, the chip, Python's minor
version, NumPy, its SIMD kernels and BLAS, the environment that chooses them: another
Mac's own libm and Accelerate make other bytes). Elsewhere a test compares what the
contract holds: ``structure`` (the tree), ``verdicts``, the spec and draws exactly
(``spec_and_draws``), and sums within a relative tolerance (``CONTRACT_REL``).
``AUTOACEM_SCENE_TESTS_ELSEWHERE=1`` runs the suite as if elsewhere. Where the bytes are not
compared, the suite's summary ends by saying why (``conftest.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from typing import Any

import numpy as np

from autoacem_scene import platform_info

#: The platform every exact-byte pin of the suite was recorded on (``platform_info()``'s
#: key), and what it is (``described``).
RECORDED_KEY = "darwin-arm64-4767496a7656"
RECORDED_ON = {"system": "Darwin", "machine": "arm64", "libm": "26.6.2", "cpu": "Apple M5 Max",
               "python": "CPython 3.14", "numpy": "2.5.2", "blas": "accelerate"}  # fmt: skip
#: Sums of float maps (a phase's amount, a channel's expected electrons) agree across
#: platforms to this relative tolerance (emulated kernels moved them by at most
#: 1e-7, a macOS-Linux comparison by 4e-9).
CONTRACT_REL = 1e-6


def described(info: dict[str, Any]) -> dict[str, Any]:
    """The main fields of a ``platform_info()`` record, as ``RECORDED_ON`` gives them."""
    minor, blas = ".".join(info["python"].split(".")[:2]), info["blas"]
    return {
        "system": info["os"]["system"],
        "machine": info["machine"],
        "libm": info["os"].get("macos") or info["os"].get("libc"),
        "cpu": info["cpu"].get("model"),
        "python": " ".join((info["python_implementation"], minor)),
        "numpy": info["numpy"],
        "blas": " ".join(str(b) for b in (blas["name"], blas.get("core")) if b is not None),
    }


def elsewhere() -> str | None:
    """Why this process does not compare the recorded bytes (None where it does)."""
    if os.environ.get("AUTOACEM_SCENE_TESTS_ELSEWHERE"):
        return "AUTOACEM_SCENE_TESTS_ELSEWHERE is set"
    info = platform_info()
    if info["key"] == RECORDED_KEY:
        return None
    now = described(info)
    diff = [f"{k} {now[k]!r} (recorded: {v!r})" for k, v in RECORDED_ON.items() if now[k] != v]
    return (f"this platform's key {info['key']} is not the recording's {RECORDED_KEY}: "
            + (", ".join(diff) if diff else "the environment that chooses kernels or "
               "threads differs (platform_info()['env'], blas.threads)"))  # fmt: skip


def recorded_here() -> bool:
    """Whether this is the platform that recorded the suite's exact-byte pins (never with
    ``AUTOACEM_SCENE_TESTS_ELSEWHERE`` set)."""
    return elsewhere() is None


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def structure(instances: Iterable[Any]) -> str:
    """The instance tree in its order: ids, parents and classes (no float)."""
    return _digest([[int(i.id), int(i.parent_id), str(i.cls)] for i in instances])


def verdicts(instances: Iterable[Any]) -> str:
    """Every instance's visibility verdict per channel (``visible_<channel>``)."""
    return _digest([[int(i.id), {k: int(v) for k, v in sorted(i.attrs.items())
                                 if k.startswith("visible_")}] for i in instances])  # fmt: skip


def spec_and_draws(meta: dict[str, Any]) -> str:
    """The drawn spec and every draw, exactly (a float hashed as its shortest repr)."""
    return _digest({"world_spec": meta.get("world_spec"), "draws": meta.get("draws")})


def view_contract(v: Any) -> dict[str, Any]:
    """What a sampled view holds on every platform: digests of its spec and draws, its tree
    and its verdicts (exact), and its per-phase amount and per-channel expected-electron
    sums (to ``CONTRACT_REL``)."""
    return {
        "spec_draws": spec_and_draws(v.meta),
        "tree": structure(v.instances),
        "verdicts": verdicts(v.instances),
        "amounts": {k: float(np.sum(a, dtype=np.float64))
                    for k, a in sorted(v.material.amounts.items())},
        "expected": {k: float(np.sum(a, dtype=np.float64))
                     for k, a in sorted(v.expected_e.items())},
    }  # fmt: skip
