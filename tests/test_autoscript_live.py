"""Live integration tests against a running AutoScript server (offline simulator).

Opt-in and doubly guarded: they run only when ``AUTOACEM_LIVE_AUTOSCRIPT=1``
AND the vendor client package is importable (site-installed, never a repo
dependency). The server host comes from ``AUTOACEM_AUTOSCRIPT_HOST`` (default
"localhost"). PowerShell:

    $env:AUTOACEM_LIVE_AUTOSCRIPT = "1"
    uv run --no-sync pytest tests/test_autoscript_live.py -v

Discipline: every mutation is tiny and restored afterwards. The offline
simulator may start in either optical mode ("Tem" is common) — tests that
need STEM switch explicitly and switch back.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

from autoacem.config import AutoScriptBackendConfig
from autoacem.errors import AdapterError
from autoacem.instrument.types import OpticalMode, ScanSettings, StagePosition

_HAS_CLIENT = importlib.util.find_spec("autoscript_tem_microscope_client") is not None

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("AUTOACEM_LIVE_AUTOSCRIPT") != "1",
        reason="live AutoScript tests run only with AUTOACEM_LIVE_AUTOSCRIPT=1",
    ),
    pytest.mark.skipif(
        not _HAS_CLIENT,
        reason="autoscript_tem_microscope_client is not installed in this environment",
    ),
]

_HOST = os.environ.get("AUTOACEM_AUTOSCRIPT_HOST", "localhost")


def _connect():
    from autoacem.adapters.autoscript import AutoScriptMicroscope

    return AutoScriptMicroscope(AutoScriptBackendConfig(host=_HOST))


@pytest.fixture(scope="module")
def scope():
    mic = _connect()
    yield mic
    mic.close()


@pytest.fixture()
def stem_scope(scope):
    """The shared adapter, guaranteed in STEM mode; initial mode restored after."""
    initial = scope.get_optical_mode()
    if initial is not OpticalMode.STEM:
        scope.set_optical_mode(OpticalMode.STEM)
    yield scope
    if initial is not OpticalMode.STEM:
        scope.set_optical_mode(initial)


def test_connect_and_describe(scope) -> None:
    info = scope.describe()
    assert info.vendor == "Thermo Fisher Scientific"
    assert info.backend == "autoscript"
    assert isinstance(info.model, str)
    assert info.model.strip()


def test_scanning_detectors_non_empty(scope) -> None:
    detectors = scope.list_stem_detectors()
    assert detectors
    assert all(isinstance(d, str) and d for d in detectors)


def test_optical_mode_reads_as_known_mode(scope) -> None:
    assert scope.get_optical_mode() in (OpticalMode.STEM, OpticalMode.TEM)


def test_defocus_roundtrip_and_restore(scope) -> None:
    initial = scope.get_defocus()
    scope.set_defocus(initial)  # idempotent re-set must succeed silently
    try:
        target = initial + 20e-9  # 20 nm, tiny
        scope.set_defocus(target)
        assert scope.get_defocus() == pytest.approx(target, abs=1e-9)
    finally:
        scope.set_defocus(initial)
    assert scope.get_defocus() == pytest.approx(initial, abs=1e-9)


def test_stage_read_and_tiny_z_move_and_back(scope) -> None:
    initial = scope.get_stage()
    for axis in ("x", "y", "z", "alpha"):
        assert getattr(initial, axis) is not None  # beta may be None (single tilt)
    delta = 100e-9  # 100 nm relative z nudge
    try:
        scope.move_stage(StagePosition(z=delta), relative=True)
        moved = scope.get_stage()
        assert moved.z == pytest.approx(initial.z + delta, abs=20e-9)
        assert moved.x == pytest.approx(initial.x, abs=20e-9)  # untouched axes stay put
        assert moved.y == pytest.approx(initial.y, abs=20e-9)
    finally:
        scope.move_stage(StagePosition(z=initial.z))
    assert scope.get_stage().z == pytest.approx(initial.z, abs=20e-9)


def test_acquire_haadf_frame(stem_scope) -> None:
    scope = stem_scope
    detectors = scope.list_stem_detectors()
    detector = "HAADF" if "HAADF" in detectors else detectors[0]
    snap = scope.snapshot()
    try:
        (frame,) = scope.acquire_stem_frames(
            ScanSettings(size_px=256, dwell_time_s=1e-6), [detector]
        )
    finally:
        scope.restore(snap)
    assert frame.data.shape == (256, 256)
    assert frame.data.dtype.kind in ("u", "i", "f")
    md = frame.metadata
    assert md.detector == detector
    assert md.optical_mode is OpticalMode.STEM
    assert md.pixel_size_m > 0
    assert md.field_of_view_m > 0
    assert md.dwell_time_s == pytest.approx(1e-6)
    assert md.extra.get("source") == "autoscript"


def test_snapshot_restore_roundtrip(stem_scope) -> None:
    scope = stem_scope
    snap = scope.snapshot()
    assert snap.optical_mode is OpticalMode.STEM
    assert snap.extra.get("fov_valid") is True
    assert snap.field_of_view_m > 0
    try:
        scope.set_defocus(snap.defocus_m + 50e-9)  # tiny excursion
    finally:
        scope.restore(snap)
    assert scope.get_defocus() == pytest.approx(snap.defocus_m, abs=1e-9)
    assert scope.get_field_of_view() == pytest.approx(snap.field_of_view_m, rel=0.01)
    assert scope.is_beam_blanked() is snap.is_beam_blanked


def test_close_is_idempotent_and_blocks_commands() -> None:
    mic = _connect()
    assert mic.describe().model.strip()
    mic.close()
    mic.close()
    with pytest.raises(AdapterError):
        mic.get_defocus()
