"""Live hybrid-backend tests against a running AutoScript offline simulator.

Opt-in and doubly guarded like ``test_autoscript_live.py``: they run only when
``AUTOACEM_LIVE_AUTOSCRIPT=1`` AND the vendor client package is importable.
The server host comes from ``AUTOACEM_AUTOSCRIPT_HOST`` (default "localhost").
PowerShell:

    $env:AUTOACEM_LIVE_AUTOSCRIPT = "1"
    uv run --no-sync pytest tests/test_hybrid_live.py -v

The point being proven: with twin physics injected behind the official
acquisition path (``service.offline.set_image``), the simulator becomes
physically responsive — autofocus genuinely converges through the real
AutoScript vendor pipeline, not through a shortcut around it.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from autoacem.config import HybridBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, ScanSettings, StagePosition
from autoacem.recipes.autofocus import AutofocusHillClimb
from autoacem.recipes.engine import Engine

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


def _connect(events: EventBus | None = None):
    from autoacem.adapters.hybrid import HybridTwinMicroscope

    return HybridTwinMicroscope(
        HybridBackendConfig(host=_HOST, seed=42, particle_count=40), events
    )


def _nv(data: np.ndarray) -> float:
    """Normalized variance — the same sharpness metric the autofocus uses."""
    values = data.astype(np.float64)
    mean = float(values.mean())
    assert mean > 0, "no signal in acquired frame"
    return float(values.var()) / (mean * mean)


def test_single_acquire_carries_twin_physics() -> None:
    """One official acquisition returns twin structure, not a canned flat field."""
    mic = _connect()
    try:
        initial_mode = mic.get_optical_mode()
        if initial_mode is not OpticalMode.STEM:
            mic.set_optical_mode(OpticalMode.STEM)
        snap = mic.snapshot()
        try:
            mic.set_field_of_view(2e-6)
            mic.move_stage(StagePosition(x=0.0, y=0.0))  # twin particle cluster is at origin
            mic.set_defocus(0.0)
            (frame,) = mic.acquire_stem_frames(
                ScanSettings(size_px=128, dwell_time_s=5e-7), ["HAADF"]
            )
        finally:
            mic.restore(snap)
            if initial_mode is not OpticalMode.STEM:
                mic.set_optical_mode(initial_mode)
        assert frame.data.shape == (128, 128)
        data = frame.data.astype(np.float64)
        assert data.std() > 0.0  # structure survived the vendor pipe
        assert data.mean() > 1.0  # real counts, not an empty canvas
        assert frame.metadata.extra.get("source") == "autoscript"
    finally:
        mic.close()


def test_autofocus_converges_through_vendor_path(tmp_path: Path) -> None:
    """THE money test: hill-climb autofocus through the real AutoScript path."""
    events = EventBus()
    mic = _connect(events)
    try:
        initial_mode = mic.get_optical_mode()
        if initial_mode is not OpticalMode.STEM:
            mic.set_optical_mode(OpticalMode.STEM)
        outer = mic.snapshot()
        try:
            settings = ScanSettings(size_px=128, dwell_time_s=5e-7)
            mic.set_field_of_view(2e-6)
            mic.move_stage(StagePosition(x=0.0, y=0.0))
            mic.set_defocus(1e-6)  # deliberately off-focus so autofocus has work to do
            (before,) = mic.acquire_stem_frames(settings, ["HAADF"])
            initial_metric = _nv(before.data)

            engine = Engine(mic, DataStore(tmp_path, events=events), events)
            result = engine.run(AutofocusHillClimb(), {"size_px": 128})

            assert result.succeeded is True
            summary = result.summary
            best = summary["best_defocus_m"]
            assert abs(best) < 1e-7
            assert summary["best_metric"] > initial_metric
            assert 1 <= summary["iterations"] <= 48
            # keep_on_success left the found focus live on the instrument.
            assert mic.get_defocus() == pytest.approx(best, abs=1e-9)
        finally:
            mic.restore(outer)
            if initial_mode is not OpticalMode.STEM:
                mic.set_optical_mode(initial_mode)
    finally:
        mic.close()
