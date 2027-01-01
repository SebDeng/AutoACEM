"""The piezo stage's jog: a stage moving at the drift's own velocity cancels it (DESIGN §3.24).

The twin knows exactly where the sample sits against the field of view at
every row (``_sample_offsets_m``), so cancellation is asserted on that truth,
not on a registration that could hide an error. The plan protocol stops a jog
on every exit path, and the column's adapter refuses to jog until the call
shape has been read off the server.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import BaseModel

from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    HybridBackendConfig,
    TwinBackendConfig,
    TwinClockConfig,
    TwinNoiseConfig,
)
from autoacem.errors import NotSupportedError, RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, PiezoState, ScanSettings
from autoacem.plans import Acquire, Jog, Plan, ReadPiezo, StopJog
from autoacem.recipes import Engine, Recipe
from autoacem.session import Session
from test_autoscript_adapter import _adapter

_DRIFT = (2e-9, -1e-9)
_SCAN = ScanSettings(size_px=64, dwell_time_s=20e-6)
_ROW_S = 64 * 20e-6


def _twin(drift: tuple[float, float] = (0.0, 0.0), **updates: object) -> TwinMicroscope:
    config = TwinBackendConfig(
        seed=3,
        particle_count=200,
        noise=TwinNoiseConfig(drift_velocity_m_per_s=drift),
        clock=TwinClockConfig(acquire_overhead_s=0.4),
        **updates,  # type: ignore[arg-type]
    )
    twin = TwinMicroscope(config)
    twin.set_field_of_view(100e-9)
    return twin


def _rows(twin: TwinMicroscope) -> np.ndarray:
    """The truth for the next scan: the sample against the view at each of its rows."""
    return twin._sample_offsets_m(64, _ROW_S, twin._twin_time_s)


# -- the twin's piezo ----------------------------------------------------------


def test_the_piezo_rests_at_zero_and_jogs_in_twin_time() -> None:
    twin = _twin()
    assert twin.get_piezo_state() == PiezoState()
    assert twin.get_piezo_limits() == {"x": (-1e-6, 1e-6), "y": (-1e-6, 1e-6)}
    twin.start_piezo_jog(1e-9, 0.0)
    for _ in range(3):
        twin.acquire_stem_frames(_SCAN, ["HAADF"])
    elapsed = twin._twin_time_s
    state = twin.get_piezo_state()
    assert state.moving and state.jogging and state.vx == 1e-9
    assert state.x == pytest.approx(1e-9 * elapsed)
    twin.stop_piezo_jog()
    twin.acquire_stem_frames(_SCAN, ["HAADF"])
    held = twin.get_piezo_state()
    assert not held.moving and held.x == pytest.approx(state.x) and (held.vx, held.vy) == (0, 0)


def test_a_jog_stops_at_the_end_of_the_travel_with_its_velocity_recorded() -> None:
    twin = _twin(piezo_range_m=2e-9)
    twin.start_piezo_jog(1e-9, 0.0)
    for _ in range(6):  # ~2.9 s of twin time at 1 nm/s: past the 2 nm end
        twin.acquire_stem_frames(_SCAN, ["HAADF"])
    state = twin.get_piezo_state()
    assert state.x == pytest.approx(2e-9) and state.vx == 1e-9 and not state.moving
    twin.start_piezo_jog(-1e-9, 0.0)  # back off the end: moving again
    assert twin.get_piezo_state().moving


def test_a_jog_at_the_drift_velocity_holds_every_row_of_every_scan_still() -> None:
    drifting = _twin(_DRIFT)
    walked = []
    for _ in range(3):
        rows = _rows(drifting)
        walked.append((rows[0], rows[-1]))
        drifting.acquire_stem_frames(_SCAN, ["HAADF"])
    # Uncancelled: the sample walks within a frame (the shear) and between frames.
    assert walked[0][1][0] > walked[0][0][0] and walked[2][0][0] > walked[1][0][0]

    held = _twin(_DRIFT)
    held.start_piezo_jog(*_DRIFT)
    for _ in range(3):
        assert np.allclose(_rows(held), 0.0, atol=1e-18)
        held.acquire_stem_frames(_SCAN, ["HAADF"])

    wrong = _twin(_DRIFT)
    wrong.start_piezo_jog(-_DRIFT[0], -_DRIFT[1])
    wrong.acquire_stem_frames(_SCAN, ["HAADF"])
    rows = _rows(wrong)
    t = wrong._twin_time_s + np.arange(64) * _ROW_S
    assert np.allclose(rows[:, 0], 2 * _DRIFT[0] * t)  # a sign error doubles it


def test_cancelled_frames_are_the_still_twin_frames() -> None:
    """End to end through the renderer: jogging at +v gives the no-drift frames."""
    still = _twin()
    held = _twin(_DRIFT)
    held.start_piezo_jog(*_DRIFT)
    for _ in range(3):
        a = still.acquire_stem_frames(_SCAN, ["HAADF"])[0].data.astype(float)
        b = held.acquire_stem_frames(_SCAN, ["HAADF"])[0].data.astype(float)
        assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.999


def test_a_piezo_at_rest_changes_nothing() -> None:
    a, b = _twin(_DRIFT), _twin(_DRIFT)
    b.stop_piezo_jog()  # a stop with nothing jogging is a no-op
    for _ in range(2):
        fa = a.acquire_stem_frames(_SCAN, ["HAADF"])[0].data
        fb = b.acquire_stem_frames(_SCAN, ["HAADF"])[0].data
        assert np.array_equal(fa, fb)


# -- the plan protocol ------------------------------------------------------------


class _JogThenScan(Recipe):
    name: ClassVar[str] = "jog_then_scan_test"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        vx: float = 1e-9
        fail: bool = False
        stop_itself: bool = False

    def plan(self, params: _JogThenScan.Params) -> Plan[dict[str, Any]]:
        yield Jog(vx_m_per_s=params.vx, vy_m_per_s=0.0, max_speed_m_per_s=5e-9)
        yield Acquire(settings=_SCAN, detectors=("HAADF",))
        during = yield ReadPiezo()
        if params.stop_itself:
            yield StopJog()
        if params.fail:
            raise RuntimeError("the plan fell over mid-jog")
        return {"moving": during.moving}


def _engine(tmp_path: Path, twin: TwinMicroscope) -> tuple[Engine, Session]:
    session = Session.scratch(tmp_path / "outputs")
    return Engine(twin, session.datastore, EventBus()), session


def test_the_driver_stops_a_jog_on_every_exit_path(tmp_path: Path) -> None:
    twin = _twin()
    engine, session = _engine(tmp_path, twin)
    result = engine.run(_JogThenScan(), {})
    assert result.summary == {"moving": True}
    assert not twin.get_piezo_state().moving  # stopped by the driver, not the plan
    with pytest.raises(RecipeError, match="fell over"):
        engine.run(_JogThenScan(), {"fail": True})
    assert not twin.get_piezo_state().moving
    engine.run(_JogThenScan(), {"stop_itself": True})
    assert not twin.get_piezo_state().moving
    session.close()


def test_a_jog_past_the_plans_bound_is_refused_before_anything_moves(tmp_path: Path) -> None:
    twin = _twin()
    engine, session = _engine(tmp_path, twin)
    with pytest.raises(RecipeError, match="refused before the stage moved"):
        engine.run(_JogThenScan(), {"vx": 50e-9})
    assert twin.get_piezo_state() == PiezoState()
    engine.outline(_JogThenScan(), {})  # a preview reads and does not jog
    assert twin.get_piezo_state() == PiezoState()
    session.close()


def test_the_hybrid_jogs_the_column_and_mirrors_the_twin() -> None:
    column, twin = _twin(), _twin()
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="unused"), inner=column, twin=twin)
    hybrid.start_piezo_jog(1e-9, 0.0)
    assert column.get_piezo_state().jogging and twin.get_piezo_state().jogging
    hybrid.stop_piezo_jog()
    assert not column.get_piezo_state().jogging and not twin.get_piezo_state().jogging


# -- the column's adapter, on a fake piezo -------------------------------------------


class _FakePiezo:
    def __init__(self) -> None:
        self.position = SimpleNamespace(x=1e-9, y=-2e-9)
        self.is_moving = False
        self.jogging_velocity = SimpleNamespace(x=0.0, y=0.0)
        self.calls: list[str] = []

    def get_axis_limits(self, axis: str) -> SimpleNamespace:
        return SimpleNamespace(min=-3e-6, max=3e-6)

    def start_jogging(self, jogging_velocity: object) -> None:
        # The column's signature: the velocity is the argument.
        self.calls.append("start_jogging")
        self.jogging_velocity = jogging_velocity
        self.is_moving = True

    def stop(self) -> None:
        self.calls.append("stop")
        self.is_moving = False


def test_the_column_reads_its_piezo_and_refuses_to_jog_until_the_gate_opens() -> None:
    scope, fake = _adapter()
    piezo = _FakePiezo()
    fake.specimen.piezo_stage = piezo
    assert scope.get_piezo_state() == PiezoState(x=1e-9, y=-2e-9)
    assert scope.get_piezo_limits() == {"x": (-3e-6, 3e-6), "y": (-3e-6, 3e-6)}
    with pytest.raises(NotSupportedError, match="piezo_jog: off"):
        scope.start_piezo_jog(1e-9, 0.0)
    assert piezo.calls == []
    scope.stop_piezo_jog()  # never gated: stopping is never the unsafe direction
    assert piezo.calls == ["stop"]


def test_with_the_gate_open_the_column_starts_jogging_at_the_velocity() -> None:
    scope, fake = _adapter(piezo_jog="on")
    piezo = _FakePiezo()
    fake.specimen.piezo_stage = piezo
    scope.start_piezo_jog(1e-9, -5e-10)
    assert piezo.calls == ["start_jogging"]
    assert (piezo.jogging_velocity.x, piezo.jogging_velocity.y) == (1e-9, -5e-10)
    state = scope.get_piezo_state()
    assert state.moving and (state.vx, state.vy) == (1e-9, -5e-10)


def test_the_board_shows_the_piezo_and_ambers_a_jog_left_running() -> None:
    from autoacem.status import read_column_status

    twin = _twin()
    entry = read_column_status(twin, backend="twin").get("piezo")
    assert entry is not None and (entry.state, entry.value) == ("ok", "at (+0.00, +0.00) nm")
    twin.start_piezo_jog(1e-10, 0.0)
    entry = read_column_status(twin, backend="twin").get("piezo")
    assert entry is not None and entry.state == "attention" and "jogging" in entry.value
