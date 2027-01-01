"""Detector insertion as ordinary state: read, set, shown, and put back by the snapshot.

Every STEM detector may be in the beam at once — they only shadow
each other — so insertion gets the blanker's
treatment: a read, a write, a row on the board, a button on the dock,
and a place in the snapshot the engine restores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import BaseModel

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import AutoScriptBackendConfig, HybridBackendConfig, TwinBackendConfig
from autoacem.errors import AdapterError, NotSupportedError
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, ScanSettings
from autoacem.plans import InsertDetector, Mark, Plan, ReadDetector, insert_detectors
from autoacem.plans.testing import run_scripted
from autoacem.recipes import Engine, Idpc, Recipe
from autoacem.session import Session
from autoacem.status import read_column_status
from test_autoscript_adapter import FakeClient, FakeInsertionState, _adapter

_SETTINGS = ScanSettings(size_px=16, dwell_time_s=1e-6)


def _twin(**updates: object) -> TwinMicroscope:
    config = TwinBackendConfig(seed=1, particle_count=10, **updates)  # type: ignore[arg-type]
    return TwinMicroscope(config)


def _wave(**updates: object) -> TwinMicroscope:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 30e-3,
        "smatrix_interpolation": 2,
        "smatrix_cache_dir": None,
    }
    values.update(updates)
    twin = TwinMicroscope(TwinBackendConfig(**values))  # type: ignore[arg-type]
    twin.set_field_of_view(3e-9)
    twin.set_defocus(0.0)
    return twin


# -- the twin ------------------------------------------------------------------


def test_the_twin_starts_with_every_detector_in_and_moves_them_on_request() -> None:
    events = EventBus()
    seen: list[str] = []
    twin = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10), events=events)
    events.subscribe(lambda event: seen.append(event.payload.get("name", "")))
    assert {name: twin.get_detector_insertion(name) for name in twin.list_stem_detectors()} == {
        "HAADF": "inserted",
        "BF-S": "inserted",
        "DF-S": "inserted",
    }
    twin.set_detector_inserted("BF-S", False)
    twin.set_detector_inserted("BF-S", False)  # idempotent: no second move
    assert twin.get_detector_insertion("BF-S") == "retracted"
    twin.set_detector_inserted("BF-S", True)
    assert twin.get_detector_insertion("BF-S") == "inserted"
    assert seen.count("retract_detector") == 1 and seen.count("insert_detector") == 1


def test_a_segment_or_an_unknown_name_is_refused_by_name() -> None:
    twin = _twin()
    with pytest.raises(AdapterError, match="segment moves with its detector"):
        twin.set_detector_inserted("BF-S/Inner1", True)
    with pytest.raises(AdapterError, match="no STEM detector named 'EDS'"):
        twin.get_detector_insertion("EDS")


def test_a_whole_retracted_detector_reads_zeros() -> None:
    twin = _twin()
    lit = twin.acquire_stem_frames(_SETTINGS, ["HAADF"])[0].data
    assert lit.max() > 0
    twin.set_detector_inserted("HAADF", False)
    frame = twin.acquire_stem_frames(_SETTINGS, ["HAADF"])[0]
    assert frame.data.dtype == np.uint16 and not frame.data.any()
    assert twin.get_detector_insertion("HAADF") == "retracted"  # the whole call does not insert


def test_a_segment_acquisition_inserts_its_detector_and_leaves_it_in() -> None:
    """The server inserts to acquire and does not retract."""
    twin = _wave()
    twin.set_detector_inserted("BF-S", False)
    assert not twin.acquire_stem_frames(_SETTINGS, ["BF-S"])[0].data.any()
    frame = twin.acquire_stem_frames(_SETTINGS, ["BF-S/Outer1"])[0]
    assert frame.data.any()
    assert twin.get_detector_insertion("BF-S") == "inserted"


def test_the_snapshot_carries_insertion_and_restore_puts_it_back() -> None:
    twin = _twin()
    twin.set_detector_inserted("DF-S", False)
    snap = twin.snapshot()
    assert snap.detectors == {"HAADF": "inserted", "BF-S": "inserted", "DF-S": "retracted"}
    twin.set_detector_inserted("DF-S", True)
    twin.set_detector_inserted("HAADF", False)
    twin.restore(snap)
    assert twin.get_detector_insertion("DF-S") == "retracted"
    assert twin.get_detector_insertion("HAADF") == "inserted"
    # A foreign snapshot that knows nothing about insertion leaves it alone,
    # and a name or a word the twin cannot act on is skipped.
    twin.restore(snap.model_copy(update={"detectors": None}))
    assert twin.get_detector_insertion("DF-S") == "retracted"
    twin.restore(snap.model_copy(update={"detectors": {"EDS": "retracted", "BF-S": "moving"}}))
    assert twin.get_detector_insertion("BF-S") == "inserted"


# -- the engine and the plan protocol -------------------------------------------


class _InsertOne(Recipe):
    name: ClassVar[str] = "insert_one_test"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        detector: str = "HAADF"
        inserted: bool = True

    def plan(self, params: _InsertOne.Params) -> Plan[dict[str, Any]]:
        found = yield ReadDetector(detector=params.detector)
        yield InsertDetector(detector=params.detector, inserted=params.inserted)
        now = yield ReadDetector(detector=params.detector)
        return {"found": found, "now": now}


def test_a_run_moves_a_detector_and_the_engine_puts_it_back(tmp_path: Path) -> None:
    twin = _twin()
    twin.set_detector_inserted("HAADF", False)
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    result = engine.run(_InsertOne(), {"detector": "HAADF"})
    assert result.summary == {"found": "retracted", "now": "inserted"}
    assert twin.get_detector_insertion("HAADF") == "retracted"
    result = engine.run(_InsertOne(), {"detector": "BF-S", "inserted": False})
    assert result.summary == {"found": "inserted", "now": "retracted"}
    assert twin.get_detector_insertion("BF-S") == "inserted"
    # A preview reads and does not move.
    twin.set_detector_inserted("DF-S", False)
    engine.outline(_InsertOne(), {"detector": "DF-S"})
    assert twin.get_detector_insertion("DF-S") == "retracted"
    session.close()


def test_insert_detectors_moves_only_what_is_out() -> None:
    state = {"BF-S": "retracted", "DF-S": "inserted"}
    moves: list[tuple[str, bool]] = []

    def respond(msg: object) -> object:
        if isinstance(msg, ReadDetector):
            return state[msg.detector]
        if isinstance(msg, InsertDetector):
            moves.append((msg.detector, msg.inserted))
        return None

    messages, found = run_scripted(insert_detectors(("BF-S", "DF-S")), respond)
    assert found == {"BF-S": "retracted", "DF-S": "inserted"}
    assert moves == [("BF-S", True)]
    assert [m.label for m in messages if isinstance(m, Mark)] == ["insert BF-S"]
    state["BF-S"] = "inserted"
    moves.clear()
    messages, _ = run_scripted(insert_detectors(("BF-S", "DF-S")), respond)
    assert moves == [] and not any(isinstance(m, Mark) for m in messages)


def test_idpc_inserts_the_panther_once_and_leaves_it_as_found(tmp_path: Path) -> None:
    twin = _wave()
    for name in ("BF-S", "DF-S"):
        twin.set_detector_inserted(name, False)
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(twin, session.datastore, EventBus())
    result = engine.run(Idpc(), {"size_px": 64, "dwell_time_s": 4e-6, "dark_size_px": 32})
    assert result.summary["detectors_found"] == {"BF-S": "retracted", "DF-S": "retracted"}
    assert result.summary["beam_signal"] > 0.0
    assert twin.get_detector_insertion("BF-S") == "retracted"
    assert twin.get_detector_insertion("DF-S") == "retracted"
    session.close()


# -- the column's adapter, on the recorded fake --------------------------------


def test_autoscript_reads_and_moves_a_detector_and_reads_it_back() -> None:
    scope, fake = _adapter()
    bf = fake.detectors.proxy("BF-S")
    assert scope.get_detector_insertion("BF-S") == "retracted"
    scope.set_detector_inserted("BF-S", True)
    scope.set_detector_inserted("BF-S", True)
    assert bf.inserts == 1 and scope.get_detector_insertion("BF-S") == "inserted"
    scope.set_detector_inserted("BF-S", False)
    assert bf.retracts == 1
    with pytest.raises(AdapterError, match="a segment moves with its detector"):
        scope.get_detector_insertion("BF-S/Inner1")


def test_autoscript_reads_a_vendor_enum_state() -> None:
    fake_client = FakeClient(state_type=FakeInsertionState)
    scope = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake-host"), client_factory=lambda: fake_client
    )
    assert scope.get_detector_insertion("DF-S") == "retracted"
    scope.set_detector_inserted("DF-S", True)
    assert fake_client.detectors.proxy("DF-S").insertion_state is FakeInsertionState.INSERTED


def test_autoscript_refuses_a_move_that_does_not_happen() -> None:
    scope, fake = _adapter()
    stuck = fake.detectors.proxy("HAADF")
    stuck.insert = lambda: None  # the call returns and nothing moves
    with pytest.raises(AdapterError, match="asked to insert HAADF; it reads 'retracted'"):
        scope.set_detector_inserted("HAADF", True)
    fixed = fake.detectors.proxy("DF-S")
    fixed.is_insertable = False
    with pytest.raises(AdapterError, match="is_insertable False"):
        scope.set_detector_inserted("DF-S", True)
    assert fixed.inserts == 0


def test_autoscript_snapshot_and_restore_cover_insertion() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Stem"
    snap = scope.snapshot()
    assert snap.detectors == {"BF-S": "retracted", "DF-S": "retracted", "HAADF": "retracted"}
    scope.set_detector_inserted("BF-S", True)
    scope.set_detector_inserted("HAADF", True)
    scope.restore(snap)
    assert {name: scope.get_detector_insertion(name) for name in snap.detectors} == snap.detectors


def test_autoscript_restore_puts_the_rest_back_before_naming_a_stuck_detector() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Stem"
    scope.blank_beam()
    snap = scope.snapshot()
    scope.set_detector_inserted("BF-S", True)
    scope.unblank_beam()
    fake.detectors.proxy("BF-S").retract_raises = True
    with pytest.raises(AdapterError, match="except detector insertion: BF-S"):
        scope.restore(snap)
    assert scope.is_beam_blanked()  # the blanker went back first


def test_a_snapshot_survives_a_detector_it_cannot_read() -> None:
    scope, fake = _adapter()
    fake.optics.optical_mode = "Stem"

    class _Unreadable:
        @property
        def insertion_state(self) -> str:
            raise RuntimeError("unlicensed")

    fake.detectors._proxies["HAADF"] = _Unreadable()
    snap = scope.snapshot()
    assert snap.detectors == {"BF-S": "retracted", "DF-S": "retracted"}


def test_the_hybrid_moves_the_column_and_mirrors_the_twin() -> None:
    column, twin = _twin(), _twin()
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="unused"), inner=column, twin=twin)
    hybrid.set_detector_inserted("DF-S", False)
    assert column.get_detector_insertion("DF-S") == "retracted"
    assert twin.get_detector_insertion("DF-S") == "retracted"
    assert hybrid.get_detector_insertion("DF-S") == "retracted"


# -- what the operator sees ----------------------------------------------------


def test_the_board_has_a_row_per_detector() -> None:
    twin = _twin()
    twin.set_detector_inserted("BF-S", False)
    status = read_column_status(twin, backend="twin")
    rows = {e.key: (e.state, e.value) for e in status.by_group("Detection")}
    assert rows["insertion:BF-S"] == ("ok", "retracted")
    assert rows["insertion:HAADF"] == ("ok", "inserted")


def test_an_unfamiliar_word_is_amber_and_a_backend_without_the_read_is_absent() -> None:
    class _Moving(TwinMicroscope):
        def get_detector_insertion(self, detector: str) -> str:
            return "moving" if detector == "DF-S" else super().get_detector_insertion(detector)

    class _Blind(TwinMicroscope):
        def get_detector_insertion(self, detector: str) -> str:
            raise NotSupportedError("no insertion read")

    moving = read_column_status(_Moving(TwinBackendConfig(seed=1)), backend="twin")
    assert moving.get("insertion:DF-S").state == "attention"  # type: ignore[union-attr]
    blind = read_column_status(_Blind(TwinBackendConfig(seed=1)), backend="twin")
    assert blind.get("insertion:HAADF").state == "absent"  # type: ignore[union-attr]


def test_the_dock_moves_a_detector_in_one_click(qtbot) -> None:
    from autoacem.qtui.panels import InstrumentPanel

    twin = _twin()
    panel = InstrumentPanel(twin)
    qtbot.addWidget(panel)
    assert set(panel._detector_rows) == {"HAADF", "BF-S", "DF-S"}
    state, button = panel._detector_rows["BF-S"]
    assert (state.text(), button.text()) == ("inserted", "Retract")
    with qtbot.waitSignal(panel.synced, timeout=2000):
        button.click()
    assert twin.get_detector_insertion("BF-S") == "retracted"
    assert (state.text(), button.text()) == ("retracted", "Insert")
    panel.set_running(True)
    assert not button.isEnabled()
    button.click()  # a click through a disabled lock changes nothing
    assert twin.get_detector_insertion("BF-S") == "retracted"


def test_the_dock_hides_the_group_on_a_backend_without_it(qtbot) -> None:
    from autoacem.qtui.panels import InstrumentPanel

    class _Blind(TwinMicroscope):
        def get_detector_insertion(self, detector: str) -> str:
            raise NotSupportedError("no insertion read")

    panel = InstrumentPanel(_Blind(TwinBackendConfig(seed=1)))
    qtbot.addWidget(panel)
    assert panel._detector_rows == {}
