"""Guards that only matter once the console is pointed at the real column.

Every one of these covers a path that the twin tolerates and a 300 kV column
does not: a control offering travel the stage does not have, a wheel notch
that reaches hardware, an optional vendor read on the window's critical path,
a disconnect underneath a live run, and a mode switch nobody asked for.

Offscreen and twin-only, like the rest of the suite: no display, no hardware.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import AutoAcemError
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode, StagePosition
from autoacem.observation import ObservationLog
from autoacem.plans.params import ScanParams
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.panels import InstrumentPanel
from autoacem.qtui.quantity import UnitSpinBox
from autoacem.recipes.engine import Engine, Recipe, RecipeContext
from autoacem.recipes.single_haadf import SingleHaadf


@pytest.fixture()
def twin():
    mic = TwinMicroscope(TwinBackendConfig(seed=1, particle_count=10))
    yield mic
    mic.close()


@pytest.fixture()
def panel(qtbot, twin) -> InstrumentPanel:
    widget = InstrumentPanel(twin)
    qtbot.addWidget(widget)
    return widget


# -- 1. travel limits --------------------------------------------------------


def test_tilt_spins_stop_at_the_stage_rating(panel: InstrumentPanel) -> None:
    """+/-35 alpha, +/-30 beta. A dock that offers +/-80 on both lets 70 typed
    into Alpha issue one absolute_move to a tilt the holder cannot take.
    """
    alpha, _unit = panel._stage_spins["alpha"]
    beta, _unit = panel._stage_spins["beta"]
    assert (alpha.minimum(), alpha.maximum()) == (-35.0, 35.0)
    assert (beta.minimum(), beta.maximum()) == (-30.0, 30.0)


def test_a_typed_impossible_tilt_is_clamped_at_the_limit(
    panel: InstrumentPanel, twin: TwinMicroscope
) -> None:
    """The clamp has to hold at the point of entry, not just in the tooltip.

    Note what this asserts: the stage DOES move, to the limit. Clamping a
    typed entry is right — the operator asked for a tilt and gets as much of
    it as exists. Clamping a value *read back from the column* is a different
    matter entirely; see the out-of-range tests below.
    """
    alpha, _unit = panel._stage_spins["alpha"]
    alpha.setValue(70.0)  # a plausible slip: two digits, one axis off
    assert alpha.value() == 35.0
    assert twin.get_stage().alpha == pytest.approx(math.radians(35.0), abs=1e-9)


def test_a_value_the_dock_cannot_display_disables_that_control(
    panel: InstrumentPanel, twin: TwinMicroscope
) -> None:
    """The travel limits make Qt's silent clamp dangerous for the first time.

    If the declared limit is tighter than the real stage, setValue() clamps on
    the way IN: the operator sees a plausible wrong number, and their next
    0.1 um nudge commits it, moving the axis by the whole difference. Measured
    before the fix: a stage at 1500 um displayed 1000 um, and one down-step
    became a 500 um move. The value must never be silently commitable.
    """
    twin.move_stage(StagePosition(x=1.5e-3))  # 1500 um, outside the +/-1000 range
    panel.sync()

    spin, _unit = panel._stage_spins["x"]
    assert not spin.isEnabled(), "a clamped display must not be commitable"
    assert "outside" in spin.toolTip()
    assert "outside the range" in panel._status.text()
    assert "X" in panel._status.text()


def test_the_dock_recovers_once_the_axis_is_back_in_range(
    panel: InstrumentPanel, twin: TwinMicroscope
) -> None:
    """The lock is a property of the reading, not a latch."""
    twin.move_stage(StagePosition(x=1.5e-3))
    panel.sync()
    spin, _unit = panel._stage_spins["x"]
    assert not spin.isEnabled()

    twin.move_stage(StagePosition(x=1e-5))
    panel.sync()
    assert spin.isEnabled()
    assert panel._status.text() == ""


def test_linear_axes_are_not_offered_a_hundred_millimetres(
    panel: InstrumentPanel,
) -> None:
    """X/Y/Z ran +/-1e5 um. A stage that travels a couple of mm should not
    accept a number four orders of magnitude past its own frame.
    """
    for axis, limit in (("x", 1000.0), ("y", 1000.0), ("z", 375.0)):
        spin, _unit = panel._stage_spins[axis]
        assert (spin.minimum(), spin.maximum()) == (-limit, limit), axis


def test_defocus_and_corrector_ranges_match_the_column(
    panel: InstrumentPanel,
) -> None:
    """Defocus ran +/-1e6 nm (= +/-1 mm) against a twin that refuses anything
    past 100 um; beam tilt ran +/-1e6 mrad against a 50 mrad cap.
    """
    assert (panel._defocus.minimum(), panel._defocus.maximum()) == (-1e5, 1e5)
    tilt, _unit = panel._controls["beam_tilt.x"]
    assert (tilt.minimum(), tilt.maximum()) == (-50.0, 50.0)


# -- 2. the mouse wheel ------------------------------------------------------


def _wheel(widget, notches: int = 1) -> QWheelEvent:
    return QWheelEvent(
        QPointF(widget.rect().center()),
        QPointF(widget.mapToGlobal(widget.rect().center())),
        QPoint(0, 0),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def test_wheel_over_an_unfocused_field_does_not_write(qtbot, twin) -> None:
    """On the Instrument dock every valueChanged is a write to the column, and
    Qt sends wheel events to whatever is under the cursor. Scrolling the dock
    past Defocus must not adjust it.
    """
    box = UnitSpinBox("nm")
    qtbot.addWidget(box)
    box.setRange(-1e5, 1e5)
    box.setSingleStep(10.0)
    box.setValue(0.0)
    box.wheelEvent(_wheel(box))
    assert box.value() == 0.0, "an unfocused wheel notch must not change the value"


class _Focused(UnitSpinBox):
    """A field the operator has clicked into, without an on-screen window.

    Answering hasFocus() rather than show()ing and activate()ing a real
    top-level window is deliberate. Nothing else in this suite maps a window;
    hundreds of tests share one QApplication, and an exposed, activated,
    focused widget is a session-wide side effect that outlives the test that
    made it. The guard's own logic is `if self.hasFocus()`, so answering that
    question tests exactly the branch, and the no-focus branch below is tested
    against a genuinely unfocused widget.
    """

    def hasFocus(self) -> bool:
        return True


def test_wheel_still_works_once_the_field_has_focus(qtbot) -> None:
    """The guard is only correct if a field the operator is editing still
    responds -- refusing every wheel event would be a different bug.
    """
    box = _Focused("nm")
    qtbot.addWidget(box)
    box.setRange(-1e5, 1e5)
    box.setSingleStep(10.0)
    box.setValue(0.0)
    box.wheelEvent(_wheel(box))
    assert box.value() == 10.0, "a focused field must still be adjustable"


def test_the_wheel_does_not_grant_focus_on_the_way_past(qtbot) -> None:
    """UnitSpinBox inherits Qt's WheelFocus policy, so if a notch could give
    the widget focus the guard would be self-defeating from the second notch.
    """
    box = UnitSpinBox("nm")
    qtbot.addWidget(box)
    box.setRange(-1e5, 1e5)
    box.setSingleStep(10.0)
    box.setValue(0.0)
    for _ in range(3):
        box.wheelEvent(_wheel(box))
        assert not box.hasFocus()
    assert box.value() == 0.0


def test_the_unfocused_wheel_event_is_left_unaccepted(qtbot) -> None:
    """Ignoring rather than swallowing lets the scroll area scroll."""
    box = UnitSpinBox("nm")
    qtbot.addWidget(box)
    event = _wheel(box)
    event.accept()
    box.wheelEvent(event)
    assert not event.isAccepted()


# -- 3. an optional vendor read on the critical path -------------------------


def _config(tmp_path: Path) -> SiteConfig:
    return SiteConfig(
        name="onsite-guards",
        backend=TwinBackendConfig(seed=3, particle_count=40),
        data=DataConfig(root=tmp_path / "outputs"),
    )


@pytest.fixture()
def make_console(qtbot, tmp_path: Path):
    """Build consoles that are guaranteed to release their session.

    Two hazards, both measured on Linux CI, neither visible on Windows.

    A ConsoleWindow owns an instrument client, an event bridge, a JSONL sink
    and an HDF5 store, and none of that is tied to widget destruction — it is
    released in closeEvent. A test that only calls qtbot.addWidget leaves all
    of it open for the rest of the session, and with the close guard a window
    still holding a run id refuses pytest-qt's teardown close outright, so the
    leak is silent. Hence: clear the run id, then close.

    Then destroy it now, rather than leaving it on the deferred-deletion queue.
    Constructing a ConsoleWindow calls apply_console_theme, which calls
    QApplication.setStyleSheet — an APPLICATION-wide restyle that walks every
    widget still in existence, including closed windows whose deleteLater has
    not been processed yet. Let those accumulate across a few dozen tests and
    eventually one is restyled while its C++ half is going away; the process
    dies, and the fault lands in whichever later test next spins an event loop
    long enough to flush the queue, on Linux and not on Windows, and not
    reproducibly. Destroying eagerly keeps the pool empty, and building fewer
    consoles keeps it small.
    """
    windows: list[ConsoleWindow] = []

    def _make(**kwargs) -> ConsoleWindow:
        window = ConsoleWindow(_config(tmp_path), **kwargs)
        qtbot.addWidget(window)
        windows.append(window)
        return window

    yield _make

    for window in windows:
        window._active_run_id = None  # never let the guard block cleanup
        window.close()
        window.deleteLater()
    QApplication.processEvents()  # actually destroy them, before the next test


def test_console_opens_when_the_column_will_not_say_who_it_is(qtbot, make_console, monkeypatch) -> None:
    """describe() reads two vendor attributes, and a column may raise on
    attribute access for anything unlicensed. It is a status-bar nicety; it
    must not be the reason there is no window.
    """

    def refuse(self) -> Any:
        raise AutoAcemError("Valid Analytical license is needed")

    monkeypatch.setattr(TwinMicroscope, "describe", refuse)
    window = make_console()
    assert "identity unavailable" in window._identity_label.text()
    assert "license" in window._identity_label.toolTip()


# -- 4. closing on top of a running recipe -----------------------------------


class _Blocking(Recipe):
    """Holds the worker thread until the test lets go."""

    name = "blocking"
    title = "Blocking"
    category = "acquire"
    summary = "test double"
    optical_mode = OpticalMode.STEM

    release = threading.Event()

    class Params(BaseModel):
        pass

    def run(self, ctx: RecipeContext, params: Any) -> dict[str, Any]:
        self.release.wait(timeout=20.0)
        return {"released": True}


def test_closing_under_a_live_run_is_refused(qtbot, make_console) -> None:
    """close() calls microscope.close(), which disconnects the client the
    worker thread is still using: the recipe's next command raises, the
    engine's restore raises with it, and the column keeps whatever the run
    last wrote.
    """
    _Blocking.release.clear()
    window = make_console(recipes={"blocking": _Blocking})
    window._start_run("blocking", {})
    assert window._active_run_id is not None

    try:
        assert window.close() is False, "the close must be refused, not queued"
        assert window._active_run_id is not None
        assert "close refused" in window.statusBar().currentMessage()
        assert window._run_panel._status.text() != "Failed", (
            "a healthy run must not be reported as failed"
        )
    finally:
        _Blocking.release.set()
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)
    assert window.close() is True, "closing must work again once the run lands"


def test_a_second_close_offers_a_way_out_of_a_run_that_will_not_stop(qtbot, make_console) -> None:
    """A stop is cooperative and lands only at a plan step boundary; the
    AutoScript client sets no socket timeout; and `RunManager._execute` catches
    Exception, not BaseException, so a worker killed by a BaseException leaves
    its record at "running" and never clears the active-run id. Refusing
    forever then made the window permanently unclosable — the only exit was
    killing the process, which skips both the session save and the orderly
    disconnect the guard exists for. The bad outcome has to stay reachable, as
    a choice with its cost named.

    Modelled as a stranded run id rather than a live worker deliberately: that
    IS the unclosable case, and a test that force-disconnects a running worker
    leaves it driving the engine's restore against a closed client, which is a
    process-level crash in a shared pytest session, not a test failure.
    """
    window = make_console()
    window._active_run_id = "stranded"  # a worker that will never report back

    assert window.close() is False, "the first close asks the run to stop"
    assert "close refused" in window.statusBar().currentMessage()

    asked: list[bool] = []
    window._confirm_force_close = lambda: (asked.append(False), False)[1]
    assert window.close() is False, "declining the force close keeps the window"
    assert len(asked) == 1, "the operator is asked exactly once per attempt"

    window._confirm_force_close = lambda: True
    assert window.close() is True, "accepting it must actually close"


def test_the_refused_close_asks_the_run_to_stop(qtbot, make_console) -> None:
    """Refusing without asking would strand an operator who wants to leave."""
    _Blocking.release.clear()
    window = make_console(recipes={"blocking": _Blocking})
    window._start_run("blocking", {})
    run_id = window._active_run_id
    assert run_id is not None
    stops: list[str] = []
    original = window._runs.request_stop
    window._runs.request_stop = lambda rid: (stops.append(rid), original(rid))[1]
    try:
        window.close()
        assert stops == [run_id]
    finally:
        _Blocking.release.set()
        qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)


# -- 5. the unrequested mode switch ------------------------------------------


@pytest.fixture()
def console(make_console) -> ConsoleWindow:
    """One console for the tests below, which only read and cancel.

    Shared deliberately: the number of consoles a session builds is itself a
    hazard (see make_console). Tests that close their window, or that need the
    column broken from the moment of construction, build their own.
    """
    return make_console()


def test_a_run_that_would_switch_modes_asks_first(console) -> None:
    """The engine writes optical mode as a run's first act and never writes it
    back. The column is found in TEM; every shipped recipe declares STEM. One
    click on any menu entry would cost the tuning.
    """
    window = console
    window._microscope.set_optical_mode(OpticalMode.TEM)
    window._instrument_panel.sync()
    assert window._instrument_panel.live_mode is OpticalMode.TEM

    asked: list[tuple[OpticalMode, OpticalMode]] = []
    window._confirm_mode_switch = lambda live, wanted: (
        asked.append((live, wanted)),
        False,
    )[1]

    window._start_run("autofocus_hill_climb", {})
    assert asked == [(OpticalMode.TEM, OpticalMode.STEM)]
    assert window._active_run_id is None, "cancelling must not start the run"
    assert window._microscope.get_optical_mode() is OpticalMode.TEM, (
        "the column must be left in the mode the operator found it in"
    )
    assert "TEM" in window._run_panel._status.text()


def test_a_run_in_the_mode_already_live_asks_nothing(qtbot, make_console) -> None:
    """The confirmation must not become noise on the normal path."""
    window = make_console(recipes={"blocking": _Blocking})
    _Blocking.release.set()
    assert window._instrument_panel.live_mode is OpticalMode.STEM

    def fail(live: OpticalMode, wanted: OpticalMode) -> bool:
        raise AssertionError(f"asked about {live} -> {wanted} with nothing to switch")

    window._confirm_mode_switch = fail
    window._start_run("blocking", {})
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)


def test_the_real_confirmation_wording_and_default(console) -> None:
    """Every other test stubs _confirm_mode_switch, so the real one was never
    exercised. Answer the window's own dialog seam instead — never
    QMessageBox itself: patching a PySide type's dictionary can cause a
    delayed segmentation fault in an unrelated test.
    """
    window = console

    seen: list[tuple[str, str]] = []
    window._warn_ok_cancel = lambda title, text: (
        seen.append((title, text)),
        False,  # what Cancel, Esc and the window's X all produce
    )[1]

    assert window._confirm_mode_switch(OpticalMode.TEM, OpticalMode.STEM) is False
    # ...and it stays answerable when the mode could not be read at all.
    assert window._confirm_mode_switch(None, OpticalMode.STEM) is False
    assert window._confirm_force_close() is False

    assert [t for t, _ in seen] == [
        "Switch optical mode?",
        "Switch optical mode?",
        "Close anyway?",
    ]
    assert "TEM" in seen[0][1] and "STEM" in seen[0][1]
    assert "could not be read" in seen[1][1]
    assert "disconnects the instrument client" in seen[2][1]


def test_the_mode_guard_reads_the_column_not_the_stale_label(console) -> None:
    """The dock's label is one sync behind: it does not notice a mode changed
    at the microscope itself, and it stays at the placeholder if the opening
    sync failed. In both cases a label-based guard waves through exactly the
    switch it exists to catch.
    """
    window = console
    # Someone switches to TEM at the microscope. The dock is not told.
    window._microscope.set_optical_mode(OpticalMode.TEM)
    assert window._instrument_panel.live_mode is OpticalMode.STEM  # stale

    asked: list[tuple] = []
    window._confirm_mode_switch = lambda live, wanted: (
        asked.append((live, wanted)),
        False,
    )[1]
    window._start_run("autofocus_hill_climb", {})
    assert asked == [(OpticalMode.TEM, OpticalMode.STEM)], (
        "the guard must consult the column, not the dock's last sync"
    )
    assert window._active_run_id is None
    assert window._microscope.get_optical_mode() is OpticalMode.TEM


def test_an_unreadable_mode_still_asks_rather_than_assuming(
    console, monkeypatch
) -> None:
    """Failing open silently is the one outcome that must not happen: a
    skipped guard is indistinguishable from "the modes already agree"."""
    window = console

    def refuse(self) -> Any:
        raise AutoAcemError("mode read failed")

    monkeypatch.setattr(TwinMicroscope, "get_optical_mode", refuse)
    window._instrument_panel._mode_label.setText("—")  # dock never synced either

    asked: list[tuple] = []
    window._confirm_mode_switch = lambda live, wanted: (
        asked.append((live, wanted)),
        False,
    )[1]
    window._start_run("autofocus_hill_climb", {})
    assert asked == [(None, OpticalMode.STEM)]
    assert window._active_run_id is None


# -- 6. the scan-parameter ceiling -------------------------------------------


def test_scan_params_refuse_impossible_sizes_and_dwells() -> None:
    """These ceilings exist on ScanSettings, but that is built inside plan() —
    after the engine has already switched optical mode. Mirroring them onto
    the params model moves the refusal ahead of the first write.
    """
    with pytest.raises(ValidationError):
        ScanParams(size_px=100_000)
    with pytest.raises(ValidationError):
        ScanParams(size_px=8)
    with pytest.raises(ValidationError):
        ScanParams(dwell_time_s=0.0)
    with pytest.raises(ValidationError):
        ScanParams(dwell_time_s=60.0)  # a slipped unit: 60 s/px, not 60 us/px
    assert ScanParams(size_px=2048, dwell_time_s=4e-6).size_px == 2048


def test_a_bad_scan_size_is_refused_before_the_mode_is_written(tmp_path: Path) -> None:
    """The whole point of the ceiling: no vendor write happens first.

    Driven through the engine rather than the console. The invariant is an
    engine one — Engine._validate_params runs before the optical-mode write —
    and proving it here needs no Qt at all.
    """
    events = EventBus()
    twin = TwinMicroscope(TwinBackendConfig(seed=3, particle_count=10))
    store = DataStore(tmp_path / "outputs", events=events)
    engine = Engine(twin, store, events, ObservationLog(tmp_path / "outputs"))
    try:
        twin.set_optical_mode(OpticalMode.TEM)
        with pytest.raises(Exception):  # noqa: B017 — any refusal will do
            engine.run(SingleHaadf(), {"size_px": 100_000})
        assert twin.get_optical_mode() is OpticalMode.TEM, (
            "params must be validated before the engine writes optical mode"
        )
    finally:
        twin.close()


def test_the_form_offers_the_bounded_range(qtbot) -> None:
    """A bound the schema knows about should reach the operator's spin box."""
    from autoacem.qtui.forms import ParamsForm

    form = ParamsForm(ScanParams.model_json_schema())
    qtbot.addWidget(form)
    spin, _kind, _unit = form._widgets["size_px"]
    assert spin.maximum() == 8192
    assert spin.minimum() == 16
