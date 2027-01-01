"""The console's Twin menu loads a sample; the dialog turns fields into a SampleSpec."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog

from autoacem.config import DataConfig, SampleSpec, SiteConfig, TwinBackendConfig
from autoacem.errors import SessionError
from autoacem.qtui import console as console_module
from autoacem.qtui import load_sample_dialog as dialog_module
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.load_sample_dialog import LoadSampleDialog


def _config(root: Path, name: str = "qtui-twin") -> SiteConfig:
    return SiteConfig(
        name=name,
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=root / "outputs"),
    )


def _load_action(window: ConsoleWindow) -> QAction:
    twin_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Twin")
    return next(a for a in twin_menu.actions() if a.text() == "Load sample…")


class _NoStageMicroscope:
    """A backend with no stage to load; every other door forwards to the twin."""

    def __init__(self, inner: object) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> object:
        if name in {"load_sample", "current_sample"}:
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_dialog_round_trips_a_spec(qtbot) -> None:
    dialog = LoadSampleDialog(
        current=SampleSpec(kind="mos2", seed=4, rotation_rad=0.2, repeats=(3, 2))
    )
    qtbot.addWidget(dialog)
    assert dialog.values() == SampleSpec(kind="mos2", seed=4, rotation_rad=0.2, repeats=(3, 2))
    dialog.kind_combo.setCurrentText("graphene")
    dialog.seed_spin.setValue(9)
    dialog.draw_rotation_check.setChecked(True)
    spec = dialog.values()
    assert spec.kind == "graphene" and spec.seed == 9 and spec.rotation_rad is None


def test_an_untouched_field_hands_back_the_spec_s_own_value(qtbot) -> None:
    """Neither spin box may requantise a value the operator never touched."""
    current = SampleSpec(kind="mos2", vacancy_fraction=0.012345, rotation_rad=0.2)
    dialog = LoadSampleDialog(current=current)
    qtbot.addWidget(dialog)
    assert dialog.values().vacancy_fraction == pytest.approx(0.012345, abs=0.0)
    dialog.vacancy_spin.setValue(0.02)
    assert dialog.values().vacancy_fraction == pytest.approx(0.02)
    dialog.rotation_spin.setValue(30.0)
    assert dialog.values().rotation_rad == pytest.approx(0.5235987755982988)


def test_ok_refuses_a_spec_the_dialog_can_already_see_is_wrong(
    qtbot, monkeypatch, tmp_path
) -> None:
    """A 'file' with no path costs a warning, not the whole form."""

    class _StubMessageBox:
        def __init__(self) -> None:
            self.said: list[str] = []

        def warning(self, parent: object, title: str, text: str) -> None:
            self.said.append(text)

    box = _StubMessageBox()
    monkeypatch.setattr(dialog_module, "QMessageBox", box)
    dialog = LoadSampleDialog(current=SampleSpec(kind="mos2"))
    qtbot.addWidget(dialog)
    dialog.kind_combo.setCurrentText("file")
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert box.said and "needs a path" in box.said[0]
    dialog.path_edit.setText(str(tmp_path / "structure.xyz"))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_console_twin_menu_has_the_action_and_loads_through_the_microscope(
    qtbot, tmp_path: Path
) -> None:
    window = ConsoleWindow(_config(tmp_path))
    qtbot.addWidget(window)
    try:
        twin_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Twin")
        assert "Load sample…" in [a.text() for a in twin_menu.actions()]
        assert _load_action(window).isEnabled() is True
        assert window._load_sample(SampleSpec(kind="au_holey", seed=5)) is True
        assert window._microscope.current_sample().kind == "au_holey"
        assert "au_holey" in window.statusBar().currentMessage()
        window._active_run_id = "busy"
        assert window._load_sample(SampleSpec(kind="nanoparticles")) is False
        assert window._microscope.current_sample().kind == "au_holey"
        window._active_run_id = None
        # the analytic twin has no renderer for graphene and refuses it
        assert window._load_sample(SampleSpec(kind="graphene")) is False
        assert (
            "graphene" in window.statusBar().currentMessage()
            or "analytic" in window.statusBar().currentMessage()
        )
    finally:
        window.close()


def test_a_session_that_cannot_record_the_swap_still_reports_it(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """The sample is on the stage: the bookkeeping failure rides along, it does not replace it."""
    window = ConsoleWindow(_config(tmp_path, name="qtui-offline-door"))
    qtbot.addWidget(window)

    def _offline(spec: SampleSpec) -> None:
        raise SessionError("the session folder is not writable")

    monkeypatch.setattr(window._session, "record_twin_sample", _offline)
    try:
        assert window._load_sample(SampleSpec(kind="au_holey", seed=5)) is True
        message = window.statusBar().currentMessage()
        assert "sample loaded: au_holey (seed 5)" in message
        assert "did not record it: the session folder is not writable" in message
        assert window._microscope.current_sample().kind == "au_holey"
    finally:
        window.close()


def test_the_action_is_greyed_out_on_a_backend_with_no_stage(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    build = console_module.create_microscope
    monkeypatch.setattr(
        console_module, "create_microscope", lambda config: _NoStageMicroscope(build(config))
    )
    window = ConsoleWindow(_config(tmp_path, name="qtui-no-stage"))
    qtbot.addWidget(window)
    try:
        assert _load_action(window).isEnabled() is False
        window._on_load_sample()  # the entry can still be reached by shortcut or script
        assert "no sample to load" in window.statusBar().currentMessage()
        assert window._load_sample(SampleSpec(kind="mos2")) is False
    finally:
        window.close()


def test_dialog_lists_only_the_kinds_this_physics_renders(qtbot) -> None:
    """An analytic twin draws seven worlds (a scene half grid among them, DESIGN §3.38); a
    wave twin builds eight; unsaid lists all."""
    analytic = LoadSampleDialog(current=SampleSpec(kind="mos2"), physics="analytic")
    qtbot.addWidget(analytic)
    listed = [analytic.kind_combo.itemText(i) for i in range(analytic.kind_combo.count())]
    assert listed == [
        "nanoparticles", "au_holey", "au_film", "half_grid", "scene_half_grid", "transfer_grid",
        "mos2",
    ]  # fmt: skip
    assert analytic.kind_combo.currentText() == "mos2"
    assert "physics 'analytic'" in analytic.physics_note.text()
    assert "physics: wave" in analytic.physics_note.text()
    assert "ws2" in analytic.physics_note.text() and "graphene" in analytic.physics_note.text()

    wave = LoadSampleDialog(current=SampleSpec(kind="ws2"), physics="wave")
    qtbot.addWidget(wave)
    listed = [wave.kind_combo.itemText(i) for i in range(wave.kind_combo.count())]
    assert listed == ["mos2", "ws2", "mose2", "wse2", "graphene", "bilayer", "mapbi3", "file"]
    assert wave.kind_combo.currentText() == "ws2"

    unsaid = LoadSampleDialog(current=SampleSpec(kind="mos2"))
    qtbot.addWidget(unsaid)
    assert unsaid.kind_combo.count() == len(dialog_module.kinds_for(None)) == 14
    assert unsaid.physics_note.isHidden()


def test_a_refused_load_is_said_where_ok_was_pressed(qtbot, tmp_path: Path, monkeypatch) -> None:
    """The menu route hands the dialog this twin's physics, and a refusal gets a dialog back.

    The twin here is analytic; the stub dialog answers with graphene, which
    it cannot draw. A status-bar line alone is easy to miss
    and reads as "Ok did nothing".
    """
    seen: dict[str, object] = {}

    class _StubDialog:
        def __init__(self, *, current: SampleSpec, physics: str | None, parent: object) -> None:
            seen["physics"] = physics
            seen["current"] = current

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

        def values(self) -> SampleSpec:
            return SampleSpec(kind="graphene")

    monkeypatch.setattr(dialog_module, "LoadSampleDialog", _StubDialog)
    window = ConsoleWindow(_config(tmp_path, name="qtui-refusal"))
    qtbot.addWidget(window)
    warned: list[tuple[str, str]] = []
    window._warn = lambda title, text: warned.append((title, text))  # on the instance
    try:
        window._on_load_sample()
        assert seen["physics"] == "analytic"
        assert seen["current"] == window._microscope.current_sample()
        assert window._microscope.current_sample().kind == "nanoparticles"
        assert warned and warned[0][0] == "Load sample"
        assert "graphene" in warned[0][1] and "analytic" in warned[0][1]
        assert warned[0][1] == window.statusBar().currentMessage()
    finally:
        window.close()


# -- the bilayer: its angle is a cell, and the dialog offers the cells ----------


def test_the_bilayer_rows_are_read_only_when_a_bilayer_is_chosen(qtbot) -> None:
    dialog = LoadSampleDialog(current=SampleSpec(kind="mos2"), physics="wave")
    qtbot.addWidget(dialog)
    for widget in (
        dialog.bottom_combo,
        dialog.top_combo,
        dialog.twist_combo,
        dialog.stacking_combo,
    ):
        assert widget.isEnabled() is False
    assert dialog.repeats_x.isEnabled() and dialog.vacancy_spin.isEnabled()
    dialog.kind_combo.setCurrentText("bilayer")
    for widget in (
        dialog.bottom_combo,
        dialog.top_combo,
        dialog.twist_combo,
        dialog.stacking_combo,
    ):
        assert widget.isEnabled() is True
    # The moiré cell IS the repeat, and a bilayer takes no vacancies: greyed, not hidden.
    assert dialog.repeats_x.isEnabled() is False and dialog.vacancy_spin.isEnabled() is False
    assert dialog.rotation_spin.isEnabled() is False  # "drawn from the seed" is checked
    dialog.draw_rotation_check.setChecked(False)
    assert dialog.rotation_spin.isEnabled() is True  # the whole stack still turns
    dialog.kind_combo.setCurrentText("file")
    assert dialog.path_edit.isEnabled() and dialog.twist_combo.isEnabled() is False


def test_the_twist_combo_lists_commensurate_cells_by_angle_and_hands_back_the_pair(
    qtbot,
) -> None:
    dialog = LoadSampleDialog(current=SampleSpec(kind="bilayer"), physics="wave")
    qtbot.addWidget(dialog)
    pairs = [dialog.twist_combo.itemData(i) for i in range(dialog.twist_combo.count())]
    labels = [dialog.twist_combo.itemText(i) for i in range(dialog.twist_combo.count())]
    assert (3, 2) in pairs and (2, 1) in pairs and (5, 1) in pairs
    assert dialog.twist() == (3, 2)  # the shipped default, and what the spec says
    assert labels[pairs.index((3, 2))] == "(3, 2)  13.17° R · moiré 13.8 Å · 228 atoms"
    assert labels[pairs.index((5, 1))] == "(5, 1)  42.10° H · moiré 10.2 Å · 372 atoms"
    angles = [dialog_module.twist_angle_rad(*pair) for pair in pairs]
    assert angles == sorted(angles)  # by angle, nearest first — the table's own order
    assert all(m > n >= 1 for m, n in pairs)
    dialog.twist_combo.setCurrentIndex(pairs.index((2, 1)))
    dialog.stacking_combo.setCurrentText("AB")
    dialog.top_combo.setCurrentText("ws2")
    spec = dialog.values()
    assert spec.kind == "bilayer" and spec.twist == (2, 1)
    assert spec.layers == ("mos2", "ws2") and spec.stacking == "AB"


def test_the_twist_labels_follow_the_bottom_layer_and_keep_the_choice(qtbot) -> None:
    dialog = LoadSampleDialog(current=SampleSpec(kind="bilayer", twist=(2, 1)), physics="wave")
    qtbot.addWidget(dialog)
    assert dialog.twist() == (2, 1)
    assert "moiré 8.4 Å" in dialog.twist_combo.currentText()  # a = 3.160 Å, MoS2
    dialog.bottom_combo.setCurrentText("mose2")  # a = 3.290 Å: the same cell, a longer beat
    assert dialog.twist() == (2, 1)
    assert "moiré 8.7 Å" in dialog.twist_combo.currentText()


def test_a_twist_past_the_table_is_still_the_one_on_the_stage(qtbot) -> None:
    """The service takes any coprime pair; the dialog must open on it, not on a neighbour."""
    dialog = LoadSampleDialog(current=SampleSpec(kind="bilayer", twist=(11, 10)), physics="wave")
    qtbot.addWidget(dialog)
    assert dialog.twist() == (11, 10)
    assert dialog.values().twist == (11, 10)
    pairs = [dialog.twist_combo.itemData(i) for i in range(dialog.twist_combo.count())]
    assert pairs[0] == (11, 10)  # 3.15 degrees: the smallest angle listed, so first


def test_the_analytic_grain_greys_what_it_draws_from_the_seed(qtbot) -> None:
    """The analytic MoS2 world takes its rotation from the seed and tiles no supercell."""
    dialog = LoadSampleDialog(current=SampleSpec(kind="mos2"), physics="analytic")
    qtbot.addWidget(dialog)
    assert dialog.vacancy_spin.isEnabled() is True
    assert dialog.rotation_spin.isEnabled() is False
    assert dialog.draw_rotation_check.isEnabled() is False
    assert dialog.repeats_x.isEnabled() is False
    dialog.kind_combo.setCurrentText("nanoparticles")
    assert dialog.vacancy_spin.isEnabled() is False
