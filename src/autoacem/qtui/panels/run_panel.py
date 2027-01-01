"""Recipe launcher panel: pick a recipe, tune params, run, watch, read the outcome.

The parameter form is generated from the recipe's Params JSON schema by
``forms.ParamsForm`` — the same schema that drives the web form and MCP
tools, so the console never grows its own parameter vocabulary.

The dock is the current workflow's inspector. Discovery lives in the shared
command browser, leaving room for a scrollable form and always-visible run
controls. Each workflow keeps its draft form for this console's lifetime.

Progress and Stop exist because a plan tells the driver what it is about to
do. The Stop button is honest about its latency: an acquisition in flight is
synchronous by the Microscope contract, so a stop lands at the next step
boundary, never mid-frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..forms import ParamsForm, field_label, format_si
from ..navigation import recipe_title
from ..theme import palette

if TYPE_CHECKING:
    from ...recipes.engine import Recipe, RecipeResult


class RunPanel(QWidget):
    """Current workflow, retained draft forms and persistent execution controls."""

    browse_requested = Signal()
    run_requested = Signal(str, dict)  # (recipe_name, SI params dict)
    stop_requested = Signal()
    preview_requested = Signal(str, dict)  # (recipe_name, SI params dict)

    def __init__(
        self,
        recipes: dict[str, type[Recipe]],
        parent: QWidget | None = None,
        *,
        field_choices: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._recipes = dict(recipes)
        # Runtime choices the schemas cannot know — e.g. the column's actual
        # detector list — offered as editable dropdowns on matching fields.
        self._field_choices = field_choices or {}
        self._current_name: str | None = None
        self._form: ParamsForm | None = None
        self._forms: dict[str, ParamsForm] = {}
        self._running = False
        self._dark = False
        self._status_role = "idle"  # idle | running | finished | stopped | failed
        # Rendered rows are kept so a theme change can repaint them, and so an
        # unchanged progress payload does not tear the form down 10x a second
        # (which would also destroy any text the operator is selecting).
        self._result_rows: list[tuple[str, str]] = []
        self._progress_rows: list[tuple[str, str]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(12)

        self._workflow_meta = QLabel("WORKFLOW")
        self._workflow_meta.setObjectName("dimLabel")
        layout.addWidget(self._workflow_meta)
        self._workflow_title = QLabel("What would you like to do?")
        self._workflow_title.setObjectName("workflowTitle")
        self._workflow_title.setWordWrap(True)
        layout.addWidget(self._workflow_title)
        self._summary_label = QLabel("Browse the workflow library to get started.")
        self._summary_label.setObjectName("dimLabel")
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)
        self._browse_button = QPushButton("Choose workflow…")
        self._browse_button.clicked.connect(self.browse_requested)
        layout.addWidget(self._browse_button)

        # Forms can grow without pushing Run and Stop below the screen.
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(12)
        self._details_scroll = QScrollArea()
        self._details_scroll.setObjectName("workflowScroll")
        self._details_scroll.setWidgetResizable(True)
        self._details_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._details_scroll.setWidget(details)
        layout.addWidget(self._details_scroll, 1)

        # -- parameters -------------------------------------------------------
        self._params_box = QGroupBox("Parameters")
        params_layout = QVBoxLayout(self._params_box)
        params_layout.setContentsMargins(8, 6, 8, 8)
        self._form_box = QVBoxLayout()
        self._form_box.setContentsMargins(0, 0, 0, 0)
        params_layout.addLayout(self._form_box)
        preview_row = QHBoxLayout()
        preview_row.addStretch(1)
        self._preview_button = QPushButton("Preview plan")
        self._preview_button.setFlat(True)
        self._preview_button.setEnabled(False)
        self._preview_button.setToolTip(
            "Derive the steps by running the workflow with every write and "
            "acquisition turned off. Reads happen; the column is not touched."
        )
        self._preview_button.clicked.connect(self._on_preview_clicked)
        preview_row.addWidget(self._preview_button)
        params_layout.addLayout(preview_row)
        details_layout.addWidget(self._params_box)
        self._params_box.hide()

        # -- plan preview -----------------------------------------------------
        self._plan_box = QGroupBox("Plan")
        plan_layout = QVBoxLayout(self._plan_box)
        plan_layout.setContentsMargins(8, 6, 8, 8)
        self._plan_label = QLabel("")
        self._plan_label.setWordWrap(True)
        self._plan_label.setTextFormat(Qt.TextFormat.PlainText)
        plan_layout.addWidget(self._plan_label)
        self._plan_box.setVisible(False)
        details_layout.addWidget(self._plan_box)

        # -- actions ----------------------------------------------------------
        actions = QHBoxLayout()
        self._run_button = QPushButton("Run")
        self._run_button.setObjectName("runButton")
        self._run_button.setEnabled(False)
        self._run_button.clicked.connect(self._on_run_clicked)
        actions.addWidget(self._run_button)
        self._stop_button = QPushButton("Stop")
        self._stop_button.setObjectName("stopButton")
        self._stop_button.setEnabled(False)
        self._stop_button.setToolTip(
            "Stop after the acquisition in flight. The column is restored and "
            "whatever the workflow already earned and archived is kept."
        )
        self._stop_button.clicked.connect(self._on_stop_clicked)
        actions.addWidget(self._stop_button)
        layout.addLayout(actions)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        # -- progress (only while a run is in flight) -------------------------
        self._progress_box = QGroupBox("Progress")
        progress_layout = QVBoxLayout(self._progress_box)
        progress_layout.setContentsMargins(8, 6, 8, 8)
        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setRange(0, 0)  # indeterminate until a Mark arrives
        progress_layout.addWidget(self._progress_bar)
        self._progress_form = QFormLayout()
        self._progress_form.setContentsMargins(0, 4, 0, 0)
        self._progress_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        progress_layout.addLayout(self._progress_form)
        self._progress_box.setVisible(False)
        details_layout.addWidget(self._progress_box)

        # -- result -----------------------------------------------------------
        self._result_box = QGroupBox("Result")
        self._result_form = QFormLayout(self._result_box)
        self._result_form.setContentsMargins(8, 6, 8, 8)
        self._result_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._result_box.setVisible(False)
        details_layout.addWidget(self._result_box)

        details_layout.addStretch(1)
        self._apply_status_style()

    # -- interaction ---------------------------------------------------------

    def select_recipe(self, name: str) -> bool:
        """Prepare a workflow without running it; keep each workflow's draft."""
        if name not in self._recipes or (self._running and name != self._current_name):
            return False
        if name == self._current_name:
            return True
        if self._form is not None:
            self._form_box.removeWidget(self._form)
            self._form.hide()
        self._plan_box.setVisible(False)
        self._result_box.setVisible(False)
        self._status.setText("")
        self._current_name = name
        recipe_cls = self._recipes[name]
        self._workflow_title.setText(recipe_title(name, recipe_cls))
        self._workflow_meta.setText(
            f"{recipe_cls.category.upper()}  ·  {recipe_cls.optical_mode.value.upper()}"
        )
        self._summary_label.setText(recipe_cls.summary)
        self._browse_button.setText("Change workflow…")
        if name not in self._forms:
            form = ParamsForm(recipe_cls.Params.model_json_schema(), choices=self._field_choices)
            form.changed.connect(lambda: self._plan_box.setVisible(False))
            self._forms[name] = form
        self._form = self._forms[name]
        self._form_box.addWidget(self._form)
        self._form.show()
        self._params_box.show()
        self._details_scroll.verticalScrollBar().setValue(0)
        self._update_run_enabled()
        return True

    def set_params(self, params: dict[str, Any]) -> None:
        """Fill the current form from SI parameters (nested groups included)."""
        if self._form is not None:
            self._form.set_values(params)

    @property
    def current_recipe(self) -> str | None:
        return self._current_name

    def current_params(self) -> dict[str, Any]:
        return self._form.values() if self._form is not None else {}

    def _on_preview_clicked(self) -> None:
        if self._current_name is None or self._form is None:
            return
        self.preview_requested.emit(self._current_name, self._form.values())

    def show_plan(self, outline: dict[str, Any]) -> None:
        """Render a derived step list. Never hand-written, so it cannot drift."""
        steps = outline.get("steps") or []
        lines = []
        for index, step in enumerate(steps, 1):
            count = step.get("count") or 1
            times = f"  x{count}" if count > 1 else ""
            lines.append(f"{index}. {step.get('label', '?')}{times}")
        if not lines:
            lines.append("no steps reported")
        acquisitions = outline.get("acquisitions")
        if acquisitions is not None:
            # Never "at most": a dry run scores synthetic zero frames, so no
            # candidate is ever accepted and every search terminates on
            # step-halving instead of running toward its iteration cap. The
            # number it produces is the shortest path, never the longest.
            word = "exactly" if outline.get("exact") else "at least"
            lines.append(f"\u2014 {word} {acquisitions} acquisitions")
        if outline.get("truncated"):
            lines.append(
                "TRUNCATED: the preview gave up part way, so the list above is "
                "not the whole workflow"
            )
        elif outline.get("approximate"):
            lines.append(
                "approximate: this workflow branches on what it measures, "
                "which a preview cannot know"
            )
        self._plan_label.setText("\n".join(lines))
        self._plan_box.setVisible(True)

    def _on_run_clicked(self) -> None:
        if self._current_name is None or self._form is None:
            return
        self.run_requested.emit(self._current_name, self._form.values())

    def _on_stop_clicked(self) -> None:
        self._stop_button.setEnabled(False)
        self._status.setText("Stopping after this frame…")
        self.stop_requested.emit()

    def _update_run_enabled(self) -> None:
        ready = not self._running and self._current_name is not None
        self._run_button.setEnabled(ready)
        self._preview_button.setEnabled(ready)

    # -- run lifecycle -------------------------------------------------------

    def set_running(self, running: bool) -> None:
        self._running = running
        self._browse_button.setEnabled(not running)
        self._params_box.setEnabled(not running)
        self._update_run_enabled()
        self._stop_button.setEnabled(running)
        if running:
            self._status_role = "running"
            self._status.setText("Running…")
            self._result_rows = []
            self._clear_form(self._result_form)
            self._result_box.setVisible(False)
            self._progress_rows = []
            self._clear_form(self._progress_form)
            self._progress_bar.setRange(0, 0)
            self._progress_bar.setFormat("")
            self._progress_box.setVisible(True)
            self._apply_status_style()
        else:
            self._progress_box.setVisible(False)

    def show_progress(self, payload: dict[str, Any] | None) -> None:
        """Render one driver progress payload. Scalars only; never arrays.

        Only ``Mark`` payloads are rendered. Other messages reach the callback
        on a rate-limited basis and carry no step context, so showing them
        would replace "climb defocus, 14 of 48" with a bare message name.
        """
        if not payload or not self._running or payload.get("kind") != "Mark":
            return
        index = payload.get("index")
        total = payload.get("total")
        if isinstance(index, int) and isinstance(total, int) and total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(min(index, total))
            self._progress_bar.setFormat(f"%v / {total}")
        rows: list[tuple[str, str]] = []
        label = payload.get("label")
        if isinstance(label, str) and label:
            rows.append(("Step", label))
        for key, value in payload.items():
            if key in {"seq", "kind", "label", "index", "total"}:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append((field_label(key), format_si(key, value)))
        if rows == self._progress_rows:
            return  # nothing changed: leave the widgets (and any selection) alone
        self._progress_rows = rows
        self._set_form_rows(self._progress_form, rows)

    def show_finished(self, result: RecipeResult) -> None:
        self._status_role = "stopped" if result.stopped else "finished"
        kept = result.summary.get("kept") if result.stopped else None
        if result.stopped:
            text = "Stopped"
            if kept:
                text += f" — kept {', '.join(field_label(k) for k in kept)}"
            elif result.data_keys:
                # "everything restored" next to a panel full of this run's
                # frames reads as if the data went too. It did not.
                text += " — column restored; archived data stands"
            else:
                text += " — column restored, nothing archived"
            if result.summary.get("restore_failed"):
                text = f"Stopped, but state restore FAILED: {result.summary['restore_failed']}"
                self._status_role = "failed"
        else:
            text = "Finished"
            # A run that finished but says its images may not mean what they
            # look like (the idpc workflow's low-signal and unmeasured-baseline
            # notes) is amber, not green: the rows below carry the sentences.
            warnings = result.summary.get("warnings")
            if warnings:
                count = len(warnings)
                text = f"Finished with {count} warning{'s' if count > 1 else ''} — see Warnings"
                self._status_role = "stopped"
        self._status.setText(text)
        self._result_rows = [
            (field_label(key), self._render_value(key, value))
            for key, value in result.summary.items()
        ]
        self._set_form_rows(self._result_form, self._result_rows)
        self._result_box.setVisible(True)
        self._apply_status_style()

    @staticmethod
    def _render_value(key: str, value: object) -> str:
        # Long collections (tile keys, per-frame metrics, grid records) belong
        # in the Results panel and the archive, not in a summary wall of text.
        if isinstance(value, (list, tuple)):
            if not value:
                return "—"
            if len(value) > 4:
                numbers = [v for v in value if isinstance(v, (int, float))]
                if len(numbers) == len(value) and numbers:
                    return (
                        f"{len(value)} values · "
                        f"{format_si(key, min(numbers))}…{format_si(key, max(numbers))}"
                    )
                return f"{len(value)} items"
            return ", ".join(format_si(key, item) for item in value)
        if isinstance(value, dict):
            return f"{len(value)} entries" if value else "—"
        return format_si(key, value)

    def show_failed(self, error: str) -> None:
        self._status_role = "failed"
        self._status.setText(f"Failed: {error}")
        self._result_rows = []
        self._clear_form(self._result_form)
        self._result_box.setVisible(False)
        self._apply_status_style()

    def summary_rows(self) -> list[tuple[str, str]]:
        """The rendered result rows as (label, value) pairs."""
        rows: list[tuple[str, str]] = []
        for index in range(self._result_form.rowCount()):
            label = self._result_form.itemAt(index, QFormLayout.ItemRole.LabelRole)
            field = self._result_form.itemAt(index, QFormLayout.ItemRole.FieldRole)
            if label is None or field is None:
                continue
            rows.append((label.widget().text(), field.widget().text()))
        return rows

    # -- form helpers --------------------------------------------------------

    @staticmethod
    def _clear_form(form: QFormLayout) -> None:
        while form.rowCount():
            form.removeRow(0)

    def _set_form_rows(self, form: QFormLayout, rows: list[tuple[str, str]]) -> None:
        self._clear_form(form)
        p = palette(self._dark)
        for name, value in rows:
            caption = QLabel(name)
            caption.setStyleSheet(f"color: {p.dim};")
            field = QLabel(value)
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            field.setWordWrap(True)
            form.addRow(caption, field)

    # -- theme ---------------------------------------------------------------

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        # Row captions are painted with the palette's dim colour, so they have
        # to be re-rendered or they keep the previous theme's ink.
        self._set_form_rows(self._result_form, self._result_rows)
        self._set_form_rows(self._progress_form, self._progress_rows)
        self._apply_status_style()

    def _apply_status_style(self) -> None:
        p = palette(self._dark)
        color = {
            "running": p.busy,
            "finished": p.ok,
            "stopped": p.busy,
            "failed": p.bad,
        }.get(self._status_role, p.dim)
        self._status.setStyleSheet(f"color: {color};")


__all__ = ["RunPanel"]
