"""Compute panel: the session's GPU work, as a table of tasks with a progress line each.

The compute plane's face in the console: what is queued, running, done or
lost on the cluster, one row per task, a progress bar from the worker's
iteration count, and the log tail of the selected task. The panel never
talks to the cluster itself; it renders the manager's records and asks the
manager to act (submit, cancel). Bus events arrive on the GUI
thread through the console's ``EventBridge`` and only tell the panel *when*
to re-read — the records on disk are the truth, so a panel that missed an
event shows the right thing on its next refresh.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..forms import ParamsForm

if TYPE_CHECKING:
    from ...compute.manager import ComputeManager
    from ...compute.protocol import LeaseRecord, TaskRecord
    from ...events import Event

_COLUMNS = ("Task", "Kind", "State", "Progress", "Loss", "Where")
_RESULT_COLUMNS = ("Task", "Series", "Iterations", "Loss", "Pixel (Å)", "Finished")
_LOG_MAX_BLOCKS = 2000
_STATE_ORDER = {"running": 0, "queued": 1, "staged": 2}


def _progress_text(record: TaskRecord) -> str:
    progress = record.progress
    if progress.iteration is None:
        return "—" if record.state in ("staged", "queued") else ""
    if progress.niter:
        return f"{progress.iteration}/{progress.niter}  ({progress.fraction:.0%})"
    return str(progress.iteration)


class ComputePanel(QWidget):
    """Tasks of the session's compute plane; select one to read its log."""

    #: The operator asked for a series to be reconstructed (kind, params).
    submit_requested = Signal(str, dict)
    cancel_requested = Signal(str)
    #: A finished reconstruction's series key, to open in a workspace panel.
    result_selected = Signal(str)
    #: The operator asked to hold a GPU (type, hours).
    lease_requested = Signal(str, float)
    release_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        fourd_keys: Callable[[], list[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager: ComputeManager | None = None
        #: The session's 4D series, for the Reconstruct dialog's key choice.
        self._fourd_keys = fourd_keys or (list)
        self._records: list[TaskRecord] = []
        self._selected: str | None = None
        self._log_offset = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._status = QLabel("No compute plane is configured at this site.")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        # -- the GPU card: what is held, and the two things one can do about it --
        card = QHBoxLayout()
        self._lease_label = QLabel("No GPU held.")
        self._lease_label.setWordWrap(True)
        card.addWidget(self._lease_label, 1)
        self._request = QToolButton()
        self._request.setText("Request GPU")
        self._request.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._request.setEnabled(False)
        self._request_menu = QMenu(self._request)
        self._request_menu.aboutToShow.connect(self._fill_request_menu)
        self._request.setMenu(self._request_menu)
        card.addWidget(self._request)
        self._release = QPushButton("Release")
        self._release.setEnabled(False)
        self._release.clicked.connect(self.release_requested.emit)
        card.addWidget(self._release)
        layout.addLayout(card)

        # Tasks · Results · Cluster: the GPU card stays above them all.
        self._tabs = QTabWidget()
        layout.addWidget(self._tabs, 1)
        tasks_tab = QWidget()
        tasks_layout = QVBoxLayout(tasks_tab)
        tasks_layout.setContentsMargins(0, 4, 0, 0)
        splitter = QSplitter(Qt.Orientation.Vertical)
        tasks_layout.addWidget(splitter, 1)

        self._table = QTableWidget(0, len(_COLUMNS))
        self._table.setHorizontalHeaderLabels(_COLUMNS)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self._table.itemSelectionChanged.connect(self._on_selection)
        self._table.itemDoubleClicked.connect(self._on_double_click)
        splitter.addWidget(self._table)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        font = QFont("Consolas")
        font.setPointSize(8)
        self._log.setFont(font)
        self._log.document().setMaximumBlockCount(_LOG_MAX_BLOCKS)
        self._log.setPlaceholderText("Select a task to read its log.")
        splitter.addWidget(self._log)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)

        buttons = QHBoxLayout()
        tasks_layout.addLayout(buttons)
        self._tabs.addTab(tasks_tab, "Tasks")

        # Results: what came back, one row per imported task; double-click opens.
        results_tab = QWidget()
        results_layout = QVBoxLayout(results_tab)
        results_layout.setContentsMargins(0, 4, 0, 0)
        self._results = QTableWidget(0, len(_RESULT_COLUMNS))
        self._results.setHorizontalHeaderLabels(_RESULT_COLUMNS)
        self._results.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._results.verticalHeader().setVisible(False)
        rheader = self._results.horizontalHeader()
        rheader.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        rheader.setStretchLastSection(True)
        self._results.itemDoubleClicked.connect(self._on_result_double_click)
        results_layout.addWidget(self._results, 1)
        result_buttons = QHBoxLayout()
        self._open_result = QPushButton("Open")
        self._open_result.setEnabled(False)
        self._open_result.clicked.connect(self._on_open_result_row)
        self._results.itemSelectionChanged.connect(
            lambda: self._open_result.setEnabled(bool(self._results.selectedItems()))
        )
        result_buttons.addWidget(self._open_result)
        result_buttons.addStretch(1)
        results_layout.addLayout(result_buttons)
        self._tabs.addTab(results_tab, "Results")

        # Cluster: the site config the plane runs with, and the scheduler's estimates on demand.
        cluster_tab = QWidget()
        cluster_layout = QVBoxLayout(cluster_tab)
        cluster_layout.setContentsMargins(6, 6, 6, 6)
        self._cluster_facts = QLabel("")
        self._cluster_facts.setTextFormat(Qt.TextFormat.PlainText)
        self._cluster_facts.setWordWrap(True)
        cluster_layout.addWidget(self._cluster_facts)
        self._estimates = QGridLayout()
        cluster_layout.addLayout(self._estimates)
        estimate_buttons = QHBoxLayout()
        self._refresh_estimates = QPushButton("Ask the scheduler")
        self._refresh_estimates.setToolTip("sbatch --test-only per GPU type: when a lease would start now")
        self._refresh_estimates.setEnabled(False)
        self._refresh_estimates.clicked.connect(self.refresh_estimates)
        estimate_buttons.addWidget(self._refresh_estimates)
        estimate_buttons.addStretch(1)
        cluster_layout.addLayout(estimate_buttons)
        cluster_layout.addStretch(1)
        self._tabs.addTab(cluster_tab, "Cluster")

        self._reconstruct = QPushButton("Reconstruct on GPU…")
        self._reconstruct.setEnabled(False)
        self._reconstruct.clicked.connect(self._on_reconstruct)
        buttons.addWidget(self._reconstruct)
        self._cancel = QPushButton("Cancel task")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self._on_cancel)
        self._open = QPushButton("Open result")
        self._open.setEnabled(False)
        self._open.clicked.connect(self._on_open)
        self._refresh_button = QPushButton("Refresh")
        self._refresh_button.clicked.connect(self.refresh)
        buttons.addWidget(self._cancel)
        buttons.addWidget(self._open)
        buttons.addStretch(1)
        buttons.addWidget(self._refresh_button)

    # -- wiring ---------------------------------------------------------------

    def set_manager(self, manager: ComputeManager | None, *, error: str | None = None) -> None:
        """Bind the panel to the session's manager (``None`` with a reason when there is none)."""
        self._manager = manager
        if manager is None:
            self._status.setText(error or "No compute plane is configured at this site.")
            self._records = []
            self._table.setRowCount(0)
            self._reconstruct.setEnabled(False)
            self._request.setEnabled(False)
            self._release.setEnabled(False)
            self._refresh_estimates.setEnabled(False)
            self._cluster_facts.setText(error or "No compute plane is configured at this site.")
            self._lease_label.setText("No GPU held.")
            return
        info = manager.describe()
        where = info["host"] or info["cluster"]
        kinds = ", ".join(info["kinds"]) or "no kinds have a command in the site config"
        self._status.setText(f"Cluster: {where} · partition {info['partition']} · kinds: {kinds}")
        self._reconstruct.setEnabled("ptyrad" in info["kinds"])
        self._request.setEnabled(True)
        self._refresh_estimates.setEnabled(True)
        account = f"account {info['account']}" if info.get("account") else "default account"
        self._cluster_facts.setText(
            f"{info['cluster']} · {where}\n"
            f"partition {info['partition']} · {account}\n"
            f"GPU types, in preference order: {', '.join(info['gpu_types'])}\n"
            f"lease default {info['default_lease_hours']:g} h (max {info['max_lease_hours']:g} h), "
            f"idle release after {info['idle_minutes']} min\n"
            f"remote session folder: {info['remote_session_dir']}"
        )
        self.refresh()

    @property
    def manager(self) -> ComputeManager | None:
        return self._manager

    def on_event(self, event: Event) -> None:
        """Bus events from the console's bridge; only ``compute`` ones matter."""
        if event.source != "compute":
            return
        self.refresh()  # task and lease events alike: re-read the records
        if event.kind in ("task.progress", "task.running") and event.payload.get("task_id") == self._selected:
            self._pull_log()

    # -- rendering ------------------------------------------------------------

    def refresh(self) -> None:
        if self._manager is None:
            return
        self._render_lease(self._manager.lease())
        records = self._manager.tasks()
        records.sort(key=lambda r: (_STATE_ORDER.get(r.state, 3), r.created_at.timestamp() * -1))
        self._records = records
        selected = self._selected
        self._table.setRowCount(len(records))
        for row, record in enumerate(records):
            values = (
                record.task_id,
                record.kind,
                record.state,
                _progress_text(record),
                f"{record.progress.loss:.4g}" if record.progress.loss is not None else "",
                record.host or (f"job {record.job_id}" if record.job_id else ""),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, record.task_id)
                    tip = record.error or (
                        f"result: {record.result}" if record.result else record.remote_dir
                    )
                    item.setToolTip(tip)
                self._table.setItem(row, column, item)
            if record.task_id == selected:
                self._table.selectRow(row)
        if selected is not None and not any(r.task_id == selected for r in records):
            self._selected = None
            self._log.clear()
        self._update_buttons()
        self._render_results(records)

    def _render_results(self, records: list[TaskRecord]) -> None:
        done = [r for r in records if r.state == "imported" and r.result]
        self._results.setRowCount(len(done))
        for row, record in enumerate(done):
            result = record.result or {}
            finished = record.finished_at.astimezone().strftime("%H:%M:%S") if record.finished_at else ""
            values = (
                record.task_id,
                str(result.get("series_key", "")),
                str(result.get("niter", "")),
                f"{result['loss']:.4g}" if isinstance(result.get("loss"), (int, float)) else "",
                f"{result['dx_a']:.4g}" if isinstance(result.get("dx_a"), (int, float)) else "",
                finished,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(result.get("series_key", "")))
                self._results.setItem(row, column, item)

    def result_rows(self) -> list[dict[str, str]]:
        """What the Results tab shows, for tests."""
        return [
            {"task_id": self._results.item(row, 0).text(), "series": self._results.item(row, 1).text()}
            for row in range(self._results.rowCount())
        ]

    def refresh_estimates(self) -> None:
        """Ask the scheduler once per GPU type and show the answers on the Cluster tab."""
        if self._manager is None:
            return
        while self._estimates.count():
            item = self._estimates.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        info = self._manager.describe()
        estimates = self._manager.estimate_starts(float(info["default_lease_hours"]))
        for row, gpu_type in enumerate(info["gpu_types"]):
            estimate = estimates.get(gpu_type)
            self._estimates.addWidget(QLabel(gpu_type.upper()), row, 0)
            self._estimates.addWidget(QLabel("no estimate" if estimate is None else _when(estimate)), row, 1)

    def _on_result_double_click(self, item: QTableWidgetItem) -> None:
        first = self._results.item(item.row(), 0)
        key = first.data(Qt.ItemDataRole.UserRole) if first is not None else None
        if key:
            self.result_selected.emit(str(key))

    def _on_open_result_row(self) -> None:
        rows = self._results.selectionModel().selectedRows() if self._results.selectionModel() else []
        if rows:
            self._on_result_double_click(self._results.item(rows[0].row(), 0))

    def show_tab(self, name: str) -> None:
        for index in range(self._tabs.count()):
            if self._tabs.tabText(index).lower() == name.lower():
                self._tabs.setCurrentIndex(index)
                return

    def _render_lease(self, lease: LeaseRecord) -> None:
        self._release.setEnabled(lease.is_held)
        self._request.setEnabled(not lease.is_held)
        gpu = (lease.gpu_type or "GPU").upper()
        if lease.state == "queued":
            eta = ""
            if lease.estimated_start is not None:
                eta = f", estimated start {lease.estimated_start.astimezone():%H:%M}"
            text = f"Requested {gpu} ×{lease.gpus} for {lease.hours:g} h — queued as job {lease.job_id}{eta}."
        elif lease.state in ("active", "releasing"):
            left = ""
            if lease.ends_at is not None:
                minutes = max(0, int((lease.ends_at - _now()).total_seconds() // 60))
                left = f", {minutes // 60} h {minutes % 60:02d} min left"
            idle = ""
            since = lease.last_task_finished_at or lease.started_at
            if lease.current_task:
                idle = f", running {lease.current_task}"
            elif since is not None:
                idle_min = int((_now() - since).total_seconds() // 60)
                idle = f", idle {idle_min} min of {lease.idle_minutes}"
            what = lease.gpu or gpu
            text = f"Holding {what} on {lease.host or '…'}{left}{idle}; {lease.tasks_run} task(s) served."
            if lease.state == "releasing":
                text += " Release asked; the worker finishes what it holds."
        elif lease.state in ("released", "expired", "lost"):
            text = f"No GPU held. Last lease {lease.state} ({lease.reason or lease.error or '-'})."
        else:
            text = "No GPU held."
        self._lease_label.setText(text)

    def _fill_request_menu(self) -> None:
        """One entry per acceptable GPU type, with the scheduler's estimate beside it."""
        self._request_menu.clear()
        if self._manager is None:
            return
        info = self._manager.describe()
        hours = float(info["default_lease_hours"])
        estimates = self._manager.estimate_starts(hours)
        for gpu_type in info["gpu_types"]:
            estimate = estimates.get(gpu_type)
            when = "no estimate" if estimate is None else _when(estimate)
            action = QAction(f"{gpu_type.upper()} ×{info['gpus']} for {hours:g} h — {when}", self._request_menu)
            action.triggered.connect(lambda _checked=False, t=gpu_type, h=hours: self.lease_requested.emit(t, h))
            self._request_menu.addAction(action)
        self._request_menu.addSeparator()
        custom = QAction("Custom…", self._request_menu)
        custom.triggered.connect(self._on_custom_request)
        self._request_menu.addAction(custom)

    def _on_custom_request(self) -> None:
        if self._manager is None:
            return
        dialog = RequestGpuDialog(self._manager, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            gpu_type, hours = dialog.values()
            self.lease_requested.emit(gpu_type, hours)

    def _record(self, task_id: str | None) -> TaskRecord | None:
        return next((r for r in self._records if r.task_id == task_id), None)

    def _update_buttons(self) -> None:
        record = self._record(self._selected)
        self._cancel.setEnabled(record is not None and not record.is_terminal)
        self._open.setEnabled(
            record is not None and record.state == "imported" and bool((record.result or {}).get("series_key"))
        )

    def _on_selection(self) -> None:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        task_id = None
        if rows:
            item = self._table.item(rows[0].row(), 0)
            task_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if task_id != self._selected:
            self._selected = task_id
            self._log.clear()
            self._log_offset = 0
            self._pull_log()
        self._update_buttons()

    def _pull_log(self) -> None:
        if self._manager is None or self._selected is None:
            return
        data, self._log_offset = self._manager.log_tail(self._selected, offset=self._log_offset)
        if data:
            self._log.appendPlainText(data.decode("utf-8", "replace").rstrip("\n"))
            scrollbar = self._log.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    # -- actions --------------------------------------------------------------

    def _on_reconstruct(self) -> None:
        """Ask for a PtyRAD reconstruction of one of the session's 4D series."""
        if self._manager is None:
            return
        keys = self._fourd_keys()
        if not keys:
            self._status.setText(
                self._status.text().split(" — ")[0] + " — no 4D series in this session to reconstruct"
            )
            return
        dialog = ReconstructDialog(self._manager, keys, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.submit_requested.emit("ptyrad", dialog.values())

    def _on_cancel(self) -> None:
        if self._selected is not None:
            self.cancel_requested.emit(self._selected)

    def _on_open(self) -> None:
        record = self._record(self._selected)
        if record is not None and record.result and record.result.get("series_key"):
            self.result_selected.emit(str(record.result["series_key"]))

    def _on_double_click(self, item: QTableWidgetItem) -> None:
        first = self._table.item(item.row(), 0)
        if first is not None:
            self._selected = first.data(Qt.ItemDataRole.UserRole)
            self._on_open()

    def selected_task(self) -> str | None:
        return self._selected

    def rows(self) -> list[dict[str, Any]]:
        """What the table shows, for tests."""
        return [
            {
                "task_id": self._table.item(row, 0).text(),
                "state": self._table.item(row, 2).text(),
                "progress": self._table.item(row, 3).text(),
            }
            for row in range(self._table.rowCount())
        ]

    def set_theme(self, dark: bool) -> None:
        """No-op: the app-wide QSS already styles tables and text views."""


def _now() -> datetime:
    return datetime.now(UTC)


def _when(estimate: datetime) -> str:
    delta = (estimate - _now()).total_seconds()
    if delta < 90:
        return "now"
    return f"{estimate.astimezone():%H:%M} (in {int(delta // 60)} min)"


class RequestGpuDialog(QDialog):
    """GPU type and hours for a lease, with the scheduler's estimate per type."""

    def __init__(self, manager: ComputeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Request GPU")
        info = manager.describe()
        layout = QVBoxLayout(self)
        note = QLabel(
            "One GPU job holds a worker for the session; tasks start in seconds while it is "
            f"held. It releases itself after {info['idle_minutes']} idle minutes, when its "
            "hours end, or when you release it."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self._type = QComboBox()
        estimates = manager.estimate_starts(float(info["default_lease_hours"]))
        for gpu_type in info["gpu_types"]:
            estimate = estimates.get(gpu_type)
            when = "no estimate" if estimate is None else _when(estimate)
            self._type.addItem(f"{gpu_type.upper()} — {when}", gpu_type)
        form.addRow("GPU", self._type)
        self._hours = QDoubleSpinBox()
        self._hours.setRange(0.25, float(info["max_lease_hours"]))
        self._hours.setSingleStep(0.5)
        self._hours.setDecimals(2)
        self._hours.setValue(float(info["default_lease_hours"]))
        self._hours.setSuffix(" h")
        form.addRow("Hold for", self._hours)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Request")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[str, float]:
        return str(self._type.currentData()), float(self._hours.value())


class ReconstructDialog(QDialog):
    """The ``ptyrad`` kind's parameters, as a form over its schema; the key is a choice."""

    def __init__(self, manager: ComputeManager, keys: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reconstruct on GPU")
        kind = manager.kinds()["ptyrad"]
        layout = QVBoxLayout(self)
        note = QLabel(
            "The series is exported in the EMPAD's layout, uploaded, and reconstructed on the "
            "cluster; the result comes back as a series of this session."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self._form = ParamsForm(kind.Params.model_json_schema(), choices={"key": keys})
        layout.addWidget(self._form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Submit")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, Any]:
        return self._form.values()


__all__ = ["ComputePanel", "ReconstructDialog", "RequestGpuDialog"]
