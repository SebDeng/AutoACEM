"""The Qt operator console — an in-process session in a QMainWindow.

The console opens a ``Session``, which owns the event sinks and DataStore,
then builds a microscope adapter and engine around it and reuses the
HTTP-free ``service.RunManager`` for single-run discipline. Engine events
cross the thread boundary once, through ``EventBridge``; the GUI polls the
run record on a timer instead of subscribing to worker-thread state.

Layout: a free-tiling workspace center
(split/close any panel, bottom Excel-style workspace tabs), run/results docks
left, metadata/log docks right, one Display toolbar that acts on whichever
panel is selected. The tiling layout persists to ``layout.json`` under the
session's hidden tree (the data root itself for a scratch session), with a
one-time ``session.json`` fallback, and is restored on the next launch.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QMimeData, QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..compute import create_manager
from ..compute.manager import ComputeManager
from ..config import (
    SampleSpec,
    SiteConfig,
    TwinBackendConfig,
    TwinNoiseConfig,
    create_microscope,
    load_config,
)
from ..errors import AutoAcemError, RecipeError
from ..events import Event, EventBus
from ..instrument.types import (
    OpticalMode,
    ScanSettings,
    StagePosition,
    TimingOverheads,
    utc_now,
)
from ..observation import ObservationLog
from ..positions import PositionStore, SavedPosition, positions_from_result
from ..recipes import RECIPES
from ..recipes.engine import Engine, Recipe, RecipeResult
from ..service import RunConflictError, RunManager
from ..session import DOOR_SUFFIX, RECENTS_NAME, RecentSessions, Session
from ..status import ColumnStatus, read_column_status
from ..terminal.claude import ConsoleContext
from ..terminal.views import caption, frame_info, sent_dir, write_picture
from ..tools import TOOLS, ToolManager
from .bridge import EventBridge, LiveFrameBridge
from .claude_panel import CLAUDE_SHORTCUT, ClaudePanel
from .engineering_controller import EngineeringController
from .map_canvas import MapCanvas
from .navigation import CommandPalette, NavigationEntry, workflow_entries
from .panels import (
    ColumnBoardPanel,
    ComputePanel,
    EngineeringPanel,
    ImagePanel,
    InstrumentPanel,
    LogPanel,
    PositionsPanel,
    ResultsPanel,
    RunPanel,
)
from .panels.image_panel import COLORMAPS
from .panels.instrument_stack import InstrumentStack
from .panels.status_strip import LogStrip, StatusSegment
from .preferences import (
    MAX_PANELS_PER_WORKSPACE,
    MIN_PANELS_PER_WORKSPACE,
    LiveViewPreference,
    clamp_live_view,
    load_column_expanded,
    load_live_view,
    load_max_panels,
    load_sidebar_panel,
    save_column_expanded,
    save_live_view,
    save_max_panels,
    save_sidebar_panel,
)
from .sidebar import ICONS, ActivityBar, Sidebar
from .terminal_view import prepare_web_engine
from .theme import apply_theme, load_theme_preference, save_theme_preference
from .toast import Toast
from .tool_views import ToolColumn, ToolNotifier, ToolsPanel
from .verbs import data_kind, verbs_for
from .workspace import Workspace, WorkspacePanel
from .workspace_tabs import WorkspaceTabs

_POLL_INTERVAL_MS = 100
# The live view's frame edge and dwell are an operator preference
# (preferences.LiveViewPreference, Settings > Live view...); the detector is
# not, yet: HAADF is the one every backend has and the one framing is done on.
_LIVE_VIEW_DETECTOR = "HAADF"

_LAMP: dict[str, tuple[str, str]] = {
    "ready": ("lampReady", "Ready"),
    "busy": ("lampBusy", "Acquiring"),
    "fault": ("lampFault", "Fault"),
}

# The Search Lab's fallback world when the active config cannot serve it —
# the same shipped fixture the standalone `autoacem search-lab` defaults to.
_TWIN_LAB_CONFIG = "configs/twin-half-grid.yaml"


def _serves_search_lab(config: SiteConfig) -> bool:
    """Whether this config can back a Search Lab window (contract + twin half-grid)."""
    return (
        config.survey is not None
        and isinstance(config.backend, TwinBackendConfig)
        and config.backend.sample == "half_grid"
    )


def _twin_lab_config_path() -> Path | None:
    """Locate the shipped twin fixture: the working directory, then the source tree.

    The second candidate makes the console's menu work no matter where the
    process was launched from; it resolves only for a src-layout checkout,
    which is how this project is deployed.
    """
    candidates = (
        Path(_TWIN_LAB_CONFIG),
        Path(__file__).resolve().parents[3] / _TWIN_LAB_CONFIG,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def doors_in_mime(mime: QMimeData) -> list[Path]:
    """Local ``.acem`` files in a drag payload, in order; everything else ignored."""
    if not mime.hasUrls():
        return []
    return [
        Path(url.toLocalFile())
        for url in mime.urls()
        if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == DOOR_SUFFIX
    ]


def _report_error(text: str) -> None:
    """Write a diagnostic to stderr when there is one to write to.

    The console's production launch is a ``.acem`` double-click running
    ``pythonw.exe``, where ``sys.stderr`` (and ``sys.stdout``) are ``None``
    and ``print`` is a silent no-op. Anything the operator must actually see
    goes in a dialog; this is for the developer running from a terminal.
    """
    if sys.stderr is not None:
        print(text, file=sys.stderr)


def relaunch_console(config_path: Path, door: Path) -> None:
    """Start a fresh console on ``door`` and let this one exit.

    Switching is a relaunch on purpose: the engine, run
    manager and adapter connection are built once and referenced by every
    panel, and a fresh AutoScript client is the surest way that no run state
    crosses sessions.
    """
    subprocess.Popen(  # our own interpreter, our own module, our own paths
        [
            sys.executable,
            "-m",
            "autoacem",
            "console",
            "--config",
            str(config_path),
            "--session",
            str(door),
        ],
        close_fds=True,
        start_new_session=True,
    )


class ConsoleWindow(QMainWindow):
    """Main window owning one instrument session and all console panels."""

    def __init__(
        self,
        config: SiteConfig,
        recipes: dict[str, type[Recipe]] | None = None,
        *,
        session_path: Path | None = None,
        config_path: Path | None = None,
        relauncher: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._config_path = Path(config_path) if config_path is not None else None
        # The lambda closes over self and reads self._config_path lazily, but
        # it is only ever reached through switch_to_session, which refuses
        # (before calling the relauncher at all) when _config_path is None.
        if relauncher is not None:
            self._relauncher = relauncher
        else:
            self._relauncher = lambda door: relaunch_console(self._config_path, door)
        # Set before anything below could raise and, more importantly, before
        # any code path could close this window — closeEvent reads both.
        self._pending_relaunch: Path | None = None
        self._relaunched: Path | None = None
        self.setAcceptDrops(True)
        registry: dict[str, type[Recipe]] = dict(RECIPES if recipes is None else recipes)
        # Kept because the plan preview must build the same recipe the Run
        # dock offered, not whatever the global registry happens to hold.
        self._registry = registry

        # -- in-process session, mirroring service.create_app's lifespan -----
        self._events = EventBus()
        self._session = (
            Session.scratch(config.data.root, events=self._events)
            if session_path is None
            else Session.open(session_path, events=self._events, central_root=config.data.root)
        )
        # A failure anywhere below (most notably create_microscope, which
        # talks to real hardware or the twin) must still close the session:
        # JsonlSink opens its file per write, so nothing leaks a handle, but a
        # session.opened with no matching session.closed leaves the central
        # log claiming this operator still holds the column.
        try:
            self._datastore = self._session.datastore
            self._observations = ObservationLog(config.data.root)
            self._microscope = create_microscope(config)
            # Kept, not inlined: the plan preview drives the same engine, and
            # RunManager was the only thing holding a reference — so "Preview
            # plan" raised AttributeError on every click and the blanket
            # except turned it into a line formatted like a real plan step.
            self._engine = Engine(
                self._microscope,
                self._datastore,
                self._events,
                observation_log=self._observations,
                survey_contract=config.survey,
                session=self._session.observation_ref(),
            )
            self._runs = RunManager(self._engine, self._events, registry)
            self._bridge = EventBridge(self._events, parent=self)
            # The compute plane beside the instrument plane:
            # its own manager and ledger, never the run lock. A site without a
            # ``compute:`` block has none, and the Compute dock says so.
            self._compute: ComputeManager | None = None
            self._compute_error: str | None = None
            if config.compute is not None:
                try:
                    self._compute = create_manager(config.compute, self._session, self._events)
                    self._compute.start()
                except AutoAcemError as exc:
                    self._compute_error = str(exc)
            # Live partial frames bypass the EventBus on purpose (arrays would hit
            # the JSONL sink); the LiveFrameBridge is a separate in-process
            # channel. No per-band progress events for v1 — a scalar
            # ``acquisition.progress`` event is a future observation-plane hook.
            self._live_bridge = LiveFrameBridge(parent=self)
            self._live_bridge.partial_received.connect(self._on_live_partial)
            self._live_target: WorkspacePanel | None = None
            # The panel allocated at run start; the finished result lands there.
            self._run_target: WorkspacePanel | None = None
            # Survey-map session (recipes with map_mode): completed frames are
            # stitched into this world-anchored composite instead of repainting a
            # single panel. Alive only while a map-mode run is.
            self._map: MapCanvas | None = None
            self._map_target: WorkspacePanel | None = None

            self._active_run_id: str | None = None
            # Set once a close has been refused, so the second attempt
            # offers a way out instead of refusing again forever.
            self._close_requested = False
            self._poll_timer = QTimer(self)
            self._poll_timer.setInterval(_POLL_INTERVAL_MS)
            self._poll_timer.timeout.connect(self._poll_run)

            # -- central free-tiling workspace ------------------------------------
            self._workspace_tabs = WorkspaceTabs(
                panel_factory=self._make_image_panel, max_panels=load_max_panels()
            )
            # The log rides under the workspace as one line (last event, unread
            # count, a handle to the drawer), not as a dock of its own.
            self._log_strip = LogStrip()
            # Tools (DESIGN §3.25): owned by the console, not by a run, so they
            # outlive every acquisition they serve. A tool's pane opens in a
            # column the work area splits off beside the workspace tabs —
            # outside them, so switching workspace never hides a running tool.
            # Threaded: a frame costs the tracker ~0.1-0.5 s, which the GUI
            # thread cannot spend; the notifier brings its changes back here.
            self._tools = ToolManager(self._microscope, TOOLS, threaded=True)
            self._tool_notifier = ToolNotifier(self._tools, self)
            self._tool_column = ToolColumn(self._tools, self._tool_notifier)
            self._work_split = QSplitter(Qt.Orientation.Horizontal)
            self._work_split.setChildrenCollapsible(False)
            self._work_split.addWidget(self._workspace_tabs)
            self._work_split.addWidget(self._tool_column)
            self._work_split.setStretchFactor(0, 1)
            central = QWidget()
            central_layout = QVBoxLayout(central)
            central_layout.setContentsMargins(0, 0, 0, 0)
            central_layout.setSpacing(0)
            central_layout.addWidget(self._work_split, 1)
            central_layout.addWidget(self._log_strip)
            self.setCentralWidget(central)
            self._toast = Toast(central)
            self._workspace_tabs.workspace_added.connect(self._on_workspace_added)
            for _name, workspace in self._workspace_tabs.workspaces():
                self._on_workspace_added(workspace)
            self._workspace_tabs.current_changed.connect(self._on_workspace_switched)

            # -- docks ------------------------------------------------------------
            # The detector field becomes a dropdown of what this column actually
            # has (BF-S/DF-S/HAADF, say): a schema cannot know a site's detector
            # list, and a free-text default can run on HAADF while the operator
            # believes they chose BF-S.
            try:
                detector_choices = list(self._microscope.list_stem_detectors())
            except AutoAcemError:
                detector_choices = []
            self._run_panel = RunPanel(
                registry,
                field_choices={"detector": detector_choices} if detector_choices else None,
            )
            self._instrument_panel = InstrumentPanel(self._microscope)
            self._instrument_panel.live_view_requested.connect(self._on_live_view_requested)
            # Where free-running live-view frames land. Distinct from
            # ``_live_target``, which is the *run's* panel: a live view is not a
            # run and must not paint over a run's destination.
            self._live_view_target: WorkspacePanel | None = None
            self._live_view_pref = load_live_view()
            self._column_board = ColumnBoardPanel(self._read_column_status)
            self._results_panel = ResultsPanel()
            # The saved-position registry AutoScript does not keep: banked
            # points persist with the session's data.
            self._position_store = self._session.positions
            self._positions_panel = PositionsPanel()
            self._positions_panel.goto_requested.connect(self._on_position_goto)
            self._positions_panel.position_selected.connect(self._on_position_selected)
            self._positions_panel.delete_requested.connect(self._on_position_delete)
            self._positions_panel.rename_requested.connect(self._on_position_rename)
            self._positions_panel.bank_requested.connect(self._on_position_bank)
            self._log_panel = LogPanel()
            self._compute_panel = ComputePanel(fourd_keys=self._fourd_keys)
            self._compute_panel.set_manager(self._compute, error=self._compute_error)
            self._compute_panel.submit_requested.connect(self._on_compute_submit)
            self._compute_panel.cancel_requested.connect(self._on_compute_cancel)
            self._compute_panel.result_selected.connect(self._show_key)
            self._compute_panel.lease_requested.connect(self._on_lease_request)
            self._compute_panel.release_requested.connect(self._on_lease_release)
            # Atomic engineering (DESIGN §3.12): a persisted record per frame,
            # summoned from a window's ⚛, drawn on that window, run from its
            # dock. Built before the layout is restored, because restoring a
            # workspace shows frames and every shown frame asks the controller
            # what it should be wearing.
            self._engineering_panel = EngineeringPanel()
            self._engineering = EngineeringController(
                self._session.engineering, self._engineering_panel, self
            )
            self._workspace_tabs.engineer_requested.connect(self._on_engineer_requested)
            self._workspace_tabs.panel_closed.connect(self._engineering.on_panel_closed)

            # The column board folds into a one-line header of the Instrument
            # dock (its own scroll areas inside), so the right column is one
            # always-visible dock: column state stays
            # readable while a workflow is being set up, without three docks
            # stacked under it. The instrument form's rigid minimum (~850 px)
            # still scrolls rather than dictating the window's height.
            self._instrument_stack = InstrumentStack(
                self._column_board, self._instrument_panel, expanded=load_column_expanded()
            )
            self._instrument_stack.toggled_by_user.connect(save_column_expanded)
            instrument_dock = self._make_dock("Instrument", "instrumentDock", self._instrument_stack)
            # The log is a bottom drawer: hidden until the strip's handle or the
            # View menu opens it, so the right column keeps its one dock.
            self._log_dock = self._make_dock("Acquisition log", "logDock", self._log_panel)
            left = Qt.DockWidgetArea.LeftDockWidgetArea
            right = Qt.DockWidgetArea.RightDockWidgetArea
            # What the operator acts on is one sidebar panel at a time, chosen
            # from a 48 px activity bar: Run,
            # Results, Positions, Compute, Atomic engineering. The engineering
            # panel is still summoned by a window's ⚛ — summoning now means
            # selecting it here — and a new feature is a new icon, not a dock.
            self._tools_panel = ToolsPanel(self._tools, self._tool_notifier)
            self._tools_panel.open_requested.connect(self.open_tool)
            self._tools_panel.stop_requested.connect(self._tools.stop)
            self._sidebar = Sidebar()
            for name, title, panel in (
                ("run", "Run", self._run_panel),
                ("results", "Results", self._results_panel),
                ("positions", "Positions", self._positions_panel),
                ("compute", "Compute", self._compute_panel),
                ("engineering", "Atomic engineering", self._engineering_panel),
                ("tools", "Tools", self._tools_panel),
            ):
                self._sidebar.add(name, title, panel)
            self._sidebar_dock = self._make_dock("Run", "sidebarDock", self._sidebar)
            self._activity = ActivityBar(self)
            for name in self._sidebar.names():
                self._activity.add(
                    name, self._sidebar.title(name), ICONS[name], tooltip=f"Show {self._sidebar.title(name)}"
                )
            self._activity.panel_requested.connect(self._on_panel_requested)
            self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self._activity)
            self.addDockWidget(left, self._sidebar_dock)
            self._sidebar_dock.visibilityChanged.connect(self._on_sidebar_visibility)
            # Instrument is its own always-visible dock, never tabbed behind the
            # recipe launcher: column state must stay readable
            # while a recipe is being set up — DM-palette style, right column on
            # top, above the passive Metadata/Log panes.
            # Summary above detail: the board says whether the column can be
            # trusted, the dock below it is where you act on that. Both stay
            # untabbed and visible while a recipe is being set up.
            self.addDockWidget(right, instrument_dock)
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._log_dock)
            self._log_dock.hide()
            self._log_dock.visibilityChanged.connect(self._log_strip.set_drawer_open)
            self._log_strip.toggle_requested.connect(self._toggle_log_drawer)
            # Claude (DESIGN §3.26): Claude Code itself on a pseudo-terminal, in
            # the bottom area beside the log as VS Code keeps its terminal beside
            # Output — tabbed when both are open. It floats out into a window of
            # its own. Nothing starts until it is first shown.
            self._claude_action = QAction("Claude", self)
            self._claude_action.setShortcut(CLAUDE_SHORTCUT)
            # Application-wide, so the same key brings it back from a floating
            # window, where the main window's shortcuts do not reach.
            self._claude_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            self._claude_action.setToolTip("Show, focus or hide the Claude terminal")
            self._claude_action.triggered.connect(self.toggle_claude)
            self.addAction(self._claude_action)
            self._claude_panel = ClaudePanel(
                self._claude_context,
                config.claude,
                dark=load_theme_preference(),
                # Keys the console keeps while the terminal has focus; every
                # other key, Ctrl+V/W/H included, belongs to the terminal.
                console_keys=[QKeySequence(CLAUDE_SHORTCUT), QKeySequence("Ctrl+Shift+P")],
            )
            self._claude_dock = self._make_dock("Claude", "claudeDock", self._claude_panel)
            self._claude_dock.setFeatures(
                self._claude_dock.features() | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            )
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._claude_dock)
            self.tabifyDockWidget(self._log_dock, self._claude_dock)
            self._claude_dock.hide()
            self._claude_sized = False
            self._claude_dock.visibilityChanged.connect(self._on_claude_visibility)
            self._claude_dock.topLevelChanged.connect(self._on_claude_floating)
            self._claude_panel.float_requested.connect(
                lambda: self._claude_dock.setFloating(not self._claude_dock.isFloating())
            )
            self._log_strip.claude_requested.connect(self.toggle_claude)
            # Pictures both ways (DESIGN §3.26): a window's ✻ hands Claude what it
            # shows; Claude's view opens the stored frame behind a picture.
            self._workspace_tabs.claude_requested.connect(self.send_to_claude)
            self._claude_panel.open_key_requested.connect(self._open_key_at)
            initial = load_sidebar_panel()
            if initial in self._sidebar.names():
                self.show_sidebar(initial)
            else:
                self.fold_sidebar()

            self._panels: tuple[QWidget, ...] = (
                self._workspace_tabs,
                self._run_panel,
                self._column_board,
                self._instrument_panel,
                self._results_panel,
                self._positions_panel,
                self._log_panel,
                self._log_strip,
                self._instrument_stack,
                self._engineering_panel,
                self._compute_panel,
                self._activity,
                self._tools_panel,
                self._tool_column,
                self._claude_panel,
            )
            self._refresh_positions()

            # A previous session that crashed or was killed can leave its scan task
            # running on the server, holding the exclusive scan generator so that
            # neither this console nor Velox can acquire. Nothing
            # legitimate of ours can be running before this window exists, so
            # reclaim first and say so — silently inheriting a blocked column reads
            # as "the new console is broken".
            try:
                reclaimed = self._microscope.release_scan_generator()
            except AutoAcemError as exc:
                self._instrument_panel.show_error(
                    f"startup: the scan generator could not be released: {exc}"
                )
            else:
                if reclaimed:
                    self.statusBar().showMessage(
                        f"released {reclaimed} scan task(s) left running by a previous session",
                        15000,
                    )

            # -- Display toolbar --------------------------------------------------
            toolbar = QToolBar("Display", self)
            toolbar.setObjectName("displayToolbar")
            colormap_label = QLabel("Colormap")
            colormap_label.setObjectName("dimLabel")
            toolbar.addWidget(colormap_label)
            self._colormap_combo = QComboBox()
            self._colormap_combo.addItems(list(COLORMAPS))
            self._colormap_combo.currentTextChanged.connect(self._on_colormap_changed)
            toolbar.addWidget(self._colormap_combo)
            self._autoscale_check = QCheckBox("Auto scale")
            self._autoscale_check.setChecked(True)
            self._autoscale_check.toggled.connect(self._on_autoscale_toggled)
            toolbar.addWidget(self._autoscale_check)
            self.addToolBar(toolbar)

            # -- menus ------------------------------------------------------------
            # Kept as an instance attribute (like _view_menu, _recent_menu
            # below), not a local — but that alone is not enough here: tested
            # and confirmed on this PySide6 6.11 build, holding this reference
            # without also touching menuAction() below still leaves an
            # external, cold menuBar().actions()[0].menu() lookup (exactly
            # what the switching test and any future caller do) raising
            # "libshiboken: Internal C++ object (QMenu) already deleted" on a
            # menu that is very much alive. Both lines are required.
            self._file_menu = self.menuBar().addMenu("File")
            # Touch the menu's own action once so PySide's binding registers a
            # wrapper for it now, before an outside caller retrieves the same
            # QAction cold via menuBar().actions() — see the comment above.
            self._file_menu.menuAction()
            new_session_action = QAction("New session…", self)
            new_session_action.triggered.connect(self._on_new_session)
            self._file_menu.addAction(new_session_action)
            open_session_action = QAction("Open session…", self)
            open_session_action.setShortcut("Ctrl+O")
            open_session_action.triggered.connect(self._on_open_session)
            self._file_menu.addAction(open_session_action)
            self._recent_menu = self._file_menu.addMenu("Recent")
            self._recent_menu.aboutToShow.connect(self._populate_recent_menu)
            self._file_menu.addSeparator()
            reveal_action = QAction("Reveal session folder", self)
            reveal_action.triggered.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._session.folder)))
            )
            self._file_menu.addAction(reveal_action)

            self._split_h_action = QAction("Split horizontally", self)
            self._split_h_action.setShortcut("Ctrl+H")
            self._split_h_action.triggered.connect(
                lambda: self._split_selected(Qt.Orientation.Horizontal)
            )
            self._split_v_action = QAction("Split vertically", self)
            self._split_v_action.setShortcut("Ctrl+V")
            self._split_v_action.triggered.connect(
                lambda: self._split_selected(Qt.Orientation.Vertical)
            )
            self._close_panel_action = QAction("Close panel", self)
            self._close_panel_action.setShortcut("Ctrl+W")
            self._close_panel_action.triggered.connect(self._close_selected)
            for action in (self._split_h_action, self._split_v_action, self._close_panel_action):
                self.addAction(action)  # shortcuts stay live while the menu is closed

            self._view_menu: QMenu = self.menuBar().addMenu("View")
            self._view_menu.aboutToShow.connect(self._populate_view_menu)
            # Held and its menuAction() touched for the File menu's reason
            # above: a cold outside lookup otherwise finds a deleted wrapper.
            self._settings_menu = settings_menu = self.menuBar().addMenu("Settings")
            settings_menu.menuAction()
            self._dark_action = QAction("Dark theme", self)
            self._dark_action.setCheckable(True)
            self._dark_action.setChecked(load_theme_preference())
            self._dark_action.toggled.connect(self._on_dark_toggled)
            settings_menu.addAction(self._dark_action)
            tiles_action = QAction("Tiles per workspace…", self)
            tiles_action.setToolTip(
                "How many tiles one workspace grows to before new data opens another"
            )
            tiles_action.triggered.connect(self._on_edit_max_panels)
            settings_menu.addAction(tiles_action)
            live_action = QAction("Live view…", self)
            live_action.setToolTip("Frame size and dwell of the free-running live view")
            live_action.triggered.connect(self._on_edit_live_view)
            settings_menu.addAction(live_action)

            # The twin menu is deliberately its own top-level entry, not a corner
            # of Settings: what lives here runs against the digital twin only and
            # never against the column, whatever backend this console is on.
            # Held as an attribute and its menuAction() touched for the same
            # PySide6 6.11 reason as the File menu above: a cold outside lookup
            # through menuBar().actions() otherwise finds a deleted wrapper.
            self._twin_menu = twin_menu = self.menuBar().addMenu("Twin")
            twin_menu.menuAction()
            lab_action = QAction("Search lab…", self)
            lab_action.setToolTip(
                "Park a start position on a drawn grid and watch the carrier search "
                "run against the twin — safe during a real session"
            )
            lab_action.triggered.connect(self._on_open_search_lab)
            twin_menu.addAction(lab_action)
            flank_action = QAction("Flank inspector…", self)
            flank_action.setToolTip(
                "Look at one flank frame the way the lamella test looks at it: "
                "both channels, the traced silhouette, and the verdict"
            )
            flank_action.triggered.connect(self._on_open_flank_inspector)
            twin_menu.addAction(flank_action)
            load_action = QAction("Load sample…", self)
            load_action.setToolTip(
                "Put a different sample on the twin's stage — only a twin or hybrid "
                "backend has one to load, and never while a run owns the instrument"
            )
            load_action.triggered.connect(self._on_load_sample)
            # A real column has no stage to load; the entry stays visible so the
            # menu reads the same everywhere, but greyed out on such a backend.
            load_action.setEnabled(hasattr(self._microscope, "load_sample"))
            twin_menu.addAction(load_action)
            drift_action = QAction("Drift…", self)
            drift_action.setToolTip(
                "What the sample does under the probe — drift, the settle after a "
                "stage move, scan noise. A twin-only knob: a column has none"
            )
            drift_action.triggered.connect(self._on_edit_drift)
            drift_action.setEnabled(hasattr(self._microscope, "set_noise"))
            twin_menu.addAction(drift_action)
            twin_menu.addSeparator()
            lookup_action = QAction("Ptychography lookup…", self)
            lookup_action.setToolTip(
                "Dose, step, defocus and window arithmetic for a 4D-STEM scan on this "
                "column — a calculator over recorded numbers; nothing is acquired"
            )
            lookup_action.triggered.connect(self._on_open_ptycho_lookup)
            twin_menu.addAction(lookup_action)

            # Search and native menus invoke the same QActions and guards.
            # No instrument writes or acquisitions are dispatched by discovery.
            self._navigation_actions = [
                (
                    new_session_action,
                    "Session",
                    "Create an experiment with its own data and layout",
                ),
                (open_session_action, "Session", "Continue an experiment from its .acem file"),
                (reveal_action, "Session", "Open this experiment's folder in the file manager"),
                (self._split_h_action, "Workspace", "Split the selected image panel side by side"),
                (
                    self._split_v_action,
                    "Workspace",
                    "Split the selected image panel top and bottom",
                ),
                (self._close_panel_action, "Workspace", "Close the selected image panel"),
                (self._dark_action, "Settings", "Switch between the light and dark appearance"),
                (tiles_action, "Settings", "Choose when new data opens another workspace"),
                (live_action, "Settings", "Set the frame size and dwell for Live View"),
                (load_action, "Twin", "Choose the sample on the digital twin's stage"),
                (drift_action, "Twin", "Adjust simulated drift, settling and scan noise"),
                (lab_action, "Twin", "Explore carrier searches in a separate digital twin"),
                (flank_action, "Twin", "Inspect the evidence behind a lamella detection"),
                (self._claude_action, "Claude", "Talk to Claude Code in a terminal in the console"),
                (
                    lookup_action,
                    "Tools",
                    "Dose, step, defocus and window arithmetic for a 4D-STEM scan",
                ),
            ]
            self._navigation_requires_idle = {
                new_session_action,
                open_session_action,
                load_action,
                drift_action,
            }
            self._command_palette: CommandPalette | None = None
            # The compute plane's three verbs, as menu actions the palette can find.
            self._compute_menu = compute_menu = self.menuBar().addMenu("Compute")
            request_action = compute_menu.addAction("Request GPU…")
            request_action.triggered.connect(self._compute_panel._on_custom_request)
            release_action = compute_menu.addAction("Release GPU")
            release_action.triggered.connect(self._on_lease_release)
            compute_menu.addSeparator()
            reconstruct_action = compute_menu.addAction("Reconstruct on GPU…")
            reconstruct_action.triggered.connect(self._compute_panel._on_reconstruct)
            compute_menu.setEnabled(self._compute is not None)
            self._navigation_menu = self.menuBar().addMenu("Navigate")
            self._navigation_menu.menuAction()
            self._find_action = QAction("Find a command…", self)
            self._find_action.setShortcut("Ctrl+K")
            self._find_action.triggered.connect(lambda: self._open_navigation())
            self._workflow_action = QAction("Browse workflows…", self)
            self._workflow_action.setShortcut("Ctrl+Shift+P")
            self._workflow_action.triggered.connect(
                lambda: self._open_navigation(workflows_only=True)
            )
            self._navigation_menu.addActions([self._find_action, self._workflow_action])
            self._run_panel.browse_requested.connect(
                lambda: self._open_navigation(workflows_only=True)
            )

            navigation_bar = QToolBar("Navigation", self)
            navigation_bar.setObjectName("navigationToolbar")
            brand = QLabel("AUTOACEM")
            brand.setObjectName("navigationBrand")
            navigation_bar.addWidget(brand)
            workflows_button = QToolButton()
            workflows_button.setDefaultAction(self._workflow_action)
            workflows_button.setText("Workflows")
            navigation_bar.addWidget(workflows_button)
            find_button = QToolButton()
            find_button.setDefaultAction(self._find_action)
            shortcut = self._find_action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            find_button.setText(f"Find a command…   {shortcut}")
            navigation_bar.addWidget(find_button)
            self.insertToolBar(toolbar, navigation_bar)

            # -- status bar -------------------------------------------------------
            # The identity is a nicety; the window is not. describe() reads two
            # vendor attributes, and an unlicensed option can raise on attribute
            # access, so an unguarded read here means one traceback and no
            # console at all — while the Instrument dock built two lines above
            # degrades control by control.
            try:
                info = self._microscope.describe()
                identity = f"{info.vendor} {info.model} — {info.backend}"
                detail = ""
                self._identity_ok = True
            except AutoAcemError as exc:
                identity = f"{config.backend.kind} — identity unavailable"
                detail = str(exc)
                self._identity_ok = False
            if not self._session.is_scratch:
                identity = f"{identity} · session: {self._session.folder}"
            self._identity_label = QLabel(identity)
            if detail:
                self._identity_label.setToolTip(detail)
            self.statusBar().addWidget(self._identity_label, 1)
            # What the operator only glances at lives here, one segment each,
            # and a click opens where it comes from: status in the bar,
            # actions in the docks.
            self._column_segment = StatusSegment("Column — not read yet", tooltip="Unfold the column board")
            self._column_segment.clicked.connect(self._reveal_column)
            self.statusBar().addPermanentWidget(self._column_segment)
            self._gpu_segment = StatusSegment("", tooltip="The session's held GPU; click for the Compute dock")
            self._gpu_segment.clicked.connect(self._reveal_compute)
            self._gpu_segment.hide()
            self.statusBar().addPermanentWidget(self._gpu_segment)
            self._tasks_segment = StatusSegment("", tooltip="Compute tasks; click for the Compute dock")
            self._tasks_segment.clicked.connect(self._reveal_compute)
            self._tasks_segment.hide()
            self.statusBar().addPermanentWidget(self._tasks_segment)
            # Every running tool, one glance: what is moving the column right
            # now that no run owns. Hidden while nothing runs.
            self._tools_segment = StatusSegment("", tooltip="Running tools; click for the Tools panel")
            self._tools_segment.clicked.connect(lambda: self.show_sidebar("tools"))
            self._tools_segment.hide()
            self.statusBar().addPermanentWidget(self._tools_segment)
            self._tool_notifier.changed.connect(self._refresh_tools_segment)
            self._lamp = QLabel()
            self.statusBar().addPermanentWidget(self._lamp)
            self._set_lamp("ready")
            self._column_board.rendered.connect(self._refresh_column_segment)
            # The lease's time left moves without an event: a bounded tick.
            self._segments_timer = QTimer(self)
            self._segments_timer.setInterval(30_000)
            self._segments_timer.timeout.connect(self._refresh_compute_segments)
            self._segments_timer.start()
            self._refresh_compute_segments()

            # -- wiring -----------------------------------------------------------
            # One refresh act, always in this order: the dock drops the adapter's
            # cache and re-reads, then the board reads behind it. Wiring it to the
            # dock's own signal is what makes the Sync button refresh both, which
            # the operator has every reason to expect.
            self._instrument_panel.synced.connect(self._column_board.refresh)

            # First reading, after the status bar exists (the board reuses the
            # identity it computed) and before anything can start a run.
            self._column_board.refresh()

            self._bridge.event_received.connect(self._log_panel.append_event)
            self._bridge.event_received.connect(self._log_strip.append_event)
            self._bridge.event_received.connect(self._compute_panel.on_event)
            self._bridge.event_received.connect(self._on_compute_event_for_segments)
            self._run_panel.run_requested.connect(self._start_run)
            self._run_panel.stop_requested.connect(self._stop_run)
            self._run_panel.preview_requested.connect(self._preview_plan)
            self._results_panel.key_selected.connect(self._show_key)
            self._results_panel.context_requested.connect(self._on_results_context)
            self._workspace_tabs.context_menu_requested.connect(self._on_window_context)
            self._results_panel.refresh(self._datastore)

            # -- session layout (saved set, else the classic two-viewport split) --
            self._restore_or_default_layout()

            self.apply_console_theme(self._dark_action.isChecked())
            self.setWindowTitle(self._window_title())
        except BaseException:
            self._session.close()
            raise

    @property
    def session(self) -> Session:
        return self._session

    def _window_title(self) -> str:
        if self._session.is_scratch:
            return "AutoACEM — scratch"
        return f"AutoACEM — {self._session.name} — {self._session.operator}"

    # ------------------------------------------------------------------ build

    def _make_dock(self, title: str, object_name: str, widget: QWidget) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(object_name)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        dock.setWidget(widget)
        return dock

    def _populate_view_menu(self) -> None:
        """Panel tiling actions on top, then QMainWindow's dock/toolbar toggles."""
        self._view_menu.clear()
        self._view_menu.addAction(self._split_h_action)
        self._view_menu.addAction(self._split_v_action)
        self._view_menu.addAction(self._close_panel_action)
        self._view_menu.addSeparator()
        self._view_menu.addAction(self._claude_action)
        popup = self.createPopupMenu()
        if popup is not None:
            # The toggle actions are owned by their docks/toolbars, not by the
            # transient popup menu, so re-parenting them into View is safe.
            # Claude's dock toggle is left out: the action above does more
            # (it also focuses the terminal) and shows its shortcut.
            claude_toggle = self._claude_dock.toggleViewAction()
            self._view_menu.addActions([a for a in popup.actions() if a is not claude_toggle])
            popup.deleteLater()

    def _select_workflow(self, name: str) -> bool:
        """Open the inspector without executing the selected recipe."""
        if self._active_run_id is not None or not self._run_panel.select_recipe(name):
            return False
        self.show_sidebar("run")
        return True

    def _navigation_entries(self, *, workflows_only: bool = False) -> list[NavigationEntry]:
        entries = workflow_entries(
            self._registry, self._select_workflow, lambda: self._active_run_id is None
        )
        if workflows_only:
            return entries
        for action, category, description in self._navigation_actions:
            detail = description
            if action.isCheckable():
                detail += " · On" if action.isChecked() else " · Off"
            entries.append(
                NavigationEntry(
                    key=f"action:{category}:{action.text()}",
                    title=action.text().removesuffix("…"),
                    description=detail,
                    category=category,
                    activate=action.trigger,
                    available=lambda action=action: (
                        action.isEnabled()
                        and (
                            action not in self._navigation_requires_idle
                            or self._active_run_id is None
                        )
                    ),
                    shortcut=action.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                )
            )
        for name in self._sidebar.names():
            entries.append(
                NavigationEntry(
                    key=f"panel:{name}",
                    title=f"Show {self._sidebar.title(name)}",
                    description="Show this panel in the sidebar",
                    category="Panels",
                    activate=lambda name=name: self.show_sidebar(name),
                )
            )
        for dock in self.findChildren(QDockWidget):
            if dock is self._sidebar_dock or dock is self._claude_dock:
                continue  # Claude has its own entry, which also focuses the terminal
            entries.append(
                NavigationEntry(
                    key=f"panel:{dock.objectName()}",
                    title=f"Show {dock.windowTitle()}",
                    description="Bring this panel into view in your workspace",
                    category="Panels",
                    activate=lambda dock=dock: (dock.show(), dock.raise_()),
                )
            )
        return entries

    def _open_navigation(self, *, workflows_only: bool = False) -> None:
        if self._command_palette is not None:
            self._command_palette.close()
            self._command_palette.deleteLater()
        browser = CommandPalette(
            self._navigation_entries(workflows_only=workflows_only),
            self,
            dark=self._dark_action.isChecked(),
            workflows_only=workflows_only,
        )
        self._command_palette = browser
        browser.show()
        browser.raise_()
        browser.activateWindow()

    # -------------------------------------------------------------- workspace

    def _make_image_panel(self) -> ImagePanel:
        """Panel factory for the workspaces: every viewport reports its frames."""
        panel = ImagePanel()
        panel.frame_changed.connect(lambda _i, md, p=panel: self._on_frame_shown(p, md))
        panel.overlay_gesture.connect(lambda g, p=panel: self._engineering.on_gesture(p, g))
        return panel

    def _on_workspace_added(self, workspace: Workspace) -> None:
        workspace.selection_changed.connect(self._on_selection_changed)

    def _current_workspace(self) -> Workspace:
        return self._workspace_tabs.current_workspace()

    def _selected_workspace_panel(self) -> WorkspacePanel:
        return self._current_workspace().selected_panel()

    def _selected_image_panel(self) -> ImagePanel:
        return self._selected_workspace_panel().image_panel

    def _split_selected(self, orientation: Qt.Orientation) -> None:
        workspace = self._current_workspace()
        workspace.split_panel(workspace.selected_panel(), orientation)

    def _close_selected(self) -> None:
        workspace = self._current_workspace()
        workspace.close_panel(workspace.selected_panel())

    # -------------------------------------------------------------- selection

    def _on_selection_changed(self, panel: WorkspacePanel) -> None:
        """Metadata dock and Display toolbar follow the newly selected panel."""
        workspace = self._workspace_tabs.current_workspace()
        if workspace is None or panel not in workspace.panels():
            return  # selection moved inside a hidden workspace
        self._sync_display_toolbar(panel.image_panel)

    def _on_workspace_switched(self, workspace: Workspace) -> None:
        panel = workspace.selected_panel()
        if panel is not None:
            self._on_selection_changed(panel)

    def _sync_display_toolbar(self, image_panel: ImagePanel) -> None:
        """Reflect the selected panel's display state without echoing it back."""
        self._colormap_combo.blockSignals(True)
        self._colormap_combo.setCurrentText(image_panel.colormap_name)
        self._colormap_combo.blockSignals(False)
        self._autoscale_check.blockSignals(True)
        self._autoscale_check.setChecked(image_panel.autoscale)
        self._autoscale_check.blockSignals(False)

    def _on_colormap_changed(self, name: str) -> None:
        self._selected_image_panel().set_display(colormap=name)

    def _on_autoscale_toggled(self, checked: bool) -> None:
        self._selected_image_panel().set_display(autoscale=checked)

    # ------------------------------------------------------------------ theme

    def _on_dark_toggled(self, dark: bool) -> None:
        save_theme_preference(dark)
        self.apply_console_theme(dark)

    def _on_open_search_lab(self) -> None:
        """Open the twin search lab, reusing the one already open if there is one.

        The Lab is hardware-free by construction — it builds its own twin and
        never opens a backend — so it must not be held hostage by what the
        *console* is connected to. If the active configuration can serve it
        (survey contract + twin half-grid backend) it is used, which keeps a
        dev twin session's Lab bound to that session's contract. Otherwise —
        on the real column above all — the Lab falls back to the shipped dev
        twin fixture, the same default the standalone `autoacem search-lab`
        command uses, and the status bar says which world it opened on.

        Imported here rather than at module scope: the lab pulls in the
        simulation package, and a console that never opens it should not pay
        for that at startup.
        """
        from .search_lab import SearchLabWindow

        existing = getattr(self, "_search_lab", None)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return
        config: SiteConfig = self._config
        note = ""
        if not _serves_search_lab(config):
            fallback = _twin_lab_config_path()
            if fallback is None:
                self.statusBar().showMessage(
                    "Search Lab: the active config cannot serve it and the dev twin "
                    f"fixture ({_TWIN_LAB_CONFIG}) was not found next to the repo"
                )
                return
            try:
                config = load_config(fallback)
            except AutoAcemError as exc:
                self.statusBar().showMessage(f"Search Lab: {fallback.name}: {exc}")
                return
            if not _serves_search_lab(config):
                self.statusBar().showMessage(
                    f"Search Lab: {fallback.name} no longer carries a survey contract "
                    "and a twin half-grid backend"
                )
                return
            note = (
                f"Search Lab opened on the dev twin fixture ({fallback.name}) — "
                "the active configuration drives the column and cannot serve it"
            )
        try:
            lab = SearchLabWindow(
                dark=self._dark_action.isChecked(),
                survey_contract=config.survey,
                twin_config=config.backend,
            )
        except ValueError as exc:
            self.statusBar().showMessage(f"Search Lab: {exc}")
            return
        lab.setStyleSheet(self.styleSheet())
        self._search_lab = lab
        lab.show()
        if note:
            self.statusBar().showMessage(note)

    def _on_open_flank_inspector(self) -> None:
        """Open the flank inspector, reusing the one already open if there is one."""
        from .flank_inspector import FlankInspectorWindow

        existing = getattr(self, "_flank_inspector", None)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return
        window = FlankInspectorWindow(dark=self._dark_action.isChecked())
        window.setStyleSheet(self.styleSheet())
        self._flank_inspector = window
        window.show()

    def _on_open_ptycho_lookup(self) -> None:
        """Open the ptychography lookup table, reusing the one already open if there is one."""
        from .ptycho_lookup_dialog import PtychoLookupDialog

        existing = getattr(self, "_ptycho_lookup", None)
        if existing is not None and existing.isVisible():
            existing.raise_()
            existing.activateWindow()
            return
        dialog = PtychoLookupDialog(parent=self)
        self._ptycho_lookup = dialog
        dialog.show()

    def _on_load_sample(self) -> None:
        """Ask for a sample and put it on the twin's stage."""
        from .load_sample_dialog import LoadSampleDialog

        current = getattr(self._microscope, "current_sample", None)
        if current is None:
            self.statusBar().showMessage("this backend has no sample to load", 10000)
            return
        # The backend's physics decides which kinds the dialog offers at all
        # (load_sample_dialog.kinds_for); an autoscript backend has none and
        # was caught above.
        physics = getattr(self._config.backend, "physics", None)
        dialog = LoadSampleDialog(current=current(), physics=physics, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            spec = dialog.values()
        except ValueError as exc:
            self.statusBar().showMessage(f"cannot load sample: {exc}", 10000)
            return
        if not self._load_sample(spec):
            # The operator just pressed Ok on a modal form. A refusal that only
            # flashes in the status bar for ten seconds reads as "nothing
            # happened" — and the next frame, the same lattice, confirms it.
            # Say it where Ok was pressed, in the words the status bar got.
            self._warn("Load sample", self.statusBar().currentMessage())

    def _on_edit_drift(self) -> None:
        """Ask what the sample should do under the probe, and tell the twin."""
        from .drift_dialog import DriftDialog

        current = getattr(self._microscope, "current_noise", None)
        if current is None:
            self.statusBar().showMessage("this backend has no drift to set", 10000)
            return
        dialog = DriftDialog(current=current(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            noise = dialog.values()
        except ValueError as exc:
            self.statusBar().showMessage(f"cannot set drift: {exc}", 10000)
            return
        if not self._set_noise(noise):
            self._warn("Drift", self.statusBar().currentMessage())

    def _set_noise(self, noise: TwinNoiseConfig) -> bool:
        """Put ``noise`` on the twin; False (and a status line) if refused.

        Not gated on a run, unlike ``_load_sample``: the world may change
        under a recipe, and a drift recipe is exactly what one would change
        it under. The twin reads the block per frame, so a running live view
        shows the new drift from its next frame with no restart.
        """
        setter = getattr(self._microscope, "set_noise", None)
        if setter is None:
            self.statusBar().showMessage("this backend has no drift to set", 10000)
            return False
        try:
            setter(noise)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"cannot set drift: {exc}", 10000)
            return False
        vx, vy = noise.drift_velocity_m_per_s
        self.statusBar().showMessage(
            f"drift set: ({vx * 1e9:.3f}, {vy * 1e9:.3f}) nm/s, settle "
            f"{noise.drift_settle_amplitude_m * 1e9:.2f} nm / {noise.drift_settle_time_s:g} s, "
            f"scan noise {noise.scan_noise_rms_m * 1e9:.3f} nm rms",
            10000,
        )
        return True

    def _load_sample(self, spec: SampleSpec) -> bool:
        """Load ``spec`` on the twin behind this console; False (and a status line) if refused.

        The load runs on the GUI thread under a wait cursor: a wave twin
        rebuilds its S-matrix here, which is seconds of work, and the operator
        must not be able to drive the console into it half-done.
        """
        if self._active_run_id is not None:
            self.statusBar().showMessage(
                f"cannot load a sample while run {self._active_run_id} owns the instrument", 10000
            )
            return False
        load = getattr(self._microscope, "load_sample", None)
        if load is None:
            self.statusBar().showMessage("this backend has no sample to load", 10000)
            return False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            load(spec)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"cannot load sample: {exc}", 10000)
            return False
        finally:
            QApplication.restoreOverrideCursor()
        # The load is the operation; writing it into the door is bookkeeping,
        # and record_twin_sample writes a file — on a session folder whose
        # share went offline it raises. A swap the instrument has already
        # taken must not leave the operator with an empty status bar (and, on
        # pythonw, nothing at all): the failure rides along with the report,
        # exactly as the same feature's HTTP endpoint reports it (service.py).
        note = ""
        try:
            self._session.record_twin_sample(spec)
        except AutoAcemError as exc:
            note = f" — but the session did not record it: {exc}"
        self.statusBar().showMessage(f"sample loaded: {spec.kind} (seed {spec.seed}){note}", 10000)
        return True

    def _on_edit_max_panels(self) -> None:
        """Ask for the per-workspace tile cap and apply it to every workspace."""
        value, accepted = QInputDialog.getInt(
            self,
            "Tiles per workspace",
            "New data opens another workspace once this many tiles are in use.\n"
            "Nothing already on screen is ever overwritten.",
            self._workspace_tabs.max_panels,
            MIN_PANELS_PER_WORKSPACE,
            MAX_PANELS_PER_WORKSPACE,
        )
        if not accepted:
            return
        save_max_panels(value)
        self._workspace_tabs.set_max_panels(value)

    def _on_edit_live_view(self) -> None:
        """Ask for the live view's frame size and dwell; a running view restarts on them."""
        from .live_view_dialog import LiveViewDialog

        dialog = LiveViewDialog(current=self._live_view_pref, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.set_live_view_preference(dialog.values())

    def set_live_view_preference(self, pref: LiveViewPreference) -> None:
        """Adopt ``pref`` for every live view from now on, the running one included.

        The running view is restarted into the SAME panel: the operator
        changed a number, not where they were looking. ``_stop_live_view``
        forgets the target, so it is held across the stop.
        """
        self._live_view_pref = clamp_live_view(pref)
        save_live_view(self._live_view_pref)
        target = self._live_view_target
        if target is None or not self._microscope.is_live_view_running():
            return
        self._stop_live_view()
        self._start_live_view(target)

    def apply_console_theme(self, dark: bool) -> None:
        """Re-apply the app stylesheet, retheme every panel, and re-polish."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, dark)
        for panel in self._panels:
            panel.set_theme(dark)  # type: ignore[attr-defined]  # console contract
        style = self.style()
        for widget in self.findChildren(QWidget):
            style.unpolish(widget)
            style.polish(widget)
        style.unpolish(self)
        style.polish(self)

    # ------------------------------------------------------------- status bar

    def _set_lamp(self, state: str) -> None:
        object_name, text = _LAMP[state]
        self._lamp.setObjectName(object_name)
        self._lamp.setText(text)
        style = self._lamp.style()
        style.unpolish(self._lamp)
        style.polish(self._lamp)

    # --------------------------------------------------------------- run flow

    def _live_optical_mode(self) -> OpticalMode | None:
        """The column's mode right now, or None if it cannot be established.

        Read from the instrument rather than from the dock's label. The label
        is one sync behind — it does not notice a mode changed at the
        microscope itself, and it stays at "—" if the dock's opening sync
        failed — and in both cases the guard would silently wave through the
        exact switch it exists to catch. The cost argument for using the label
        does not survive contact with the numbers: ``Engine.run`` reads the
        mode itself milliseconds later, and the run that follows makes
        hundreds of round trips. One read here, on the GUI thread before the
        worker exists, is free by comparison.
        """
        try:
            return self._microscope.get_optical_mode()
        except AutoAcemError:
            # Fall back to the dock, then to None — which still asks, rather
            # than assuming the modes agree.
            return self._instrument_panel.live_mode

    def _warn_ok_cancel(self, title: str, text: str) -> bool:
        """Show one Cancel/Ok warning; report whether Ok was chosen.

        Every confirmation in this window goes through here, and it exists as
        a method so a test can answer it by overriding it ON THE INSTANCE. The
        alternative — reaching into this module and replacing
        ``QMessageBox.warning`` — mutates a PySide type's dictionary, which can
        cause a delayed segmentation fault in an unrelated test. Do not patch Qt
        classes; override this.

        Cancel is the default, so Esc and the window's X both decline.
        """
        answer = QMessageBox.warning(
            self,
            title,
            text,
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _warn(self, title: str, text: str) -> None:
        """Show one Ok-only warning — a method for the reason ``_warn_ok_cancel`` is one."""
        QMessageBox.warning(self, title, text)

    def _confirm_mode_switch(self, live: OpticalMode | None, wanted: OpticalMode) -> bool:
        """Ask before a run switches the column's optical mode."""
        found = (
            f"The column is in {live.value.upper()}"
            if live is not None
            else "The column's optical mode could not be read"
        )
        return self._warn_ok_cancel(
            "Switch optical mode?",
            f"{found}; this workflow runs in "
            f"{wanted.value.upper()}.\n\n"
            "Starting it switches the column now, as the run's first act, and "
            "nothing switches it back afterwards. A TEM/STEM round trip walks "
            "the aberrations: a tuned corrector state does not survive it.",
        )

    def _start_run(self, recipe_name: str, params: dict) -> None:
        # The engine writes optical mode as its first act and deliberately
        # never writes it back. Every shipped recipe declares STEM and the
        # column may be in TEM, so the second vendor op of any run can be
        # `optics.optical_mode = Stem`, a mode switch. Compare
        # against the mode the dock already holds (no extra round trip) and
        # make the operator say yes to it.
        recipe_cls = self._registry.get(recipe_name)
        if recipe_cls is not None:
            try:
                self._engine.admit(recipe_cls)
            except RecipeError as exc:
                self._run_panel.show_failed(str(exc))
                return
            live = self._live_optical_mode()
            if live is not recipe_cls.optical_mode and not self._confirm_mode_switch(
                live, recipe_cls.optical_mode
            ):
                found = live.value.upper() if live is not None else "an unknown mode"
                self._run_panel.show_failed(
                    f"cancelled: the column is in {found}, and {recipe_name} "
                    f"would switch it to {recipe_cls.optical_mode.value.upper()}"
                )
                return
        # The scan generator is exclusive, so a live view
        # would make every acquisition in the run fail. Stop it rather than
        # letting the operator discover that from a vendor error — and reclaim
        # any task this console has no handle to (an orphan from a killed or
        # amnesiac session), which _stop_live_view cannot see.
        self._stop_live_view()
        try:
            self._microscope.release_scan_generator()
        except AutoAcemError as exc:
            self._run_panel.show_failed(
                f"cannot start: the scan generator could not be released: {exc}"
            )
            return
        # Lock the manual controls BEFORE the worker thread exists: locking
        # steals focus and flushes/discards any pending typed edit while this
        # thread still owns the instrument (the adapters are not thread-safe).
        self._instrument_panel.set_running(True)
        self._column_board.set_running(True)
        try:
            run_id = self._runs.start(recipe_name, params)
        except RunConflictError as exc:
            # A run really is active somewhere, so the lock is right in
            # principle — but nothing will ever clear it from here: there is no
            # run id to poll, the poll timer is not running, and the dock's
            # Sync button (the documented retry handle) is itself locked. The
            # only exit was restarting the console. Unlock, and let the run
            # that IS active re-lock through the normal path.
            self._unlock_instrument()
            self._run_panel.show_failed(str(exc))
            return
        except KeyError:
            self._unlock_instrument()
            self._run_panel.show_failed(f"unknown recipe: {recipe_name!r}")
            return
        self._active_run_id = run_id
        if recipe_cls is not None and recipe_cls.map_mode:
            # A survey run wanders the stage, so its picture is the composite,
            # not any single frame: open a fresh workspace holding exactly one
            # panel and stitch every completed frame into a world-anchored map
            # as it lands. Sparse and scattered at first, a map gradually.
            workspace = self._workspace_tabs.add_workspace("Map")
            self._workspace_tabs.set_current_index(len(self._workspace_tabs.workspaces()) - 1)
            target = workspace.panels()[0]
            workspace.select(target)
            self._map = MapCanvas()
            self._map_target = target
            target.set_caption("map: waiting for the first frame")
            # No per-frame reveal target: partial paints of individual frames
            # would fight the growing composite for the single panel, and the
            # end-of-run repaint would replace the map with one frame.
            self._run_target = None
            self._live_target = None
        else:
            # Allocate the run's destination panel up front — never one already
            # showing data — select it, and aim the live scan at it: the live
            # reveal must paint exactly where the finished result will land.
            workspace, target = self._workspace_tabs.allocate_panel()
            workspace.select(target)
            self._run_target = target
            self._live_target = target
        self._microscope.set_live_sink(self._live_bridge.as_sink)
        self._run_panel.set_running(True)
        # Drawing is an edit of what a run is executing: it waits for the run,
        # like the manual controls do. Released on the unlock path.
        self._engineering.set_drawing_enabled(False)
        self._set_lamp("busy")
        self._poll_timer.start()

    def _poll_run(self) -> None:
        run_id = self._active_run_id
        if run_id is None:
            self._poll_timer.stop()
            return
        record = self._runs.get(run_id)
        if record is None:  # fell out of retention — treat as gone, stand down
            self._poll_timer.stop()
            self._active_run_id = None
            self._end_map_session()
            self._clear_run_live_sink()
            self._run_target = None
            self._run_panel.set_running(False)
            self._unlock_instrument()
            # The console lost the run it launched; a record still marked
            # "running" would be a lie no later ending could correct.
            self._engineering.on_run_finished(
                "failed", None, "the run record fell out of retention"
            )
            self._set_lamp("ready")
            return
        if record.state == "running":
            self._run_panel.show_progress(record.progress)
            return
        self._poll_timer.stop()
        self._active_run_id = None
        self._clear_run_live_sink()
        self._run_panel.set_running(False)
        self._unlock_instrument()
        if record.state in {"succeeded", "stopped"} and record.result is not None:
            # A stopped run is not a failure: it kept what it earned and
            # archived what it had, so it shows its data like any other.
            self._finish_succeeded(record.result)
            if record.state == "stopped":
                # A stop is not a fault — unless the column could not be put
                # back, which is the one outcome the operator must not miss.
                failed = record.result.summary.get("restore_failed") or (
                    record.result.summary.get("scope_restore_failed")
                )
                self._set_lamp("fault" if failed else "ready")
        else:
            self._run_target = None
            self._end_map_session()
            self._run_panel.show_failed(record.error or "run failed")
            self._set_lamp("fault")
        # After the result is on screen (a witness frame is shown before its
        # record knows it is one) and after every ending, success or not: the
        # record takes the outcome, then every viewport re-reads its overlay.
        self._engineering.on_run_finished(record.state, record.result, record.error)
        self._engineering.refresh_overlays(
            panel
            for _name, workspace in self._workspace_tabs.workspaces()
            for panel in workspace.panels()
        )

    def _preview_plan(self, recipe_name: str, params: dict) -> None:
        """Derive the workflow's steps without touching the column.

        A dry run: reads happen so a preview can say what it would set things
        to, writes and acquisitions do not. Refused while a run owns the
        instrument — the adapters are not thread-safe and the worker holds it.
        """
        if self._active_run_id is not None:
            return
        try:
            outline = self._engine.outline(self._registry[recipe_name](), params)
        except Exception as exc:  # noqa: BLE001 — a preview must never be the failure
            self._run_panel.show_plan({"steps": [{"label": f"preview failed: {exc}", "count": 1}]})
            return
        self._run_panel.show_plan(outline)

    def _stop_run(self) -> None:
        """Ask the active run to stop; it lands at the next step boundary."""
        run_id = self._active_run_id
        if run_id is not None:
            self._runs.request_stop(run_id)

    def _clear_run_live_sink(self) -> None:
        """Terminal state: clear the sink; stale queued partials are dropped."""
        self._microscope.set_live_sink(None)
        self._live_target = None

    def _read_column_status(self) -> ColumnStatus:
        """One reading of the column, for the board.

        The identity is reused rather than re-read: describe() is immutable for
        the session and the console already paid for it at build.
        """
        return read_column_status(
            self._microscope,
            backend=self._config.backend.kind,
            identity=self._identity_label.text(),
            identity_ok=self._identity_ok,
            stage_limits=self._instrument_panel.declared_stage_limits(),
        )

    def _unlock_instrument(self) -> None:
        """Unlock the manual controls and re-read state the run may have kept.

        One bounded read-set per run (keep_on_success can leave defocus, FOV,
        stage, or corrector values changed) — never a polling loop.
        """
        # Unlock the board first: sync() emits `synced`, which refreshes the
        # board, and a board still marked running would refuse that read.
        self._column_board.set_running(False)
        self._instrument_panel.set_running(False)
        self._instrument_panel.sync()
        # Every terminal path passes here — including a run that fell out of
        # retention — so this is where drawing comes back.
        self._engineering.set_drawing_enabled(True)

    def _on_live_view_requested(self, start: bool) -> None:
        """Start or stop a free-running live view at the operator's request."""
        if not start:
            self._stop_live_view()
            return
        if self._active_run_id is not None:
            self._instrument_panel.set_live_view_active(False)
            return  # a run owns the instrument; the dock is locked anyway
        workspace, target = self._workspace_tabs.allocate_panel()
        workspace.select(target)
        self._start_live_view(target)

    def _start_live_view(self, target: WorkspacePanel) -> None:
        """Stream the live view into ``target``; on refusal, leave nothing half-armed."""
        self._live_view_target = target
        self._microscope.set_live_sink(self._live_bridge.as_sink)
        settings = self._live_view_settings()
        try:
            self._microscope.start_live_view(settings, _LIVE_VIEW_DETECTOR)
        except AutoAcemError as exc:
            self._live_view_target = None
            self._microscope.set_live_sink(None)
            self._instrument_panel.set_live_view_active(False)
            self._instrument_panel.show_error(str(exc))
            return
        self._instrument_panel.set_live_view_active(True)

    def _live_view_settings(self) -> ScanSettings:
        """Scan settings for the live view: the operator's preference, as SI."""
        pref = self._live_view_pref
        return ScanSettings(size_px=pref.size_px, dwell_time_s=pref.dwell_us * 1e-6)

    def _end_map_session(self) -> None:
        """Freeze the survey map — and bank it.

        The map is the run's real picture and the raw material for refining
        the navigation heuristics, so it is archived on EVERY ending —
        success, failure, manual stop, console close. The frames already
        stream to the archive individually; this adds the world-scaled SVG
        render the operator actually watched, so a run the algorithm fumbled
        is still reviewable exactly as it looked.
        """
        survey_map, self._map = self._map, None
        target, self._map_target = self._map_target, None
        if survey_map is None:
            return
        key: str | None = None
        if survey_map.frames > 0:
            try:
                key = self._save_map_svg(survey_map)
            except Exception as exc:  # noqa: BLE001 — a failed save must not block teardown
                print(f"console: survey map save failed: {exc}", file=sys.stderr)
        if target is not None:
            try:
                ending = f" — saved as {key}.svg" if key else " — run ended"
                target.set_caption(f"map: {survey_map.frames} frames{ending}")
            except RuntimeError:  # the panel died with its workspace
                pass

    def _save_map_svg(self, survey_map: MapCanvas) -> str:
        """Archive the map as a world-scaled SVG sidecar; return its key.

        A composite duplicates pixels already banked frame by frame, so it
        is a render, not an observation (the montage_step precedent) — and
        the dense render of a real 2 mm survey was a ~500 MB frame that
        could not even keep every tile. The SVG embeds each frame at its
        stage rect in micrometres, weighs megabytes, and opens in any
        browser; ``MapCanvas.render`` still composes pixels on demand for
        analysis that wants them.
        """
        return self._datastore.put_artifact("survey-map", "svg", survey_map.to_svg())

    def _stop_live_view(self) -> None:
        """Stop any live view and release the scan generator. Idempotent."""
        if self._live_view_target is None and not self._microscope.is_live_view_running():
            return
        try:
            self._microscope.stop_live_view()
        except AutoAcemError as exc:
            # The one failure that must not be quiet: if the
            # stop truly failed, the scan generator is still held and every
            # acquisition — Velox's included — will fail until it is released.
            self._instrument_panel.show_error(
                f"live view stop failed — the scan generator may still be held: {exc}"
            )
        self._live_view_target = None
        if self._active_run_id is None:
            self._microscope.set_live_sink(None)
        self._instrument_panel.set_live_view_active(False)
        # What a tool set in motion goes on (the jog keeps cancelling the
        # drift); it only stops being corrected until live view is back.
        self._tools.on_live_paused()

    def _on_live_partial(self, data: object, info: dict) -> None:
        """Paint one frame into its target panel (GUI thread).

        Two producers share this path: a recipe's partial reveal, which paints
        into the run's panel, and a free-running live view, which paints into
        its own. ``info["live_view"]`` says which.
        """
        if self._map is not None and info.get("completed"):
            target = self._map_target
            if target is None:
                return
            x_m, y_m, fov_m = info.get("stage_x_m"), info.get("stage_y_m"), info.get("fov_m")
            if x_m is None or y_m is None or not fov_m:
                return
            tile = self._map.place(data, x_m, y_m, fov_m)  # type: ignore[arg-type]
            if tile is None:  # degenerate frame; nothing to place
                return
            try:
                target.image_panel.show_world_tile(tile.data, x_m, y_m, fov_m, self._map.levels)
                target.set_caption(f"map: {self._map.frames} frames")
            except RuntimeError:  # the map panel was closed mid-run
                self._map_target = None
            return
        if info.get("live_view"):
            # Tools see every live frame, shown or not: the drift tracker's
            # feedback is the live view (DESIGN §3.25).
            self._tools.on_live_frame(data, info)  # type: ignore[arg-type]
            panel = self._live_view_target
            if panel is None:
                return
            try:
                panel.image_panel.show_live(data, info)  # type: ignore[arg-type]
            except RuntimeError:  # the panel was closed while streaming
                self._stop_live_view()
            return
        panel = self._live_target
        if panel is None or self._active_run_id is None:
            return  # partial queued behind the run's terminal state — drop it
        try:
            panel.image_panel.show_live(data, info)  # type: ignore[arg-type]
        except RuntimeError:  # the target panel was closed mid-run
            self._live_target = None

    def _finish_succeeded(self, result: RecipeResult) -> None:
        self._run_panel.show_finished(result)
        # A map run's picture is the composite already on screen: end the
        # session (freezing the map) and skip the result repaint, which would
        # otherwise allocate a second panel in the one-panel map workspace.
        was_map_run = self._map is not None
        self._end_map_session()
        primary = self._run_target
        self._run_target = None
        if result.data_keys and not was_map_run:
            workspace = self._panel_workspace(primary)
            if workspace is None:  # target closed mid-run — allocate a new one
                workspace, primary = self._workspace_tabs.allocate_panel()
                workspace.select(primary)
            assert primary is not None
            key = result.data_keys[-1]
            frames = self._frames_or_none(key)
            if frames:
                primary.show_key_frames(key, frames)
            # Multi-key recipes tell a story: composite/last on the run's
            # pre-allocated panel, first key on a second allocated panel for
            # an immediate contrast (nhdf/DM convention — e.g. atlas map vs.
            # its tiles). Allocated after the primary is filled so it never
            # reuses it, and without stealing the primary's selection — the
            # Metadata dock stays on the primary panel's frame.
            # An engineering run's story is reference-and-witness, and the
            # reference is already on screen in the window it was drawn on: a
            # contrast window here would only bury it.
            if len(result.data_keys) > 1 and not self._engineering.owns_active_run():
                first = self._frames_or_none(result.data_keys[0])
                if first:
                    _, secondary = self._workspace_tabs.allocate_panel(prefer=workspace)
                    secondary.show_key_frames(result.data_keys[0], first)
        self._results_panel.refresh(self._datastore)
        banked = positions_from_result(result)
        if banked:
            self._position_store.extend(banked)
            self._refresh_positions()
        self._set_lamp("ready")

    def _panel_workspace(self, panel: WorkspacePanel | None) -> Workspace | None:
        """The workspace that still contains ``panel``, if any."""
        if panel is None:
            return None
        for _name, workspace in self._workspace_tabs.workspaces():
            if panel in workspace.panels():
                return workspace
        return None

    # ---------------------------------------------------------------- results

    def _show_key(self, key: str) -> None:
        frames = self._frames_or_none(key)
        if not frames:
            return
        # Reopened archive data follows the same doctrine as run results:
        # never overwrite a panel holding data — allocate one.
        workspace, target = self._workspace_tabs.allocate_panel()
        workspace.select(target)
        target.show_key_frames(key, frames)

    # -------------------------------------------------------------- positions

    def _refresh_positions(self) -> None:
        self._positions_panel.refresh(self._position_store.list())

    def _on_position_delete(self, position: SavedPosition) -> None:
        self._position_store.remove(position.position_id)
        self._refresh_positions()

    def _on_position_rename(self, position: SavedPosition) -> None:
        """Labels are the operator's notes on the registry — free text."""
        label, accepted = QInputDialog.getText(
            self, "Rename position", "Label:", text=position.label
        )
        if not accepted or not label.strip():
            return
        self._position_store.rename(position.position_id, label.strip())
        self._refresh_positions()

    def _on_position_bank(self) -> None:
        """Bank wherever the stage currently stands, under a chosen name."""
        try:
            stage = self._microscope.get_stage()
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"cannot read the stage: {exc}")
            return
        if stage.x is None or stage.y is None:
            self.statusBar().showMessage("cannot bank: the stage reports no x/y position")
            return
        label, accepted = QInputDialog.getText(
            self,
            "Bank current position",
            f"Name for ({stage.x * 1e6:.1f}, {stage.y * 1e6:.1f}) um:",
        )
        if not accepted or not label.strip():
            return
        self._position_store.add(
            PositionStore.bank(label.strip(), "manual", float(stage.x), float(stage.y))
        )
        self._refresh_positions()

    def _on_position_selected(self, position: SavedPosition) -> None:
        """Show WHERE the banked point is, on the frame the operator is looking at."""
        workspace = self._workspace_tabs.current_workspace()
        panel = None if workspace is None else workspace.selected_panel()
        shown = False
        if panel is not None:
            shown = panel.image_panel.mark_stage_point(position.x_m, position.y_m)
        place = "on the shown frame" if shown else "outside the shown frame"
        self.statusBar().showMessage(
            f"{position.label}: ({position.x_m * 1e6:.1f}, {position.y_m * 1e6:.1f}) um — {place}"
        )

    def _on_position_goto(self, position: SavedPosition) -> None:
        """Drive the stage to a banked point — a real move, guarded like one.

        Refused while a run owns the instrument, and refused for a target
        outside the declared stage travel: a registry entry is a memory, not
        an authorization to move anywhere.
        """
        if self._active_run_id is not None:
            self.statusBar().showMessage("cannot move the stage while a run owns the instrument")
            return
        try:
            limits = self._microscope.get_stage_limits()
        except AutoAcemError:
            limits = {}
        for axis, value in (("x", position.x_m), ("y", position.y_m)):
            low, high = limits.get(axis, (-float("inf"), float("inf")))
            if not low <= value <= high:
                self.statusBar().showMessage(
                    f"refused: {position.label} lies outside stage travel on {axis}"
                )
                return
        try:
            self._microscope.move_stage(StagePosition(x=position.x_m, y=position.y_m))
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"stage move refused: {exc}")
            return
        self._instrument_panel.sync()
        self.statusBar().showMessage(
            f"stage at {position.label} ({position.x_m * 1e6:.1f}, {position.y_m * 1e6:.1f}) um"
        )

    def _on_frame_shown(self, panel: ImagePanel, metadata: object) -> None:
        """Overlays follow every panel.

        The frame's metadata is the window's own ⓘ overlay (WorkspacePanel
        keeps it current). An engineering overlay is a property of the frame
        itself, so every viewport that changes frame asks the controller what
        it now wears.
        """
        self._engineering.on_frame_shown(panel)

    def _frames_or_none(self, key: str) -> list | None:
        try:
            return self._datastore.get_frames(key)
        except KeyError:  # evicted between listing and loading
            return None

    # ------------------------------------------------------ atomic engineering

    def _on_engineer_requested(self, panel: WorkspacePanel) -> None:
        """A window pressed ⚛: summon the panel and bind it to that frame."""
        self.show_sidebar("engineering")
        self._engineering.bind(panel)

    # EngineeringHost — the few things only the window can do for the controller.

    def frames_for(self, key: str) -> list | None:
        return self._frames_or_none(key)

    def archive_reference(self, frames: list) -> str:
        key = self._datastore.put_frames("engineering-reference", frames)
        # The copy is a session result like any other: the archive browser has
        # to show it, or the frame a record points at is nowhere on screen.
        self._results_panel.refresh(self._datastore)
        return key

    def is_archival(self, key: str) -> bool:
        return key in set(self._datastore.list_keys(archival_only=True))

    def start_run(self, recipe: str, params: dict) -> bool:
        self._start_run(recipe, params)
        return self._active_run_id is not None

    def outline(self, recipe: str, params: dict) -> dict | None:
        if self._active_run_id is not None:
            return None
        try:
            return self._engine.outline(self._registry[recipe](), params)
        except Exception as exc:  # noqa: BLE001 — a preview must never be the failure
            self.statusBar().showMessage(f"preview failed: {exc}", 8000)
            return None

    def open_frame(self, key: str, index: int) -> WorkspacePanel | None:
        frames = self._frames_or_none(key)
        if not frames:
            return None
        workspace, target = self._workspace_tabs.allocate_panel()
        workspace.select(target)
        target.show_key_frames(key, frames, index)
        return target

    def run_active(self) -> bool:
        return self._active_run_id is not None

    def status(self, text: str) -> None:
        self.statusBar().showMessage(text, 8000)

    def timing_overheads(self) -> TimingOverheads:
        """The backend's own park and scan overheads, so the dock prices a run
        in the column's numbers rather than in beam time alone."""
        return self._microscope.timing_overheads()

    # ----------------------------------------------------------------- layout

    def _layout_path(self) -> Path:
        return self._session.layout_path

    def _layout_source(self) -> Path | None:
        """The layout file to read: the current name, else the pre-session name."""
        if self._layout_path().is_file():
            return self._layout_path()
        legacy = self._session.legacy_layout_path
        return legacy if legacy.is_file() else None

    def _restore_or_default_layout(self) -> None:
        """Restore the saved workspace set, else build the two-viewport default."""
        path = self._layout_source()
        if path is not None:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._workspace_tabs.restore(data, self._load_panel_state)
            except Exception as exc:  # noqa: BLE001 — any corrupt layout falls back
                print(
                    f"console: layout restore failed ({exc}); using default layout",
                    file=sys.stderr,
                )
                self._build_default_layout()
        else:
            self._build_default_layout()
        self._on_workspace_switched(self._current_workspace())

    def _build_default_layout(self) -> None:
        """One workspace, one panel split into two — the classic viewport pair."""
        if not self._workspace_tabs.workspaces():
            self._workspace_tabs.add_workspace()
        workspace = self._current_workspace()
        if len(workspace.panels()) == 1:
            workspace.split_panel(workspace.panels()[0], Qt.Orientation.Horizontal)
        workspace.select(workspace.panels()[0])

    def _load_panel_state(self, state: dict, panel: WorkspacePanel) -> None:
        """Session loader: display state always, frames when the key still exists."""
        panel.apply_display_state(state)
        key = state.get("key")
        if not key:
            return
        frames = self._frames_or_none(str(key))
        if not frames:  # evicted/ephemeral key: leave the panel empty
            panel.set_caption("")
            return
        try:
            index = int(state.get("frame_index") or 0)
        except (TypeError, ValueError):
            index = 0
        panel.show_key_frames(str(key), frames, index)

    def _save_layout(self) -> None:
        """Write the workspace set atomically-ish: temp file, then replace."""
        path = self._layout_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self._workspace_tabs.serialize(), indent=2), encoding="utf-8")
        tmp.replace(path)

    # ---------------------------------------------------------- session switch

    def switch_to_session(self, door: Path) -> bool:
        """Close cleanly and relaunch on ``door``; False when refused."""
        if self._active_run_id is not None:
            self.statusBar().showMessage(
                "switching refused: a run is in progress — stop it first", 10000
            )
            return False
        if self._config_path is None:
            self.statusBar().showMessage(
                "switching needs the console's config path "
                "(start it with autoacem console --config)",
                10000,
            )
            return False
        try:
            Session.peek(door)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"cannot open session: {exc}", 10000)
            # File > Recent is where a moved or deleted session surfaces:
            # drop the row now, so the list stops offering a door that is
            # not there. The recents are disposable by design.
            RecentSessions(self._config.data.root / RECENTS_NAME).forget(door)
            return False
        self._pending_relaunch = door
        self._relaunched = None
        self.close()
        # closeEvent clears _pending_relaunch when it refuses the close and
        # sets _relaunched once the relauncher has actually been called.
        return self._relaunched == door

    def _on_new_session(self) -> None:
        from .session_chooser import NewSessionDialog, create_session_from_values

        dialog = NewSessionDialog(
            site=self._config.name, default_location=self._session.folder.parent, parent=self
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            door = create_session_from_values(dialog.values(), site=self._config.name)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"cannot create session: {exc}", 10000)
            return
        self.switch_to_session(door)

    def _on_open_session(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Open session",
            str(self._session.folder.parent),
            f"AutoACEM session (*{DOOR_SUFFIX})",
        )
        if path:
            self.switch_to_session(Path(path))

    def _populate_recent_menu(self) -> None:
        self._recent_menu.clear()
        entries = RecentSessions(self._config.data.root / RECENTS_NAME).load()
        if not entries:
            placeholder = self._recent_menu.addAction("(none)")
            placeholder.setEnabled(False)
            return
        for entry in entries:
            action = self._recent_menu.addAction(f"{entry.name} — {entry.operator}")
            action.setToolTip(str(entry.door))
            action.setEnabled(entry.door.is_file())
            action.triggered.connect(
                lambda _checked=False, door=entry.door: self.switch_to_session(door)
            )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # Qt override
        if doors_in_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # Qt override
        doors = doors_in_mime(event.mimeData())
        if doors:
            event.acceptProposedAction()
            self.switch_to_session(doors[0])
        else:
            super().dropEvent(event)

    # --------------------------------------------------------------- lifetime

    def _confirm_force_close(self) -> bool:
        """Ask whether to close on top of a run that has not stopped."""
        return self._warn_ok_cancel(
            "Close anyway?",
            "The run has been asked to stop and has not landed yet.\n\n"
            "Closing now disconnects the instrument client the run is still "
            "using: its next command fails, the engine's restore fails with "
            "it, and the column keeps whatever the run last wrote — a probe "
            "defocus, a mid-atlas stage position. Note the state before you "
            "trust the column.",
        )

    # -- the glance line and the drawer ------------------------------------------

    def _toggle_log_drawer(self) -> None:
        if self._log_dock.isVisible():
            self._log_dock.hide()
        else:
            self._log_dock.show()
            self._log_dock.raise_()

    # -- Claude (DESIGN §3.26) -----------------------------------------------------

    def toggle_claude(self) -> None:
        """VS Code's Ctrl+`: show and focus the terminal, or hide it once it has focus."""
        dock = self._claude_dock
        # "On screen", not isVisible(): tabbed behind the log the dock still
        # counts as visible and the focus can still sit in its terminal, and
        # the key must then bring its tab forward, not hide it.
        on_screen = dock.isVisible() and not dock.visibleRegion().isEmpty()
        if on_screen and self._claude_panel.has_terminal_focus():
            dock.hide()
            self.activateWindow()
            return
        dock.show()
        dock.raise_()
        if dock.isFloating():
            dock.activateWindow()
        # After the show has been laid out, or the focus lands on a hidden widget.
        # The panel is the timer's context: a window torn down first cancels it.
        QTimer.singleShot(0, self._claude_panel, self._claude_panel.focus_terminal)

    def send_to_claude(self, panel: WorkspacePanel) -> Path | None:
        """✻ on a window: hand Claude what it shows, as the operator sees it.

        The frame's own pixels through the window's levels and colormap, saved
        under the session's Claude folder with a sidecar (key, frame, pixel
        size), shown in Claude's view and pasted into the terminal with a
        one-line caption. Returns the picture, or ``None`` when there was none.
        """
        image_panel = panel.image_panel
        rendered = image_panel.rendered_view()
        if rendered is None:
            self.statusBar().showMessage("nothing to send: this window shows no image", 8000)
            return None
        key = panel.shown_key
        frame = image_panel.current_frame
        shape = tuple(frame.data.shape) if frame is not None else tuple(rendered.pixels.shape[:2])
        info = frame_info(
            image_panel.current_metadata if frame is not None else None,
            key=key,
            frame=image_panel.current_index if key else None,
            count=image_panel.frame_count or None,
            shape=shape,
            colormap=image_panel.colormap_name,
        )
        info["source"] = "sent"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        stem = f"{key or 'window'}-f{image_panel.current_index}-{stamp}"
        try:
            picture = write_picture(sent_dir(self._session.internal), stem, rendered, info)
        except OSError as exc:
            self.statusBar().showMessage(f"cannot write the picture for Claude: {exc}", 10000)
            return None
        detail = caption({**info, "binning": rendered.binning})
        self._claude_panel.send_picture(
            picture, f"from the console: {detail}" if detail else "from the console"
        )
        dock = self._claude_dock
        dock.show()
        dock.raise_()
        if dock.isFloating():
            dock.activateWindow()
        return picture

    def _open_key_at(self, key: str, frame: int) -> None:
        """Claude's view → "Open in workspace": the stored frame, in a fresh panel."""
        frames = self._frames_or_none(key)
        if not frames:
            self.statusBar().showMessage(f"{key} is not in this session's store", 8000)
            return
        workspace, target = self._workspace_tabs.allocate_panel()
        workspace.select(target)
        target.show_key_frames(key, frames, max(0, min(int(frame), len(frames) - 1)))

    def _claude_context(self) -> ConsoleContext:
        session = self._session
        return ConsoleContext(
            site=self._config.name,
            backend=self._config.backend.kind,
            config_path=None if self._config_path is None else self._config_path.resolve(),
            session_name=session.name,
            operator=session.operator,
            session_folder=session.folder.resolve(),
            session_internal=session.internal.resolve(),
            session_door=None if session.door is None else Path(session.door).resolve(),
        )

    def _on_claude_visibility(self, visible: bool) -> None:
        self._log_strip.set_claude_open(visible)
        if not visible:
            return
        if not self._claude_sized and not self._claude_dock.isFloating():
            # A bottom dock opens at its minimum height; a third of the window
            # is a terminal one can read.
            self._claude_sized = True
            self.resizeDocks(
                [self._claude_dock], [max(240, self.height() // 3)], Qt.Orientation.Vertical
            )
        self._claude_panel.ensure_started()

    def _on_claude_floating(self, floating: bool) -> None:
        self._claude_panel.set_floating(floating)
        dock = self._claude_dock
        if floating and (dock.width() < 640 or dock.height() < 480):
            # Out of the bottom area it keeps the strip's shape (full width, a
            # third high); a window of its own wants a window's proportions.
            dock.resize(max(900, min(dock.width(), 1200)), 640)

    def _reveal_column(self) -> None:
        dock = self.findChild(QDockWidget, "instrumentDock")
        if dock is not None:
            dock.show()
            dock.raise_()
        self._instrument_stack.set_expanded(True)

    def _reveal_compute(self) -> None:
        self.show_sidebar("compute")

    # -- the sidebar ---------------------------------------------------------------

    def open_tool(self, name: str) -> None:
        """Split the work area for ``name``'s pane (or bring it back), beside the workspace.

        Opening does not start the tool: its pane has Start, with the
        parameters in view. The column takes two fifths of the width the
        first time it appears; after that the operator's split is kept.
        """
        was_hidden = not self._tool_column.isVisible()
        self._tool_column.open(name)
        if was_hidden:
            total = max(self._work_split.width(), 900)
            pane = max(self._tool_column.minimumWidth(), total * 2 // 5)
            self._work_split.setSizes([total - pane, pane])

    def _refresh_tools_segment(self) -> None:
        text = self._tools.summary()
        failed = [t for t in self._tools.tools() if t.state.value == "error"]
        if failed:
            text = (text + " · " if text else "") + ", ".join(
                f"{t.title.lower()} failed" for t in failed
            )
        self._tools_segment.set_state(
            text, "lampFault" if failed else "colAttention" if text else None
        )
        self._tools_segment.setVisible(bool(text))

    def show_sidebar(self, name: str) -> None:
        """Show one panel in the sidebar (and the sidebar, if folded); remembered as a preference."""
        self._sidebar.show_panel(name)
        self._sidebar_dock.setWindowTitle(self._sidebar.title(name))
        self._sidebar_dock.show()
        self._sidebar_dock.raise_()
        self._activity.set_active(name)
        save_sidebar_panel(name)

    def fold_sidebar(self) -> None:
        self._sidebar_dock.hide()
        self._activity.set_active(None)
        save_sidebar_panel("")

    def _on_panel_requested(self, name: str) -> None:
        if name:
            self.show_sidebar(name)
        else:
            self.fold_sidebar()

    def _on_sidebar_visibility(self, visible: bool) -> None:
        # The dock's own × folds the sidebar; the bar must not keep an icon lit.
        if not visible and not self.isMinimized():
            self._activity.set_active(None)

    # -- verbs on the data ----------------------------------------------------------

    def _verb_menu(self, key: str, *, panel: WorkspacePanel | None = None) -> QMenu:
        """The verbs a series gets, from the registry, as a menu that acts on it."""
        try:
            kind = data_kind(self._datastore.file_attrs(key), key)
        except (KeyError, OSError):
            kind = "frame"
        compute_ok = self._compute is not None and "ptyrad" in self._compute.kinds()
        menu = QMenu(self)
        for verb in verbs_for(kind, compute=compute_ok, in_window=panel is not None):
            action = menu.addAction(verb.label)
            action.triggered.connect(lambda _checked=False, v=verb.name: self._run_verb(v, key, panel))
        return menu

    def _run_verb(self, verb: str, key: str, panel: WorkspacePanel | None) -> None:
        if verb == "open":
            self._show_key(key)
        elif verb == "reconstruct":
            self._reconstruct_key(key)
        elif verb == "idpc":
            self._rebuild_idpc(key)
        elif verb == "export_npz":
            self._export_segments(key)
        elif verb == "metadata" and panel is not None:
            panel.set_metadata_visible(not panel.metadata_visible())
        elif verb == "engineer" and panel is not None:
            self._on_engineer_requested(panel)
        elif verb == "claude" and panel is not None:
            self.send_to_claude(panel)

    def _reconstruct_key(self, key: str) -> None:
        """The Reconstruct dialog for one series, then the compute plane."""
        from .panels.compute_panel import ReconstructDialog

        if self._compute is None:
            self.statusBar().showMessage(self._compute_error or "no compute plane here", 8000)
            return
        dialog = ReconstructDialog(self._compute, [key], parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._on_compute_submit("ptyrad", dialog.values())

    def _rebuild_idpc(self, key: str) -> None:
        """iDPC again from stored segments: a new series, opened beside the rest.

        Refused while a run holds the session — the run's worker writes to the
        same store — and otherwise quick enough for this thread (a 1024² set
        reduces in about a second).
        """
        from ..data.panther import rebuild_idpc
        from .idpc_dialog import RebuildIdpcDialog

        if self._active_run_id is not None:
            self.statusBar().showMessage("reconstruction waits until the run ends", 8000)
            return
        dialog = RebuildIdpcDialog(key, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            rebuild = rebuild_idpc(self._datastore, key, dialog.params())
        except (KeyError, ValueError, OSError, AutoAcemError) as exc:
            self.statusBar().showMessage(f"iDPC reconstruction failed: {exc}", 12000)
            return
        orientation = rebuild.reduced.orientation
        self.statusBar().showMessage(
            f"iDPC {', '.join(rebuild.reduced.rings)}: {math.degrees(orientation.angle_rad):.1f}° "
            f"± {math.degrees(orientation.angle_sigma_rad):.1f}° ({orientation.source}); "
            f"dark {rebuild.dark_match}",
            12000,
        )
        self._results_panel.refresh(self._datastore)
        if rebuild.key is not None:
            self._show_key(rebuild.key)

    def _export_segments(self, key: str) -> None:
        """One self-contained .npz of the raw segments, darks and a reconstruction."""
        from ..data.panther import export_npz, rebuild_idpc

        path, _filter = QFileDialog.getSaveFileName(
            self, "Export Panther segments", f"{key}.npz", "NumPy archive (*.npz)"
        )
        if not path:
            return
        try:
            rebuild = rebuild_idpc(self._datastore, key, save=False)
            written = export_npz(self._datastore, rebuild, Path(path))
        except (KeyError, ValueError, OSError, AutoAcemError) as exc:
            self.statusBar().showMessage(f"export failed: {exc}", 12000)
            return
        self.statusBar().showMessage(f"exported {written}", 12000)

    def _on_results_context(self, key: str, global_pos: QPoint) -> None:
        self._verb_menu(key).exec(global_pos)

    def _on_window_context(self, panel: WorkspacePanel, global_pos: QPoint) -> None:
        if panel.shown_key is None:
            menu = QMenu(self)
            action = menu.addAction("Atomic engineering on this frame")
            action.triggered.connect(lambda: self._on_engineer_requested(panel))
            send = menu.addAction("Send to Claude")
            send.triggered.connect(lambda: self.send_to_claude(panel))
            menu.exec(global_pos)
            return
        self._verb_menu(panel.shown_key, panel=panel).exec(global_pos)

    def _refresh_column_segment(self) -> None:
        text, role = self._column_board.summary(short=True)
        self._column_segment.set_state(text, role, tooltip=self._column_board.summary()[0])

    def _on_compute_event_for_segments(self, event: Event) -> None:
        if event.source != "compute":
            return
        self._refresh_compute_segments()
        payload = event.payload
        if event.kind == "task.imported":
            result = payload.get("result") or {}
            key = str(result.get("series_key") or "")
            loss = result.get("loss")
            text = f"Reconstruction ready: {key}" + (f" · loss {loss:.3g}" if isinstance(loss, (int, float)) else "")
            self._toast.show_message(
                text, action="Open", callback=(lambda k=key: self._show_key(k)) if key else None
            )
        elif event.kind == "task.failed" or event.kind == "task.lost":
            self._toast.show_message(
                f"Compute task {payload.get('task_id', '')} {payload.get('state', 'failed')}",
                action="Show",
                callback=lambda: self.show_sidebar("compute"),
            )
        elif event.kind == "lease.active":
            gpu = payload.get("gpu") or (payload.get("gpu_type") or "GPU").upper()
            self._toast.show_message(f"GPU held: {gpu} on {payload.get('host', '…')}", action="Compute", callback=lambda: self.show_sidebar("compute"))

    def _refresh_compute_segments(self) -> None:
        """The held GPU and the task counts, as the manager's records say now."""
        manager = self._compute
        if manager is None:
            self._gpu_segment.hide()
            self._tasks_segment.hide()
            return
        lease = manager.lease()
        if lease.state == "queued":
            eta = ""
            if lease.estimated_start is not None:
                eta = f" · est. {lease.estimated_start.astimezone():%H:%M}"
            self._gpu_segment.set_state(f"GPU: {(lease.gpu_type or '').upper()} queued{eta}", "colAttention")
        elif lease.state in ("active", "releasing"):
            left = ""
            if lease.ends_at is not None:
                minutes = max(0, int((lease.ends_at - utc_now()).total_seconds() // 60))
                left = f" · {minutes // 60} h {minutes % 60:02d} min"
            what = (lease.gpu_type or "GPU").upper()
            state = " · releasing" if lease.state == "releasing" else ""
            self._gpu_segment.set_state(f"▮ GPU: {what} held{left}{state}", "colOk")
        else:
            self._gpu_segment.set_state("GPU: none held", "colHeld")
        self._gpu_segment.show()
        records = manager.tasks()
        running = sum(1 for r in records if r.state in ("queued", "running", "staged"))
        done = sum(1 for r in records if r.state == "imported")
        failed = sum(1 for r in records if r.state in ("failed", "lost"))
        parts = [f"{running} running" if running else "", f"{done} done" if done else "", f"{failed} failed" if failed else ""]
        text = " · ".join(part for part in parts if part) or "no tasks"
        role = "colAttention" if running else ("colUnknown" if failed and not done else "statusSegment")
        self._tasks_segment.set_state(f"↻ {text}", role)
        self._tasks_segment.show()

    # -- compute ---------------------------------------------------------------

    def _fourd_keys(self) -> list[str]:
        """The session's 4D series, newest first: what a reconstruction can be asked for."""
        keys = []
        for key in reversed(self._datastore.list_keys(archival_only=True)):
            try:
                if self._datastore.file_attrs(key).get("plane") == "diffraction":
                    keys.append(key)
            except (KeyError, OSError):
                continue
        return keys

    def _on_compute_submit(self, kind: str, params: dict) -> None:
        if self._compute is None:
            self.statusBar().showMessage(self._compute_error or "no compute plane here", 8000)
            return
        try:
            record = self._compute.submit(kind, params)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"compute: {exc}", 15000)
            return
        self.statusBar().showMessage(f"compute: {record.task_id} queued as job {record.job_id}", 8000)
        self._compute_panel.refresh()

    def _on_lease_request(self, gpu_type: str, hours: float) -> None:
        if self._compute is None:
            self.statusBar().showMessage(self._compute_error or "no compute plane here", 8000)
            return
        try:
            lease = self._compute.request_lease(gpu_type=gpu_type, hours=hours)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"compute: {exc}", 15000)
            return
        when = ""
        if lease.estimated_start is not None:
            when = f", estimated start {lease.estimated_start.astimezone():%H:%M}"
        self.statusBar().showMessage(
            f"compute: {gpu_type.upper()} requested for {hours:g} h as job {lease.job_id}{when}", 8000
        )
        self._compute_panel.refresh()

    def _on_lease_release(self) -> None:
        if self._compute is None:
            return
        try:
            lease = self._compute.release_lease()
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"compute: {exc}", 15000)
            return
        self.statusBar().showMessage(f"compute: lease {lease.state}", 8000)
        self._compute_panel.refresh()

    def _on_compute_cancel(self, task_id: str) -> None:
        if self._compute is None:
            return
        try:
            self._compute.cancel(task_id)
        except AutoAcemError as exc:
            self.statusBar().showMessage(f"compute: {exc}", 15000)
        self._compute_panel.refresh()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._active_run_id is not None and not self._close_requested:
            # Closing calls microscope.close(), which disconnects the client the
            # worker thread is still holding: the recipe's next command raises,
            # the engine's restore raises with it, and the column keeps whatever
            # the run last wrote — a probe defocus, a mid-atlas stage position.
            # The engine does record that correctly, into a RunRecord whose
            # window has just been destroyed. Ask the run to stop instead.
            self._stop_run()
            self._close_requested = True
            self.statusBar().showMessage(
                "close refused: a run is in progress and has been asked to "
                "stop — close again once it lands",
                15000,
            )
            self._pending_relaunch = None
            event.ignore()
            return
        if self._active_run_id is not None and not self._confirm_force_close():
            # A stop was already asked for and the run has not landed. Refusing
            # forever is not an option: a stop is cooperative and lands only at
            # a plan step boundary, the AutoScript client sets no socket
            # timeout, and a worker killed by a BaseException never clears
            # _active_run_id at all — measured, the window became permanently
            # unclosable, so the only exit was killing the process, which skips
            # the session save AND the orderly disconnect this guard is for.
            # Make the bad outcome a choice the operator makes, with the cost
            # spelled out, instead of a trap.
            self._pending_relaunch = None
            event.ignore()
            return
        self._poll_timer.stop()
        # A tool left running would go on moving the column with no console to
        # show it or stop it: the jog is stopped with the window.
        try:
            self._tools.close()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: stopping the tools failed: {exc}")
        # Claude Code runs as a child of this window: it ends with it, and its
        # reader thread is cut loose first so a late line lands nowhere.
        try:
            self._claude_panel.shutdown()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: ending the Claude panel failed: {exc}")
        # The engineering preview drives a timer of its own; nothing else
        # stops it, and a tick after this window is destroyed paints into a
        # dock that is no longer there.
        self._engineering.shutdown()
        try:
            self._save_layout()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on a save
            _report_error(f"console: layout save failed: {exc}")
        # Hand the live sink back BEFORE anything is torn down. The sink is a
        # bound method of _live_bridge, a QObject child of this window: once
        # the window is destroyed the C++ half is gone, and an adapter still
        # holding that callable emits from a dead object the next time a frame
        # arrives. Nothing else clears it — _stop_live_view runs only on a
        # run's terminal poll, so a console closed at any other moment left
        # the adapter pointing at a corpse.
        try:
            self._stop_live_view()
        except AutoAcemError as exc:  # a dead client cannot hold a sink anyway
            _report_error(f"console: releasing the live sink failed: {exc}")
        # A force-closed console must not take an unbanked survey map with it.
        try:
            self._end_map_session()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: ending the map session failed: {exc}")
        # Every step below must run even if an earlier one raises: a relaunch
        # may be pending (switch_to_session), and super().closeEvent(event)
        # plus the relaunch block must always be reached, or the operator is
        # left with a half-torn-down window and no replacement console.
        # The compute plane's poll thread and cluster handle go first: nothing
        # is cancelled on the cluster (a task in flight finishes there and is
        # collected when the session is reopened), the manager just stops
        # looking.
        if self._compute is not None:
            try:
                self._compute.close()
            except Exception as exc:  # noqa: BLE001 — closing must never hang on this
                _report_error(f"console: closing the compute plane failed: {exc}")
        try:
            self._bridge.close()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: closing the event bridge failed: {exc}")
        try:
            self._microscope.close()
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: closing the microscope failed: {exc}")
        try:
            self._session.close()  # idempotent — safe even if already closed above
        except Exception as exc:  # noqa: BLE001 — closing must never hang on this
            _report_error(f"console: closing the session failed: {exc}")
        super().closeEvent(event)
        if self._pending_relaunch is not None:
            door, self._pending_relaunch = self._pending_relaunch, None
            try:
                self._relauncher(door)
            except Exception as exc:  # noqa: BLE001 — the last statement of a close
                # Nothing above this can still be undone, and an exception here
                # would escape into Qt's dispatch from an already torn-down
                # window. Leave _relaunched unset: switch_to_session reports the
                # failure by returning False.
                _report_error(f"console: relaunch on {door} failed: {exc}")
            else:
                self._relaunched = door  # switch_to_session reads success from this


class _ConsoleApplication(QApplication):
    """QApplication that turns a macOS document-open into a session switch."""

    file_opened = Signal(object)

    def event(self, event: QEvent) -> bool:  # Qt override
        if event.type() == QEvent.Type.FileOpen:
            path = Path(event.file())
            if path.suffix.lower() == DOOR_SUFFIX:
                self.file_opened.emit(path)
                return True
        return super().event(event)


def run_console(
    config_path: str | Path, session_path: str | Path | None = None, *, scratch: bool = False
) -> int:
    """Open the console for one site config; returns a process exit code.

    ``session_path`` is the double-click / ``--session`` route; ``scratch``
    skips the chooser (developer flow). With neither, the chooser decides.
    """
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        prepare_web_engine()
        app = _ConsoleApplication(sys.argv)
    dark = load_theme_preference()
    apply_theme(app, dark)
    try:
        config = load_config(config_path)
        door = Path(session_path) if session_path is not None else None
        if door is None and not scratch:
            from .session_chooser import choose_session

            choice = choose_session(config)
            if choice is None:
                return 0  # cancelled: no console, no unattributed data
            door = choice.path
        window = ConsoleWindow(config, session_path=door, config_path=Path(config_path))
    except AutoAcemError as exc:
        # The front door of the double-click route, where there is no terminal
        # to read: a corrupt manifest, two .acem files in one folder or an
        # offline share used to end the process with a message nobody could
        # see. The QApplication exists by now, so say it in a dialog.
        _report_error(f"error: {exc}")
        QMessageBox.critical(None, "AutoACEM", f"Cannot open the console:\n{exc}")
        return 1
    if isinstance(app, _ConsoleApplication):
        app.file_opened.connect(window.switch_to_session)
    RecentSessions(config.data.root / RECENTS_NAME).touch(window.session)
    window.showMaximized()
    return app.exec()


__all__ = ["ConsoleWindow", "run_console"]
