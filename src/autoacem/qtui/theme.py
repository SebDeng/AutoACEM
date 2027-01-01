"""Dual theme for the console — light is primary, dark is the second theme.

Light: #f5f5f5 ground, white panels.
Dark: #1e1e1e/#2b2b2b/#353535 with #505050 lines. Two accents only:
blue #2a82da (selection/interaction) and teal #0d7377 (active state).
Every custom widget implements ``set_theme(dark: bool)``; pyqtgraph
backgrounds/axes switch alongside.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyqtgraph as pg
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

SETTINGS_ORG = "AutoACEM"
SETTINGS_APP = "Console"
_THEME_KEY = "theme"  # "light" | "dark"


def console_settings() -> QSettings:
    """The console's preference store — the ONE way this package opens it.

    The format is passed explicitly, as ``QSettings.defaultFormat()``, because
    the two-argument ``QSettings(org, app)`` always uses the NATIVE format and
    ignores ``setDefaultFormat`` (Qt documents this). In production the
    default IS native, so nothing changes; under the test suite conftest sets
    the default to an ini in a temporary directory, and only a store opened
    this way follows it. With the two-argument way a test run would read and
    write the operator's real preferences.
    """
    return QSettings(
        QSettings.defaultFormat(), QSettings.Scope.UserScope, SETTINGS_ORG, SETTINGS_APP
    )


@dataclass(frozen=True)
class Palette:
    ground: str
    panel: str
    panel_2: str
    line: str
    text: str
    dim: str
    accent: str
    active: str
    ok: str
    busy: str
    bad: str
    viewport: str  # micrograph surround follows the theme (white in light)
    viewport_fg: str  # scale bars / overlays drawn on the viewport
    overlay: str  # a translucent card over a viewport (the frame's metadata)


LIGHT = Palette(
    ground="#f5f5f5",
    panel="#ffffff",
    panel_2="#ececec",
    line="#c9c9c9",
    text="#222222",
    dim="#777777",
    accent="#2a82da",
    active="#0d7377",
    ok="#1e8a4a",
    busy="#b57614",
    bad="#c23f33",
    viewport="#ffffff",
    viewport_fg="#333333",
    overlay="rgba(255, 255, 255, 235)",
)

DARK = Palette(
    ground="#1e1e1e",
    panel="#2b2b2b",
    panel_2="#353535",
    line="#505050",
    text="#dddddd",
    dim="#9a9a9a",
    accent="#2a82da",
    active="#14a085",
    ok="#3fae6d",
    busy="#cf963a",
    bad="#d9695e",
    viewport="#101315",
    viewport_fg="#ffffff",
    overlay="rgba(43, 43, 43, 235)",
)


def palette(dark: bool) -> Palette:
    return DARK if dark else LIGHT


def _qss(p: Palette) -> str:
    return f"""
QMainWindow, QDialog {{ background: {p.ground}; }}
QWidget {{ color: {p.text}; font-size: 9pt; }}
QDockWidget::title {{
    background: {p.panel_2};
    padding: 4px 8px;
    border: 1px solid {p.line};
}}
QGroupBox {{
    background: {p.panel};
    border: 1px solid {p.line};
    border-radius: 4px;
    margin-top: 1.1em;
    padding: 6px;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {p.dim}; }}
QPushButton {{
    background: {p.panel_2};
    border: 1px solid {p.line};
    border-radius: 3px;
    padding: 4px 14px;
}}
QPushButton:hover {{ border-color: {p.accent}; }}
QPushButton:disabled {{ color: {p.dim}; }}
QPushButton#runButton {{
    background: {p.accent};
    color: white;
    font-weight: 600;
    padding: 6px 22px;
}}
QPushButton#runButton:disabled {{ background: {p.line}; color: {p.dim}; }}
QPushButton#stopButton {{
    background: {p.panel};
    color: {p.bad};
    border: 1px solid {p.bad};
    font-weight: 600;
    padding: 6px 22px;
    border-radius: 3px;
}}
QPushButton#stopButton:disabled {{ background: {p.panel}; color: {p.dim}; border-color: {p.line}; }}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
    background: {p.panel};
    border: 1px solid {p.line};
    border-radius: 3px;
    padding: 2px 6px;
}}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{
    border-color: {p.accent};
}}
QListWidget, QTreeWidget, QPlainTextEdit {{
    background: {p.panel};
    border: 1px solid {p.line};
    border-radius: 3px;
}}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: {p.accent};
    color: white;
}}
QTabBar::tab {{
    background: {p.panel_2};
    color: {p.dim};
    border: 1px solid {p.line};
    border-top: none;
    border-bottom-left-radius: 3px;
    border-bottom-right-radius: 3px;
    padding: 3px 14px;
    margin-right: 1px;
}}
QTabBar::tab:selected {{ background: {p.panel}; color: {p.text}; font-weight: 600; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QToolBar {{ background: {p.panel}; border-bottom: 1px solid {p.line}; spacing: 6px; }}
QToolBar#navigationToolbar {{ padding: 7px 8px; spacing: 10px; }}
QToolBar#navigationToolbar QToolButton {{
    background: {p.panel}; border: 1px solid {p.line}; border-radius: 6px;
    padding: 7px 12px;
}}
QToolBar#navigationToolbar QToolButton:hover {{
    background: {p.panel_2}; border-color: {p.accent};
}}
QLabel#navigationBrand {{ color: {p.active}; font-weight: 700; padding: 0 12px 0 4px; }}
QLabel#workflowTitle {{ font-size: 15pt; font-weight: 600; }}
QLabel#navigationTitle {{ font-size: 21pt; font-weight: 600; }}
QDialog#commandPalette {{ background: {p.panel}; }}
QListWidget#navigationCategories, QListWidget#navigationResults {{ border: none; }}
QListWidget#navigationCategories::item {{ border-radius: 5px; padding: 0 9px; }}
QListWidget#navigationCategories::item:selected {{ background: {p.panel_2}; color: {p.text}; }}
QDialog#commandPalette QScrollBar:vertical {{
    background: {p.panel}; width: 8px; margin: 0;
}}
QDialog#commandPalette QScrollBar::handle:vertical {{
    background: {p.line}; min-height: 32px; border-radius: 4px;
}}
QDialog#commandPalette QScrollBar::add-line:vertical,
QDialog#commandPalette QScrollBar::sub-line:vertical {{ height: 0; }}
QDialog#commandPalette QScrollBar::add-page:vertical,
QDialog#commandPalette QScrollBar::sub-page:vertical {{ background: none; }}
QScrollArea#workflowScroll, QScrollArea#workflowScroll > QWidget > QWidget {{
    background: {p.ground};
}}
/* A tool's pane (DESIGN §3.25): its scroll viewport would otherwise keep the
   OS palette, light under dark text. */
QFrame#toolPane, QScrollArea#toolScroll, QScrollArea#toolScroll > QWidget > QWidget {{
    background: {p.ground};
}}
QFrame#toolRow {{ background: {p.panel}; border: 1px solid {p.line}; border-radius: 4px; }}
QPushButton#navigationOpen {{
    background: {p.accent}; color: white; border: none; padding: 8px 16px; border-radius: 5px;
}}
QPushButton#navigationOpen:disabled {{ background: {p.line}; color: {p.dim}; }}
QStatusBar {{ background: {p.panel}; border-top: 1px solid {p.line}; }}
QLabel#dimLabel {{ color: {p.dim}; }}
/* An error the operator has to act on, not a caption: the session chooser's
   messages read as help text while they wore the dim style. */
QLabel#errorLabel {{ color: {p.bad}; }}
/* A refusal the run would make, shown before it is made: the toolpath
   preview's reach and budget warnings read as advice, in the same red. */
QLabel#warnLabel {{ color: {p.bad}; }}
QLabel#lampReady {{ color: {p.ok}; font-weight: 600; }}
QLabel#lampBusy {{ color: {p.busy}; font-weight: 600; }}
QLabel#lampFault {{ color: {p.bad}; font-weight: 600; }}
/* Column-board indicator states. Separate from the three lamps above, which
   mean RUN state and live in the status bar; these mean COLUMN state. There is
   deliberately no "bad" among them -- see autoacem.status.State. */
QLabel#colOk {{ color: {p.ok}; font-weight: 600; }}
QLabel#colAttention {{ color: {p.busy}; font-weight: 600; }}
QLabel#colUnknown {{ color: {p.dim}; font-weight: 600; }}
QLabel#colAbsent {{ color: {p.dim}; }}
QLabel#colHeld {{ color: {p.dim}; font-style: italic; }}
QLabel#statusSegment {{ color: {p.text}; padding: 0 8px; border-right: 1px solid {p.line}; }}
QStatusBar QLabel#colOk, QStatusBar QLabel#colAttention, QStatusBar QLabel#colUnknown, QStatusBar QLabel#colHeld {{ padding: 0 8px; border-right: 1px solid {p.line}; }}
QWidget#logStrip {{ background: {p.panel}; border-top: 1px solid {p.line}; }}
QLabel#logBadge {{ color: white; background: {p.busy}; border-radius: 8px; padding: 0 6px; font-weight: 600; }}
QWidget#columnHeader {{ background: {p.panel}; border-bottom: 1px solid {p.line}; }}
QFrame#metadataOverlay {{ background: {p.overlay}; border: 1px solid {p.line}; border-radius: 6px; }}
QToolBar#activityBar {{ background: {p.panel_2}; border-right: 1px solid {p.line}; padding: 4px 0; spacing: 2px; }}
QToolBar#activityBar QToolButton {{ width: 36px; height: 36px; margin: 2px 4px; border-radius: 6px; border: none; }}
QToolBar#activityBar QToolButton:hover {{ background: {p.panel}; }}
QToolBar#activityBar QToolButton:checked {{ background: {p.panel}; border-left: 3px solid {p.active}; }}
QFrame#toast {{ background: {p.panel}; border: 1px solid {p.line}; border-left: 4px solid {p.active}; border-radius: 6px; }}
"""


def load_theme_preference() -> bool:
    """True = dark. Light is the primary theme."""
    return console_settings().value(_THEME_KEY, "light") == "dark"


def save_theme_preference(dark: bool) -> None:
    console_settings().setValue(_THEME_KEY, "dark" if dark else "light")


def apply_theme(app: QApplication, dark: bool) -> None:
    """Apply the app-wide stylesheet and pyqtgraph defaults for one theme.

    ``setStyleSheet`` on the QApplication restyles EVERY widget the process
    owns, so it is skipped when the sheet is already the one we would set.
    That is not a micro-optimisation: every ConsoleWindow applies its theme
    while building, and an application-wide restyle walks widgets belonging to
    windows that are closed but whose deleteLater has not been processed. One
    console is fine; a test session that opens a dozen eventually restyles a
    widget whose C++ half is going away, and the process takes SIGSEGV
    somewhere else entirely.
    """
    p = palette(dark)
    sheet = _qss(p)
    if app.styleSheet() != sheet:
        app.setStyleSheet(sheet)
    pg.setConfigOptions(
        background=p.viewport,
        foreground=p.dim,
        antialias=False,  # speed over smoothing for live imaging
        useOpenGL=False,  # OpenGL can misrender here; stay on raster
    )


__all__ = [
    "DARK",
    "LIGHT",
    "Palette",
    "apply_theme",
    "load_theme_preference",
    "palette",
    "save_theme_preference",
]
