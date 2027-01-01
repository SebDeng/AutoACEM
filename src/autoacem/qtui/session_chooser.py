"""Choosing the work session a console opens on.

The dialog the console shows when it is launched without a ``.acem`` path:
recent sessions, a new one, an existing one, or scratch. Every route ends in
the same thing — a door path (or none, for scratch) — so the window never
learns how it was chosen. The methods the buttons call are public and take
plain values, so tests drive the dialog without native file pickers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import SiteConfig
from ..errors import AutoAcemError
from ..session import DOOR_SUFFIX, RECENTS_NAME, RecentSession, RecentSessions, Session, door_stem


class NewSessionValues(NamedTuple):
    name: str
    operator: str
    sample: str
    notes: str
    location: Path  # the parent folder; the session folder is created inside it


class SessionChoice(NamedTuple):
    kind: Literal["open", "scratch"]
    path: Path | None  # the door for "open", None for scratch


def create_session_from_values(values: NewSessionValues, *, site: str) -> Path:
    """Create ``<location>/<name>/`` with its door and return the door path."""
    folder = Path(values.location) / door_stem(values.name)
    session = Session.create(
        folder,
        name=values.name,
        operator=values.operator,
        sample=values.sample,
        notes=values.notes,
        site=site,
    )
    session.close()
    assert session.door is not None
    return session.door


class NewSessionDialog(QDialog):
    """Name, operator, sample, notes, and where the session folder goes."""

    def __init__(self, *, site: str, default_location: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New session")
        self._site = site
        self.name_edit = QLineEdit()
        self.operator_edit = QLineEdit()
        self.sample_edit = QLineEdit()
        self.notes_edit = QLineEdit()
        self.location_edit = QLineEdit(str(default_location))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        location_row = QHBoxLayout()
        location_row.addWidget(self.location_edit, 1)
        location_row.addWidget(browse)
        form = QFormLayout()
        form.addRow("Name", self.name_edit)
        form.addRow("Operator", self.operator_edit)
        form.addRow("Sample", self.sample_edit)
        form.addRow("Notes", self.notes_edit)
        form.addRow("Create in", location_row)
        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error_label)
        layout.addWidget(buttons)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Where to create the session", self.location_edit.text()
        )
        if chosen:
            self.location_edit.setText(chosen)

    def values(self) -> NewSessionValues:
        return NewSessionValues(
            name=self.name_edit.text(),
            operator=self.operator_edit.text(),
            sample=self.sample_edit.text(),
            notes=self.notes_edit.text(),
            location=Path(self.location_edit.text()).expanduser(),
        )


class SessionChooser(QDialog):
    """Recent / New… / Open… / Scratch. ``choice`` is None until a route completes."""

    def __init__(
        self,
        recents: list[RecentSession],
        *,
        site: str,
        default_location: Path,
        recents_store: RecentSessions | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("AutoACEM — choose a session")
        self._site = site
        self._default_location = Path(default_location)
        self._recents = list(recents)
        # Given, the list prunes itself: a row whose door is gone is dropped
        # the moment the operator finds out, so it is not offered again.
        self._recents_store = recents_store
        self.choice: SessionChoice | None = None

        self.recent_list = QListWidget()
        for entry in self._recents:
            item = QListWidgetItem(f"{entry.name} — {entry.operator}\n{entry.door}")
            if not entry.door.is_file():
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip("This session's .acem file is no longer where it was")
            self.recent_list.addItem(item)
        self.recent_list.itemDoubleClicked.connect(
            lambda _item: self.choose_recent(self.recent_list.currentRow())
        )

        open_recent = QPushButton("Open selected")
        open_recent.clicked.connect(lambda: self.choose_recent(self.recent_list.currentRow()))
        new_button = QPushButton("New session…")
        new_button.clicked.connect(self._on_new)
        open_button = QPushButton("Open…")
        open_button.clicked.connect(self._on_open)
        scratch_button = QPushButton("Scratch")
        scratch_button.setToolTip("No session: write to the site data root, unattributed")
        scratch_button.clicked.connect(self.choose_scratch)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)

        buttons = QHBoxLayout()
        for button in (new_button, open_button, open_recent):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(scratch_button)
        buttons.addWidget(cancel_button)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Recent sessions"))
        layout.addWidget(self.recent_list, 1)
        layout.addWidget(self.error_label)
        layout.addLayout(buttons)
        self.resize(640, 420)

    # -- routes (public so tests can drive them without native dialogs) -----

    def choose_recent(self, row: int) -> None:
        if row < 0 or row >= len(self._recents):
            return
        item = self.recent_list.item(row)
        if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.error_label.setText(
                "That session's .acem file is gone; open it from where it is now."
            )
            if self._recents_store is not None:
                self._recents_store.forget(self._recents[row].door)
            return
        self._finish(SessionChoice("open", self._recents[row].door.resolve()))

    def choose_open(self, path: Path) -> None:
        try:
            door = Session.resolve(path)
        except AutoAcemError as exc:
            self.error_label.setText(str(exc))
            return
        self._finish(SessionChoice("open", door))

    def choose_scratch(self) -> None:
        self._finish(SessionChoice("scratch", None))

    def choose_new(self, values: NewSessionValues) -> None:
        try:
            door = create_session_from_values(values, site=self._site)
        except AutoAcemError as exc:
            self.error_label.setText(str(exc))
            return
        self._finish(SessionChoice("open", door))

    # -- native dialogs -------------------------------------------------------

    def _on_new(self) -> None:
        dialog = NewSessionDialog(
            site=self._site, default_location=self._default_location, parent=self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.choose_new(dialog.values())

    def _on_open(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open session", str(self._default_location), f"AutoACEM session (*{DOOR_SUFFIX})"
        )
        if path:
            self.choose_open(Path(path))

    def _finish(self, choice: SessionChoice) -> None:
        self.choice = choice
        self.accept()


def choose_session(config: SiteConfig, parent: QWidget | None = None) -> SessionChoice | None:
    """Run the chooser modally; ``None`` means the operator cancelled."""
    store = RecentSessions(config.data.root / RECENTS_NAME)
    chooser = SessionChooser(
        store.load(),
        site=config.name,
        default_location=Path.home(),
        recents_store=store,
        parent=parent,
    )
    if chooser.exec() != QDialog.DialogCode.Accepted:
        return None
    return chooser.choice


__all__ = [
    "NewSessionDialog",
    "NewSessionValues",
    "SessionChoice",
    "SessionChooser",
    "choose_session",
    "create_session_from_values",
]
