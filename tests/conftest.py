"""Shared test bootstrap.

The offscreen Qt platform is pinned before any Qt import so the suite runs
headless everywhere (CI, remote shells, a Windows PC).

Importing ``autoacem.qtui`` here runs its Windows ICU preload before the
pytest-qt plugin probes ``PySide6.QtCore`` at configure time — on conda-based
interpreters a stale ``icuuc.dll`` in the conda DLL directory otherwise
shadows System32's and Qt fails to import (WinError 127). A no-op elsewhere.
"""

import argparse
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import autoacem.qtui  # noqa: F401
from autoacem.qtui.terminal_view import prepare_web_engine

# QtWebEngine wants shared GL contexts set before pytest-qt builds the
# QApplication; the Claude panel tests draw real terminals.
prepare_web_engine()
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")


@pytest.fixture(autouse=True, scope="session")
def _isolated_qsettings(tmp_path_factory: pytest.TempPathFactory):
    """Every console preference store in the suite reads and writes a temporary ini.

    This holds only for stores opened through ``qtui.theme.console_settings``,
    which passes ``QSettings.defaultFormat()`` explicitly: the two-argument
    ``QSettings(org, app)`` always opens the NATIVE store and ignores the
    default set here, so a test that used it would write the operator's real
    preferences (``test_console_settings_are_isolated``).

    The console keeps operator preferences (theme, tiles, the folded column
    board, the sidebar panel) in QSettings, and a test that toggles one
    must not change what the operator sees at the next launch.
    """
    from PySide6.QtCore import QSettings

    root = tmp_path_factory.mktemp("qsettings")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root))
    yield


def _golden_reason(value: str) -> str:
    """Refuse a blank reason at the command line, where a missing one is refused.

    ``--update-golden ""`` and ``--update-golden`` are the same mistake — a
    re-recording nobody has justified — so they get the same answer, before
    any route runs.
    """
    reason = value.strip()
    if not reason:
        raise argparse.ArgumentTypeError(
            "--update-golden takes the reason for re-recording as its value; "
            'say why the frames moved, e.g. --update-golden "the crater blur is now a '
            'measured FWHM"'
        )
    return reason


def pytest_addoption(parser: pytest.Parser) -> None:
    """``--update-golden "<reason>"`` rewrites tests/data/twin_golden.json.

    The hashes it holds are the twin's contract with itself: seven scan routes
    whose bytes must not move unless moving them is the deliberate point of a
    commit. The flag therefore takes the reason as its value, records it in
    the file beside the date, and the test fails afterwards on purpose, so a
    run with the flag left on can never be mistaken for a green one.
    """
    parser.addoption(
        "--update-golden",
        action="store",
        default=None,
        metavar="REASON",
        type=_golden_reason,
        help="rewrite tests/data/twin_golden.json from this run, recording REASON in it",
    )
