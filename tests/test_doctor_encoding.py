"""doctor has to survive the machine it is diagnosing.

Both regressions here are Windows-and-localized-Windows only, which is exactly
why tests elsewhere miss them: CI is Linux with a UTF-8 stdout and can
never reproduce either one.
"""

from __future__ import annotations

import io
import subprocess
import sys

import pytest

from autoacem.cli import _printable, _report, _run_check

#: What a localized Windows returns for an error, and what the Qt check's
#: failure detail therefore contains there.
_LOCALIZED_ERROR = "DLL load failed while importing QtCore: 지정된 프로시저를 찾을 수 없습니다."


def test_report_survives_text_the_console_cannot_encode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cp1252 stdout used to turn a clean FAIL into an opaque internal error
    and lose every check after it."""
    monkeypatch.setattr(
        sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    )
    _report(False, "import PySide6 (Qt console)", f"ImportError: {_LOCALIZED_ERROR}")
    sys.stdout.flush()
    written = sys.stdout.buffer.getvalue().decode("cp1252")  # type: ignore[attr-defined]
    assert "[FAIL]" in written
    assert "import PySide6" in written
    assert "DLL load failed" in written  # the useful half survives


def test_a_check_that_fails_in_another_language_does_not_abort_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    )

    def localized_failure() -> str:
        raise ImportError(_LOCALIZED_ERROR)

    assert _run_check("import PySide6 (Qt console)", localized_failure) is False


def test_printable_is_a_no_op_when_the_console_can_encode() -> None:
    assert _printable("Qt 6.11.1 — fine") == "Qt 6.11.1 — fine"


def test_qt_check_uses_the_import_path_the_console_uses() -> None:
    """doctor must test the product's import path, in a clean interpreter.

    A bare ``from PySide6 import QtCore`` fails on a conda-based interpreter
    where the console opens perfectly, because ``autoacem.qtui`` preloads the
    System32 ICU first — so doctor imports through ``autoacem.qtui``, and the
    ORDER of those two imports is load-bearing.

    This runs in a subprocess on purpose. Calling ``_check_qt()`` in-process
    proves nothing: ``tests/conftest.py`` imports ``autoacem.qtui`` before
    pytest-qt touches Qt, so the preload has already happened and a wrongly
    ordered check passes anyway. An isort reordering of this very
    function would go unseen.
    """
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from autoacem.cli import _check_qt; print(_check_qt())",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.startswith("Qt "), probe.stdout
    assert "base interpreter" in probe.stdout
