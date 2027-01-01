"""The window. Optional: it needs the ``gui`` extra, and nothing else in the package needs Qt."""

from __future__ import annotations

from typing import Any

from ..errors import ProbetuneError


def launch(args: Any) -> int:
    """Open the window from the command line's arguments."""
    try:
        import pyqtgraph  # noqa: F401
        import PySide6  # noqa: F401
    except ImportError as exc:
        raise ProbetuneError("the window needs the gui extra: pip install 'probetune[gui]'") from exc
    from .window import run_window

    return run_window(args)


__all__ = ["launch"]
