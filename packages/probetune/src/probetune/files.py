"""Reading and replacing a file that someone else may have open.

On Windows a file cannot be replaced while another handle has it open, and cannot be read while it is
being replaced: a window reading the ledger, a second process, or a virus scanner is enough to make
``Path.replace`` raise ``PermissionError``. Microscope PCs run Windows, and a ledger entry that
could not be settled must not end a tune. So both wait a little before they give up.
"""

from __future__ import annotations

import time
from pathlib import Path

_TRIES = 50
_WAIT_S = 0.1


def replace_file(source: Path, target: Path) -> None:
    """Move ``source`` over ``target``, waiting out a brief hold on either."""
    for attempt in range(_TRIES):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == _TRIES - 1:
                raise
            time.sleep(_WAIT_S)


def read_text(path: Path) -> str:
    """A UTF-8 file's text, waiting out a replace in progress."""
    for attempt in range(_TRIES):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if attempt == _TRIES - 1:
                raise
            time.sleep(_WAIT_S)
    raise AssertionError("unreachable")


__all__ = ["read_text", "replace_file"]
