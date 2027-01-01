"""What can end a run."""

from __future__ import annotations


class StemfocusError(RuntimeError):
    """Anything this package raises on purpose."""


class Refused(StemfocusError):
    """A run or a write refused before it went out."""


class Stopped(StemfocusError):
    """The stop: nothing more moves and no further frame is taken."""


class RunFailed(StemfocusError):
    """A check ended the run: no focus in reach, a blanker that did not close, a write not taken."""


__all__ = ["Refused", "RunFailed", "StemfocusError", "Stopped"]
