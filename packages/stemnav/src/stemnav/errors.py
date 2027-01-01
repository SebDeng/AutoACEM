"""What can end a run."""

from __future__ import annotations


class StemnavError(RuntimeError):
    """Anything this package raises on purpose."""


class Refused(StemnavError):
    """Refused before anything was sent: no frame, no move."""


class Stopped(StemnavError):
    """The stop: nothing more moves and no further frame is taken."""


class RunFailed(StemnavError):
    """A check ended the run: a frame that does not register, a move that made it worse, a blanker that did
    not close."""


__all__ = ["Refused", "RunFailed", "StemnavError", "Stopped"]
