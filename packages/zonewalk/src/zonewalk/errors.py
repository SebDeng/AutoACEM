"""What can end a call or a run."""

from __future__ import annotations


class ZonewalkError(RuntimeError):
    """Anything this package raises on purpose."""


class Refused(ZonewalkError):
    """Refused before it went out: nothing was sent, and no dose came of it."""


class Stopped(ZonewalkError):
    """A stop: the stop file, or Ctrl-C. Nothing further is sent."""


class RunFailed(ZonewalkError):
    """A check ended the run: a blanker that did not close, a frame that does not register."""


class NoPattern(ZonewalkError):
    """A frame with no disc to read: no beam, or no camera."""


__all__ = ["NoPattern", "Refused", "RunFailed", "Stopped", "ZonewalkError"]
