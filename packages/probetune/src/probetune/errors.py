"""What can end a call or a run."""

from __future__ import annotations


class ProbetuneError(RuntimeError):
    """Anything this package raises on purpose."""


class Refused(ProbetuneError):
    """A call refused before it was sent: nothing reached the corrector."""


class Stopped(ProbetuneError):
    """The operator's stop, or a stop file: no further measurement or write."""


class RunFailed(ProbetuneError):
    """A check ended the run: a wrong field, an invalid tableau, a blanker that did not close."""


__all__ = ["ProbetuneError", "Refused", "RunFailed", "Stopped"]
