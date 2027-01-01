"""The one error the command line turns into exit status 2."""


class NoResult(RuntimeError):
    """The data cannot give what was asked; the message says why."""
