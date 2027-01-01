"""What the tool raises when it cannot answer."""


class NoFit(RuntimeError):
    """The scan does not hold a measurement: too few patches could be followed."""
