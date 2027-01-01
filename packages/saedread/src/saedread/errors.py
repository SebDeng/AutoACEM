"""What the tool raises when it cannot answer."""


class NoReading(RuntimeError):
    """The pattern does not hold what was asked for: no beam, too few spots, no net."""
