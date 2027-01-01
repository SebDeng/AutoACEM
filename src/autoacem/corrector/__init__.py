"""The probe corrector, driven through CEOS's own gateway (DESIGN §3.31).

``adapters.ceos_rpc`` is the wire and ``getInfo``. This package is the layer
that may measure and write, behind a ladder of permissions (``corrector.policy``) and
a ledger of every write: ``client`` is the corrector, ``fake`` a stand-in
gateway for the twin and the tests, ``cli`` the ``autoacem corrector`` command.
"""

from .client import (
    LOW_ORDER,
    WRITABLE,
    Corrector,
    CorrectorRefused,
    Ledger,
    Measurement,
    parse_coefficients,
)

__all__ = [
    "LOW_ORDER",
    "WRITABLE",
    "Corrector",
    "CorrectorRefused",
    "Ledger",
    "Measurement",
    "parse_coefficients",
]
