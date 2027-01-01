"""Optics physics for the digital twin and the research plane.

Pure-numpy, instrument-agnostic electron-optics building blocks. Everything
here is implemented from the standard textbook formulas (CEOS/Krivanek
low-order aberration series, relativistic electron wavelength) and carries
no site constants — see ``aberrations`` for the exact conventions.
"""

from __future__ import annotations

from . import wave
from .aberrations import (
    CONTROL_NAMES,
    Aberrations,
    chi,
    probe_psf,
    rotate_aberrations,
    wavelength_m,
)

__all__ = [
    "CONTROL_NAMES",
    "Aberrations",
    "chi",
    "probe_psf",
    "rotate_aberrations",
    "wave",
    "wavelength_m",
]
