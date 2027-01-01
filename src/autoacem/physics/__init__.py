"""Compatibility alias for the standalone :mod:`autoacem_optics` package.

Every historical ``autoacem.physics`` module name is registered as an alias
of its canonical ``autoacem_optics`` module. This preserves module identity
for monkeypatching and unpickling; this package deliberately contains no
second implementation of the optics code.
"""

from __future__ import annotations

import importlib
import sys

_CANONICAL_PACKAGE = "autoacem_optics"
_SUBMODULES = (
    "aberrations",
    "hashing",
    "gold_film",
    "film_reference",
    "film_synthesis",
    "physical_probe",
    "wave",
    "wave.cache",
    "wave.coherence",
    "wave.detectors",
    "wave.grid",
    "wave.lobato",
    "wave.multislice",
    "wave.phonons",
    "wave.potential",
    "wave.probe",
    "wave.scan",
    "wave.smatrix",
    "wave.structure",
    "wave.units",
)

_canonical = importlib.import_module(_CANONICAL_PACKAGE)
for _suffix in _SUBMODULES:
    sys.modules[f"{__name__}.{_suffix}"] = importlib.import_module(
        f"{_CANONICAL_PACKAGE}.{_suffix}"
    )

sys.modules[__name__] = _canonical
