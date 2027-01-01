"""Wave-optical STEM kernel: potentials, multislice, S-matrix, detectors.

Unit contract (differs from the rest of AutoACEM on purpose): inside this
package **lengths are ångström** (``_a`` suffixes), projected potentials
V·Å, angles radians, high tension volts. The twin converts SI to Å exactly
once, at its boundary. Arrays are ``(..., ny, nx)`` with rows = y and
columns = x, matching the twin's image orientation; every function takes an
``xp`` handle (numpy by default) so a CuPy array module can be substituted
for GPU work without touching the code.

MIT, numpy only. abTEM is never imported here; it is a validation oracle in
``packages/optics/tests/validation`` under the optional ``oracle`` extra.
"""

from __future__ import annotations

__all__ = [
    "bloch",
    "cache",
    "cif",
    "coherence",
    "columns",
    "detectors",
    "grid",
    "kikuchi",
    "lobato",
    "multislice",
    "potential",
    "probe",
    "rocking",
    "scan",
    "smatrix",
    "structure",
    "symmetry",
    "tables",
    "units",
]
