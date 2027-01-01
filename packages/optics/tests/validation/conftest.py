"""The validation suite runs only with the core's ``oracle`` extra installed.

The gate itself is ``pytest.importorskip`` at the top of each test module rather
than here: pytest loads the conftest of an explicit validation directory
while parsing the command line, and a ``Skipped`` raised at that point escapes as
an error instead of being reported as a skip. What this file does is keep a
validation run's output down to its assertions — abTEM draws a tqdm task bar on
every ``compute()``, and ASE 3.29 trips one numpy 2.5 deprecation per ``Atoms``
it builds.
"""

from __future__ import annotations

import pytest

#: ase/atoms.py assigns to ``ndarray.shape``, deprecated in numpy 2.5. Nothing
#: this repository can fix, and it says nothing about the kernel under test.
_ASE_NUMPY_SHAPE_WARNING = (
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning:ase.atoms"
)

try:
    import abtem
except ImportError:  # then every module in this directory skips itself
    pass
else:
    abtem.config.set({"diagnostics.progress_bar": False})


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("filterwarnings", _ASE_NUMPY_SHAPE_WARNING)
