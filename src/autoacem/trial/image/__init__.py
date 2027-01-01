"""The trial's image chain (DESIGN §3.34): from an on-zone field to a judged stack.

* ``scores``: the measures of one frame (the low orders, the high orders, the columns' shape);
* ``search``: the focus search, as a plan the driver runs;
* ``judge``: the stack aligned and judged, offline;
* ``step``: ``autoacem trial image-field``.
"""

from __future__ import annotations

from .judge import fft_resolution
from .scores import column_shape, hi_score, lattice_score
from .search import ImageRun, NoFocus, image_plan
from .step import image_field

__all__ = [
    "ImageRun",
    "NoFocus",
    "column_shape",
    "fft_resolution",
    "hi_score",
    "image_field",
    "image_plan",
    "lattice_score",
]
