"""A spot change moves the probe's focus and astigmatism (DESIGN §3.48, the model
``spot_aberrations``).

**Why.** A spot change breaks the probe's tune: it moves the aberrations as well as the current
(DESIGN §3.45). That is why a good method keeps the spot fixed (tune at gun lens 1, raise the gun
lens for imaging, DESIGN §3.47). Without this model, skipping that would cost nothing on the twin.

**How.** The spot is the C1 lens's setting. Each spot has the probe's C1 and A1 of its own,
relative to the spot the world declares (``spot_size_index``, the spot its alignment holds at):

* **C1** moves by a slope per spot step, drawn per world over ``spot.c1_shift_nm_per_step``, a
  measured span;
* **A1**: each spot's own, drawn per world in a disc of radius ``spot.a1_scatter_nm``, so a
  change moves A1 by the difference of two. A stand-in of the right size.

Going back to the spot restores the probe: no hysteresis. The gun lens moves nothing here: on a
column it barely moves the focus.

Pure functions of a :class:`SpotOptics`: the twin keeps it and asks.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .twin_facts import Facts

#: The model's name in ``twin_models``.
MODEL = "spot_aberrations"
#: The fact a preset needs for the model to run (a test's preset may have none).
NEEDS = "spot.c1_shift_nm_per_step"
#: The spots the column has: 1 to 11, as in the current table.
SPOTS = 11


@dataclass(frozen=True)
class SpotOptics:
    """This world's spot optics: C1's move per spot step and each spot's own A1, metres."""

    c1_m_per_step: float
    #: Spot ``s``'s own A1 at index ``s - 1``.
    a1_m: tuple[complex, ...]


def draw(facts: Facts, seed: int) -> SpotOptics:
    """This world's spot optics, from its seed on a stream of their own (DESIGN §3.44)."""
    rng = np.random.default_rng([int(seed) % 2**63, zlib.crc32(b"spot/optics")])
    slope_nm = rng.uniform(*facts.value("spot.c1_shift_nm_per_step"))
    radius_m = float(facts.value("spot.a1_scatter_nm")) * 1e-9
    # Uniform over the disc: the radius by the square root of a uniform draw.
    r = radius_m * np.sqrt(rng.uniform(0.0, 1.0, SPOTS))
    phi = rng.uniform(0.0, 2.0 * math.pi, SPOTS)
    return SpotOptics(
        c1_m_per_step=float(slope_nm) * 1e-9,
        a1_m=tuple(complex(rr * math.cos(p), rr * math.sin(p)) for rr, p in zip(r, phi)),
    )


def shift(optics: SpotOptics, spot: int, anchor: int) -> tuple[float, complex]:
    """What spot ``spot`` adds to the probe against spot ``anchor``: C1 (m) and A1 (m)."""
    for s in (spot, anchor):
        if not 1 <= int(s) <= len(optics.a1_m):
            raise ValueError(f"no spot {s}; spots run 1-{len(optics.a1_m)}")
    c1 = optics.c1_m_per_step * (int(spot) - int(anchor))
    a1 = optics.a1_m[int(spot) - 1] - optics.a1_m[int(anchor) - 1]
    return c1, a1
