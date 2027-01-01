"""The beam current follows the spot, the gun lens and the C2 aperture (DESIGN §3.45, the model
``illumination_current``), and the probe's semi-angle follows C2 (``illumination_alpha``).

**Why.** The probe current was a declared number: a spot change left it at 87.5 pA, a TEM beam
stayed at 1 nA whatever the condenser did, and a register Set changed nothing an agent could
measure. The current is what dose, counts, contamination and the screen read all follow.

**How.** A table measured on a 300 kV column (``twin_facts`` ``beam.current_pa``): the probe
current at gun lens 4, 6 and 8, spots 1 to 11, with C2 70. A gun lens between or beyond the three
is read on the log-linear segment of the two nearest (each step about -37 %). The C2 aperture
scales the current by its area against the table's 70 um.

**Relative, not absolute.** A world keeps the current it declares (``probe_current_a``, the TEM
optics' ``beam_current_a``) at the state it starts in: the table only says how the current changes
from there. So a world nobody re-tunes reads what it always did; the trial's 87.5 pA is, besides,
the table's own value at its start (spot 5, gun lens 2, C2 70: 36.1 pA x 36.1 / 14.9).

Pure functions of the facts: the twin keeps the state and asks.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .twin_facts import Facts

#: The model's name in ``twin_models``.
MODEL = "illumination_current"
#: The convergence half of the chain: the probe's semi-angle follows the C2 aperture.
ALPHA_MODEL = "illumination_alpha"
#: The gun lens's range.
GUN_LENS_RANGE = (1.0, 8.0)


@dataclass(frozen=True)
class Illumination:
    """What sets the beam's current: the spot, the gun lens, the C2 aperture's diameter (um)."""

    spot: int
    gun_lens: float
    c2_um: float


def _on_spot(table: Mapping[str, Sequence[float]], spot: int) -> list[tuple[float, float]]:
    """(gun lens, ln current) for one spot, ascending in gun lens."""
    rows = sorted((float(lens), list(row)) for lens, row in table.items())
    index = int(spot) - 1
    if not 0 <= index < len(rows[0][1]):
        raise ValueError(f"no spot {spot} in the current table (1-{len(rows[0][1])})")
    return [(lens, math.log(float(row[index]))) for lens, row in rows]


def table_current_a(facts: Facts, state: Illumination) -> float:
    """The table's current at ``state``, amperes: its value at the C2 the table was taken with,
    scaled by the aperture's area."""
    points = _on_spot(facts.value("beam.current_pa"), state.spot)
    lens = float(state.gun_lens)
    # The segment of the two nearest gun lenses, extended past the ends.
    if lens <= points[0][0]:
        (l0, v0), (l1, v1) = points[0], points[1]
    elif lens >= points[-1][0]:
        (l0, v0), (l1, v1) = points[-2], points[-1]
    else:
        (l0, v0), (l1, v1) = next(
            (a, b) for a, b in itertools.pairwise(points) if a[0] <= lens <= b[0]
        )
    pa = math.exp(v0 + (v1 - v0) * (lens - l0) / (l1 - l0))
    reference = float(facts.value("beam.current_c2_um"))
    return pa * 1e-12 * (float(state.c2_um) / reference) ** 2


def factor(facts: Facts, now: Illumination, anchor: Illumination) -> float:
    """How the current at ``now`` compares with the current at ``anchor``."""
    return table_current_a(facts, now) / table_current_a(facts, anchor)


def alpha_rad(declared_rad: float, c2_um: float, start_c2_um: float) -> float:
    """The probe's semi-angle with C2 ``c2_um`` in, for a world that declares ``declared_rad``
    at the C2 it starts with: in proportion to the aperture's diameter, as the C2 aperture is
    what limits the cone (30 mrad with C2 70 is 21.43 with C2 50)."""
    return float(declared_rad) * float(c2_um) / float(start_c2_um)


def aperture_um(name: str | None, names: Sequence[str]) -> float:
    """An aperture's diameter in um from its name; with none in, the largest the mechanism holds
    (a stand-in for what an open condenser passes)."""
    if name is not None:
        return float(name)
    return max(float(n) for n in names)


__all__ = [
    "ALPHA_MODEL",
    "GUN_LENS_RANGE",
    "MODEL",
    "Illumination",
    "alpha_rad",
    "aperture_um",
    "factor",
    "table_current_a",
]
