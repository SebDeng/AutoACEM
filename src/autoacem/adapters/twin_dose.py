"""One account of where the beam has been: every scan, look, park and TEM exposure.

A trial spends dose at each step, and what a step may spend depends on what the place has had.
The twin kept three ledgers for three purposes (parks for sputtering, scans for contamination
when imaging is set to dose, TEM exposures for their own tally), each in its own units and none
in the units a budget is written in. This is the one a budget reads: each event with the
electrons it delivered, where on the specimen, and over what.

The arithmetic is zonewalk's (``zonewalk.dose``): electrons are current times seconds over the
charge; a scan spreads them over the rectangle it swept, and a probe at rest over the small disc
it burns (``resting_probe_diameter_m``, 2 nm there). ``e_per_a2`` is one event's; ``dose_at`` adds
every event that covers a place.

**What it does not hold.** Time between two commands is not on the twin's clock, so a beam left
open between them is not booked: only what an exposure, a scan or a park's dwell took. And the
account only counts. Nothing here damages the specimen; the sputtering and contamination
models stay with their own ledgers.

**Which dose damages** (DESIGN §3.38, "One switch for imaging damage"). The account books every
dose. Whether a dose also damages is one rule, ``damages``, which every damage and mass-change
model of the twin reads. A park's dwell and a diffraction exposure always damage: the wave
path's standing rule (DESIGN §3.38, "Which dose damages the wave path's atoms"),
which the one switch keeps. Imaging (a scan, a FluCam look, a 4D scan, a TEM camera exposure)
damages only on a world with ``dose_from_imaging``, which is off by default.
A look's probe rests too, but that rule counts it as imaging (DESIGN §3.38, "One switch for
imaging damage", Limits).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

ELEMENTARY_CHARGE_C = 1.602176634e-19


@dataclass(frozen=True)
class DoseEvent:
    """One time the beam was on the specimen."""

    #: ``scan`` (a STEM frame), ``4d`` (a 4D scan), ``look`` (a FluCam look, the probe at
    #: rest), ``park`` (a park's dwell), ``exposure`` (a diffraction exposure), ``tem`` (a TEM
    #: camera exposure) or ``tableau`` (a CEOS tableau's beam time over its field, booked by the
    #: trial's gateway stand-in, ``trial/twin_tools.py``; imaging, as a scan is).
    kind: str
    #: The centre, in the specimen's own coordinates, metres.
    x_m: float
    y_m: float
    #: A rectangle's sides, or a disc's diameter twice.
    width_m: float
    height_m: float
    round: bool
    electrons: float
    #: The twin's clock when it ended, seconds.
    at_s: float

    @property
    def area_a2(self) -> float:
        area = self.width_m * self.height_m * (math.pi / 4.0 if self.round else 1.0)
        return area * 1e20

    @property
    def e_per_a2(self) -> float:
        return self.electrons / self.area_a2

    def covers(self, x_m: float, y_m: float) -> bool:
        dx, dy = x_m - self.x_m, y_m - self.y_m
        if self.round:
            return math.hypot(dx / (self.width_m / 2.0), dy / (self.height_m / 2.0)) <= 1.0
        return abs(dx) <= self.width_m / 2.0 and abs(dy) <= self.height_m / 2.0


def electrons(current_a: float, seconds: float) -> float:
    return current_a * seconds / ELEMENTARY_CHARGE_C


#: The kinds that damage whatever the world says about imaging: a park's dwell and a diffraction
#: exposure. That is the wave path's standing rule (DESIGN §3.38, "Which dose
#: damages the wave path's atoms"), kept by the one switch. Every other kind is imaging, the
#: FluCam look among them although its probe rests (§3.38 Limits).
STATIONARY_KINDS = frozenset({"park", "exposure"})


def damages(kind: str, from_imaging: bool) -> bool:
    """Whether a dose of ``kind`` damages the specimen: a park or an exposure always, imaging
    only on a world with ``dose_from_imaging`` (``from_imaging``). The one rule every damage and
    mass-change model reads (DESIGN §3.38, "One switch for imaging damage")."""
    return kind in STATIONARY_KINDS or bool(from_imaging)


def damaging(events: Iterable[DoseEvent], from_imaging: bool) -> list[DoseEvent]:
    """The events of an account that damage, in order (``damages``)."""
    return [e for e in events if damages(e.kind, from_imaging)]


__all__ = ["ELEMENTARY_CHARGE_C", "STATIONARY_KINDS", "DoseEvent", "damages", "damaging", "electrons"]
