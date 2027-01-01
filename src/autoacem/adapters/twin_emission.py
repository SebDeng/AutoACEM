"""The cold FEG's emission falls after a flash, and a flash brings it back (DESIGN §3.46, the model
``cold_feg``).

**Why.** The gun was a panel of fixed words: 4.2 uA whatever the hour, "flashing advised" a
constructor flag, and a flash that changed the words and nothing an agent could measure. On a
column with a cold FEG the beam current falls through a session, the probe current with it, and
a flash puts both back.

**How.** After a flash at ``flashed_at_s`` on the twin's clock the gun shows two readings
(``twin_facts`` ``gun.*``):

* the **beam current**, ``I0 exp(-(t/T)^2)``: steady at first, then falling faster; the probe
  current and the TEM beam follow it, relative to the moment the world declared its currents at,
  as they follow the condenser (DESIGN §3.45);
* the **emission**, ``E0 exp(-t/tau)``: about a tenth an hour; below ``gun.advise_below_ua`` the
  panel advises a Low T flash.

``I0`` and ``E0`` are drawn at each flash, ``T`` and ``tau`` once per world, all from the
world's seed on streams of their own, so a replay repeats and no other draw moves.

**Not modelled.** Flicker and steps in the current, a probe current that falls with the gun
steady, the extractor's own changes, a High T flash, the tableau's noise in the hour after a
flash.

Pure functions of a :class:`Gun` and the facts: the twin keeps the gun and asks.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .twin_facts import Facts

#: The model's name in ``twin_models``.
MODEL = "cold_feg"
#: The facts a preset needs for the model to run (a test's preset may have none).
NEEDS = "gun.flash_beam_current_na"
_HOUR_S = 3600.0


@dataclass(frozen=True)
class Gun:
    """The gun since its last flash: when it was, what it gave, how fast this world's falls."""

    #: The last flash, seconds on the twin's clock (before the world began, negative).
    flashed_at_s: float
    #: The beam current just after it, nA, and the emission, uA.
    beam_na: float
    emission_ua: float
    #: This world's fall: the emission's time constant and the beam current's T, seconds.
    emission_decay_s: float
    beam_decay_s: float
    #: An advice a door or the start put on the panel; a flash clears it.
    advised: bool = False
    #: Flashes since the world began.
    flashes: int = 0


def _stream(seed: int, kind: str, n: int = 0) -> np.random.Generator:
    """A generator of the gun's own, keyed as the twin's noise streams are (DESIGN §3.44)."""
    return np.random.default_rng([int(seed) % 2**63, zlib.crc32(kind.encode()), int(n)])


def _mid(span: list[float]) -> float:
    return 0.5 * (float(span[0]) + float(span[1]))


def start(facts: Facts, seed: int) -> Gun:
    """The gun a world starts with: flashed ``gun.start_since_flash_h`` before, at the middle of
    what a flash gives; this world's fall drawn from its seed."""
    rng = _stream(seed, "gun/world")
    tau_h = rng.uniform(*facts.value("gun.emission_decay_h"))
    t_h = rng.uniform(*facts.value("gun.beam_current_decay_h"))
    since_s = float(facts.value("gun.start_since_flash_h")) * _HOUR_S
    return Gun(
        flashed_at_s=-since_s,
        beam_na=_mid(facts.value("gun.flash_beam_current_na")),
        emission_ua=_mid(facts.value("gun.flash_emission_ua")),
        emission_decay_s=float(tau_h) * _HOUR_S,
        beam_decay_s=float(t_h) * _HOUR_S,
    )


def _since_s(gun: Gun, now_s: float) -> float:
    return max(0.0, float(now_s) - gun.flashed_at_s)


def beam_current_na(facts: Facts, gun: Gun, now_s: float) -> float:
    """The panel's beam current at ``now_s``, nA."""
    power = float(facts.value("gun.beam_current_decay_power"))
    return gun.beam_na * math.exp(-((_since_s(gun, now_s) / gun.beam_decay_s) ** power))


def emission_ua(gun: Gun, now_s: float) -> float:
    """The panel's emission at ``now_s``, uA."""
    return gun.emission_ua * math.exp(-_since_s(gun, now_s) / gun.emission_decay_s)


def advised(facts: Facts, gun: Gun, now_s: float) -> bool:
    """Whether the panel advises a Low T flash: put on by a door, or the emission low."""
    return gun.advised or emission_ua(gun, now_s) < float(facts.value("gun.advise_below_ua"))


def flashed(facts: Facts, gun: Gun, seed: int, now_s: float) -> Gun:
    """The gun after a flash at ``now_s``: what this flash gives, drawn on the flash's stream."""
    rng = _stream(seed, "gun/flash", gun.flashes)
    return replace(
        gun,
        flashed_at_s=float(now_s),
        beam_na=float(rng.uniform(*facts.value("gun.flash_beam_current_na"))),
        emission_ua=float(rng.uniform(*facts.value("gun.flash_emission_ua"))),
        advised=False,
        flashes=gun.flashes + 1,
    )


def showing(gun: Gun, emission: float, now_s: float) -> Gun:
    """The gun as far from its flash as shows ``emission`` uA at ``now_s`` (a door, a start):
    the beam current follows from the same hour. An emission above the flash's is the flash's
    own moment."""
    emission = float(emission)
    if not (math.isfinite(emission) and emission > 0.0):
        raise ValueError(f"an emission is a positive current, not {emission!r}")
    since = 0.0
    if emission < gun.emission_ua:
        since = gun.emission_decay_s * math.log(gun.emission_ua / emission)
    return replace(gun, flashed_at_s=float(now_s) - since)


def reading(facts: Facts, gun: Gun, now_s: float) -> dict[str, float | bool]:
    """What the panel shows at ``now_s``."""
    return {
        "beam_current_na": beam_current_na(facts, gun, now_s),
        "emission_ua": emission_ua(gun, now_s),
        "extractor_v": float(facts.value("gun.extractor_v")),
        "advised": advised(facts, gun, now_s),
        "hours_since_flash": _since_s(gun, now_s) / _HOUR_S,
    }


__all__ = [
    "MODEL",
    "NEEDS",
    "Gun",
    "advised",
    "beam_current_na",
    "emission_ua",
    "flashed",
    "reading",
    "showing",
    "start",
]
