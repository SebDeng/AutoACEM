"""From the detector's terms to a corrector's, and the values to send. Nothing is sent from here.

CEOS's convention (w the complex angle, w' its conjugate):

    chi = Re{ 1/2 w w' C1 + 1/2 w'^2 A1 + w^2 w' B2 + 1/3 w'^3 A2
              + 1/4 (w w')^2 C3 + w^3 w' S3 + 1/4 w'^4 A3 }

Its sign is the opposite of the fit's (an over focus is positive), and its axes are turned against
the detector's by one angle, ``Calibration.turn_deg``, which a site measures once.
"""

from __future__ import annotations

import cmath
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .terms import parse_name

#: Corrector term -> (the fit's term, its divisor, whether the convention conjugates it).
CEOS: dict[str, tuple[str, float, bool]] = {
    "C1": ("C10", 1.0, False),
    "A1": ("C12", 1.0, False),
    "B2": ("C21", 3.0, True),
    "A2": ("C23", 1.0, False),
    "C3": ("C30", 1.0, False),
    "S3": ("C32", 4.0, True),
    "A3": ("C34", 1.0, False),
}


@dataclass(frozen=True)
class Calibration:
    """What one column's corrector does with a value, and how its axes lie on the detector.

    ``gain`` and ``response_turn_deg`` are the measured change per value sent: a compensating
    corrector moves a term by ``-gain e^(i turn) value``. ``offset`` (metres, corrector frame) is
    added to a reading. ``max_step`` bounds the size of one value. A term is planned only when it
    has a gain and a ``max_step``: there is no default for either.
    """

    turn_deg: float
    mirrored: bool = False
    gain: dict[str, float] = field(default_factory=dict)
    response_turn_deg: dict[str, float] = field(default_factory=dict)
    offset: dict[str, complex] = field(default_factory=dict)
    max_step: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        known = {"turn_deg", "mirrored", "gain", "response_turn_deg", "offset", "max_step"}
        if unknown := set(raw) - known:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        if "turn_deg" not in raw:
            raise ValueError(f"{path}: turn_deg is missing, and there is no default for it")
        for table in known & set(raw) - {"turn_deg", "mirrored"}:
            if stray := set(raw[table]) - set(CEOS):
                raise ValueError(f"{path}: [{table}] names unknown terms {sorted(stray)}")
        raw["offset"] = {k: complex(*v) for k, v in raw.get("offset", {}).items()}
        return cls(**raw)


@dataclass(frozen=True)
class Move:
    """One value to send, in the corrector's frame, and the reading it answers."""

    term: str
    value: complex
    reading: complex
    capped: bool


def to_corrector(values: dict[str, complex], calibration: Calibration) -> dict[str, complex]:
    """The fit's terms in CEOS's names, sign and axes, offsets added."""
    out = {}
    for term, (source, divisor, conjugated) in CEOS.items():
        if source not in values:
            continue
        m = parse_name(source)[1]
        v = complex(values[source])
        if calibration.mirrored:
            v = v.conjugate()
        v = -v * cmath.exp(1j * m * math.radians(calibration.turn_deg)) / divisor
        out[term] = (v.conjugate() if conjugated else v) + calibration.offset.get(term, 0)
    return out


def plan(
    readings: dict[str, complex], calibration: Calibration, *, fraction: float = 0.75,
    terms: tuple[str, ...] = ("B2", "A2", "C3", "A1"),
) -> list[Move]:
    """The values that take ``fraction`` of each reading out, lowest trust in the first write.

    A term without a measured gain and a bound is left out, never guessed.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    moves = []
    for term in terms:
        if term not in readings or term not in calibration.gain or term not in calibration.max_step:
            continue
        turn = cmath.exp(1j * math.radians(calibration.response_turn_deg.get(term, 0.0)))
        value = fraction * readings[term] / (calibration.gain[term] * turn)
        bound = calibration.max_step[term]
        capped = abs(value) > bound
        moves.append(Move(term, value * bound / abs(value) if capped else value,
                          readings[term], capped))
    return moves
