"""What a corrector does with a value, from fits taken before, during and after known pulses.

A pulse is one value sent, measured and taken back. Its response is its own fit minus the mean of
the fits on either side, so a drift that is linear over the three cancels. In the corrector's frame
(``plan.to_corrector``) a value w then moves a reading by

    change = -(a w + b conj(w))

With the axes the right way round b is zero and a = gain e^(i turn), as ``Calibration`` holds them.
With ``mirrored`` set wrongly a is zero instead. Pulses along one line give one number for the two,
so there a turn cannot be told from a mirror. Nothing is sent from here.
"""

from __future__ import annotations

import cmath
import json
import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .fit import Fit
from .plan import CEOS, Calibration, to_corrector
from .terms import parse_name

#: Two pulses count as two directions when the sine of the angle between them passes this.
CROSSED = 0.3
#: A gain below this many sigma is not a gain.
CLEAR = 5.0


@dataclass(frozen=True)
class Shot:
    """One fit, and the value (metres, corrector frame) that stood only while it was scanned."""

    fit: Fit
    term: str | None = None
    value: complex = 0j


@dataclass(frozen=True)
class Map:
    """Change of one reading per value sent: ``direct`` is a, ``mirror`` is b, ``sigma`` of each."""

    direct: complex
    mirror: complex
    sigma: float

    @property
    def size(self) -> float:
        """The rms change per value over the directions of the value."""
        return math.hypot(abs(self.direct), abs(self.mirror))

    @property
    def clear(self) -> bool:
        """Above what four noisy components add up to."""
        return self.size > 4 * self.sigma


@dataclass(frozen=True)
class TermResponse:
    """One pulsed term. ``refused`` says why its turn is not called; empty when it is."""

    gain: float
    gain_sigma: float
    turn_deg: float
    turn_sigma_deg: float
    knock_on: dict[str, Map]
    refused: str = ""


@dataclass(frozen=True)
class Response:
    """``mirrored`` is what the pulses say, or the calibration's own when none of them can."""

    turn_deg: float
    mirrored: bool
    terms: dict[str, TermResponse]
    warnings: tuple[str, ...] = ()

    def called(self) -> dict[str, TermResponse]:
        return {t: r for t, r in self.terms.items() if not r.refused}

    def toml(self) -> str:
        """A calibration file without [max_step], so nothing is planned from it as it stands."""
        good = {t: self.called()[t] for t in CEOS if t in self.called()}
        lines = ["# Measured by `empadtune response`. Add [max_step] yourself: no term is planned",
                 "# without one.", f"turn_deg = {self.turn_deg}"]
        lines += ["mirrored = true"] * self.mirrored
        lines += [f"# {t} left out: {r.refused}" for t, r in self.terms.items() if r.refused]
        lines += ["", "[gain]"]
        lines += [f"{t} = {r.gain:.3f}  # +- {r.gain_sigma:.3f}" for t, r in good.items()]
        lines += ["", "[response_turn_deg]"]
        lines += [f"{t} = {r.turn_deg:.1f}  # +- {r.turn_sigma_deg:.1f}" for t, r in good.items()
                  if not _real(t) or r.turn_deg]
        return "\n".join(lines) + "\n"


def _real(term: str) -> bool:
    return parse_name(CEOS[term][0])[1] == 0


def load_shots(path: str | Path) -> list[Shot]:
    """The list of fits in the order they were taken: TOML ``[[fit]]`` tables or a JSON list.

    Each entry has ``file`` (beside the list unless absolute) and, for a pulse,
    ``sent = ["A1", x, y]`` in nm.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text) if path.suffix == ".json" else tomllib.loads(text).get("fit")
    if not isinstance(raw, list) or not all(isinstance(e, dict) and "file" in e for e in raw):
        raise ValueError(f"{path}: expected a list of fits, each with a file")
    return [_shot(path, entry) for entry in raw]


def _shot(path: Path, entry: dict) -> Shot:
    if stray := set(entry) - {"file", "sent"}:
        raise ValueError(f"{path}: unknown keys {sorted(stray)}")
    fit = Fit.from_dict(json.loads((path.parent / entry["file"]).read_text(encoding="utf-8")))
    sent = entry.get("sent")
    if not sent:
        return Shot(fit)
    if len(sent) != 3 or sent[0] not in CEOS:
        raise ValueError(f"{path}: sent must be [term, x, y] in nm with a term of {list(CEOS)}")
    return Shot(fit, sent[0], complex(float(sent[1]), float(sent[2])) * 1e-9)


def _check(shots: list[Shot]) -> None:
    if not any(s.term for s in shots):
        raise ValueError("no fit has a value sent: there is no pulse to read")
    if len({tuple(s.fit.values) for s in shots}) > 1:
        raise ValueError("the fits do not hold the same terms: use one --order")
    if np.ptp([s.fit.step_m for s in shots]) > 1e-3 * shots[0].fit.step_m:
        raise ValueError("the fits have different scan steps")
    for s in shots:
        if s.term and (s.value == 0 or (_real(s.term) and s.value.imag)):
            raise ValueError(f"{s.term}: a pulse needs a size, and C1 and C3 have no y")


def _noise(shots: list[Shot], readings: list[dict[str, complex]]) -> dict[str, float]:
    """One reading's error, per component: the fits' own or how the quiet fits scatter, the larger.

    The scatter is each fit without a pulse against the line through its two quiet neighbours.
    """
    quiet = [k for k, s in enumerate(shots) if s.term is None]
    out = {}
    for term in readings[0]:
        source, divisor, _ = CEOS[term]
        own = np.mean([(s.fit.sigma[source] / divisor) ** 2 for s in shots])
        seen = []
        for i, j, k in zip(quiet, quiet[1:], quiet[2:], strict=False):
            u = (j - i) / (k - i)
            miss = readings[j][term] - (1 - u) * readings[i][term] - u * readings[k][term]
            seen.append(abs(miss) ** 2 / (1 + u**2 + (1 - u) ** 2) / (1 if _real(term) else 2))
        out[term] = math.sqrt(max(own, np.mean(seen) if seen else 0.0))
    return out


def _quiet_beside(shots: list[Shot], k: int) -> list[int]:
    return [j for j in (k - 1, k + 1) if 0 <= j < len(shots) and shots[j].term is None]


def _crossed(values: np.ndarray) -> bool:
    unit = values / np.abs(values)
    return bool(np.abs(np.outer(unit, unit.conj()).imag).max() > CROSSED)


def _solve(values: np.ndarray, changes: np.ndarray, sigmas: np.ndarray) -> Map:
    """Least squares for a and b; from pulses along one line, a alone."""
    columns = [values, values.conj()] if _crossed(values) else [values]
    inverse = np.linalg.pinv(np.column_stack(columns))
    found = -(inverse @ changes)
    sigma = float(np.sqrt(np.abs(inverse) ** 2 @ sigmas**2).max())
    return Map(complex(found[0]), complex(found[1]) if len(found) > 1 else 0j, sigma)


def _maps(shots: list[Shot], calibration: Calibration) -> dict[str, dict[str, Map]]:
    """Pulsed term -> reading -> its map."""
    readings = [to_corrector(s.fit.values, calibration) for s in shots]
    noise = _noise(shots, readings)
    out = {}
    for term in dict.fromkeys(s.term for s in shots if s.term):
        at = [k for k, s in enumerate(shots) if s.term == term]
        beside = [_quiet_beside(shots, k) for k in at]
        if not all(beside):
            raise ValueError(f"{term}: a pulse has no fit without a pulse next to it")
        values = np.array([shots[k].value for k in at])
        spread = np.sqrt([1 + 1 / len(b) for b in beside])
        out[term] = {
            t: _solve(values, np.array([readings[k][t] - np.mean([readings[j][t] for j in b])
                                        for k, b in zip(at, beside, strict=True)]), spread * s)
            for t, s in noise.items()
        }
    return out


def _handedness(maps: dict[str, dict[str, Map]], crossed: dict[str, bool]) -> bool:
    """Whether the pulses ask for the other handedness; every term that can tell must agree."""
    votes = {}
    for term, own in ((t, m[t]) for t, m in maps.items() if crossed[t]):
        if abs(abs(own.mirror) - abs(own.direct)) > CLEAR * own.sigma:
            votes[term] = abs(own.mirror) > abs(own.direct)
    if len(set(votes.values())) > 1:
        raise ValueError("the terms disagree about the mirror: turned "
                         f"{[t for t, v in votes.items() if not v]}, mirrored "
                         f"{[t for t, v in votes.items() if v]}; check the signs and axes sent")
    return any(votes.values())


def _term(term: str, maps: dict[str, Map], crossed: bool) -> TermResponse:
    own = maps[term]
    gain = abs(own.direct)
    size = f"gain {gain:.3f} +- {own.sigma:.3f}"
    refused = ""
    if own.size < CLEAR * own.sigma:
        refused = f"lost in the noise ({size}); send a larger pulse"
    elif not crossed and not _real(term):
        refused = (f"pulsed along one line only ({size} along it), which cannot tell a turn from "
                   "a mirror; pulse across it too")
    elif abs(own.mirror) > 0.5 * gain:
        refused = "its response is neither a turn nor a mirror; measure it again"
    return TermResponse(
        gain, own.sigma, math.degrees(cmath.phase(own.direct)),
        math.degrees(own.sigma / gain) if gain else math.inf,
        {t: m for t, m in maps.items() if t != term}, refused)


def _warnings(shots: list[Shot], flipped: bool, maps: dict[str, dict[str, Map]]) -> list[str]:
    out = []
    for k, s in enumerate(shots):
        if s.term and len(_quiet_beside(shots, k)) == 1:
            out.append(f"{s.term} pulse, fit {k + 1}: only one fit without a pulse beside it; drift "
                       "is in its response and not in the errors")
    if sum(s.term is None for s in shots) < 3:
        out.append("fewer than three fits without a pulse: the errors are the fits' own, which "
                   "are too small")
    if flipped:
        out.append("the pulses say `mirrored` is set wrongly in the calibration: it is changed "
                   "here, and turn_deg has to be found again")
    for term, own in ((t, m[t]) for t, m in maps.items()):
        if abs(own.mirror) > max(0.1 * abs(own.direct), CLEAR * own.sigma):
            out.append(f"{term}: the gain depends on the direction, by "
                       f"{abs(own.mirror):.2f} either way")
    out += [f"fit {k + 1}: {w}" for k, s in enumerate(shots) for w in s.fit.warnings]
    return out


def respond(shots: list[Shot], calibration: Calibration) -> Response:
    """Gain, turn, handedness and knock-on of every pulsed term.

    Of ``calibration`` only ``turn_deg`` and ``mirrored`` are used. ``shots`` are in the order they
    were taken, evenly spaced in time.
    """
    _check(shots)
    crossed = {t: _crossed(np.array([s.value for s in shots if s.term == t]))
               for t in {s.term for s in shots if s.term}}
    maps = _maps(shots, calibration)
    flipped = _handedness(maps, crossed)
    if flipped:
        calibration = replace(calibration, mirrored=not calibration.mirrored)
        maps = _maps(shots, calibration)
    found = {t: _term(t, m, crossed[t]) for t, m in maps.items()}
    return Response(calibration.turn_deg, calibration.mirrored, found,
                    tuple(_warnings(shots, flipped, maps)))
