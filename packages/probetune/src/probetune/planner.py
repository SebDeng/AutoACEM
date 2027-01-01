"""From a measured state to the writes for it. Pure: no corrector, no clock, no file.

WD first when above the noise floor (it is the axis, and it shows up as B2 and A1). Then greedy on
the probe model: the term whose removal shrinks the D50 most, then again on what its planned step
leaves. Judged one at a time, a large A1 hides the worth of an A2 and a B2 beside it. C1
goes last. Each step is the measured value x shrinkage (``|v|^2 / (|v|^2 + sigma^2)``: a noisy
estimate earns a partial step), or the profile's half step for a high order, divided by the term's
gain, turned back by the turn it lands with, and split into pieces under the per-call cap.

With ``couplings`` a planned step also moves the other terms by the profile's coupling matrices
(B2 moves B4, A2 moves D4, C3 moves C1), so a term planned later is planned from what the earlier
steps will leave, and a term's worth counts what its step does elsewhere. Without it, each step is
planned as if it moved its own term alone.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from .profile import Profile
from .terms import SCALAR, State, size_of, state_to_lists, unit_of


@dataclass(frozen=True)
class PlannedWrite:
    """One term's step for one reading: ``pieces`` writes of ``each``."""

    term: str
    total: np.ndarray
    each: np.ndarray
    pieces: int
    fraction: float
    why: str

    def to_dict(self) -> dict:
        return {
            "term": self.term,
            "total": [float(x) for x in self.total],
            "each": [float(x) for x in self.each],
            "pieces": self.pieces,
            "fraction": self.fraction,
            "why": self.why,
        }


@dataclass(frozen=True)
class Plan:
    """The writes for one reading, and what they should leave if every step lands."""

    writes: tuple[PlannedWrite, ...]
    model: State
    planned_d50_pm: float
    d50_pm: float


def d50_of(state: Mapping[str, np.ndarray], profile: Profile, drop: Iterable[str] = ()) -> float:
    """The D50 from the planner's terms only: focus is set last, so C1 and WD are left out."""
    dropped = set(drop)
    coef = {
        k: v
        for k, v in state_to_lists(state).items()
        if k in profile.planner.candidates and k not in dropped
    }
    return profile.probe.d50_pm(coef)


def _turned(term: str, value: np.ndarray, deg: float) -> np.ndarray:
    if not deg or term in SCALAR:
        return value
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    v = np.asarray(value, dtype=float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def landed(term: str, sent: np.ndarray, profile: Profile) -> np.ndarray:
    """What a value sent takes off its own term: the gain, turned as the profile says it lands."""
    return _turned(term, profile.gain[term] * np.asarray(sent, dtype=float),
                   profile.turn_deg.get(term, 0.0))


def knock_on(term: str, sent: np.ndarray, profile: Profile) -> dict[str, np.ndarray]:
    """How a value sent moves the other terms, by the profile's couplings: ``{to: change}``."""
    out: dict[str, np.ndarray] = {}
    x = np.asarray(sent, dtype=float)
    for (src, dst), matrix in profile.coupling.items():
        if src != term:
            continue
        m = np.asarray(matrix, dtype=float)
        change = -(m @ x[: m.shape[1]])
        out[dst] = np.array((list(change) + [0.0])[:2])
    return out


def step_of(
    term: str, value: np.ndarray, profile: Profile, sigma: Mapping[str, float]
) -> tuple[np.ndarray, float]:
    """The value to send for this reading of a term, and the fraction of it that is."""
    size = size_of(value)
    planner = profile.planner
    shrink = size**2 / (size**2 + sigma[term] ** 2)
    base = planner.half_step_fraction if term in planner.half_step else shrink
    fraction = base / profile.gain[term]
    return _turned(term, fraction * value, -profile.turn_deg.get(term, 0.0)), fraction


def pieces_of(term: str, value: np.ndarray, profile: Profile) -> tuple[np.ndarray, int]:
    """One step in equal pieces, each just under the per-call cap."""
    cap = profile.policy.max_step_m.get(term)
    n = 1 if cap is None else max(1, math.ceil(size_of(value) / (0.98 * cap)))
    return value / n, n


def _planned(
    term: str, value: np.ndarray, fraction: float, why: str, profile: Profile
) -> PlannedWrite:
    each, n = pieces_of(term, value, profile)
    return PlannedWrite(term, value, each, n, fraction, why)


def make_plan(
    state: Mapping[str, np.ndarray],
    profile: Profile,
    sigma: Mapping[str, float],
    *,
    allowed: tuple[str, ...] | None = None,
    min_gain_pm: float | None = None,
    couplings: bool = False,
) -> Plan:
    """The writes for one measured state."""
    planner = profile.planner
    allowed = planner.candidates if allowed is None else allowed
    min_gain = planner.min_gain_pm if min_gain_pm is None else min_gain_pm
    floor = planner.noise_floor_sigmas
    writes: list[PlannedWrite] = []
    model: State = {k: np.array(v, dtype=float) for k, v in state.items()}

    def spread(term: str, sent: np.ndarray, into: State) -> None:
        """A planned step's knock-on, into the model (only when the tune asks for couplings)."""
        if couplings:
            for k, change in knock_on(term, sent, profile).items():
                if k in into:
                    into[k] = into[k] + change

    if "WD" in state and size_of(state["WD"]) > floor * sigma["WD"]:
        value, fraction = step_of("WD", state["WD"], profile, sigma)
        writes.append(
            _planned(
                "WD",
                value,
                fraction,
                f"WD {size_of(state['WD']) * 1e3:.2f} mrad > {floor:g} sigma: {fraction:.0%}",
                profile,
            )
        )
        # WD's own reading stays as measured (a C1A1 or a Fast reads it next); its knock-on counts.
        spread("WD", value, model)

    start = d50_of(model, profile)
    current = start
    planned: list[str] = []

    def worth(k: str) -> float:
        after = {**model, k: np.zeros(2)}
        if couplings and k not in planner.never_write:
            spread(k, step_of(k, model[k], profile, sigma)[0], after)
        return current - d50_of(after, profile, (k,))

    for _ in allowed:
        gains = {k: worth(k) for k in allowed if k in model and k not in planned}
        if not gains:
            break
        term, gain = max(gains.items(), key=lambda kv: kv[1])
        if gain < min_gain:
            break
        planned.append(term)
        if term in planner.never_write:
            continue  # planned, so that the next term is looked at; not written
        if term in planner.half_step and gain < planner.high_min_gain_pm:
            continue
        size = size_of(model[term])
        if size < floor * sigma[term]:
            continue  # within the tableau's noise: nothing to correct
        value, fraction = step_of(term, model[term], profile, sigma)
        model[term] = model[term] - landed(term, value, profile)
        spread(term, value, model)
        current = d50_of(model, profile)
        factor, unit = unit_of(term)
        writes.append(
            _planned(
                term,
                value,
                fraction,
                f"{term} {size * factor:.2f} {unit}; worth {gain:.0f} pm of D50 now: "
                f"{fraction:.0%}",
                profile,
            )
        )
    planned_d50 = current

    if "C1" in model and abs(float(model["C1"][0])) > floor * sigma["C1"]:
        value, fraction = step_of("C1", model["C1"], profile, sigma)
        c1_nm = float(model["C1"][0]) * 1e9
        writes.append(
            _planned("C1", value, fraction, f"C1 {c1_nm:+.1f} nm to focus: {fraction:.0%}", profile)
        )
    return Plan(tuple(writes), model, planned_d50, start)


__all__ = [
    "Plan",
    "PlannedWrite",
    "d50_of",
    "knock_on",
    "landed",
    "make_plan",
    "pieces_of",
    "step_of",
]
