"""The workflows, as generators that yield intent. The driver does the work.

A plan never opens the beam, reads a clock, sends a move or checks a budget, so it cannot forget to. It says what
it wants next and gets the answer back. What it has found so far goes in ``progress``, which a run's result carries
however the run ends: a goto that stopped still says where the target was when it stopped.

The closed loop of ``goto_plan`` is zonewalk's ``centre_plan`` (``zonewalk/plans.py``): move by the map, frame,
register against the reference, stop if a move made it worse by more than 1.25 x + 50 nm. Two things are added: the
first frame finds where the reference is now, rather than trusting the read-back; and a move is judged by its
direction as well as by where it ended, so a map whose sign is wrong stops after its first move, whichever way the
target lay.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .backends import ColumnState
from .errors import RunFailed
from .geometry import Registration, edge_sigma_px, register, stage_move_um, structure
from .profile import Profile
from .stagemap import MapRules, shape_problems


@dataclass(frozen=True)
class ReadState:
    """The column's state, read now."""


@dataclass(frozen=True)
class SetField:
    """Write the field, and read it back."""

    field_nm: float


@dataclass(frozen=True)
class TakeFrame:
    """One frame of the present field. The beam is closed and read back after it."""

    label: str
    px: int


@dataclass(frozen=True)
class MoveStage:
    """A relative stage move, um. The driver makes it in legs (``legs_for``), with the beam closed."""

    dx_um: float
    dy_um: float
    why: str


@dataclass(frozen=True)
class Preload:
    """Take the stage's play up upward on x and y, if the profile says so: -approach, then +approach."""


@dataclass(frozen=True)
class Say:
    """Something for the record."""

    event: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Taken:
    """A frame, as the driver hands it to a plan."""

    data: np.ndarray
    field_nm: float
    state: ColumnState
    saved: str | None


Intent = ReadState | SetField | TakeFrame | MoveStage | Preload | Say
Plan = Generator[Intent, Any, dict[str, Any]]


# -- how a move is made ---------------------------------------------------------------------------


def legs_for(dx_um: float, dy_um: float, approach_um: float, min_leg_um: float) -> list[tuple[float, float]]:
    """The legs a move is made of.

    With an approach, every axis that moves ends with a +approach leg: first ``d - a``, then ``+a``. So the
    backlash is always taken up the same way, upward, and the specimen ends where the drive does, whatever the
    stage did before. No leg is shorter than ``min_leg_um``, because the stage loses short steps: when ``d - a`` would
    be, the approach grows by twice that. Without an approach, one leg.
    """
    if not (dx_um or dy_um):
        return []
    if approach_um <= 0.0:
        return [(dx_um, dy_um)]
    first, second = [0.0, 0.0], [0.0, 0.0]
    for k, d in enumerate((dx_um, dy_um)):
        if d == 0.0:
            continue
        a = approach_um
        if abs(d - a) < min_leg_um:
            a = approach_um + 2.0 * min_leg_um
        first[k], second[k] = d - a, a
    return [tuple(first), tuple(second)]  # type: ignore[list-item]


def capped(
    move_um: np.ndarray, cap_um: float, approach_um: float, min_leg_um: float
) -> tuple[np.ndarray, bool]:
    """The move, shortened along its own direction until no leg is longer than the cap."""
    move = np.asarray(move_um, dtype=float)
    scale = 1.0
    for _ in range(200):
        legs = legs_for(*(move * scale), approach_um, min_leg_um)
        if all(max(abs(a), abs(b)) <= cap_um + 1e-9 for a, b in legs):
            return move * scale, scale < 1.0
        scale *= 0.95
    raise RunFailed(f"no move along this direction fits the {cap_um:g} um cap")


# -- registering a frame --------------------------------------------------------------------------


def checked(
    profile: Profile, reference: np.ndarray, image: np.ndarray, nm_per_px: float, what: str
) -> Registration:
    """Register a frame against a reference, or end the run saying why it cannot be believed."""
    settings = profile.register
    seen = structure(image)
    if seen < profile.frame.min_structure:
        raise RunFailed(
            f"{what} has no structure ({seen:.2f} under {profile.frame.min_structure:g}): vacuum, or no "
            "beam on the specimen (the column valves, the blanker). No more moves"
        )
    sigma = edge_sigma_px(nm_per_px, settings.lowpass_nm)
    reg = register(reference, image, sigma_px=sigma, reach=settings.reach)
    if reg.quality < settings.min_quality:
        raise RunFailed(
            f"{what} does not register (quality {reg.quality:.1f} under {settings.min_quality:g}): where the "
            "reference is, is not known. No more moves"
        )
    if reg.ambiguity > settings.max_ambiguity:
        raise RunFailed(
            f"{what} registers two ways almost equally (ambiguity {reg.ambiguity:.2f} over "
            f"{settings.max_ambiguity:g}): a lattice, a repeating pattern, or a change in the detector's gain. "
            "Navigate on a field with structure that does not repeat. No more moves"
        )
    return reg


def _reg(reg: Registration, nm_per_px: float) -> dict[str, Any]:
    shift = reg.shift_nm(nm_per_px)
    return {
        "shift_nm": [float(shift[0]), float(shift[1])],
        "quality": reg.quality,
        "ambiguity": reg.ambiguity,
    }


# -- a reference ----------------------------------------------------------------------------------


def frame_plan(profile: Profile, field_nm: float, out: dict[str, Any]) -> Plan:
    """Set the field and take one frame: a reference. ``out`` gets the frame and the state it was taken in."""
    yield SetField(field_nm)
    taken: Taken = yield TakeFrame("reference", profile.frame.px)
    seen = structure(taken.data)
    out.update(data=taken.data, state=taken.state, structure=seen, field_nm=taken.field_nm)
    usable = seen >= profile.frame.min_structure
    return {
        "reason": "a reference" if usable else (
            f"a reference with no structure ({seen:.2f} under {profile.frame.min_structure:g}): vacuum, or "
            "no beam on the specimen. A goto will refuse it"
        ),
        "structure": seen,
        "usable": usable,
    }


# -- calibration ----------------------------------------------------------------------------------


def calibrate_plan(
    profile: Profile, field_nm: float, step_um: float, rules: MapRules, progress: dict[str, Any]
) -> Plan:
    """Two test moves, +step in x and back, then +step in y and back, each checked by frames.

    Each column of the map is read twice, out and back, and the two must agree. Every move is made in legs that
    end upward (``legs_for``), so the backlash is taken up the same way each time; the frame after a move back
    must land where the one before the move out was. Anything weak ends the run and no map is kept.
    """
    settings = profile.calibrate
    px = profile.frame.px
    yield SetField(field_nm)
    yield Preload()
    start: Taken = yield TakeFrame("cal_start", px)
    nm_per_px = start.field_nm / start.data.shape[1]
    seen = structure(start.data)
    if seen < profile.frame.min_structure:
        raise RunFailed(
            f"the first frame has no structure ({seen:.2f}): vacuum or no beam. No test move was made"
        )
    progress["moves"] = []
    progress["state_at_start"] = start.state.to_dict()
    base = start.data
    columns = []
    for k, axis in enumerate("xy"):
        step = np.zeros(2)
        step[k] = step_um
        yield MoveStage(float(step[0]), float(step[1]), f"calibration: +{step_um:g} um in {axis}")
        out = yield TakeFrame(f"cal_{axis}_out", px)
        reg_out = checked(profile, base, out.data, nm_per_px, f"the frame after +{step_um:g} um in {axis}")
        yield MoveStage(float(-step[0]), float(-step[1]), f"calibration: back in {axis}")
        back = yield TakeFrame(f"cal_{axis}_back", px)
        reg_back = checked(profile, out.data, back.data, nm_per_px, f"the frame after the move back in {axis}")
        reg_ret = checked(profile, base, back.data, nm_per_px, f"the frame back in {axis}, against the start")
        s_out = reg_out.shift_nm(nm_per_px)
        s_back = reg_back.shift_nm(nm_per_px)
        s_ret = reg_ret.shift_nm(nm_per_px)
        col_out = s_out / (step_um * 1e3)
        col_back = -s_back / (step_um * 1e3)
        column = 0.5 * (col_out + col_back)
        apart = float(np.hypot(*(col_out - col_back)) / max(float(np.hypot(*column)), 1e-12))
        record = {
            "axis": axis,
            "step_um": step_um,
            "out": _reg(reg_out, nm_per_px),
            "back": _reg(reg_back, nm_per_px),
            "return": _reg(reg_ret, nm_per_px),
            "column": [float(column[0]), float(column[1])],
            "disagreement": apart,
        }
        progress["moves"].append(record)
        yield Say("test_move", record)
        shift_px = float(np.hypot(*s_out)) / nm_per_px
        if shift_px < settings.min_shift_px:
            raise RunFailed(
                f"+{step_um:g} um in {axis} moved the picture {shift_px:.1f} px, under "
                f"{settings.min_shift_px:g}: the stage did not move, or the step is too small for this field"
            )
        if apart > settings.max_disagreement:
            raise RunFailed(
                f"the move out and the move back in {axis} read the map {apart * 100:.0f} % apart, over "
                f"{settings.max_disagreement * 100:.0f} %: the stage did not move the same both ways"
            )
        returned = float(np.hypot(*s_ret))
        if returned > settings.max_return_nm:
            raise RunFailed(
                f"after the move back in {axis} the picture is {returned:.0f} nm from where it started, over "
                f"{settings.max_return_nm:g} nm: the approach did not take the backlash up"
            )
        columns.append(column)
        base = back.data
    matrix = np.column_stack(columns)
    progress["matrix"] = matrix.tolist()
    problems = shape_problems(matrix, rules)
    if problems:
        raise RunFailed("the measured map is not one this column can have: " + "; ".join(problems))
    lengths = [float(np.hypot(*matrix[:, k])) for k in range(2)]
    angles = [math.degrees(math.atan2(matrix[1, k], matrix[0, k])) for k in range(2)]
    return {
        "reason": (
            f"stage x moves the picture {lengths[0]:.3f} nm per nm toward {angles[0]:+.1f} deg, stage y "
            f"{lengths[1]:.3f} toward {angles[1]:+.1f} deg (x right, y down the picture)"
        ),
        "matrix": matrix.tolist(),
        "column_lengths": lengths,
        "column_angles_deg": angles,
    }


# -- the goto -------------------------------------------------------------------------------------


def goto_plan(
    profile: Profile,
    reference: np.ndarray,
    nm_per_px: float,
    target_nm: np.ndarray,
    matrix: np.ndarray,
    progress: dict[str, Any],
    *,
    tol_nm: float,
    rounds: int,
) -> Plan:
    """Bring the target, ``target_nm`` from the reference's centre, to the field's centre. Closed loop.

    ``shift`` is how far the reference's features have moved in the frame now; the target sits at
    ``target + shift`` from the centre. Each round moves by the map, frames, registers, and judges the move by
    where the target went and by the direction the picture moved.
    """
    goto, moves = profile.goto, profile.moves
    px = reference.shape[1]
    target = np.asarray(target_nm, dtype=float)
    progress.update(target_nm=[float(v) for v in target], moves=[], rounds=0)
    yield Preload()
    where: Taken = yield TakeFrame("where", px)
    reg = checked(profile, reference, where.data, nm_per_px, "the first frame")
    shift = reg.shift_nm(nm_per_px)
    off = target + shift
    progress["start"] = {**_reg(reg, nm_per_px), "target_from_centre_nm": [float(v) for v in off]}
    progress["residual_nm"] = [float(v) for v in off]
    yield Say("where", progress["start"])
    total = np.zeros(2)
    k = 0
    while float(np.hypot(*off)) > tol_nm:
        k += 1
        if k > rounds:
            raise RunFailed(
                f"still {float(np.hypot(*off)):.0f} nm off after {rounds} moves; the stage is left where it is"
            )
        wanted = stage_move_um(off, matrix)
        move, shortened = capped(wanted, goto.max_move_um, moves.approach_um, moves.min_leg_um)
        predicted = matrix @ move * 1e3
        yield MoveStage(float(move[0]), float(move[1]), f"round {k}")
        total += move
        progress["rounds"] = k
        progress["total_move_um"] = [float(v) for v in total]
        taken: Taken = yield TakeFrame(f"round{k}", px)
        reg = checked(profile, reference, taken.data, nm_per_px, f"the frame after move {k}")
        new_shift = reg.shift_nm(nm_per_px)
        seen = new_shift - shift
        new_off = target + new_shift
        size_p, size_s = float(np.hypot(*predicted)), float(np.hypot(*seen))
        agreement = float(np.dot(seen, predicted) / (size_p * size_s)) if size_p and size_s else 1.0
        record = {
            "round": k,
            "move_um": [float(v) for v in move],
            "shortened_to_the_cap": shortened,
            "predicted_shift_nm": [float(v) for v in predicted],
            "seen_shift_nm": [float(v) for v in seen],
            "agreement": agreement,
            "off_before_nm": [float(v) for v in off],
            "off_after_nm": [float(v) for v in new_off],
            **{k2: v for k2, v in _reg(reg, nm_per_px).items() if k2 != "shift_nm"},
        }
        progress["moves"].append(record)
        progress["residual_nm"] = [float(v) for v in new_off]
        yield Say("round", record)
        if size_p >= goto.check_above_nm and agreement < goto.min_agreement:
            turned = math.degrees(math.acos(max(-1.0, min(1.0, agreement))))
            raise RunFailed(
                f"move {k} moved the picture {turned:.0f} deg away from where the map said it would: the map does "
                "not hold here (its sign, the scan rotation, or the frames' orientation). No more moves"
            )
        if float(np.hypot(*new_off)) > goto.worse_factor * float(np.hypot(*off)) + goto.worse_margin_nm:
            raise RunFailed(
                f"move {k} took the target further off, from {float(np.hypot(*off)):.0f} to "
                f"{float(np.hypot(*new_off)):.0f} nm: is the map this column's? No more moves"
            )
        shift, off = new_shift, new_off
    return {
        "reason": f"the target is {float(np.hypot(*off)):.0f} nm from the field's centre after {k} moves",
        "arrived": True,
    }


__all__ = [
    "Intent",
    "MoveStage",
    "Plan",
    "Preload",
    "ReadState",
    "Say",
    "SetField",
    "TakeFrame",
    "Taken",
    "calibrate_plan",
    "capped",
    "checked",
    "frame_plan",
    "goto_plan",
    "legs_for",
]
