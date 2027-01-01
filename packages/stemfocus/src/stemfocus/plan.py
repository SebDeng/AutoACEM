"""The method: what to do next, as intents. Nothing here touches a column, a clock or a file.

A run is three ring pairs and a sweep:

    Z at 40 kx (coarse)   the height, from up to about 2 um off (shown on one area only)
    Z at 120 kx (medium)  the height, from within about 0.7 um
    objective at 160 kx   focus, from within +-500 nm
    objective sweep       the second opinion, which uses no calibration, and the last word

When a Z pair cannot say (its answer is on the end of its search, or outside the window), or when the objective
finds no texture or no peak, the height was not found. Then the run walks Z upward through its window once,
scoring each frame by sharpness, and does the objective's pair and sweep again. A second failure ends the
run, and the record says so. The sweep's peak is the only thing that makes a run claim near focus, so a
pair that lied costs frames, not a false claim.

Every Z move ends upward, from below the backlash. Z's read-back is the drive's, so a pair uses the step
it read, not the step it asked for.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import RunFailed
from .profile import PairStage, Profile
from .rulers import PairEstimate, pair_offset, peak_of, ring_spectrum, sharpness, texture_snr

STARTS = ("coarse", "medium", "fine")


# -- what a plan can ask for --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadPosition:
    """Reply: a :class:`Position`."""


@dataclass(frozen=True)
class SetField:
    field_m: float


@dataclass(frozen=True)
class SetObjective:
    value_m: float
    why: str


@dataclass(frozen=True)
class MoveZ:
    """To ``target_m``, by way of ``approach_m`` below it when that is not zero."""

    target_m: float
    approach_m: float
    why: str


@dataclass(frozen=True)
class TakeFrame:
    """Reply: a :class:`Taken`."""

    label: str


@dataclass(frozen=True)
class Say:
    """One event on the record."""

    event: str
    data: dict[str, Any]


@dataclass(frozen=True)
class Position:
    objective_m: float
    z_m: float
    field_m: float


@dataclass(frozen=True)
class Taken:
    """A frame, and where the axes read when it was taken."""

    data: np.ndarray
    pixel_m: float
    position: Position


Plan = Generator[Any, Any, dict[str, Any]]


# -- the steps --------------------------------------------------------------------------------------


@dataclass
class _Run:
    """What a plan remembers across its steps."""

    profile: Profile
    home: Position
    from_below: bool = False

    @property
    def limit(self) -> float:
        return float(self.profile.policy.objective_limit_m or 0.0)

    def z_fits(self, target_m: float, approach_m: float) -> bool:
        window = self.profile.policy.z_window_m
        if window is None:
            return False
        lo, hi = self.home.z_m - window, self.home.z_m + window
        return lo <= target_m - approach_m and target_m <= hi


def _read_pair(stage: PairStage, a: Taken, b: Taken, step_m: float) -> PairEstimate:
    return pair_offset(
        ring_spectrum(a.data, a.pixel_m),
        ring_spectrum(b.data, b.pixel_m),
        step_m=step_m,
        calibration=stage.calibration,
        span_m=stage.span_m,
        resolution_m=stage.resolution_m,
        band_inv_m=stage.band_m,
        texture_band_inv_m=stage.texture_band_m,
        texture_threshold=stage.texture_threshold,
        texture_radius_m=stage.texture_radius_m,
    )


def _pair_event(name: str, axis: str, start_m: float, focus_m: float, e: PairEstimate) -> Say:
    return Say(
        "pair",
        {
            "stage": name,
            "axis": axis,
            "start_m": start_m,
            "step_m": e.step_m,
            "offset_m": e.offset_m,
            "focus_m": focus_m,
            "radius_a_m": e.radius_a_m,
            "radius_b_m": e.radius_b_m,
            "margin": e.margin,
            "at_edge": e.at_edge,
            "texture_a": e.texture_a,
            "texture_b": e.texture_b,
        },
    )


def _z_pair(run: _Run, name: str, stage: PairStage) -> Generator[Any, Any, str | None]:
    """Two frames a step apart in Z, and Z to their answer. Returns why not, or ``None``."""
    approach = run.profile.z.approach_m
    yield SetField(stage.field_m)
    if not run.from_below:
        here = yield ReadPosition()
        yield MoveZ(here.z_m, approach, f"{name}: the first frame, reached from below")
        run.from_below = True
    a = yield TakeFrame(f"{name}_a")
    if not run.z_fits(a.position.z_m + stage.step_m, 0.0):
        return f"the {name} pair's second frame would leave the window"
    yield MoveZ(a.position.z_m + stage.step_m, 0.0, f"{name}: the second frame, one step up")
    b = yield TakeFrame(f"{name}_b")
    try:
        estimate = _read_pair(stage, a, b, b.position.z_m - a.position.z_m)
    except ValueError as exc:
        return f"the {name} pair cannot be read: {exc}"
    focus = a.position.z_m - estimate.offset_m
    yield _pair_event(name, "z", a.position.z_m, focus, estimate)
    if estimate.at_edge:
        return f"the {name} pair's answer is on the end of its search"
    if not run.z_fits(focus, approach):
        return f"the {name} pair puts focus at Z {focus * 1e6:+.2f} um, outside the window"
    yield MoveZ(focus, approach, f"{name}: to the pair's answer")
    return None


def _objective_pair(run: _Run) -> Generator[Any, Any, float | str]:
    """Two frames a step apart on the objective. Returns the answer, or why there is none."""
    stage = run.profile.fine
    yield SetField(stage.field_m)
    here = yield ReadPosition()
    step = stage.step_m if here.objective_m + stage.step_m <= run.limit else -stage.step_m
    a = yield TakeFrame("fine_a")
    yield SetObjective(a.position.objective_m + step, "fine: the second frame")
    b = yield TakeFrame("fine_b")
    try:
        estimate = _read_pair(stage, a, b, step)
    except ValueError as exc:
        return f"the objective pair cannot be read: {exc}"
    focus = a.position.objective_m - estimate.offset_m
    yield _pair_event("fine", "objective", a.position.objective_m, focus, estimate)
    if estimate.at_edge:
        return "the objective pair's answer is on the end of its search"
    if abs(focus) > run.limit:
        return (
            f"the objective pair puts focus at {focus * 1e9:+.0f} nm, past the +-"
            f"{run.limit * 1e9:.0f} nm limit: the height is corrected by Z"
        )
    return focus


@dataclass
class _Seen:
    """The sweep's frames so far."""

    positions: list[float] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    textures: list[float] = field(default_factory=list)


def _look(run: _Run, seen: _Seen, position_m: float) -> Generator[Any, Any, float]:
    """The objective to a position and one scored frame there. Returns its texture."""
    sweep = run.profile.sweep
    yield SetObjective(position_m, "sweep")
    taken = yield TakeFrame(f"sweep_{len(seen.positions) + 1}")
    score = sharpness(taken.data, saturated_counts=run.profile.frame.saturated_counts)
    texture = texture_snr(ring_spectrum(taken.data, taken.pixel_m), sweep.texture_band_m)
    seen.positions.append(taken.position.objective_m)
    seen.scores.append(score)
    seen.textures.append(texture)
    yield Say(
        "sweep_frame",
        {"objective_m": taken.position.objective_m, "sharpness": score, "texture": texture},
    )
    return texture


def _sweep(run: _Run, centre_m: float, seen: _Seen) -> Generator[Any, Any, float | str]:
    """The objective across its answer, scored by sharpness. Returns the peak, or why there is none."""
    sweep = run.profile.sweep
    positions, scores, textures = seen.positions, seen.scores, seen.textures
    for j in range(-sweep.half_steps, sweep.half_steps + 1):
        planned = centre_m + j * sweep.step_m
        if j != 0 and abs(planned) <= run.limit:
            yield from _look(run, seen, planned)
    peak = peak_of(positions, scores)
    for _ in range(sweep.extra_frames):
        if peak.bracketed:
            break
        # The best is on an end: look one step further that way, if the limit allows.
        lowest = peak.at <= min(positions)
        further = (min(positions) - sweep.step_m) if lowest else (max(positions) + sweep.step_m)
        if abs(further) > run.limit:
            break
        yield from _look(run, seen, further)
        peak = peak_of(positions, scores)
    best_texture = textures[int(np.nanargmax(scores))] if np.isfinite(scores).any() else 0.0
    yield Say(
        "sweep",
        {
            "centre_m": centre_m,
            "peak_m": peak.at,
            "bracketed": peak.bracketed,
            "contrast": peak.contrast,
            "texture_at_best": best_texture,
        },
    )
    if not peak.bracketed:
        return "the sweep's best sits on its end: no peak in reach"
    if peak.contrast < sweep.min_contrast:
        return f"the sweep is flat: contrast {peak.contrast:.2f}, under {sweep.min_contrast:g}"
    if best_texture < sweep.min_texture:
        return f"no texture at the sweep's best: {best_texture:.2f}, under {sweep.min_texture:g}"
    yield SetObjective(peak.at, "the sweep's peak")
    return peak.at


def _objective_stage(run: _Run) -> Generator[Any, Any, tuple[float, float] | str]:
    """The objective's pair and sweep. Returns (rings' answer, sweep's peak), or why not.

    The sweep's centre frame is taken first, because it says whether the pair was right: a pair that
    landed off the texture costs one more pair, not a sweep over nothing.
    """
    sweep = run.profile.sweep
    texture = 0.0
    for _ in range(sweep.max_pairs):
        rings = yield from _objective_pair(run)
        if isinstance(rings, str):
            return rings
        yield SetField(sweep.field_m)
        seen = _Seen()
        texture = yield from _look(run, seen, rings)
        if texture >= sweep.min_texture:
            break
    else:
        return f"no texture where {sweep.max_pairs} pairs put focus, which reads {texture:.2f}"
    peak = yield from _sweep(run, rings, seen)
    if isinstance(peak, str):
        return peak
    return rings, peak


def _walk(run: _Run) -> Generator[Any, Any, None]:
    """Z upward through its window, scored by sharpness, then Z to the peak from below."""
    walk = run.profile.walk
    frame = run.profile.frame
    approach = run.profile.z.approach_m
    window = float(run.profile.policy.z_window_m or 0.0)
    low = run.home.z_m - window + approach
    high = run.home.z_m + window
    yield SetField(walk.field_m)
    yield SetObjective(0.0, "the walk reads the height with the objective at zero")
    zs: list[float] = []
    scores: list[float] = []
    target = low
    first = True
    while target <= high + 1e-12:
        yield MoveZ(target, approach if first else 0.0, "the walk")
        first = False
        taken = yield TakeFrame(f"walk_{len(zs) + 1}")
        score = sharpness(taken.data, saturated_counts=frame.saturated_counts)
        zs.append(taken.position.z_m)
        scores.append(score)
        yield Say("walk_frame", {"z_m": taken.position.z_m, "sharpness": score})
        if _walk_passed_a_peak(scores, walk.min_contrast):
            break
        target += walk.step_m
    peak = peak_of(zs, scores)
    yield Say(
        "walk",
        {
            "from_z_m": low,
            "to_z_m": zs[-1],
            "peak_z_m": peak.at,
            "bracketed": peak.bracketed,
            "contrast": peak.contrast,
            "frames": len(zs),
        },
    )
    if peak.contrast < walk.min_contrast:
        raise RunFailed(
            f"no focus in Z {low * 1e6:+.2f} to {zs[-1] * 1e6:+.2f} um: the walk's contrast is "
            f"{peak.contrast:.2f}, under {walk.min_contrast:g}. Either this view has nothing to focus "
            "on (move to the Pt cap or another granular area), or the height is further off than the "
            "window (bring it nearer in TEM by the alpha wobble)"
        )
    if not peak.bracketed:
        raise RunFailed(
            f"the walk's best is on the end of its reach, at Z {peak.at * 1e6:+.2f} um: focus may lie "
            "just beyond it. A new run centres its window where this one left Z"
        )
    if not run.z_fits(peak.at, approach):
        raise RunFailed(f"the walk's peak at Z {peak.at * 1e6:+.2f} um cannot be reached from below")
    yield MoveZ(peak.at, approach, "to the walk's peak")


def _walk_passed_a_peak(scores: list[float], min_contrast: float) -> bool:
    """A real peak, and two frames past it well down its far side: no need to walk further."""
    finite = [s for s in scores if np.isfinite(s)]
    if len(finite) < 4 or len(finite) != len(scores):
        return False
    best = int(np.argmax(scores))
    floor = min(scores)
    if best > len(scores) - 3 or scores[best] < floor * min_contrast:
        return False
    half = floor + 0.5 * (scores[best] - floor)
    return all(s < half for s in scores[-2:])


# -- a run ------------------------------------------------------------------------------------------


def focus_plan(profile: Profile, start: str = "coarse") -> Plan:
    """From ``start`` to near focus. Raises :class:`RunFailed` when it cannot honestly say it got there."""
    if start not in STARTS:
        raise ValueError(f"a run starts at {' or '.join(STARTS)}, not {start!r}")
    home = yield ReadPosition()
    run = _Run(profile, home)
    yield Say("home", {"objective_m": home.objective_m, "z_m": home.z_m, "field_m": home.field_m})
    trouble: str | None = None
    walked = False
    if start != "fine":
        # The height is read with the objective at its zero, which leaves it the whole +-limit for the
        # rest.
        yield SetObjective(0.0, "the Z stages read the height with the objective at zero")
        if start == "coarse":
            trouble = yield from _z_pair(run, "coarse", profile.coarse)
        if trouble is None:
            trouble = yield from _z_pair(run, "medium", profile.medium)
    result: tuple[float, float] | str = trouble or ""
    if trouble is None:
        result = yield from _objective_stage(run)
    if isinstance(result, str):
        if start == "fine":
            raise RunFailed(
                f"{result}. This run was told not to move Z: run it again from medium or coarse"
            )
        yield Say("fallback", {"why": result})
        walked = True
        yield from _walk(run)
        yield SetObjective(0.0, "the objective pair starts from zero")
        result = yield from _objective_stage(run)
        if isinstance(result, str):
            raise RunFailed(f"{result}, after the walk too: no focus here")
    rings, peak = result
    yield SetField(profile.end_field_m)
    return {
        "near_focus": True,
        "objective_m": peak,
        "rings_objective_m": rings,
        "rulers_differ_m": abs(rings - peak),
        "walked": walked,
        "start": start,
    }


__all__ = [
    "STARTS",
    "MoveZ",
    "Plan",
    "Position",
    "ReadPosition",
    "Say",
    "SetField",
    "SetObjective",
    "TakeFrame",
    "Taken",
    "focus_plan",
]
