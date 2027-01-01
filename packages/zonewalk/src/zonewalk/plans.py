"""The workflows, as generators that yield intent. The driver does the work.

A plan never opens the beam, reads a clock or checks a budget, so it cannot forget to. It says what it
wants next and gets the answer back. What it has found so far goes in ``progress``, which a run's result
carries however the run ends: a walk that ran out of budget still says where it got to.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .backends import ColumnState
from .errors import RunFailed
from .geometry import (
    frame_offset_nm,
    has_structure,
    park_at,
    register,
    shared_sharpness,
    shares_a_window,
    stage_move_um,
)
from .kikuchi import Reading
from .pole import PoleReading
from .profile import Profile
from .zone import (
    Cell,
    best_cell,
    broyden,
    choose_target,
    fit_bend,
    has_fresh_square,
    neighbours,
    newton_step,
    patch,
)


@dataclass(frozen=True)
class ReadState:
    """The column's state, read now."""


@dataclass(frozen=True)
class Look:
    """Open the beam on the camera at this park, read it, close the beam. ``None``: where it is parked."""

    label: str
    park: tuple[float, float] | None = None


@dataclass(frozen=True)
class Frame:
    """One HAADF frame of the field."""

    label: str


@dataclass(frozen=True)
class SetPark:
    """Move the blanked probe."""

    park: tuple[float, float]
    why: str


@dataclass(frozen=True)
class MoveStage:
    """A relative stage move, um."""

    dx_um: float
    dy_um: float
    why: str


@dataclass(frozen=True)
class Moved:
    """The specimen sits this far from where it did when the ledger began, by the frames."""

    shift_nm: tuple[float, float]


@dataclass(frozen=True)
class Note:
    """Something for the record."""

    text: str


@dataclass(frozen=True)
class PoleLook:
    """A raw FluCam look at this park: the HAADF detector out, the beam open, the beam closed, the detector in,
    each read back by the driver. ``None``: where it is parked."""

    label: str
    park: tuple[float, float] | None = None


@dataclass(frozen=True)
class Tilt:
    """A relative stage tilt, degrees. The driver sends alpha, then beta, never both at once, and reads each back."""

    dalpha_deg: float
    dbeta_deg: float
    why: str


@dataclass(frozen=True)
class MoveZ:
    """A relative Z move, um."""

    dz_um: float
    why: str


@dataclass(frozen=True)
class RecallTiltMap:
    """The tilt map stored for this place, if it is fresh: px per degree, columns alpha and beta. Else ``None``."""


@dataclass(frozen=True)
class StoreTiltMap:
    """Keep the tilt map for the next run at this place."""

    jacobian: tuple[tuple[float, float], tuple[float, float]]


Intent = (
    ReadState | Look | Frame | SetPark | MoveStage | Moved | Note | PoleLook | Tilt | MoveZ | RecallTiltMap
    | StoreTiltMap
)
Plan = Generator[Intent, Any, dict[str, Any]]

#: What a look found.
ON_ZONE, POLE, NO_POLE, PLAIN_DISC, NO_PATTERN = "on_zone", "pole", "no_pole", "plain_disc", "no_pattern"


@dataclass(frozen=True)
class LookResult:
    """A look, as the driver hands it to a plan."""

    verdict: str
    park: tuple[float, float]
    reading: Reading | None = None
    pole_mrad: tuple[float, float] | None = None
    mrad_per_px: float = 0.0
    why: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"verdict": self.verdict, "park": list(self.park)}
        if self.why:
            out["why"] = self.why
        if self.reading is not None:
            r = self.reading
            out.update(
                fan=r.fan,
                fan_at_centre=r.fan_at_centre,
                contrast=r.contrast,
                bands=r.bands,
                s90=r.s90,
                s180=r.s180,
                disc_mrad=r.disc.r * self.mrad_per_px,
            )
        if self.pole_mrad is not None:
            pole = np.hypot(*self.pole_mrad)
            out.update(
                pole_mrad=list(self.pole_mrad),
                pole_off_mrad=float(pole),
                pole_off_deg=float(np.degrees(pole * 1e-3)),
            )
        return out


@dataclass(frozen=True)
class PoleLookResult:
    """A FluCam look, as the driver hands it to a plan. ``reading`` is ``None`` when there was no disc."""

    park: tuple[float, float]
    reading: PoleReading | None
    px_per_deg: float
    why: str = ""

    @property
    def pole(self) -> np.ndarray | None:
        if self.reading is None or self.reading.pole_px is None:
            return None
        return np.array(self.reading.pole_px, dtype=float)

    @property
    def problem(self) -> str:
        """Why there is no pole, or ``""``."""
        if self.reading is None:
            return self.why or "no reading"
        return self.reading.why

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"park": list(self.park)}
        if self.reading is not None:
            out.update(self.reading.to_dict(self.px_per_deg))
        if self.why:
            out["why"] = self.why
        return out


def classify(reading: Reading, *, on_zone_s90: float, bands_min: float) -> str:
    """What a reading says about the place. A plain disc is first: it is four-fold about its own centre."""
    if reading.bands < bands_min:
        return PLAIN_DISC
    if reading.s90 >= on_zone_s90:
        return ON_ZONE
    return POLE if reading.pole_px is not None else NO_POLE


# -- one look ---------------------------------------------------------------------------------------


def look_plan(profile: Profile, progress: dict[str, Any]) -> Plan:
    """Where is the zone from here? One look where the probe is parked."""
    if profile.policy.camera == "flucam":
        return (yield from _flucam_look(profile, progress))
    result = yield Look("look")
    progress["look"] = result.to_dict()
    if result.verdict == NO_PATTERN:
        raise RunFailed(result.why)
    return {"reason": _say(result, profile)}


def _flucam_look(profile: Profile, progress: dict[str, Any]) -> Plan:
    result: PoleLookResult = yield PoleLook("look")
    progress["look"] = result.to_dict()
    if result.reading is None:
        raise RunFailed(result.why)
    if result.pole is None:
        return {"reason": result.problem}
    r = result.reading
    off = float(np.hypot(*result.pole))
    return {
        "reason": (
            f"the pole is {off:.0f} px from the disc centre, about {off / result.px_per_deg:.2f} deg by the profile's "
            f"scale, toward ({r.pole_px[0]:+.0f}, {r.pole_px[1]:+.0f}) px; {r.bands} bands meet there"
        )
    }


def _say(result: LookResult, profile: Profile) -> str:
    r = result.reading
    if result.verdict == PLAIN_DISC:
        return "a plain disc: no bands here. Vacuum, or not crystal"
    if result.verdict == ON_ZONE:
        return f"on the zone here: a star, four-fold {r.s90:.2f}"
    if result.verdict == POLE:
        off = np.hypot(*result.pole_mrad)
        return (
            f"the pole is {off:.1f} mrad ({np.degrees(off * 1e-3):.2f} deg) from the disc centre; four-fold "
            f"{r.s90:.2f}. Its direction is sharper than its distance"
        )
    return (
        f"no pole and no star here (fan {r.fan:.2f} under {profile.camera.fan_min}, four-fold {r.s90:.2f}): "
        "the zone is further than this can see, or this is not a zone it knows"
    )


# -- the walk ---------------------------------------------------------------------------------------


@dataclass
class _Walker:
    """A walk's memory: everywhere it looked, in the park's axes, nm."""

    profile: Profile
    progress: dict[str, Any]
    field_nm: float
    start_nm: np.ndarray
    looks_nm: list[np.ndarray] = field(default_factory=list)
    poles: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def park_of(self, position_nm: np.ndarray) -> tuple[float, float]:
        return (float(position_nm[0] / self.field_nm), float(position_nm[1] / self.field_nm))

    def look(self, label: str, position_nm: np.ndarray) -> Generator[Intent, Any, LookResult]:
        away = float(np.hypot(*(position_nm - self.start_nm)))
        if away > self.profile.walk.reach_nm:
            raise RunFailed(
                f"the next look is {away:.0f} nm from the start, past the walk's reach of "
                f"{self.profile.walk.reach_nm:.0f} nm: the bend is weaker here than it looks, or a large "
                "tilt is what is needed, and a large tilt is the operator's"
            )
        result = yield Look(label, self.park_of(position_nm))
        self.looks_nm.append(position_nm.copy())
        self.progress["path"].append({"label": label, **result.to_dict()})
        if result.pole_mrad is not None:
            self.poles.append((position_nm.copy(), np.array(result.pole_mrad)))
        return result

    def bend(self) -> None:
        """The map from what has been read: reported, and not steered by."""
        if len(self.poles) < 3:
            return
        fit = fit_bend(np.array([p for p, _ in self.poles]), np.array([q for _, q in self.poles]))
        if fit is None:
            return
        self.progress["bend"] = {
            "n": fit.n,
            "gradients_deg_per_um": list(fit.gradients_deg_per_um),
            "rms_mrad": fit.rms_mrad,
            "zero_park": None if fit.zero_nm is None else list(self.park_of(np.array(fit.zero_nm))),
            "jacobian_mrad_per_nm": [list(row) for row in fit.jacobian_mrad_per_nm],
        }


def walk_plan(profile: Profile, progress: dict[str, Any]) -> Plan:
    """Walk the parked probe to the on-zone patch at fixed tilt, and leave it blanked on a fresh place in it."""
    state: ColumnState = yield ReadState()
    field_nm = float(state.field_nm)
    start = np.array(state.park) * field_nm
    walk = _Walker(profile, progress, field_nm, start)
    progress["path"] = []
    progress["park_goal"] = list(state.park)
    settings = profile.walk

    here = start
    result = yield from walk.look("hunt0", here)
    if result.verdict in (NO_PATTERN, PLAIN_DISC):
        raise RunFailed(result.why or _say(result, profile))
    if result.verdict == NO_POLE:
        raise RunFailed(_say(result, profile))

    arrived = result.verdict == ON_ZONE
    if not arrived:
        pole = np.array(result.pole_mrad)
        slopes = np.zeros((2, 2))
        for k, axis in enumerate("xy"):
            offset = np.zeros(2)
            offset[k] = settings.test_step_nm
            test = yield from walk.look(f"hunt_d{axis}", here + offset)
            if test.verdict == ON_ZONE:
                here, arrived = here + offset, True
                result = test
                break
            if test.pole_mrad is None:
                raise RunFailed(
                    f"no pole on the test move along {axis}: {test.why or _say(test, profile)}"
                )
            slopes[:, k] = (np.array(test.pole_mrad) - pole) / settings.test_step_nm
        walk.bend()

    rounds = 0
    while not arrived:
        if float(np.hypot(*pole)) <= settings.tol_mrad:
            yield Note(f"the pole is within {settings.tol_mrad} mrad: no more steps, the scan decides")
            break
        rounds += 1
        if rounds > settings.rounds:
            off = float(np.hypot(*pole))
            if off > settings.near_mrad:
                raise RunFailed(f"not on the zone after {settings.rounds} steps: the pole is {off:.1f} mrad off")
            yield Note(f"out of steps with the pole {off:.1f} mrad off, near enough to ask the scan")
            break
        try:
            step = newton_step(slopes, pole, settings.fraction, settings.max_step_nm)
        except np.linalg.LinAlgError as exc:
            raise RunFailed("the pole does not change with position: the map is singular") from exc
        result = yield from walk.look(f"hunt{rounds}", here + step)
        if result.verdict != ON_ZONE and result.pole_mrad is None:
            yield Note(f"no pole at step {rounds}: half the step back")
            step = 0.5 * step
            result = yield from walk.look(f"hunt{rounds}b", here + step)
            if result.verdict != ON_ZONE and result.pole_mrad is None:
                raise RunFailed(f"lost the pole: {result.why or _say(result, profile)}")
        here = here + step
        progress["park_goal"] = list(walk.park_of(here))
        if result.verdict == ON_ZONE:
            arrived = True
            break
        slopes = broyden(slopes, step, np.array(result.pole_mrad) - pole)
        pole = np.array(result.pole_mrad)
        walk.bend()
    walk.bend()

    progress["park_goal"] = list(walk.park_of(here))
    target = yield from _scan(walk, here, result)
    return {"reason": f"on the zone: the probe is blanked on {target.how}"}


def _scan(walk: _Walker, origin: np.ndarray, first: LookResult) -> Generator[Intent, Any, Any]:
    """A grid of looks about ``origin``, scored by four-fold symmetry; no place looked at twice."""
    profile, progress = walk.profile, walk.progress
    step, s90_min = profile.scan.step_nm, profile.camera.on_zone_s90
    cells: dict[tuple[int, int], Cell] = {}
    if first.reading is not None:
        cells[(0, 0)] = Cell(0, 0, first.reading.s90, first.reading.s180)
    centre = (0, 0)
    for _ in range(profile.scan.passes):
        for i, j in neighbours(*centre):
            if (i, j) in cells:
                continue
            position = origin + np.array([i, j]) * step
            result = yield from walk.look(f"scan_{i:+d}_{j:+d}", position)
            s90 = -1.0 if result.reading is None or result.verdict == PLAIN_DISC else result.reading.s90
            s180 = 0.0 if result.reading is None else result.reading.s180
            cells[(i, j)] = Cell(i, j, s90, s180)
        walk.bend()
        best = best_cell(cells)
        progress["park_goal"] = list(walk.park_of(origin + np.array([best.i, best.j]) * step))
        progress["zone"] = _zone_summary(walk, cells, origin)
        if has_fresh_square(cells, s90_min) or (best.i, best.j) == centre:
            break
        centre = (best.i, best.j)
    best = best_cell(cells)
    target = choose_target(
        cells, origin_nm=origin, step_nm=step, s90_min=s90_min, looks_nm=walk.looks_nm
    )
    if target is None:
        raise RunFailed(
            f"no star: the best four-fold is {best.s90:.2f}, under {s90_min}. The probe is left blanked on "
            "that look. A lower score may still be the zone on a poor frame: look at the record"
        )
    progress["zone"]["target"] = {
        "park": list(walk.park_of(np.array([target.x_nm, target.y_nm]))),
        "how": target.how,
        "mean_s90": target.mean_s90,
        "nearest_look_nm": target.nearest_look_nm,
    }
    progress["park_goal"] = progress["zone"]["target"]["park"]
    return target


def _zone_summary(walk: _Walker, cells: dict[tuple[int, int], Cell], origin: np.ndarray) -> dict[str, Any]:
    step, s90_min = walk.profile.scan.step_nm, walk.profile.camera.on_zone_s90
    best = best_cell(cells)
    on_zone = patch(cells, s90_min)
    across = 0.0
    if on_zone:
        across = step * (1 + max(max(c.i for c in on_zone) - min(c.i for c in on_zone),
                                 max(c.j for c in on_zone) - min(c.j for c in on_zone)))
    return {
        "best": {
            "park": list(walk.park_of(origin + np.array([best.i, best.j]) * step)),
            "s90": best.s90,
            "s180": best.s180,
        },
        "cells_on_zone": len(on_zone),
        "cells_read": len(cells),
        "across_at_least_nm": across,
    }


# -- centring ---------------------------------------------------------------------------------------


def centre_plan(profile: Profile, progress: dict[str, Any]) -> Plan:
    """Bring the spot under the parked probe to the field's centre, and check the zone came with it.

    Stage moves by the stage map, each checked by a frame registered against one taken first. No tilt, so even
    the contours hold still. The probe is put back on the spot at the end, whatever happens. Image shift, the
    finer control, is refused in STEM on the column this was written for.
    """
    settings, frames = profile.centre, profile.frame
    state: ColumnState = yield ReadState()
    field_nm = float(state.field_nm)
    park = np.array(state.park)
    start = frame_offset_nm(park, field_nm)
    stage_map = np.array(settings.stage_map, dtype=float)
    nm_per_px = field_nm / frames.px
    progress["moves"] = []
    progress["start_nm"] = [float(v) for v in start]

    reference = yield Frame("centre_ref")
    if not has_structure(reference, frames.min_structure):
        raise RunFailed("the reference frame is noise only: no beam on the specimen? Column valves, blanker")

    off = start.copy()
    progress["residual_nm"] = float(np.hypot(*off))
    rounds = 0
    while float(np.hypot(*off)) > settings.tol_nm:
        rounds += 1
        if rounds > settings.rounds:
            raise RunFailed(
                f"still {float(np.hypot(*off)):.0f} nm off after {settings.rounds} moves; the probe is back on "
                "the spot"
            )
        move = stage_move_um(off, stage_map)
        yield MoveStage(float(move[0]), float(move[1]), f"centring, round {rounds}")
        image = yield Frame(f"centre{rounds}")
        if not has_structure(image, frames.min_structure):
            raise RunFailed("the frame after a stage move is noise only: no beam on the specimen?")
        dx, dy, quality = register(reference, image)
        if quality < frames.min_quality:
            raise RunFailed(
                f"the frame after a stage move does not register (quality {quality:.1f} under "
                f"{frames.min_quality:g}): the spot's place is not known. The stage stays where it is"
            )
        shift = np.array([dx, dy]) * nm_per_px
        new = start + shift
        yield Moved((float(shift[0]), float(shift[1])))
        progress["moves"].append(
            {"stage_um": [float(move[0]), float(move[1])], "off_nm": [float(new[0]), float(new[1])],
             "quality": quality}
        )
        worse = float(np.hypot(*new)) > 1.25 * float(np.hypot(*off)) + 50.0
        off = new
        progress["residual_nm"] = float(np.hypot(*off))
        progress["park_goal"] = [float(v) for v in park_at(off, field_nm)]
        if worse:
            raise RunFailed(
                f"a stage move took the spot further off, to {float(np.hypot(*off)):.0f} nm: is the stage map "
                "this column's? No more moves"
            )

    on_spot = park_at(off, field_nm)
    progress["park_goal"] = [float(v) for v in on_spot]
    yield SetPark((float(on_spot[0]), float(on_spot[1])), "back on the spot")

    if settings.verify_offset_nm > 0.0:
        beside = park_at(off + np.array([settings.verify_offset_nm, 0.0]), field_nm)
        check = yield Look("check", (float(beside[0]), float(beside[1])))
        progress["check"] = check.to_dict()
        yield SetPark((float(on_spot[0]), float(on_spot[1])), "back on the spot")
        reading = check.reading
        if reading is None or check.verdict == PLAIN_DISC or reading.s90 < settings.verify_s90:
            said = "no reading" if reading is None else f"four-fold {reading.s90:.2f}"
            raise RunFailed(
                f"centred to {float(np.hypot(*off)):.0f} nm, but the check look {settings.verify_offset_nm:.0f} "
                f"nm beside the spot reads {said}, under {settings.verify_s90}: the zone did not come with it"
            )
    return {"reason": f"the spot is {float(np.hypot(*off)):.0f} nm from the field's centre"}


# -- the tilt to the zone ---------------------------------------------------------------------------


def _spiral(step_nm: float) -> Iterator[np.ndarray]:
    """Offsets on a square spiral, ``step_nm`` apart: a fresh spot for every look, all near the first."""
    x = y = 0
    yield np.zeros(2)
    leg, direction = 1, (1, 0)
    while True:
        for _ in range(2):
            for _ in range(leg):
                x, y = x + direction[0], y + direction[1]
                yield np.array([x, y], dtype=float) * step_nm
            direction = (-direction[1], direction[0])
        leg += 1


@dataclass
class _Tilter:
    """A tilt run's memory: the frame to find the field by, where the looks go, and what was read."""

    profile: Profile
    progress: dict[str, Any]
    field_nm: float
    home_nm: np.ndarray
    reference: np.ndarray
    spots: Iterator[np.ndarray]
    #: How far the field sits from where the first frame had it, nm, by the last registration: the looks go there.
    offset_nm: np.ndarray = field(default_factory=lambda: np.zeros(2))
    #: The height the beta steps since the last Z scan predict, um: summed until it is worth a scan.
    unscanned_um: float = 0.0

    def look(self, label: str) -> Generator[Intent, Any, PoleLookResult]:
        park = park_at(self.home_nm + self.offset_nm + next(self.spots), self.field_nm)
        result: PoleLookResult = yield PoleLook(label, (float(park[0]), float(park[1])))
        entry = {"label": label, **result.to_dict()}
        self.progress["path"].append(entry)
        self.progress["pole"] = entry
        if result.pole is None:
            raise RunFailed(f"look {label} found no pole: {result.problem}")
        return result

    def tilt(self, step: np.ndarray, why: str) -> Generator[Intent, Any, np.ndarray]:
        """Tilt, find the height again after beta, bring the field back. The tilt that was read back."""
        settings = self.profile.tilt
        before: ColumnState = yield ReadState()
        yield Tilt(float(step[0]), float(step[1]), why)
        after: ColumnState = yield ReadState()
        actual = np.array(
            [after.tilt_deg["alpha"] - before.tilt_deg["alpha"], after.tilt_deg["beta"] - before.tilt_deg["beta"]]
        )
        self.progress["tilts"].append({"why": why, "sent_deg": [float(v) for v in step],
                                       "read_deg": [float(v) for v in actual]})
        if actual[1] != 0.0:
            # A specimen x um from beta's axis rises by x tan(beta): 4.4 um/deg on one lamella, about 0 on the next.
            # What a step predicts is summed until it reaches z_min_height_um: a step too small to scan for still
            # moves the height, and a Z move under 0.3 um does not land, so small ones are not made one by one.
            arm_um = float(before.stage_um["x"]) - settings.beta_axis_x_um
            self.unscanned_um += -arm_um * float(np.tan(np.radians(actual[1])))
            self.progress["tilts"][-1]["unscanned_um"] = self.unscanned_um
            if abs(self.unscanned_um) >= settings.z_min_height_um:
                predicted, self.unscanned_um = self.unscanned_um, 0.0
                yield from self.refind_z(predicted)
        yield from self.reregister()
        return actual

    def refind_z(self, predicted_um: float) -> Generator[Intent, Any, None]:
        """The height after a beta step: overview frames about the predicted Z, each approached from below (Z backlash
        is 0.8 to 1 um), the sharpest by a parabola. Past an end, on to where the height is."""
        t = self.profile.tilt
        here = 0.0
        scan: dict[str, Any] = {"predicted_um": predicted_um, "frames": []}
        self.progress["z_scans"].append(scan)

        def go(to: float) -> Generator[Intent, Any, None]:
            nonlocal here
            if to < here - 1e-9:
                yield MoveZ(to - t.z_backlash_um - here, "below the next Z, to come up to it")
                here = to - t.z_backlash_um
            if abs(to - here) > 1e-9:
                yield MoveZ(to - here, "the Z scan after a beta step")
                here = to

        offsets: list[float] = []
        scores: list[float] = []
        frames: list[np.ndarray] = []
        shifts: list[tuple[float, float]] = []

        def rescore() -> None:
            # Every frame scored on the same part of the specimen: a Z move moves the field (y with Z, and the
            # tilt's own share), and a bright edge leaving it moved a scan's peak by 1.2 um on the twin (AutoACEM
            # DESIGN §3.35). The window is the first frame's, less the largest shift yet, found in each frame.
            scores[:] = shared_sharpness(frames, shifts)
            scan["scored_on"] = "one window" if shares_a_window(frames[0].shape, shifts) else "whole frames"
            for entry, score in zip(scan["frames"], scores, strict=True):
                entry["sharpness"] = score

        def sweep(points: np.ndarray) -> Generator[Intent, Any, None]:
            for z in np.sort(points):
                yield from go(float(z))
                frame = yield Frame(f"z{len(self.progress['z_scans'])}_{len(offsets)}")
                frame = np.asarray(frame, dtype=float)
                if frames:
                    dx, dy, quality = register(frames[0], frame)
                    shift = (dx, dy) if quality >= self.profile.frame.min_quality else (0.0, 0.0)
                else:
                    shift, quality = (0.0, 0.0), float("inf")
                offsets.append(float(z))
                frames.append(frame)
                shifts.append((float(shift[0]), float(shift[1])))
                scan["frames"].append({"offset_um": float(z), "sharpness": 0.0,
                                       "shift_px": [float(shift[0]), float(shift[1])],
                                       "registered": bool(quality >= self.profile.frame.min_quality)})
                scores.append(0.0)
                rescore()

        half, step = t.z_scan_half_um, t.z_scan_step_um
        yield from sweep(predicted_um + np.arange(-half, half + 1e-9, step))
        for _ in range(t.z_scan_extend):
            order = np.argsort(offsets)
            k = int(np.argmax(np.array(scores)[order]))
            if 0 < k < len(order) - 1:
                break
            side = 1.0 if k else -1.0
            edge = offsets[order[k]]
            yield from sweep(edge + side * step * np.arange(1.0, 3.0))
        z, s = np.array(offsets), np.array(scores)
        order = np.argsort(z)
        z, s = z[order], s[order]
        k = int(np.argmax(s))
        if k in (0, len(z) - 1):
            raise RunFailed(
                f"the sharpest frame of the Z scan is at its end, {z[k]:+.1f} um from where it began: the height moved "
                "more than the distance from beta's axis says, or the field holds nothing to focus on. Find Z by hand"
            )
        peak = float(s[k] / max(float(s.min()), 1e-12))
        scan["peak_over_least"] = peak
        if peak < t.z_peak_min:
            raise RunFailed(
                f"the Z scan has no clear sharpest frame (its peak is {peak:.2f} times its least, under "
                f"{t.z_peak_min}): read its frames, and find Z by hand"
            )
        a, b, c = s[k - 1], s[k], s[k + 1]
        d = a - 2.0 * b + c
        best = float(z[k] + (0.0 if d >= 0.0 else 0.5 * (a - c) / d * (z[k + 1] - z[k])))
        yield from go(best)
        scan["moved_um"] = best

    def reregister(self) -> Generator[Intent, Any, None]:
        """Bring the field back near where the first frame had it, by x, y stage moves, and the probe the rest of
        the way: stage steps under 0.3 um are lost, and a park is exact to a frame's pixel."""
        t, frames = self.profile.tilt, self.profile.frame
        nm_per_px = self.field_nm / frames.px
        stage_map = np.array(self.profile.centre.stage_map, dtype=float)
        for k in range(1, t.register_rounds + 1):
            image = yield Frame(f"reg{len(self.progress['registered'])}")
            if not has_structure(image, frames.min_structure):
                raise RunFailed("the frame after a tilt is noise only: no beam on the specimen, or HAADF out?")
            dx, dy, quality = register(self.reference, image)
            if quality < frames.min_quality:
                raise RunFailed(
                    f"the field after the tilt does not register against the frame taken before it (quality "
                    f"{quality:.1f} under {frames.min_quality:g}): it moved past the window's edge, or more than "
                    "half the field. The stage stays where it is"
                )
            shift = np.array([dx, dy]) * nm_per_px
            yield Moved((float(shift[0]), float(shift[1])))
            self.offset_nm = shift
            self.progress["park_goal"] = [float(v) for v in park_at(self.home_nm + shift, self.field_nm)]
            off = float(np.hypot(*shift))
            self.progress["registered"].append({"off_nm": [float(v) for v in shift], "quality": quality})
            if off <= t.register_tol_nm:
                return
            if k == t.register_rounds:
                raise RunFailed(f"the field is still {off:.0f} nm from where it was after {k - 1} moves")
            move = stage_move_um(shift, stage_map)
            yield MoveStage(float(move[0]), float(move[1]), "the field back after a tilt")


def _map_problem(jac: np.ndarray, profile: Profile) -> str | None:
    """Why a measured tilt map is not one to steer by, or ``None``."""
    t, nominal = profile.tilt, profile.flucam.px_per_deg
    for k, axis in enumerate(("alpha", "beta")):
        size = float(np.hypot(*jac[:, k]))
        if not nominal / t.map_ratio <= size <= nominal * t.map_ratio:
            return (
                f"a degree of {axis} moved the pole {size:.1f} px, not about {nominal:g}: the camera length is not "
                "the profile's, the stage did not move, or the pole was misread"
            )
    cosine = float(jac[:, 0] @ jac[:, 1] / (np.hypot(*jac[:, 0]) * np.hypot(*jac[:, 1])))
    angle = float(np.degrees(np.arccos(np.clip(abs(cosine), 0.0, 1.0))))
    if angle < t.map_min_angle_deg:
        return f"alpha and beta move the pole along lines {angle:.0f} deg apart: the map cannot be inverted"
    return None


def _measure_map(run: _Tilter, result: PoleLookResult) -> Generator[Intent, Any, tuple[np.ndarray, PoleLookResult]]:
    """The map afresh: a test tilt of alpha, a look, a test tilt of beta, a look. Away from the bound."""
    profile = run.profile
    t = profile.tilt
    pole = result.pole
    columns = []
    for k, axis in enumerate(("alpha", "beta")):
        now: ColumnState = yield ReadState()
        step = np.zeros(2)
        fits = now.tilt_beyond(axis, now.tilt_deg[axis] + t.test_step_deg, profile.limits.alpha_deg) is None
        step[k] = t.test_step_deg if fits else -t.test_step_deg
        actual = yield from run.tilt(step, f"the test tilt of {axis}")
        if abs(actual[k]) < 0.5 * abs(step[k]) or abs(actual[1 - k]) > t.readback_deg:
            raise RunFailed(f"the test tilt of {axis} read back {actual.tolist()} deg for {step.tolist()}")
        result = yield from run.look(f"tilt_test_{axis}")
        columns.append((result.pole - pole) / actual[k])
        pole = result.pole
    jac = np.column_stack(columns)
    run.progress["map"] = {"px_per_deg": jac.tolist(), "from": "measured"}
    problem = _map_problem(jac, profile)
    if problem:
        raise RunFailed(f"the tilt map is not one to steer by: {problem}")
    yield StoreTiltMap(tuple(tuple(float(v) for v in row) for row in jac))
    return jac, result


def tilt_plan(profile: Profile, progress: dict[str, Any]) -> Plan:
    """Tilt the stage until the pole sits on the disc: look, step by the tilt map, find Z and the field again, look.

    The map is the pole's motion per degree of alpha and of beta. It starts from the one stored for this place if
    that is fresh, else from the profile's, so a run spends no looks on test tilts. Every step
    corrects it from where the pole went (Broyden). Only a first step that lands far from its prediction has the map
    measured afresh, by a test tilt of each axis. A step is capped, and a zone the map puts past alpha's bound, or past what
    the column reads for beta, is refused.
    """
    t, frames = profile.tilt, profile.frame
    state: ColumnState = yield ReadState()
    field_nm = float(state.field_nm)
    progress["tilt_start_deg"] = dict(state.tilt_deg)
    progress["park_goal"] = list(state.park)
    progress.update(path=[], tilts=[], steps=[], z_scans=[], registered=[])
    reference = yield Frame("tilt_ref")
    if not has_structure(reference, frames.min_structure):
        raise RunFailed("the reference frame is noise only: no beam on the specimen, or the HAADF detector out?")
    run = _Tilter(profile, progress, field_nm, frame_offset_nm(np.array(state.park), field_nm), reference,
                  _spiral(t.look_spacing_nm))

    result = yield from run.look("tilt0")
    pole = result.pole
    stored = yield RecallTiltMap()
    if stored is not None:
        jac, source = np.array(stored, dtype=float), "stored"
    else:
        jac, source = np.column_stack([t.map_alpha_px_per_deg, t.map_beta_px_per_deg]).astype(float), "profile"
    progress["map"] = {"px_per_deg": jac.tolist(), "from": source}
    steps, measured = 0, False
    for rounds in range(1, t.rounds + 2):
        now: ColumnState = yield ReadState()
        here = np.array([now.tilt_deg["alpha"], now.tilt_deg["beta"]])
        need = -np.linalg.solve(jac, pole)
        remaining = float(np.hypot(*need))
        progress["remaining_deg"] = remaining
        progress["zone_at_deg"] = [float(v) for v in here + need]
        if remaining <= t.tol_deg:
            if steps and not measured and _map_problem(jac, profile) is None:
                yield StoreTiltMap(tuple(tuple(float(v) for v in row) for row in jac))
            how = "on the zone already: no tilt" if not steps else f"on the zone after {steps} steps"
            return {"reason": _arrived(result, remaining, how)}
        target = here + need
        for axis, value in (("alpha", float(target[0])), ("beta", float(target[1]))):
            problem = now.tilt_beyond(axis, value, profile.limits.alpha_deg)
            if problem:
                raise RunFailed(f"the zone is at alpha {target[0]:+.1f}, beta {target[1]:+.1f} deg by the map: {problem}")
        if rounds > t.rounds:
            raise RunFailed(f"not on the zone after {t.rounds} steps: {remaining:.2f} deg to go by the map")
        step = t.fraction * need
        step *= min(1.0, t.max_step_deg / float(np.max(np.abs(step))))
        actual = yield from run.tilt(step, f"step {rounds}")
        result = yield from run.look(f"tilt{rounds}")
        steps += 1
        predicted, moved = jac @ actual, result.pole - pole
        miss = float(np.hypot(*(moved - predicted)) / max(float(np.hypot(*predicted)), 1e-9))
        progress["steps"].append({
            "tilt_deg": [float(v) for v in actual], "predicted_px": [float(v) for v in predicted],
            "moved_px": [float(v) for v in moved], "miss": miss,
        })
        pole = result.pole
        if steps == 1 and miss > t.map_misbehave:
            yield Note(
                f"the first step moved the pole ({moved[0]:+.0f}, {moved[1]:+.0f}) px against "
                f"({predicted[0]:+.0f}, {predicted[1]:+.0f}) predicted: the map is measured afresh"
            )
            jac, result = yield from _measure_map(run, result)
            pole, measured = result.pole, True
            continue
        if float(actual @ actual) > 1e-9:
            jac = broyden(jac, actual, moved)
            origin = progress["map"]["from"].split(",")[0]
            progress["map"] = {"px_per_deg": jac.tolist(), "from": f"{origin}, corrected"}
    raise AssertionError("unreachable")  # pragma: no cover


def _arrived(result: PoleLookResult, remaining: float | None, how: str) -> str:
    r = result.reading
    off = float(np.hypot(*result.pole))
    by_map = "" if remaining is None else f", {remaining:.2f} deg by the map"
    return (
        f"{how}: the pole is {off:.0f} px from the disc centre{by_map}; {r.bands} bands meet there, four-fold "
        f"{r.fourfold:.2f} about the disc"
    )


PLANS = {"look": look_plan, "walk": walk_plan, "centre": centre_plan, "tilt": tilt_plan}

__all__ = [
    "NO_PATTERN",
    "NO_POLE",
    "ON_ZONE",
    "PLAIN_DISC",
    "PLANS",
    "POLE",
    "Frame",
    "Intent",
    "Look",
    "LookResult",
    "MoveStage",
    "MoveZ",
    "Moved",
    "Note",
    "Plan",
    "PoleLook",
    "PoleLookResult",
    "ReadState",
    "RecallTiltMap",
    "SetPark",
    "StoreTiltMap",
    "Tilt",
    "centre_plan",
    "classify",
    "look_plan",
    "tilt_plan",
    "walk_plan",
]
