"""The fine tune: on the crystal, from the image. Press start, and A2, A1 and C1 are tuned.

After the tune on amorphous Pt and the move to the crystal, the corrector's own measurements break, so
the image is the instrument. A2 goes by the corrector, read on the columns' three-fold shape in the
averaged unit cell. A1 goes by the condenser stigmator and C1 by the objective, read on the high-order
lattice. A2 goes first, because a write of it brings A1 along (m = 2 went 0.017 to 0.036 across one).

What real frames of SrTiO3 [001] taught it:

* **The triangle depends on the focus.** With A2 untouched, m = 3 read 0.011 at +4 nm of objective and
  0.043 at -4 nm; with A2 tuned it stayed near 0.01 at every focus. So A2 is judged through focus, on three
  frames of the wider field, whose dose is small.
* **Each field has its own lattice.** The calibration differs by about 0.4 % between 11 and 3 Mx. A cell
  folded by the other field's g smears: m = 3 of 0.042 read 0.016 that way.
* **Two rulers.** A large A2 reads round, because its three-fold part has gone to tails outside the window.
  Only the score says that the probe got worse. So a write must lower m = 3 and keep the score.
* **A fit is measured against itself.** A response no larger than the drift between two looks at the same
  state is not written. A shape that differs across the field is the place, not the probe.

If it goes wrong, run it again on a fresh area, and if that does not mend it, reload the alignment. It
offers no way back of its own: an inverse write does not reliably return the corrector to where it was,
and reloading does.

Like ``engine.py`` this says what to do next and touches nothing.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .engine import Emit, Stats, Write
from .errors import RunFailed
from .lattice import (
    Lattice,
    Shape,
    align,
    fft_limit,
    find_lattice,
    fit_response,
    fold_cell,
    high_order_score,
    read_shape,
    refine_lattice,
    vertex,
)
from .planner import pieces_of
from .profile import Profile

_ELEMENTARY_CHARGE = 1.602176634e-19


@dataclass(frozen=True)
class Look:
    """Scan the crystal: answered with the frames."""

    round: str
    tag: str
    field_m: float
    size_px: int
    dwell_s: float
    frames: int


@dataclass(frozen=True)
class Knob:
    """Move the stigmator (vendor units) or the objective (metres), by this much."""

    round: str
    name: str
    dx: float
    dy: float
    why: str


@dataclass(frozen=True)
class KeepImage:
    """Keep this image with the run: answered with where it went."""

    tag: str
    mean: np.ndarray
    cell: np.ndarray | None


@dataclass(frozen=True)
class FineConfig:
    """A fine tune has nothing to choose, beyond whether to move anything."""

    #: One look, and nothing moved.
    dry_run: bool = False
    #: The columns' site symmetry, when it is less than the lattice alone would allow.
    site_fold: int | None = None
    mode: str = "fine"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_STIG_STEPS = (0, 1, -1, 2, -2, 0)
_FOCUS_STEPS = (0, 1, -1, 2, -2, 3, -3, 0)
_KICK_TAGS = ("ref", "+x", "-x", "+y", "-y", "ref again")
#: The stacks of a run: the first look, the six of A2's response, the one after its write, the last.
_STACKS = 9
#: One reading through focus: at, over and under, a frame each on the wider field.
_THROUGH_FOCUS = (0, 1, -1)


def frame_dose(profile: Profile, size_px: int, dwell_s: float, field_m: float) -> float | None:
    """One frame's dose on its field, e/A^2, if the profile knows the current."""
    current = profile.dose.current_pa
    if current is None:
        return None
    electrons = current * 1e-12 * dwell_s * size_px**2 / _ELEMENTARY_CHARGE
    return electrons / (field_m * 1e10) ** 2


def run_dose(profile: Profile) -> float | None:
    """What a whole run gives the centre of the field, e/A^2, if the profile knows the current."""
    f = profile.fine
    stack = frame_dose(profile, f.size_px, f.shape_dwell_s, f.shape_field_m)
    frame = frame_dose(profile, f.size_px, f.score_dwell_s, f.score_field_m)
    if stack is None or frame is None:
        return None
    scans = f.rounds * (2 * len(_STIG_STEPS) + len(_FOCUS_STEPS))
    return _STACKS * f.shape_frames * stack + (scans + 2 * len(_THROUGH_FOCUS)) * frame


def scan_reach(profile: Profile) -> tuple[float, float]:
    """How far a run can take the stigmator (each axis) and the objective from where it found them."""
    f = profile.fine
    halves = sum(0.5**i for i in range(f.rounds))
    return (
        max(_STIG_STEPS) * f.stig_step * halves,
        (max(_FOCUS_STEPS) * halves + max(_THROUGH_FOCUS)) * f.focus_step_m,
    )


class _Fine:
    def __init__(self, cfg: FineConfig, profile: Profile) -> None:
        self.cfg = cfg
        self.profile = profile
        self.f = profile.fine
        #: The lattice first found, and each field's own, refined from it.
        self.lattice: Lattice | None = None
        self.lattices: dict[float, Lattice] = {}
        self.count = 0
        self.written: list[float] | None = None

    def _say(self, text: str) -> Generator[Any, Any, None]:
        yield Emit("note", {"text": text})

    def _keep_name(self, tag: str) -> str:
        """A file name that every file system takes."""
        self.count += 1
        safe = tag.replace(" ", "_").replace("+", "p").replace("-", "m").replace(".", "_")
        return f"{self.count:03d}_{safe}"

    def _lattice_for(
        self, frame: np.ndarray, px: float, field_m: float
    ) -> Generator[Any, Any, Lattice]:
        found = self.lattices.get(field_m)
        if found is not None:
            return found
        if self.lattice is None:
            found = find_lattice(frame, px, site_fold=self.cfg.site_fold)
            self.lattice = found
        else:
            found = refine_lattice(frame, px, self.lattice)
        self.lattices[field_m] = found
        yield Emit(
            "lattice",
            {
                "g": found.g.tolist(), "fold": found.fold, "spacing_nm": list(found.spacing_nm),
                "field_m": field_m,
            },
        )
        return found

    def _look(
        self, label: str, tag: str, *, offset: np.ndarray | None = None
    ) -> Generator[Any, Any, tuple[dict[int, Shape], float]]:
        """A stack on the small field: the columns' shape, and the lattice."""
        f = self.f
        px = f.shape_field_m * 1e9 / f.size_px
        frames = yield Look(label, tag, f.shape_field_m, f.size_px, f.shape_dwell_s, f.shape_frames)
        mean = align(frames)
        lattice = yield from self._lattice_for(mean, px, f.shape_field_m)
        shapes = read_shape(mean, px, lattice, b=f.bins)
        score = high_order_score(mean, px)
        n = mean.shape[0]
        c0 = n // 8
        cell = fold_cell(mean[c0 : n - c0, c0 : n - c0], px, lattice.g, f.bins)
        limit = fft_limit(mean, px, lattice) if tag in ("survey", "final") else None
        kept = yield KeepImage(self._keep_name(f"{label} {tag}"), mean, cell)
        yield Emit(
            "look",
            {
                "round": label,
                "tag": tag,
                "offset": None if offset is None else offset.tolist(),
                "px_nm": px,
                "shapes": {str(m): s.to_dict() for m, s in shapes.items()},
                "score": score,
                "fold": lattice.fold,
                "limit_pm": limit,
                **(kept or {}),
            },
        )
        return shapes, score

    def _through_focus(
        self, label: str
    ) -> Generator[Any, Any, dict[float, tuple[dict[int, Shape], float]]]:
        """The columns' shape and the score at this focus and a step either side, a frame each."""
        f = self.f
        px = f.score_field_m * 1e9 / f.size_px
        here = 0.0
        out: dict[float, tuple[dict[int, Shape], float]] = {}
        for count in _THROUGH_FOCUS:
            target = count * f.focus_step_m
            if target != here:
                yield self._move(label, "focus", "z", target - here, f"{label}: through focus")
                here = target
            tag = f"z {target * 1e9:+.0f} nm"
            frames = yield Look(label, tag, f.score_field_m, f.size_px, f.score_dwell_s, 1)
            mean = np.asarray(frames[0], dtype=float)
            # The first frame on this field is the one at this focus, the sharpest of the three.
            lattice = yield from self._lattice_for(mean, px, f.score_field_m)
            shapes = read_shape(mean, px, lattice, b=f.bins)
            score = high_order_score(mean, px)
            kept = yield KeepImage(self._keep_name(f"{label} {tag}"), mean, None)
            yield Emit(
                "look",
                {
                    "round": label, "tag": tag, "offset": None, "focus_m": target, "px_nm": px,
                    "shapes": {str(m): s.to_dict() for m, s in shapes.items()},
                    "score": score, "fold": lattice.fold, "limit_pm": None, **(kept or {}),
                },
            )
            out[target] = (shapes, score)
        if here:
            yield self._move(label, "focus", "z", -here, f"{label}: back")
        return out

    def _where_a2_shows(
        self, through: dict[float, tuple[dict[int, Shape], float]]
    ) -> tuple[float, Shape]:
        """Where to read A2's response: where m = 3 stands above the floor, is the probe's and shows
        most, among the foci still sharp enough; failing those, wherever it shows. If it shows nowhere,
        its largest reading, which says why there is nothing to do."""
        f = self.f
        showing = [
            z
            for z, (shapes, _) in through.items()
            if shapes[3].size >= f.min_shape and shapes[3].coherence >= f.min_coherence
        ]
        sharpest = max(score for _, score in through.values())
        sharp = [z for z in showing if sharpest - through[z][1] <= f.focus_score_span]
        pool = sharp or showing or list(through)
        z = max(pool, key=lambda key: through[key][0][3].size)
        return z, through[z][0][3]

    def _skip_reason(self, shape: Shape) -> str | None:
        f = self.f
        assert self.lattice is not None
        if not shape.trusted:
            return (
                f"A2 is left alone: a {self.lattice.fold}-fold site can show m = 3 with a perfect "
                "probe, so it may be the crystal's own"
            )
        if shape.size < f.min_shape:
            return f"A2 is left alone: m = 3 reads {shape.size:.3f} through focus, under {f.min_shape:g}"
        if shape.coherence < f.min_coherence:
            return (
                f"A2 is left alone: m = 3 reads {shape.size:.3f} but differs across the field "
                f"(uniformity {shape.coherence:.2f}): the place, not the probe"
            )
        return None

    def _send(self, value: np.ndarray, why: str) -> Generator[Any, Any, None]:
        if float(np.hypot(*value)) < 1e-13:
            return
        each, pieces = pieces_of("A2", value, self.profile)
        yield Write("A2", "A2", each, pieces, 1.0, why, event="kick")

    @staticmethod
    def _move(label: str, name: str, axis: str, by: float, why: str) -> Knob:
        return Knob(label, name, 0.0 if axis == "y" else by, by if axis == "y" else 0.0, why)

    def _tune_a2(self) -> Generator[Any, Any, None]:
        f = self.f
        through = yield from self._through_focus("A2 focus")
        z, shape = self._where_a2_shows(through)
        why = self._skip_reason(shape)
        if why:
            yield from self._say(why)
            return
        yield from self._say(f"A2: m = 3 reads {shape.size:.3f} at {z * 1e9:+.0f} nm of focus: tuning it there")
        if z:
            yield self._move("A2", "focus", "z", z, "A2: to where it shows")
        k = f.a2_kick_m
        points = ((0.0, 0.0), (k, 0.0), (-k, 0.0), (0.0, k), (0.0, -k), (0.0, 0.0))
        offset = np.zeros(2)
        offsets, readings, scores_at_zero, sizes_at_zero = [], [], [], []
        for tag, point in zip(_KICK_TAGS, points, strict=True):
            target = np.array(point)
            yield from self._send(target - offset, f"A2 kick: {tag}")
            offset = target
            shapes, score = yield from self._look("A2", tag, offset=offset)
            offsets.append(offset.copy())
            readings.append(shapes[3].c)
            if not np.any(target):
                scores_at_zero.append(score)
                sizes_at_zero.append(shapes[3].size)
        fit = fit_response(offsets, readings, kick=k, clip=2 * k, min_ratio=f.min_effect_ratio)
        yield Emit("fit", {"round": "A2", "term": "A2", "m": 3, **fit.to_dict()})
        if fit.clear:
            yield from self._send(fit.best, "A2: the fitted best")
            after, score = yield from self._look("A2", "after", offset=fit.best)
            size_was, score_was = float(np.mean(sizes_at_zero)), float(np.mean(scores_at_zero))
            # Two rulers: m = 3 can fall because the probe got worse, and only the score says so.
            if after[3].size >= size_was or score_was - score > f.max_score_drop:
                yield from self._send(-fit.best, "A2: taken back")
                yield from self._say(
                    f"A2 taken back: m = 3 {size_was:.3f} to {after[3].size:.3f}, score {score_was:.2f} "
                    f"to {score:.2f}"
                )
            else:
                self.written = fit.best.tolist()
        else:
            yield from self._say(
                f"A2 not written: the kicks moved m = 3 by {min(fit.effect):.4f}, against "
                f"{fit.drift:.4f} of drift in the same state"
            )
        if z:
            yield self._move("A2", "focus", "z", -z, "A2: focus back")

    def _score(self, label: str, tag: str, axis: str, offset: float) -> Generator[Any, Any, float]:
        """One frame on the wider field: how far the fine lattice stands out."""
        f = self.f
        px = f.score_field_m * 1e9 / f.size_px
        frames = yield Look(label, tag, f.score_field_m, f.size_px, f.score_dwell_s, 1)
        mean = np.asarray(frames[0], dtype=float)
        score = high_order_score(mean, px)
        kept = yield KeepImage(self._keep_name(f"{label} {tag}"), mean, None)
        yield Emit(
            "score",
            {
                "round": label, "tag": tag, "axis": axis, "offset": offset, "score": score,
                "px_nm": px, **(kept or {}),
            },
        )
        return score

    def _scan(
        self, label: str, name: str, axis: str, steps: tuple[int, ...], step: float
    ) -> Generator[Any, Any, None]:
        """Offsets about the present value, scored; then to the best of them."""
        here = 0.0
        offsets, scores = [], []
        for count in steps:
            target = count * step
            if target != here:
                yield self._move(label, name, axis, target - here, f"{label}: scan")
                here = target
            scores.append((yield from self._score(label, f"{axis} {target:+.5g}", axis, target)))
            offsets.append(target)
        drift = scores[-1] - scores[0]
        span = max(scores) - min(scores)
        # The two ends are the same setting: if they differ by as much as the scan moved it, it was
        # the specimen that changed and not the knob that did it.
        if abs(drift) > 0.5 * span:
            best, how = 0.0, "drift"
        else:
            best, how = vertex(np.array(offsets), np.array(scores))
        if best != here:
            yield self._move(label, name, axis, best - here, f"{label}: to the best ({how})")
        yield Emit(
            "scan",
            {
                "round": label, "knob": name, "axis": axis, "offsets": offsets, "scores": scores,
                "best": best, "how": how, "drift": drift,
            },
        )

    def _scans(self) -> Generator[Any, Any, None]:
        f = self.f
        stig, focus = f.stig_step, f.focus_step_m
        for n in range(1, f.rounds + 1):
            yield from self._scan(f"A1.{n}", "stig", "x", _STIG_STEPS, stig)
            yield from self._scan(f"A1.{n}", "stig", "y", _STIG_STEPS, stig)
            yield from self._scan(f"C1.{n}", "focus", "z", _FOCUS_STEPS, focus)
            stig, focus = stig / 2, focus / 2

    def run(self) -> Generator[Any, Any, dict[str, Any]]:
        f = self.f
        shapes, score = yield from self._look("survey", "survey")
        if score < f.min_score:
            raise RunFailed(
                f"the high-order lattice reads {score:.2f}, under {f.min_score:g}: too little lattice "
                "to judge by. Check the zone and the focus"
            )
        if self.cfg.dry_run:
            stats = dict((yield Stats()))
            return {
                **stats,
                "reason": f"a dry run, nothing moved: m = 3 reads {shapes[3].size:.3f} at this focus",
            }
        yield from self._tune_a2()
        yield from self._scans()
        final, final_score = yield from self._look("final", "final")
        through = yield from self._through_focus("final focus")
        most = max(s[3].size for s, _ in through.values())
        if final[3].trusted and most >= f.min_shape:
            yield from self._say(
                f"m = 3 still reads {most:.3f} through focus: A2 is not done. Run it again on a fresh area"
            )
        stats = dict((yield Stats()))
        return {
            **stats,
            "reason": f"A2 {'written' if self.written else 'left'}; m = 3 at most {most:.3f} through focus",
            "written": self.written,
            "m3_most": most,
            "final_score": final_score,
        }


def fine_tune(cfg: FineConfig, profile: Profile) -> Generator[Any, Any, dict[str, Any]]:
    """A fine tune on the crystal. Returns the run's summary."""
    return _Fine(cfg, profile).run()


__all__ = [
    "FineConfig",
    "KeepImage",
    "Knob",
    "Look",
    "fine_tune",
    "frame_dose",
    "run_dose",
    "scan_reach",
]
