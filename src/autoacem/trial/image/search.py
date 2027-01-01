"""From an on-zone field to a fine-focused stack, quickly, with no crystal known, as a plan.

It is a plan the driver runs (DESIGN §3.5), so every write and frame goes through the door, the
defocus bound is checked before the write, and each step is in the run's provenance.

1. **The lattice:** small frames (512 px at 3 Mx) outward from where the objective is, in 30 nm
   steps. A real peak scores over 10,000, and its tail, out to about 60 nm, scores in the
   hundreds and is not monotonic, so a first hit only says where to look: scan +-75 nm around it
   in 15 nm steps, and go on past an end while the score holds up.
2. **The high orders:** 2 nm steps at 1024 px, 2 us, extended until their peak has frames on both
   sides. A focus is believed only if the high orders stand well over the pass's floor; if they
   do not, that was a tail, and the search goes on. With nothing believed in the whole range, the
   stack is taken at the best seen, said so, if it is over noise.
3. **The columns:** frames at 4 us across the peak, each with its stretch. Columns are round only
   within about 2 nm of one focus, near but not at the high-order peak: among the frames with at
   least ``keep`` of the peak's high orders, the roundest.
4. **At once, a short stack there:** focus creeps about 1 nm/min.

Why these rules: a search that stops +-30 nm from its first hit can miss the focus, a tail's
score can pass for a peak, and a test against the pass's median can throw the true focus away.

With no focus at all, the objective goes back to where it started.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ...errors import RecipeError
from ...instrument.types import ScanSettings
from ...plans.messages import (
    Acquire,
    Axis,
    Blank,
    Bound,
    Compute,
    Intent,
    Plan,
    Read,
    ReadBlanker,
    ReadTem,
    Set,
)
from .scores import column_shape, hi_score, lattice_only

if TYPE_CHECKING:
    from ...config import TrialImageConfig

# -- the rules, pure ----------------------------------------------------------------------------


def search_offsets(step_nm: float, reach_nm: float) -> list[float]:
    """0, +step, -step, +2 step, ...: outward from where the objective is."""
    out = [0.0]
    k = 1
    while k * step_nm <= reach_nm + 1e-6:
        out += [k * step_nm, -k * step_nm]
        k += 1
    return out


def found_lattice(scores: list[float], *, ratio: float = 8.0, floor: float = 40.0) -> bool:
    """Does the newest score stand out? Over the absolute floor, and over the earlier frames'
    median if there are any. Noise frames score 14 to 21 at 512 px."""
    if len(scores) < 1 or scores[-1] < floor:
        return False
    earlier = scores[:-1]
    return not earlier or scores[-1] >= ratio * float(np.median(earlier))


def needs_more(rows: list[dict]) -> int:
    """+1 or -1 if the high-order peak is the last frame on that side, else 0. Rows sorted by
    focus."""
    peak = int(np.argmax([r["hi"] for r in rows]))
    if peak == len(rows) - 1:
        return 1
    return -1 if peak == 0 else 0


def high_orders_stand_out(rows: list[dict], ratio: float = 5.0, enough: float = 500.0) -> bool:
    """Is this focus, or a tail? Against the pass's floor, not its median.

    A broad peak raises the median, so a true focus can stand only a few times over it and still
    be a hundred times over the floor. Noise reads about 20, little over its own floor. A peak over
    ``enough`` is believed whatever the floor, for a pass that lies wholly inside a broad peak.
    """
    his = [r["hi"] for r in rows]
    return max(his) >= enough or max(his) >= ratio * min(his)


def pick_focus(rows: list[dict], keep: float) -> dict:
    """Among frames with at least ``keep`` of the peak's high orders and a measured stretch, the
    roundest."""
    top = max(r["hi"] for r in rows)
    usable = [r for r in rows if r["hi"] >= keep * top and r.get("stretch") is not None]
    if not usable:
        return max(rows, key=lambda r: r["hi"])
    return min(usable, key=lambda r: r["stretch"])


# -- the plan -----------------------------------------------------------------------------------


class NoFocus(Exception):
    """No focus inside the range with high orders: the height is wrong, or no zone is in view."""


@dataclass
class ImageRun:
    """What the plan did and decided; ``summary.json`` is this."""

    out: Path
    found: bool = False
    believed: bool = True
    tried: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    rows: list[dict] | None = None
    round_rows: list[dict] = field(default_factory=list)
    chosen: dict | None = None
    peak_nm: float | None = None
    px_nm: float | None = None
    start_nm: float | None = None
    seconds: float = 0.0
    stack_done: str | None = None
    #: The run's events, in order: what the step shows of the run.
    events: list[dict] = field(default_factory=list)

    def summary(self, cfg: TrialImageConfig) -> dict[str, Any]:
        if not self.found:
            return {"found": False, "tried": self.tried, "rejected": self.rejected}
        return {
            "found": True,
            "believed": self.believed,
            "tried": self.tried,
            "rejected": self.rejected,
            "rows": self.rows,
            "round_rows": self.round_rows,
            "chosen": self.chosen,
            "best_nm": None if self.chosen is None else self.chosen["defocus_nm"],
            "px_nm": self.px_nm,
            "stack_frames": cfg.stack_frames,
            "stack_dwell_us": cfg.stack_dwell_us,
            "seconds": self.seconds,
        }


class _Image:
    """The four steps' state, as generators the driver runs."""

    def __init__(
        self,
        cfg: TrialImageConfig,
        out: Path,
        src: tuple[tuple[str, str], ...],
        clock: Callable[[], float],
    ) -> None:
        self.cfg = cfg
        self.out = out
        self.src = src
        self.clock = clock
        self.t0 = clock()
        self.run = ImageRun(out=out)
        self.fov_m = cfg.field_nm * 1e-9
        self.px_small = cfg.field_nm / cfg.search_px
        self.px_nm = cfg.field_nm / cfg.px
        self.limit = cfg.defocus_limit_nm
        self._defocus = Axis.defocus()
        self._bound = Bound(
            lo=-self.limit * 1e-9,
            hi=self.limit * 1e-9,
            reason=f"the image search stays within +-{self.limit:g} nm of defocus; past it, "
            "adjust Z instead",
        )
        self._scores: dict[float, float] = {}
        self._outward: list[float] = []
        self._searched: list[tuple[float, float]] = []

    def stamp(self) -> float:
        return round(self.clock() - self.t0, 1)

    def say(self, event: dict) -> None:
        self.run.events.append(event)

    def intent(self, what: str, why: str) -> Intent:
        return Intent(what=what, why=why, src=self.src)

    # -- the column ---------------------------------------------------------------------------

    def set_defocus(self, nm: float) -> Plan[None]:
        yield Set(self._defocus, nm * 1e-9, bound=self._bound)

    def frame(self, size: int, dwell_us: float, purpose: str) -> Plan[np.ndarray]:
        """One HAADF frame, and the blanker closed after it."""
        settings = ScanSettings(size_px=size, dwell_time_s=dwell_us * 1e-6)
        frames = yield Acquire(settings, (self.cfg.detector,), purpose=purpose)  # type: ignore[arg-type]
        if not (yield ReadBlanker()):
            yield Blank(True)
            if not (yield ReadBlanker()):
                raise RecipeError("STOP: the blanker would not close after a HAADF frame")
            self.say({"warning": "beam found open after a HAADF frame; blanked"})
        return np.asarray(frames[0].data)

    def save(self, name: str, data: np.ndarray) -> None:
        np.save(self.out / name, np.asarray(data, dtype=np.float32))

    # -- step 1, the lattice ------------------------------------------------------------------

    def score_small(self, f: float) -> Plan[float]:
        yield from self.set_defocus(f)
        data = yield from self.frame(self.cfg.search_px, self.cfg.search_dwell_us, "probe")
        s = yield Compute("lattice score", lattice_only, (data, self.px_small))
        row = {"defocus_nm": f, "score": round(float(s), 1), "t_s": self.stamp()}
        self.run.tried.append(row)
        self.say({"search": row})
        return float(s)

    def _score(self, f: float) -> Plan[float]:
        f = round(f, 1)
        for known, s in self._scores.items():
            if abs(known - f) < 5.0:
                return s
        s = yield from self.score_small(f)
        self._scores[f] = s
        return s

    def _inside_searched(self, f: float) -> bool:
        return any(lo <= f <= hi for lo, hi in self._searched)

    def _around(self, hit: float) -> Plan[float]:
        local, reach = self.cfg.local_step_nm, self.cfg.local_reach_nm
        n = int(reach / local)
        points = [round(hit + k * local, 1) for k in range(-n, n + 1)]
        points = [p for p in points if abs(p) <= self.limit]
        got: dict[float, float] = {}
        for p in sorted(points, key=lambda p: abs(p - hit)):
            got[p] = yield from self._score(p)
        lo, hi = min(got), max(got)
        best = max(got, key=got.__getitem__)
        # Past an end, while the score holds up.
        while True:
            if best >= hi - 1e-6 and hi + local <= self.limit:
                hi = round(hi + local, 1)
                got[hi] = yield from self._score(hi)
            elif best <= lo + 1e-6 and lo - local >= -self.limit:
                lo = round(lo - local, 1)
                got[lo] = yield from self._score(lo)
            else:
                break
            new_best = max(got, key=got.__getitem__)
            if new_best == best:
                break
            best = new_best
        self._searched.append((lo, hi))
        return best

    def next_peak(self, offsets: Any, start: float) -> Plan[float | None]:
        """The next place the low orders peak, or ``None`` when the range is used up."""
        for off in offsets:
            f = round(start + off, 1)
            if abs(f) > self.limit or self._inside_searched(f):
                continue
            s = yield from self._score(f)
            self._outward.append(s)
            if found_lattice(self._outward):
                return (yield from self._around(f))
        return None

    # -- step 2, the high orders --------------------------------------------------------------

    def hi_frame(self, f: float) -> Plan[dict]:
        yield from self.set_defocus(f)
        data = yield from self.frame(self.cfg.px, self.cfg.pass_dwell_us, "probe")
        self.save(f"pass_{f:+07.1f}.npy", data)
        hi = yield Compute("high orders", hi_score, (data, self.px_nm))
        row = {"defocus_nm": f, "hi": round(float(hi), 1), "t_s": self.stamp()}
        self.say(row)
        return row

    def high_pass(self, centre: float) -> Plan[list[dict]]:
        cfg = self.cfg
        here = []
        for f in np.arange(centre - cfg.span_nm, centre + cfg.span_nm + 1e-6, cfg.step_nm):
            here.append((yield from self.hi_frame(round(float(f), 1))))
        for _ in range(cfg.extend_max):
            side = needs_more(here)
            if side == 0:
                break
            f = round(here[-1 if side > 0 else 0]["defocus_nm"] + side * cfg.step_nm, 1)
            if abs(f) > self.limit:
                break
            here.append((yield from self.hi_frame(f)))
            here.sort(key=lambda x: x["defocus_nm"])
        return here

    # -- the whole ----------------------------------------------------------------------------

    def plan(self, start_nm: float | None) -> Plan[ImageRun]:
        cfg, run = self.cfg, self.run
        yield self.intent(
            "image-field: the lattice, the high orders, the columns, the stack",
            "an on-zone field to a fine-focused stack",
        )
        # STEM or nothing, and the beam blanked before the first frame.
        mode = yield ReadTem("optical_mode")
        if str(mode).lower() != "stem":
            raise RecipeError(f"refused: optical mode {mode}, not STEM")
        if not (yield ReadBlanker()):
            yield Blank(True)
        yield Set(Axis.fov(), self.fov_m)
        start_m = yield Read(self._defocus)
        start = float(start_m) * 1e9 if start_nm is None else start_nm
        run.start_nm, run.px_nm = float(start_m) * 1e9, self.px_nm
        offsets = iter(search_offsets(cfg.search_step_nm, 2 * self.limit))
        held: list[list[dict]] = []
        while True:
            centre = yield from self.next_peak(offsets, start)
            if centre is None:
                # Nothing passed. An image at the best seen is worth more than none, and says that
                # it was not believed.
                best_held = max(held, key=lambda rs: max(x["hi"] for x in rs), default=None)
                if best_held is None or max(x["hi"] for x in best_held) < cfg.least_hi:
                    yield self.intent("the objective back", "no focus was found: as it started")
                    yield from self.set_defocus(run.start_nm)
                    raise NoFocus(
                        f"no focus inside +-{self.limit:g} nm with high orders: the height is "
                        "wrong (Z first), or the field is not on a zone"
                    )
                run.rows = best_held
                run.peak_nm = max(best_held, key=lambda x: x["hi"])["defocus_nm"]
                run.believed = False
                break
            self.say({"lattice_at_nm": centre, "frames": len(run.tried), "t_s": self.stamp()})
            here = yield from self.high_pass(centre)
            if needs_more(here) == 0 and high_orders_stand_out(here):
                run.rows, run.peak_nm = here, max(here, key=lambda x: x["hi"])["defocus_nm"]
                break
            held.append(here)
            rejected = {
                "lattice_at_nm": centre,
                "best_hi": max(x["hi"] for x in here),
                "least_hi": min(x["hi"] for x in here),
            }
            run.rejected.append(rejected)
            self.say({"not_focus": rejected, "t_s": self.stamp()})
        self.say(
            {
                "high_order_peak_nm": run.peak_nm,
                "rejected": len(run.rejected),
                "believed": run.believed,
                "t_s": self.stamp(),
            }
        )
        # 3. The columns: which focus is round.
        yield self.intent("the columns", "the roundest focus near the high-order peak")
        assert run.peak_nm is not None
        for off in np.arange(-cfg.round_span_nm, cfg.round_span_nm + 1e-6, cfg.step_nm):
            f = round(run.peak_nm + float(off), 1)
            yield from self.set_defocus(f)
            data = yield from self.frame(cfg.px, cfg.stack_dwell_us, "probe")
            self.save(f"round_{f:+07.1f}.npy", data)
            hi = yield Compute("high orders", hi_score, (data, self.px_nm))
            row: dict[str, Any] = {"defocus_nm": f, "hi": round(float(hi), 1), "t_s": self.stamp()}
            shape = yield Compute("column shape", _shape_or_reason, (data, self.px_nm))
            if isinstance(shape, dict):
                row.update(
                    stretch=round(max(shape["stretch"]), 3),
                    stretch_each=[round(v, 3) for v in shape["stretch"]],
                    axis_deg=[round(v, 1) for v in shape["axis_deg"]],
                    d_nm=[round(v, 3) for v in shape["d_nm"]],
                )
            else:
                row.update(stretch=None, note=str(shape))
            run.round_rows.append(row)
            self.say(row)
        run.chosen = pick_focus(run.round_rows, cfg.keep)
        self.say({"chosen": run.chosen, "high_order_peak_nm": run.peak_nm, "t_s": self.stamp()})
        # 4. At once, the stack.
        yield self.intent("the stack", "at once at the chosen focus: focus creeps ~1 nm/min")
        yield from self.set_defocus(run.chosen["defocus_nm"])
        frames = []
        for _ in range(cfg.stack_frames):
            data = yield from self.frame(cfg.px, cfg.stack_dwell_us, "series")
            frames.append(np.asarray(data, dtype=np.float32))
        np.save(self.out / "stack.npy", np.stack(frames))
        run.found = True
        run.seconds = self.stamp()
        run.stack_done = time.strftime("%H:%M:%S")
        return run


def _shape_or_reason(data: np.ndarray, px_nm: float) -> dict | str:
    """``column_shape``, or why there is none."""
    try:
        return column_shape(data, px_nm)
    except ValueError as exc:
        return str(exc)


def image_plan(
    cfg: TrialImageConfig,
    out: Path,
    src: tuple[tuple[str, str], ...],
    *,
    start_nm: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[ImageRun, Plan[ImageRun]]:
    """The run's record, filled as it goes, and the plan that fills it."""
    out.mkdir(parents=True, exist_ok=True)
    image = _Image(cfg, out, src, clock)
    return image.run, image.plan(start_nm)


def write_summary(run: ImageRun, cfg: TrialImageConfig) -> Path:
    path = run.out / "summary.json"
    path.write_text(json.dumps(run.summary(cfg), indent=1, default=str), encoding="utf-8")
    return path


__all__ = [
    "ImageRun",
    "NoFocus",
    "found_lattice",
    "high_orders_stand_out",
    "image_plan",
    "needs_more",
    "pick_focus",
    "search_offsets",
    "write_summary",
]
