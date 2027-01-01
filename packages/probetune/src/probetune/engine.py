"""The tune as a plan: it says what to do next, and something else does it.

``quick_or_full`` and ``checks_only`` are generators. Each yields an intent (measure, write, what
time is it) and receives the result. They touch no corrector, no clock and no file, so the same
logic runs on the column, on the simulator, in a dry run, under an operator's confirmation, and
against a recorded run. The driver (``driver.py``) executes the intents.

Quick: one Standard tableau and the full planner on it, then Fast tableaux corrected by Fast's
offset follow the low orders, only A2, B2, A1, WD and C1 being written in those rounds. Full:
Standard tableaux only. Both may end with check Standards, which judge the probe and are not part
of the method's time or dose.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from .errors import RunFailed
from .offsets import Offset, OffsetBook
from .planner import d50_of, make_plan
from .profile import Profile
from .terms import State, size_of, state_to_lists


@dataclass(frozen=True)
class Measure:
    """Take a tableau: answered with the state it read."""

    kind: str


@dataclass(frozen=True)
class Write:
    """Send one planned step: answered with a ``WriteResult``."""

    round: str
    term: str
    each: np.ndarray
    pieces: int
    fraction: float
    why: str
    #: What the record calls it: a kick is a measurement's own move, and is not the tune's.
    event: str = "write"


@dataclass(frozen=True)
class WriteResult:
    """``skipped``: the operator declined it, so the corrector still holds the old value."""

    sent: bool
    skipped: bool = False


@dataclass(frozen=True)
class Elapsed:
    """How long the run has taken: answered with minutes."""


@dataclass(frozen=True)
class Stats:
    """The run's counts so far: answered with a dict."""


@dataclass(frozen=True)
class Emit:
    """Put something on the record: answered with nothing."""

    event: str
    data: Mapping[str, Any]


@dataclass(frozen=True)
class KeepOffset:
    """Book one same-state offset pair: answered with nothing."""

    offset: Mapping[str, Any]
    source: str
    s3: Any = None


@dataclass(frozen=True)
class TuneConfig:
    """How one tune runs. ``quick()`` and ``full()`` are the two sets of settings to start from."""

    mode: str = "quick"
    goal_pm: float = 54.9
    min_gain_pm: float | None = None
    rounds: int = 10
    max_minutes: float = 40.0
    exposure_s: float | None = None
    sigma_scale: float | None = None
    quick_rounds: int = 4
    #: Check Standards after the tune; their mean state is the fairer judge of the probe.
    verify_n: int = 3
    stop_at_noise: bool = True
    confirm_standard: bool = False
    offset_mean: bool = True
    offset_s3: bool = False
    measure_offset: bool = False
    converge_on_plan: bool = True
    blind_high: bool = False
    dry_run: bool = False
    #: Full mode: this many C1A1 rounds after the first Standard's writes, each writing A1 and C1 only.
    #: A1 is the leading error the first writes leave, and a C1A1 takes 17 s against a Standard's
    #: 102 s. After later Standards it has nothing to write, so it runs after the first only.
    c1a1_follow: int = 0
    #: Before the first Standard: up to this many C1A1 rounds, each writing A1 and C1 while the C1A1
    #: reads A1 at or over ``c1a1_min_a1_m``, as an operator corrects a large A1 before a tableau.
    c1a1_first: int = 0
    #: A C1A1 is trusted for A1 from here up, and nothing is written from one below it: the next
    #: Standard decides. Beside Standards, C1A1s read A1 within 13 % at 3 nm and over, and were off
    #: by more than the value itself under that.
    c1a1_min_a1_m: float = 3e-9
    #: Plan with the profile's couplings (what a write moves in other terms). Off: each step is
    #: planned as if it moved its own term alone.
    couplings: bool = False

    @classmethod
    def quick(cls, **changes: Any) -> TuneConfig:
        """One Standard, then Fast tableaux: about 4 to 6 min, a fifth of the dose of ``full``."""
        return replace(cls(mode="quick", exposure_s=0.5), **changes)

    @classmethod
    def full(cls, **changes: Any) -> TuneConfig:
        """Standard tableaux only: about 10 to 13 min."""
        return replace(cls(mode="full"), **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Plan = Generator[Any, Any, dict[str, Any]]


class _Tune:
    def __init__(self, cfg: TuneConfig, profile: Profile, offsets: OffsetBook | None) -> None:
        self.cfg = cfg
        self.profile = profile
        self.offsets = OffsetBook(None) if offsets is None else offsets
        self.sigma = profile.sigma(cfg.exposure_s, cfg.sigma_scale)
        planner = profile.planner
        self.min_gain = planner.min_gain_pm if cfg.min_gain_pm is None else cfg.min_gain_pm
        self.floor = planner.noise_floor_sigmas
        self.low = planner.fast_terms
        self.rounds: list[dict[str, Any]] = []
        self.reason = ""
        self.stopped_at_noise = False
        if cfg.couplings and not profile.coupling:
            where = profile.response or "the profile"
            raise RunFailed(f"couplings were asked for, but {where} records none")

    def d50(self, state: Mapping[str, np.ndarray], drop: tuple[str, ...] = ()) -> float:
        return d50_of(state, self.profile, drop)

    def _round(self, label: str, kind: str, state: State, d50: float, **extra: Any) -> dict:
        rec = {
            "round": label,
            "kind": kind,
            "d50_pm": d50,
            "state": state_to_lists(state),
            "decisions": [],
            **extra,
        }
        self.rounds.append(rec)
        return rec

    def _say(self, text: str) -> Generator[Any, Any, None]:
        yield Emit("note", {"text": text})

    def _end(self, text: str) -> Generator[Any, Any, None]:
        self.reason = text
        yield from self._say(text)

    def _plan_and_write(
        self, state: State, rec: dict, allowed: tuple[str, ...] | None
    ) -> Generator[Any, Any, State]:
        plan = make_plan(
            state, self.profile, self.sigma, allowed=allowed, min_gain_pm=self.min_gain,
            couplings=self.cfg.couplings,
        )
        rec["planned_d50_pm"] = plan.planned_d50_pm
        yield Emit(
            "plan",
            {
                "round": rec["round"],
                "d50_pm": plan.d50_pm,
                "planned_d50_pm": plan.planned_d50_pm,
                "writes": [w.to_dict() for w in plan.writes],
            },
        )
        model = plan.model
        for w in plan.writes:
            result = yield Write(rec["round"], w.term, w.each, w.pieces, w.fraction, w.why)
            if result.skipped:
                rec.setdefault("skipped", []).append(w.why)
                if w.term in model and w.term in state:
                    model[w.term] = np.array(state[w.term], dtype=float)
            else:
                rec["decisions"].append(w.why)
        return model

    def _unwritten(self, st: State, rec: dict) -> Generator[Any, Any, str | None]:
        """What the terms this tune never writes cost on their own; a stop if they alone miss the goal.

        A term that is never written can still grow past what the other terms make up for. No number
        of rounds mends that, so such a tune stops and says so.
        """
        planner, cfg = self.profile.planner, self.cfg
        never = tuple(k for k in planner.never_write if k in st)
        if not never:
            return None
        floor = self.d50(st, tuple(k for k in planner.candidates if k not in never))
        rec["unwritten_d50_pm"] = floor
        over = [
            f"{k} {size_of(st[k]) * 1e6:.1f} um"
            for k in never
            if k in self.profile.targets_m and size_of(st[k]) > self.profile.targets_m[k]
        ]
        if over:
            yield from self._say(
                f"over target and never written: {', '.join(over)}; alone they hold the D50 at "
                f"{floor:.1f} pm"
            )
        if floor > cfg.goal_pm:
            return (
                f"stop: the terms this tune never writes ({', '.join(never)}) alone hold the D50 at "
                f"{floor:.1f} pm, over the goal {cfg.goal_pm} pm: a person decides"
            )
        return None

    def _c1a1_round(self, label: str, base: State) -> Generator[Any, Any, State | None]:
        """A1 and C1 read by a C1A1, the other terms as ``base`` holds them; A1 and C1 written only
        when the C1A1 reads A1 at or over ``c1a1_min_a1_m``. None when it wrote nothing. WD is left
        out of the estimate: the plan's model does not carry its write, and a C1A1 is no reading of
        it."""
        reading = yield Measure("C1A1")
        est = {k: np.array(v, dtype=float) for k, v in base.items() if k != "WD"}
        for k in ("A1", "C1"):
            if k not in reading:
                raise RunFailed(f"the C1A1's reply has no {k}")
            est[k] = reading[k]
        rec = self._round(label, "C1A1", est, self.d50(est), c1a1=state_to_lists(reading))
        yield Emit("round", rec)
        a1, least = size_of(reading["A1"]), self.cfg.c1a1_min_a1_m
        if a1 < least:
            rec["held"] = (
                f"A1 {a1 * 1e9:.2f} nm < {least * 1e9:g} nm: a C1A1 is not trusted there; "
                "nothing written"
            )
            yield from self._say(rec["held"])
            return None
        return (yield from self._plan_and_write(est, rec, ("A1",)))

    def _c1a1_first(self) -> Generator[Any, Any, None]:
        for q in range(1, self.cfg.c1a1_first + 1):
            left = yield from self._c1a1_round(f"C{q}", {})
            if left is None or self.cfg.dry_run:
                return

    def _quiet(self, est: State) -> bool:
        """Would a quick round write nothing? WD and C1 at the floor, no low term worth writing."""
        wd, c1 = size_of(est["WD"]), abs(float(est["C1"][0]))
        if wd > self.floor * self.sigma["WD"] or c1 > self.floor * self.sigma["C1"]:
            return False
        cur = self.d50(est)
        allowed = self.profile.planner.quick_allowed
        return all(cur - self.d50(est, (k,)) < self.min_gain for k in allowed if k in est)

    def _first_offset(self, st: State) -> tuple[Offset | None, str]:
        cfg = self.cfg
        if cfg.measure_offset:
            return None, ""
        if cfg.offset_s3 and "S3" in st:
            offset = self.offsets.for_s3(cfg.exposure_s, st["S3"])
            if offset:
                s3 = ", ".join(f"{x * 1e6:+.2f}" for x in st["S3"])
                return offset, f"predicted for this S3 ({s3} um)"
        offset = self.offsets.stored(cfg.exposure_s, mean=cfg.offset_mean)
        if offset:
            return offset, "the mean of the kept pairs" if cfg.offset_mean else "the kept pair"
        return None, ""

    def quick(self) -> Generator[Any, Any, None]:
        """One Standard corrects everything; Fast rounds, offset-corrected, follow the low orders."""
        cfg = self.cfg
        planner = self.profile.planner
        quick_rounds = min(cfg.quick_rounds, 1) if cfg.dry_run else cfg.quick_rounds
        n_std = 0
        yield from self._c1a1_first()
        while True:
            st = yield Measure("Standard")
            n_std += 1
            d = self.d50(st)
            label = f"S{n_std}"
            rec = self._round(label, "Standard", st, d)
            yield Emit("round", rec)
            if d <= cfg.goal_pm:
                yield from self._end(f"goal reached: D50 {d:.1f} pm <= {cfg.goal_pm} pm (Standard)")
                return
            stop = yield from self._unwritten(st, rec)
            if stop:
                yield from self._end(stop)
                return
            offset, how = self._first_offset(st) if n_std == 1 else (None, "")
            if offset is None:
                fast = yield Measure("Fast")
                offset = {k: fast[k] - st[k] for k in self.low if k in fast and k in st}
                rec["fast_same_state"] = state_to_lists(fast)
                how = "measured on the same state"
                if not cfg.dry_run:
                    yield KeepOffset(offset, f"{label} + a Fast on its state", st.get("S3"))
            rec["fast_offset"] = state_to_lists(offset)
            yield Emit("offset", {"round": label, "how": how, "offset": rec["fast_offset"]})
            model = yield from self._plan_and_write(st, rec, None)
            stale, best = 0, math.inf
            for q in range(1, quick_rounds + 1):
                if (yield Elapsed()) > cfg.max_minutes:
                    yield from self._end("stop: out of time")
                    return
                fast = yield Measure("Fast")
                est = {k: np.array(v, dtype=float) for k, v in model.items()}
                for k, off in offset.items():
                    if k not in fast:
                        raise RunFailed(f"the Fast tableau's reply has no {k}")
                    est[k] = fast[k] - off
                d = self.d50(est)
                label_q = f"S{n_std}.F{q}"
                rec = self._round(label_q, "Fast", est, d, fast=state_to_lists(fast))
                yield Emit("round", rec)
                if d <= cfg.goal_pm:
                    yield from self._end(
                        f"goal reached: D50 {d:.1f} pm <= {cfg.goal_pm} pm (Fast - offset; high "
                        "orders as left)"
                    )
                    return
                noisy = {
                    k: size_of(est[k]) / (self.floor * self.sigma[k])
                    for k in ("A1", "A2", "B2", "WD")
                    if k in est
                }
                quiet = cfg.converge_on_plan and self._quiet(est)
                if (cfg.stop_at_noise or cfg.confirm_standard) and (
                    max(noisy.values()) < 1.0 or quiet
                ):
                    yield from self._end(
                        f"converged: A1, A2, B2, WD within {self.floor:g} sigma, or nothing worth "
                        "writing"
                    )
                    self.stopped_at_noise = True
                    if cfg.confirm_standard and n_std < 2:
                        break
                    return
                if d < best - 1.0:
                    stale = 0
                elif d < 1.1 * best:
                    stale += 1
                best = min(best, d)
                if stale >= 2:
                    break
                floor = self.d50(est, planner.quick_allowed)
                high = cfg.blind_high and floor > cfg.goal_pm - 1.0
                rec["floor_d50_pm"] = floor
                if high:
                    yield from self._say(
                        f"the high orders hold the D50 at {floor:.1f} pm: their next steps from "
                        "the model"
                    )
                left = yield from self._plan_and_write(
                    est, rec, None if high else planner.quick_allowed
                )
                if high:
                    model.update(left)
                else:
                    model.update({k: v for k, v in left.items() if k in self.low})
            if cfg.dry_run or n_std >= 3 or (yield Elapsed()) > cfg.max_minutes:
                yield from self._end("stop: a dry run, 3 Standard rounds or out of time")
                return
            confirm = self.stopped_at_noise
            yield from self._say(
                "the noise floor: a Standard to confirm" if confirm
                 else "the low orders stopped improving: a Standard round again"
            )

    def full(self) -> Generator[Any, Any, None]:
        """Standard tableaux only, each corrected in full."""
        cfg = self.cfg
        best, stale = math.inf, 0
        yield from self._c1a1_first()
        for n in range(1, cfg.rounds + 1):
            st = yield Measure("Standard")
            d = self.d50(st)
            rec = self._round(f"R{n}", "Standard", st, d)
            yield Emit("round", rec)
            if d <= cfg.goal_pm:
                yield from self._end(f"goal reached: D50 {d:.1f} pm <= {cfg.goal_pm} pm")
                return
            stop = yield from self._unwritten(st, rec)
            if stop:
                yield from self._end(stop)
                return
            # A regression is not "no improvement": correct it. One high-order write can double the
            # D50 by what it moves in A1. Only rounds near the best count as stale.
            if d < best - 1.0:
                stale = 0
            elif d < 1.1 * best:
                stale += 1
            best = min(best, d)
            if stale >= 2 or (yield Elapsed()) > cfg.max_minutes:
                yield from self._end(
                    f"stop: no improvement for {stale} rounds or out of time (best {best:.1f} pm)"
                )
                return
            model = yield from self._plan_and_write(st, rec, None)
            if cfg.dry_run:
                yield from self._end("stop: a dry run")
                return
            if n == 1:
                for q in range(1, cfg.c1a1_follow + 1):
                    left = yield from self._c1a1_round(f"R{n}.C{q}", model)
                    if left is None:
                        break
                    model = left
        yield from self._end(f"stop: {cfg.rounds} rounds (best {best:.1f} pm)")

    def checks(self, n: int) -> Generator[Any, Any, dict[str, Any]]:
        """``n`` Standards that write nothing, and the D50 of their mean state."""
        taken: list[tuple[State, float]] = []
        for i in range(max(1, n)):
            st = yield Measure("Standard")
            d = self.d50(st)
            taken.append((st, d))
            rec = {"round": f"check{i + 1}", "kind": "Check", "d50_pm": d,
                   "state": state_to_lists(st), "decisions": []}
            yield Emit("round", rec)
        first = taken[0][0]
        out: dict[str, Any] = {"d50_pm": taken[0][1], "state": state_to_lists(first), "n": len(taken),
                               "d50s_pm": [d for _, d in taken]}
        keys = set.intersection(*(set(st) for st, _ in taken))
        mean = {k: np.mean([st[k] for st, _ in taken], axis=0) for k in keys}
        out["mean_state"] = state_to_lists(mean)
        out["mean_d50_pm"] = self.d50(mean)
        yield Emit("checks", out)
        return out

    def keep_after_checks(self, first: Mapping[str, Any]) -> Generator[Any, Any, None]:
        """No write since the last Fast: the check read the same state, so one more offset sample."""
        if not self.rounds or self.cfg.dry_run:
            return
        last = self.rounds[-1]
        if last["kind"] != "Fast" or last.get("decisions") or "fast" not in last:
            return
        state = first["state"]
        offset = {
            k: np.array(last["fast"][k][:2]) - np.array(state[k][:2])
            for k in self.low
            if k in state and k in last["fast"]
        }
        yield KeepOffset(offset, f"{last['round']} + the check", state.get("S3"))


def quick_or_full(cfg: TuneConfig, profile: Profile, offsets: OffsetBook | None = None) -> Plan:
    """A tune, then its checks. Returns the run's summary."""
    if cfg.mode not in ("quick", "full"):
        raise ValueError(f"a tune is quick or full, not {cfg.mode!r}")
    t = _Tune(cfg, profile, offsets)
    if cfg.mode == "quick":
        yield from t.quick()
    else:
        yield from t.full()
    stats = dict((yield Stats()))
    summary: dict[str, Any] = {
        **stats,
        "reason": t.reason,
        "final_d50_pm": t.rounds[-1]["d50_pm"] if t.rounds else None,
        "stopped_at_noise": t.stopped_at_noise,
        "offset_measured": any("fast_same_state" in r for r in t.rounds),
        "rounds": t.rounds,
    }
    if cfg.verify_n > 0 and not cfg.dry_run and t.rounds:
        checks = yield from t.checks(cfg.verify_n)
        summary["checks"] = checks
        yield from t.keep_after_checks(checks)
    return summary


def checks_only(n: int, profile: Profile, exposure_s: float | None = None) -> Plan:
    """Check Standards alone: no write."""
    t = _Tune(TuneConfig(mode="full", exposure_s=exposure_s), profile, None)
    checks = yield from t.checks(n)
    stats = dict((yield Stats()))
    return {**stats, "reason": f"{checks['n']} checks", "checks": checks,
            "final_d50_pm": checks["mean_d50_pm"]}


def one_measurement(kind: str, profile: Profile) -> Plan:
    """One reading, on the record; writes nothing. ``kind`` is C1A1, Fast or Standard."""
    state = yield Measure(kind)
    rec = {
        "round": kind,
        "kind": "Check",
        "d50_pm": d50_of(state, profile),
        "state": state_to_lists(state),
        "decisions": [],
    }
    yield Emit("round", rec)
    stats = dict((yield Stats()))
    return {**stats, "reason": f"one {kind}", "state": rec["state"], "final_d50_pm": rec["d50_pm"]}


__all__ = [
    "Elapsed",
    "Emit",
    "KeepOffset",
    "Measure",
    "Plan",
    "Stats",
    "TuneConfig",
    "Write",
    "WriteResult",
    "checks_only",
    "one_measurement",
    "quick_or_full",
]
