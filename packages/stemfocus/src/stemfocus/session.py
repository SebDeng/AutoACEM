"""Putting a run together: where its files live, which column it uses, and what is refused before dose."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Self

from .backends.column import AutoScriptColumn
from .backends.sim import Scenario, SimColumn
from .driver import Driver, StopSignal, frame_dose
from .errors import Refused, StemfocusError
from .plan import STARTS, focus_plan
from .profile import PairStage, Profile
from .record import EventLog, now


@dataclass(frozen=True)
class Paths:
    """Where one backend's state lives. The simulator's and a column's never mix."""

    root: Path

    @classmethod
    def under(cls, state_dir: Path | None, backend: str) -> Paths:
        base = Path(state_dir) if state_dir else Path.home() / ".stemfocus"
        return cls(base / backend)

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def lock(self) -> Path:
        return self.root / "driver.lock"

    @property
    def stop_file(self) -> Path:
        return self.root / "STOP"

    def new_run(self, label: str) -> tuple[str, Path]:
        """A run's id and record path. Never reuses one: a record is not appended to."""
        moment = now()
        folder = self.runs / moment.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{label}_{moment.strftime('%H%M%S')}"
        path, n = folder / f"{stem}.jsonl", 2
        while path.exists():
            path, n = folder / f"{stem}_{n}.jsonl", n + 1
        return path.stem, path

    def newest_record(self) -> Path | None:
        if not self.runs.exists():
            return None
        records = sorted(self.runs.glob("*/*.jsonl"), key=lambda p: (p.parent.name, p.stat().st_mtime))
        return records[-1] if records else None


class DriverBusy(Refused):
    """Another process is driving this column."""


class DriverLock:
    """One driver at a time. An OS file lock, so a killed process releases it by itself."""

    def __init__(self, path: Path, *, wait_s: float = 0.5) -> None:
        self.path = Path(path)
        self.wait_s = wait_s
        self._fh: IO[bytes] | None = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.path.open("a+b")
        deadline = time.monotonic() + self.wait_s
        while True:
            try:
                _lock(fh)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    fh.close()
                    raise DriverBusy(f"another process is driving this column ({self.path})") from exc
                time.sleep(0.05)
        self._fh = fh
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fh is not None:
            _unlock(self._fh)
            self._fh.close()
            self._fh = None


if sys.platform == "win32":
    import msvcrt

    def _lock(fh: IO[bytes]) -> None:
        fh.seek(0)  # the first byte; a lock may lie past the end of an empty file
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(fh: IO[bytes]) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fh: IO[bytes]) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fh: IO[bytes]) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def open_sim(
    profile: Profile, scenario: str | Path = "sim_pt_cap", *, seed: int | None = 0
) -> tuple[Profile, SimColumn]:
    """The simulator, under its scenario's own policy: it can move nothing."""
    loaded, policy = Scenario.load(scenario)
    known = set(profile.policy.__dataclass_fields__)
    bad = set(policy) - known
    if bad:
        raise StemfocusError(f"unknown [policy] key in the scenario: {', '.join(sorted(bad))}")
    # Its frames are no evidence of anything, so they are not kept.
    profile = replace(
        profile,
        policy=replace(profile.policy, **policy),
        frame=replace(profile.frame, keep=False),
    )
    return profile, SimColumn(loaded, seed=seed)


def open_column(profile: Profile) -> AutoScriptColumn:
    """The real column. Only ever called once its policy says so."""
    policy = profile.policy
    if policy.drive != "on":
        raise Refused("policy.drive is off: a site turns it on in its local policy file")
    if not policy.host:
        raise Refused("no AutoScript address: a site gives policy.host in its local policy file")
    try:
        return AutoScriptColumn(policy.host, policy.port, timeout_s=policy.call_timeout_s)
    except ImportError as exc:
        raise Refused(
            "the AutoScript client is not installed in this environment: it comes with the "
            "microscope's software and is never shipped here"
        ) from exc
    except Exception as exc:
        raise Refused(f"no connection to {policy.host}:{policy.port}: {exc}") from exc


@dataclass(frozen=True)
class Check:
    """One line of what is true before a run."""

    name: str
    ok: bool
    detail: str


def worst_case_frames(profile: Profile, start: str = "coarse") -> list[float]:
    """Every field the frames of the longest run land on. Longest: the pairs, a walk, then the rest."""
    sweep = profile.sweep
    # Each pair is judged by one frame where it lands, and the last of those starts the sweep.
    sweep_frames = sweep.max_pairs + 2 * sweep.half_steps + sweep.extra_frames
    objective = [profile.fine.field_m] * (2 * sweep.max_pairs) + [sweep.field_m] * sweep_frames
    out = list(objective)
    if start != "fine":
        z: list[PairStage] = [profile.medium] if start == "medium" else [profile.coarse, profile.medium]
        out = [s.field_m for s in z for _ in range(2)] + objective
        window = profile.policy.z_window_m or 0.0
        reach = 2.0 * window - profile.z.approach_m
        n_walk = max(int(reach / profile.walk.step_m) + 1, 0)
        out += [profile.walk.field_m] * n_walk + objective
    return out


def worst_case_dose(profile: Profile, start: str = "coarse") -> float | None:
    """The whole longest run's dose, e/A^2, at the centre of its fields, if the current is known."""
    frame = profile.frame
    doses = [
        frame_dose(profile.dose.current_pa, f, frame.size_px, frame.dwell_s)
        for f in worst_case_frames(profile, start)
    ]
    return None if any(d is None for d in doses) else float(sum(d for d in doses if d is not None))


def _policy_checks(profile: Profile, start: str) -> list[Check]:
    policy = profile.policy
    out = [Check("policy", policy.drive == "on", f"policy.drive = {policy.drive}")]
    limit = policy.objective_limit_m
    out.append(
        Check(
            "objective limit",
            limit is not None,
            "not stated" if limit is None else f"+-{limit * 1e9:.0f} nm displayed",
        )
    )
    if start != "fine":
        window = policy.z_window_m
        needed = profile.z.approach_m + max(profile.coarse.step_m, profile.medium.step_m)
        if window is None:
            out.append(
                Check("Z window", False, "not stated: a local policy gives policy.z_window_m")
            )
        else:
            out.append(
                Check(
                    "Z window",
                    window >= needed,
                    f"+-{window * 1e6:.2f} um around the start; a pair needs {needed * 1e6:.2f} um",
                )
            )
    frames = len(worst_case_frames(profile, start))
    # Until the window is stated the walk has no length, so the longest run is not yet known.
    longest = (
        "the longest run without a walk takes"
        if start != "fine" and policy.z_window_m is None
        else "the longest run takes"
    )
    out.append(
        Check(
            "frame budget",
            frames <= policy.max_frames,
            f"{policy.max_frames} frames; {longest} {frames}",
        )
    )
    budget = policy.max_run_dose_e_per_a2
    worst = worst_case_dose(profile, start)
    if budget is None:
        out.append(
            Check(
                "dose budget",
                False,
                "not stated: a local policy gives policy.max_run_dose_e_per_a2 "
                + ("" if worst is None else f"({longest} {worst:.0f} e/A^2)"),
            )
        )
    elif worst is None:
        out.append(Check("dose budget", False, "dose.current_pa is not known, so it cannot be kept"))
    else:
        out.append(
            Check(
                "dose budget",
                worst <= budget,
                f"{budget:g} e/A^2; {longest} {worst:.0f} e/A^2",
            )
        )
    return out


def preflight(
    column: Any, profile: Profile, stop: StopSignal, start: str = "coarse"
) -> tuple[list[Check], dict[str, Any]]:
    """Everything that can be known without a frame. Reads only. Returns the lines and the state read."""
    out = _policy_checks(profile, start)
    reason = stop.engaged()
    out.append(Check("stop file", reason is None, reason or "none"))
    state: dict[str, Any] = {}
    if column is None:
        out.append(Check("column", False, "no connection was made"))
        return out, state
    try:
        for name, (ok, detail) in column.readiness(profile.frame.detector).items():
            out.append(Check(name, ok, detail))
        state["blanked"] = column.is_blanked()
        state["objective_m"] = column.objective_m()
        state["z_m"] = column.z_m()
        state["field_m"] = column.field_m()
        state["xy_m"] = column.xy_m()
        out.append(Check("blanker", state["blanked"] is not None, _blanker(state["blanked"])))
        window = profile.policy.z_window_m
        if start != "fine" and window is not None:
            limits = column.z_limits_m()
            if limits is None:
                out.append(Check("Z travel", False, "the column will not say what its Z travel is"))
            else:
                lo, hi = state["z_m"] - window, state["z_m"] + window
                out.append(
                    Check(
                        "Z travel",
                        limits[0] <= lo and hi <= limits[1],
                        f"window {lo * 1e6:+.1f} to {hi * 1e6:+.1f} um in travel "
                        f"{limits[0] * 1e6:+.0f} to {limits[1] * 1e6:+.0f} um",
                    )
                )
    except Exception as exc:  # noqa: BLE001 - a line of the report, whatever it was
        out.append(Check("column", False, f"{type(exc).__name__}: {exc}"))
    return out, state


def _blanker(blanked: bool | None) -> str:
    if blanked is None:
        return "cannot be read"
    return "closed" if blanked else "OPEN: a run closes it first"


def run_focus(
    column: Any,
    profile: Profile,
    paths: Paths,
    *,
    start: str = "coarse",
    stop: StopSignal | None = None,
    sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
    keep_frames: bool | None = None,
) -> dict[str, Any]:
    """One run, on the record, holding the column. A refusal costs no dose and moves nothing."""
    if start not in STARTS:
        raise Refused(f"a run starts at {' or '.join(STARTS)}, not {start!r}")
    if keep_frames is not None:
        profile = replace(profile, frame=replace(profile.frame, keep=keep_frames))
    stop = stop or StopSignal(paths.stop_file)
    run_id, path = paths.new_run("focus")
    log = EventLog(path)
    base = {"record": str(path), "backend": getattr(column, "label", "none"), "run": run_id}
    try:
        checks, _ = preflight(column, profile, stop, start)
        bad = [c for c in checks if not c.ok]
        if bad:
            return {**base, **_refuse(log, profile, column, start, run_id, bad)}
        driver = Driver(
            column,
            profile,
            sinks=[log, *sinks],
            stop=stop,
            run_id=run_id,
            frames_dir=path.with_suffix("") if profile.frame.keep else None,
        )
        config = {"start": start, "backend": base["backend"]}
        try:
            with DriverLock(paths.lock):
                return {**base, **driver.run(focus_plan(profile, start), config)}
        except DriverBusy as exc:
            one = [Check("driver", False, str(exc))]
            return {**base, **_refuse(log, profile, column, start, run_id, one)}
    finally:
        log.close()


def _refuse(
    log: EventLog, profile: Profile, column: Any, start: str, run_id: str, bad: list[Check]
) -> dict[str, Any]:
    """A refusal is on the record too: it says what was refused, and that nothing was done."""
    reason = "; ".join(f"{c.name}: {c.detail}" for c in bad)
    log(
        {
            "event": "start",
            "t_min": 0.0,
            "at": now().isoformat(timespec="seconds"),
            "run": run_id,
            "column": getattr(column, "label", "none"),
            "config": {"start": start},
            "profile": profile.to_dict(),
        }
    )
    stands = {
        "beam_closed": None,
        "near_focus": False,
        "frames": 0,
        "dose_e_per_a2": 0.0,
        "holds": "nothing was done: no frame was taken and nothing was moved",
    }
    end = {"status": "refused", "reason": reason, "stands": stands, "refusals": [c.name for c in bad]}
    log({"event": "end", "t_min": 0.0, **end})
    return end


__all__ = [
    "Check",
    "DriverBusy",
    "DriverLock",
    "Paths",
    "open_column",
    "open_sim",
    "preflight",
    "run_focus",
    "worst_case_dose",
    "worst_case_frames",
]
