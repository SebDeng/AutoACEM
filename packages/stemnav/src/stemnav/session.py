"""Putting a run together: where its files live, the stage map in use, what is refused before any dose, and
one run of each command from end to end."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Self

import numpy as np

from .backends import Backend, ColumnState
from .driver import Driver, StopSignal, plain, tilt_problem
from .errors import Refused
from .geometry import CONVENTION, structure
from .plans import calibrate_plan, capped, frame_plan, goto_plan, legs_for
from .profile import Profile
from .record import EventLog, now, read_events, summary
from .reference import Reference
from .stagemap import Judgement, StageMap, judge

DEFAULT_PROFILE = "acem_spectra_ultra_300kv"
#: Which of the policy's switches each command needs on a column.
NEEDS = {"status": (), "frame": ("frames",), "calibrate": ("frames", "moves"), "goto": ("frames", "moves")}


@dataclass(frozen=True)
class Paths:
    """Where one backend's state lives. The simulator's and a column's never mix."""

    root: Path

    @classmethod
    def under(cls, state_dir: Path | str | None, backend: str) -> Paths:
        base = Path(state_dir).expanduser() if state_dir else Path.home() / ".stemnav"
        return cls(base / backend)

    @property
    def stop_file(self) -> Path:
        return self.root / "STOP"

    @property
    def lock(self) -> Path:
        return self.root / "driver.lock"

    @property
    def sim_state(self) -> Path:
        return self.root / "sim_state.json"

    @property
    def stage_map(self) -> Path:
        return self.root / "stage_map.json"

    @property
    def maps_log(self) -> Path:
        return self.root / "stage_maps.jsonl"

    def run_files(self, command: str) -> tuple[str, Path, Path]:
        """A new run's id, its record and its frames' folder. Never reuses one."""
        moment = now()
        folder = self.root / "runs" / moment.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{command}_{moment.strftime('%H%M%S')}"
        run_id, n = stem, 1
        while (folder / f"{run_id}.jsonl").exists():
            n += 1
            run_id = f"{stem}_{n}"
        return run_id, folder / f"{run_id}.jsonl", folder / f"{run_id}_frames"

    def new_reference(self) -> Path:
        moment = now()
        folder = self.root / "refs" / moment.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem, n = f"ref_{moment.strftime('%H%M%S')}", 1
        path = folder / stem
        while path.with_suffix(".npy").exists():
            n += 1
            path = folder / f"{stem}_{n}"
        return path

    def newest_record(self) -> Path | None:
        runs = self.root / "runs"
        if not runs.exists():
            return None
        records = sorted(runs.glob("*/*.jsonl"), key=lambda p: (p.parent.name, p.stat().st_mtime))
        return records[-1] if records else None


class Busy(Refused):
    """Another process is driving this column."""


class DriverLock:
    """One run at a time on a column. An OS file lock, so that a killed process releases it by itself."""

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
                    raise Busy(f"another run is driving this column ({self.path})") from exc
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


# -- the stage map --------------------------------------------------------------------------------


def current_map(paths: Paths, profile: Profile) -> StageMap:
    """The newest calibration on this backend, or the profile's map."""
    if paths.stage_map.exists():
        return StageMap.from_dict(json.loads(paths.stage_map.read_text(encoding="utf-8")))
    return profile.map.stage_map()


def store_map(paths: Paths, stage_map: StageMap) -> Path:
    paths.root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain(stage_map.to_dict()), indent=1)
    paths.stage_map.write_text(text, encoding="utf-8")
    with paths.maps_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(plain(stage_map.to_dict())) + "\n")
    return paths.stage_map


def judge_now(stage_map: StageMap, profile: Profile, state: ColumnState) -> Judgement:
    tilt = None if state.tilt_deg is None else (state.tilt_deg["alpha"], state.tilt_deg["beta"])
    return judge(
        stage_map,
        profile.map.rules(),
        scan_rotation_rad=state.scan_rotation_rad,
        field_nm=state.field_nm,
        tilt_deg=tilt,
    )


# -- what is refused before any dose --------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _word(value: str | None) -> str:
    """A vendor's state as a bare lowercase word: ``'VacuumState.Ready'`` is ``ready``."""
    return "" if value is None else str(value).rsplit(".", 1)[-1].strip().lower()


def policy_checks(profile: Profile, command: str) -> list[Check]:
    """What a column run needs from the local policy, before a connection is even opened."""
    out = []
    for switch in NEEDS[command]:
        value = getattr(profile.policy, switch)
        out.append(
            Check(
                f"policy.{switch}",
                value == "on",
                "on, by the local policy" if value == "on"
                else "off: the shipped policy is off, and a local policy file turns it on",
            )
        )
    moves = "moves" in NEEDS[command]
    unanswered = profile.unconfirmed(moves=moves)
    out.append(
        Check(
            "open limits",
            not unanswered,
            "each confirmed in the local policy" if not unanswered
            else "an unknown limit means stop and ask. Not confirmed: " + ", ".join(unanswered),
        )
    )
    if command != "status":
        out.append(
            Check("host", bool(profile.policy.host), "given" if profile.policy.host else
                  "the local policy file gives no AutoScript address")
        )
    return out


def stop_files(paths: Paths, profile: Profile) -> list[Path]:
    return [paths.stop_file, *([Path(profile.policy.stop_file)] if profile.policy.stop_file else [])]


def column_checks(state: ColumnState) -> list[Check]:
    """What must be true of the column before any frame."""
    return [
        Check("STEM", _word(state.optical_mode) == "stem", f"the optical mode reads {state.optical_mode}"),
        Check("vacuum", _word(state.vacuum) == "ready",
              f"the vacuum reads {state.vacuum} (start only in Ready)"),
        Check("column valves", _word(state.valves) in ("open", "opened"),
              f"the column valves read {state.valves}: closed, every frame is noise"),
        Check("blanker", state.blanked is not None,
              "cannot be read" if state.blanked is None
              else ("closed" if state.blanked else "OPEN: a run closes it first")),
        Check("scan rotation", state.scan_rotation_rad is not None,
              "cannot be read" if state.scan_rotation_rad is None
              else f"{math.degrees(state.scan_rotation_rad):+.2f} deg (read, never written)"),
    ]


def move_checks(profile: Profile, state: ColumnState) -> list[Check]:
    problem = tilt_problem(state, profile.limits.alpha_deg)
    limits = state.stage_limits_um or {}
    known = "x" in limits and "y" in limits and state.stage_um is not None
    return [
        Check("tilt", problem is None, problem or (
            f"alpha {state.tilt_deg['alpha']:+.2f}, beta {state.tilt_deg['beta']:+.2f} deg, within alpha "
            f"+-{profile.limits.alpha_deg:g} and what the column reads" if state.tilt_deg else "unknown")),
        Check("stage travel", known, "the column says its x and y travel" if known
              else "the column did not say its x and y travel: unknown is not unlimited, stop and ask"),
    ]


def _refuse_if(checks: Iterable[Check]) -> None:
    failed = [c for c in checks if not c.ok]
    if failed:
        raise Refused("; ".join(f"{c.name}: {c.detail}" for c in failed))


def _stops(paths: Paths, profile: Profile) -> Check:
    standing = [str(p) for p in stop_files(paths, profile) if p.exists()]
    return Check(
        "stop file", not standing,
        f"none at {paths.stop_file}" if not standing else f"it exists: {', '.join(standing)}",
    )


def _base_checks(
    backend: Backend, profile: Profile, paths: Paths, command: str, on_column: bool
) -> tuple[list[Check], ColumnState]:
    checks = policy_checks(profile, command) if on_column else []
    checks.append(_stops(paths, profile))
    state = backend.state()
    checks += column_checks(state)
    if "moves" in NEEDS[command]:
        checks += move_checks(profile, state)
    return checks, state


# -- one run --------------------------------------------------------------------------------------


def _run(
    backend: Backend,
    profile: Profile,
    paths: Paths,
    command: str,
    plan_of: Callable[[Driver], Any],
    config: dict[str, Any],
    stop: StopSignal,
    extra_sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
    keep_frames: bool = True,
) -> dict[str, Any]:
    run_id, record, frames = paths.run_files(command)
    log = EventLog(record)
    driver = Driver(
        backend,
        profile,
        command=command,
        run_id=run_id,
        stop=stop,
        sinks=(log, *extra_sinks),
        frames_dir=frames if keep_frames else None,
    )
    try:
        result = driver.run(plan_of(driver), {**config, "backend": getattr(backend, "label", "?")})
    finally:
        log.close()
    result["record"] = str(record)
    return result


def run_frame(
    backend: Backend,
    profile: Profile,
    paths: Paths,
    *,
    field_nm: float,
    on_column: bool,
    stop: StopSignal,
    out: Path | None = None,
    keep_frames: bool = True,
) -> dict[str, Any]:
    """Take a reference: set the field, one frame, and its three files."""
    with DriverLock(paths.lock):
        checks, _ = _base_checks(backend, profile, paths, "frame", on_column)
        fov = profile.fov
        checks.append(Check(
            "field", fov.min_nm <= field_nm <= fov.max_nm,
            f"{field_nm:g} nm; this tool navigates on {fov.min_nm:g} to {fov.max_nm:g} nm",
        ))
        _refuse_if(checks)
        taken: dict[str, Any] = {}
        result = _run(
            backend, profile, paths, "frame", lambda _d: frame_plan(profile, field_nm, taken),
            {"field_nm": field_nm}, stop, keep_frames=False,
        )
        if result["status"] != "done" or "data" not in taken:
            return result
        state: ColumnState = taken["state"]
        stem = out if out is not None else paths.new_reference()
        files = Reference.save(
            stem,
            taken["data"],
            {
                "taken_at": now().isoformat(timespec="seconds"),
                "backend": getattr(backend, "label", "?"),
                "run": result["run"],
                "record": result["record"],
                "field_nm": taken["field_nm"],
                "scan_rotation_rad": state.scan_rotation_rad,
                "stage_um": state.stage_um,
                "tilt_deg": state.tilt_deg,
                "detector": profile.frame.detector,
                "dwell_s": profile.frame.dwell_s,
                "structure": taken["structure"],
                "usable": result.get("usable"),
            },
        )
        h, w = np.asarray(taken["data"]).shape
        result.update(
            reference=files["npy"],
            json=files["json"],
            png=files["png"],
            px=[w, h],
            nm_per_px=taken["field_nm"] / w,
            centre_px=[(w - 1) / 2.0, (h - 1) / 2.0],
            convention=CONVENTION,
            field_nm=taken["field_nm"],
            scan_rotation_deg=None if state.scan_rotation_rad is None
            else math.degrees(state.scan_rotation_rad),
            stage_um=state.stage_um,
            tilt_deg=state.tilt_deg,
        )
        return result


def default_step_um(profile: Profile, field_nm: float) -> float:
    c = profile.calibrate
    return max(c.min_step_um, c.step_fraction * field_nm / 1e3)


def run_calibrate(
    backend: Backend,
    profile: Profile,
    paths: Paths,
    *,
    field_nm: float,
    step_um: float | None,
    on_column: bool,
    stop: StopSignal,
    keep_frames: bool = True,
) -> dict[str, Any]:
    """Measure the stage map at this field and scan rotation, and keep it if every check held."""
    step = default_step_um(profile, field_nm) if step_um is None else float(step_um)
    c, moves = profile.calibrate, profile.moves
    with DriverLock(paths.lock):
        checks, state = _base_checks(backend, profile, paths, "calibrate", on_column)
        fov = profile.fov
        checks.append(Check(
            "field", fov.min_nm <= field_nm <= fov.max_nm,
            f"{field_nm:g} nm; this tool navigates on {fov.min_nm:g} to {fov.max_nm:g} nm",
        ))
        checks.append(Check(
            "step", step >= c.min_step_um,
            f"{step:g} um; at least {c.min_step_um:g}: a shorter one is not much longer than the stage's backlash",
        ))
        largest = c.max_step_fraction * field_nm / 1e3
        checks.append(Check(
            "step against the field", step <= largest,
            f"{step:g} um; at most {c.max_step_fraction:g} of the field, {largest:.2f} um: calibrate at a "
            "larger field" if step > largest else f"{step:g} um, {step * 1e3 / field_nm:.2f} of the field",
        ))
        legs = legs_for(-step, 0.0, moves.approach_um, moves.min_leg_um)
        longest = max(abs(a) for leg in legs for a in leg)
        checks.append(Check(
            "legs", longest <= profile.goto.max_move_um,
            f"the longest leg is {longest:.2f} um, against the {profile.goto.max_move_um:g} um cap",
        ))
        _refuse_if(checks)
        progress: dict[str, Any] = {}
        rules = profile.map.rules()
        result = _run(
            backend, profile, paths, "calibrate",
            lambda _d: calibrate_plan(profile, field_nm, step, rules, progress),
            {"field_nm": field_nm, "step_um": step}, stop, keep_frames=keep_frames,
        )
        result["test_moves"] = progress.get("moves", [])
        if result["status"] == "done":
            tilt = None if state.tilt_deg is None else (state.tilt_deg["alpha"], state.tilt_deg["beta"])
            matrix = result["matrix"]
            stage_map = StageMap(
                matrix=((matrix[0][0], matrix[0][1]), (matrix[1][0], matrix[1][1])),
                scan_rotation_rad=float(state.scan_rotation_rad or 0.0),
                field_nm=field_nm,
                convention=CONVENTION,
                measured_at=now().isoformat(timespec="seconds"),
                source=f"calibrate {result['run']} on {getattr(backend, 'label', '?')}",
                tilt_deg=tilt,
                detail={"step_um": step, "record": result["record"], "moves": progress.get("moves", [])},
            )
            result["map_stored"] = str(store_map(paths, stage_map))
            result["map"] = plain(stage_map.to_dict())
        else:
            result["map_stored"] = None
            result["kept"] = "no map was stored; the one in use is unchanged"
        return result


def goto_checks(
    profile: Profile,
    paths: Paths,
    state: ColumnState,
    reference: Reference,
    target: np.ndarray,
) -> tuple[list[Check], Judgement, StageMap]:
    """What a goto needs beyond a working column: a reference that still holds, a map that does."""
    checks = []
    stale = reference.stale(
        state,
        tilt_deg=profile.stale.tilt_deg,
        rotation_deg=profile.stale.rotation_deg,
        field=profile.stale.field,
    )
    checks.append(Check("reference", not stale, "; ".join(stale) or "still points at what it marked"))
    seen = structure(reference.data)
    checks.append(Check(
        "reference structure", seen >= profile.frame.min_structure,
        f"{seen:.2f}" + ("" if seen >= profile.frame.min_structure else
                         f", under {profile.frame.min_structure:g}: vacuum or no beam, nothing to register on"),
    ))
    stage_map = current_map(paths, profile)
    verdict = judge_now(stage_map, profile, state)
    checks.append(Check(
        "stage map", verdict.ok,
        "; ".join(verdict.reasons) if not verdict.ok else (
            f"{stage_map.source}" + (f"; {'; '.join(verdict.notes)}" if verdict.notes else "")),
    ))
    if verdict.ok and state.stage_um is not None:
        away_um = np.array([state.stage_um["x"] - reference.stage_um["x"],
                            state.stage_um["y"] - reference.stage_um["y"]])
        away_nm = float(np.hypot(*(verdict.matrix @ away_um * 1e3)))
        limit = profile.stale.max_away * reference.field_nm
        checks.append(Check(
            "reference in view", away_nm <= limit,
            f"the stage is {away_nm:.0f} nm of picture from where the reference was taken"
            + ("" if away_nm <= limit else f", over {limit:.0f}: it is out of view, take a new reference"),
        ))
    if verdict.ok:
        moves = profile.moves
        wanted = -np.linalg.solve(verdict.matrix, target) / 1e3
        _, shortened = capped(wanted, profile.goto.max_move_um, moves.approach_um, moves.min_leg_um)
        checks.append(Check(
            "first move", True,
            f"about ({wanted[0]:+.2f}, {wanted[1]:+.2f}) um"
            + (f", in pieces of at most {profile.goto.max_move_um:g} um a leg" if shortened else ""),
        ))
    return checks, verdict, stage_map


def run_goto(
    backend: Backend,
    profile: Profile,
    paths: Paths,
    *,
    reference_path: Path,
    px: tuple[float, float] | None = None,
    nm: tuple[float, float] | None = None,
    tol_nm: float | None = None,
    rounds: int | None = None,
    on_column: bool,
    stop: StopSignal,
    keep_frames: bool = True,
) -> dict[str, Any]:
    """Bring a point of a reference to the field's centre, closed loop."""
    reference = Reference.load(reference_path)
    target, pixel = reference.target_nm(px=px, nm=nm, edge_margin=profile.goto.edge_margin)
    tol = profile.goto.tol_nm if tol_nm is None else float(tol_nm)
    n = profile.goto.rounds if rounds is None else int(rounds)
    if not tol > 0.0 or n < 1:
        raise Refused(f"--tol-nm is positive and --rounds at least 1, not {tol} and {n}")
    if reference.data.shape[1] > 4096:
        raise Refused("a reference wider than 4096 px is not one this tool took")
    with DriverLock(paths.lock):
        checks, state = _base_checks(backend, profile, paths, "goto", on_column)
        more, verdict, stage_map = goto_checks(profile, paths, state, reference, target)
        checks += more
        _refuse_if(checks)
        assert verdict.matrix is not None
        progress: dict[str, Any] = {}
        matrix = verdict.matrix
        # The goto's frames are the reference's: the same pixel count, the profile's dwell.
        run_profile = replace(profile, frame=replace(profile.frame, px=reference.data.shape[1]))
        result = _run(
            backend, run_profile, paths, "goto",
            lambda _d: goto_plan(
                run_profile, reference.data, reference.nm_per_px, target, matrix, progress,
                tol_nm=tol, rounds=n,
            ),
            {
                "reference": str(reference.stem.with_suffix(".npy")),
                "target_px": [float(v) for v in pixel],
                "target_nm": [float(v) for v in target],
                "tol_nm": tol,
                "rounds": n,
                "map": plain(stage_map.to_dict()),
                "map_now": verdict.to_dict(),
            },
            stop, keep_frames=keep_frames,
        )
        residual = progress.get("residual_nm")
        kept = [e.get("saved") for e in read_events(Path(result["record"])) if e.get("event") == "frame"]
        result.update(
            last_frame=kept[-1] if kept else None,
            reference=str(reference.stem.with_suffix(".npy")),
            target_px=[float(v) for v in pixel],
            target_nm=[float(v) for v in target],
            map={"source": stage_map.source, **verdict.to_dict()},
            start=progress.get("start"),
            moves=progress.get("moves", []),
            rounds=progress.get("rounds", 0),
            residual_nm=residual,
            residual_norm_nm=None if residual is None else float(np.hypot(*residual)),
            total_move_um=progress.get("total_move_um", [0.0, 0.0]),
            arrived=result.get("status") == "done",
        )
        return result


def status_report(
    backend: Backend | None, profile: Profile, paths: Paths, *, on_column: bool
) -> dict[str, Any]:
    """What is true before a run. Reads only."""
    checks = policy_checks(profile, "goto") if on_column else []
    checks.append(_stops(paths, profile))
    out: dict[str, Any] = {"stop_file": str(paths.stop_file), "profile": profile.name}
    stage_map = current_map(paths, profile)
    out["map"] = {"in_use": plain(stage_map.to_dict()),
                  "from": "a calibration on this backend" if paths.stage_map.exists() else "the profile"}
    if on_column:
        out["open_limits"] = {k: profile.open[k] for k in profile.unconfirmed(moves=True)}
    if backend is None:
        checks.append(Check("column", False, "no connection was made"))
    else:
        state = backend.state()
        checks += column_checks(state) + move_checks(profile, state)
        verdict = judge_now(stage_map, profile, state)
        checks.append(Check("stage map", verdict.ok, "; ".join(verdict.reasons) or "; ".join(
            verdict.notes) or "measured at this scan rotation"))
        out["map"]["now"] = verdict.to_dict()
        out["state"] = state.to_dict()
        out["mode"], out["blanked"] = state.optical_mode, state.blanked
        out["scan_rotation_deg"] = None if state.scan_rotation_rad is None else math.degrees(
            state.scan_rotation_rad)
        out["field_nm"] = state.field_nm
    failed = [c for c in checks if not c.ok]
    newest = paths.newest_record()
    out.update(
        status="ready" if not failed else "not ready",
        reason="; ".join(f"{c.name}: {c.detail}" for c in failed) or "nothing would be refused",
        checks=[c.__dict__ for c in checks],
        last_run=None if newest is None else summary(newest),
    )
    return out


__all__ = [
    "DEFAULT_PROFILE",
    "NEEDS",
    "Busy",
    "Check",
    "DriverLock",
    "Paths",
    "current_map",
    "default_step_um",
    "goto_checks",
    "policy_checks",
    "run_calibrate",
    "run_frame",
    "run_goto",
    "status_report",
    "stop_files",
    "store_map",
]
