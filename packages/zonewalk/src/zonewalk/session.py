"""Opening a column, the refusals that come before any dose, and one run from end to end."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Self

from .backends import Backend, ColumnState
from .dose import DoseBook, over_field, over_spot
from .driver import Driver, StopSignal, plain, state_dict, tilt_problem
from .errors import Refused
from .plans import PLANS
from .profile import Profile

DEFAULT_PROFILE = "acem_spectra_ultra_300kv"
#: Which of the policy's switches each command needs.
NEEDS = {
    "look": ("looks",),
    "walk": ("looks", "parks"),
    "centre": ("looks", "parks", "stage_moves"),
    "tilt": ("looks", "parks", "stage_moves", "tilts"),
}


def uses_flucam(command: str, profile: Profile) -> bool:
    """Whether a command looks through the FluCam: ``tilt`` always, ``look`` when the policy says so."""
    return command == "tilt" or (command == "look" and profile.policy.camera == "flucam")


def open_items(command: str, profile: Profile) -> list[str]:
    """The ``[open]`` items a command needs answered."""
    needs = NEEDS[command]
    return profile.unconfirmed(
        stage_moves="stage_moves" in needs, tilts="tilts" in needs, flucam=uses_flucam(command, profile)
    )


@dataclass(frozen=True)
class Paths:
    """Where a run's files go. Each backend has its own, so a simulator cannot touch a column's."""

    root: Path

    @classmethod
    def under(cls, state_dir: Path | str | None, backend: str) -> Paths:
        base = Path(state_dir).expanduser() if state_dir else Path.home() / ".zonewalk"
        return cls(base / backend)

    @property
    def stop_file(self) -> Path:
        return self.root / "STOP"

    @property
    def dose(self) -> Path:
        return self.root / "dose.jsonl"

    @property
    def lock(self) -> Path:
        return self.root / "writer.lock"

    @property
    def sim_state(self) -> Path:
        return self.root / "sim_state.json"

    @property
    def tilt_map(self) -> Path:
        return self.root / "tilt_map.json"

    def run_files(self, command: str) -> tuple[str, Path, Path]:
        """A new run's id, its record and its frames' folder. No character a file system refuses."""
        today = datetime.now(UTC).astimezone()
        folder = self.root / "runs" / today.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{command}_{today.strftime('%H%M%S')}"
        run_id, n = stem, 1
        while (folder / f"{run_id}.jsonl").exists():
            n += 1
            run_id = f"{stem}_{n}"
        return run_id, folder / f"{run_id}.jsonl", folder / f"{run_id}_frames"


class Busy(Refused):
    """Another process is driving this column."""


class WriterLock:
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


class EventLog:
    """A sink: each event a line of JSON, flushed, so that a crash leaves everything up to the crash."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, event: dict[str, Any]) -> None:
        self._fh.write(json.dumps(event, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _word(value: str | None) -> str:
    """A vendor's state as a bare lowercase word: ``'VacuumState.Ready'`` is ``ready``."""
    return "" if value is None else str(value).rsplit(".", 1)[-1].strip().lower()


def preflight(
    backend: Backend,
    profile: Profile,
    paths: Paths,
    command: str,
    *,
    on_column: bool,
    current_pa: float | None = None,
    budget: float | None = None,
) -> tuple[list[Check], ColumnState]:
    """Everything that can refuse a run before any dose. Each with its reason."""
    checks: list[Check] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(Check(name, bool(ok), detail))

    if on_column:
        for switch in NEEDS[command]:
            value = getattr(profile.policy, switch)
            check(
                f"policy.{switch}",
                value == "on",
                "on, by the local policy" if value == "on"
                else "off: the shipped policy is off, and a local policy file turns it on",
            )
        unanswered = open_items(command, profile)
        check(
            "open limits",
            not unanswered,
            "each confirmed in the local policy" if not unanswered
            else "an unknown limit means stop and ask. Not confirmed: " + ", ".join(unanswered),
        )
    stops = [paths.stop_file, *([Path(profile.policy.stop_file)] if profile.policy.stop_file else [])]
    standing = [str(p) for p in stops if p.exists()]
    check(
        "stop file", not standing,
        f"none at {stops[0]}" if not standing else f"it exists: {', '.join(standing)}",
    )
    state = backend.state()
    mode = _word(state.optical_mode)
    check("STEM", mode == "stem", f"the optical mode reads {state.optical_mode}")
    check(
        "vacuum", _word(state.vacuum) == "ready",
        f"the vacuum state reads {state.vacuum} (start only in Ready)",
    )
    check(
        "column valves", _word(state.valves) in ("open", "opened"),
        f"the column valves read {state.valves}: closed, every frame is noise",
    )
    check(
        "scan rotation",
        state.scan_rotation_rad is not None and abs(state.scan_rotation_rad) < 1e-6,
        f"it reads {state.scan_rotation_rad} rad (a rotated scan puts the probe elsewhere)",
    )
    if command in ("walk", "centre") and profile.policy.camera == "flucam":
        check(
            "camera", False,
            f"{command} reads Velox's SmartCam panel, and the policy's camera is flucam: use look and tilt, or "
            "set camera = smartcam",
        )
    if uses_flucam(command, profile):
        check(
            "screen", state.screen_inserted is True,
            f"the main screen reads {'in' if state.screen_inserted else state.screen_inserted}: a FluCam look needs "
            "it in, and this tool does not move it",
        )
        check(
            "HAADF", state.haadf_inserted is True,
            f"the HAADF detector reads {state.haadf_inserted}: it starts in, and each look takes it out and puts "
            "it back",
        )
    if command in ("walk", "centre", "tilt"):
        settings = profile.walk
        field = state.field_nm
        fits = field is not None and abs(field / settings.field_nm - 1.0) <= settings.field_tolerance
        check(
            "field", fits,
            f"it reads {field} nm; this tool walks in {settings.field_nm:g} nm, and does not set it",
        )
        park = state.park
        margin = settings.park_margin
        inside = park is not None and all(margin < v < 1.0 - margin for v in park)
        check("park", inside, f"the probe is parked at {park}, margin {margin:g} of the field")
    if command in ("centre", "tilt"):
        problem = tilt_problem(state, profile.limits.alpha_deg)
        check("tilt", problem is None, problem or f"{state.tilt_deg}")
        limits = state.stage_limits_um or {}
        axes = ("x", "y", "z") if command == "tilt" else ("x", "y")
        known = all(a in limits for a in axes) and state.stage_um is not None
        check(
            "stage travel", known,
            f"the column says its {', '.join(axes)} travel" if known
            else f"the column did not say its {', '.join(axes)} travel: unknown is not unlimited, stop and ask",
        )
    looks = command != "centre" or profile.centre.verify_offset_nm > 0.0
    if budget is not None and current_pa is not None and looks:
        open_s = profile.flucam.exposure_s if uses_flucam(command, profile) else profile.look.open_s
        look = over_spot(current_pa, open_s, profile.look.footprint_nm)
        check(
            "budget",
            look <= budget,
            f"one parked look is {look:.3g} e/A^2 on its spot ({current_pa:g} pA, {open_s:g} s, "
            f"{profile.look.footprint_nm:g} nm) against a budget of {budget:.3g}",
        )
    return checks, state


def _frame_seconds(profile: Profile) -> float:
    return profile.frame.px**2 * profile.frame.dwell_s


def what_it_costs(profile: Profile, current_pa: float, field_nm: float | None) -> dict[str, float]:
    """The price of one of each, for whoever is setting a budget."""
    out = {
        "look_on_its_spot_e_per_a2": over_spot(current_pa, profile.look.open_s, profile.look.footprint_nm),
        "flucam_look_on_its_spot_e_per_a2": over_spot(
            current_pa, profile.flucam.exposure_s, profile.look.footprint_nm
        ),
    }
    if field_nm:
        out["frame_on_the_field_e_per_a2"] = over_field(current_pa, _frame_seconds(profile), field_nm)
    return out


def run_command(
    command: str,
    backend: Backend,
    profile: Profile,
    paths: Paths,
    *,
    on_column: bool,
    current_pa: float,
    budget: float,
    stop: StopSignal,
    keep_frames: bool = True,
    extra_sinks: tuple[Any, ...] = (),
) -> dict[str, Any]:
    """One run. Refuses before any dose or runs to a recorded end; never leaves the beam to chance."""
    if not (current_pa > 0.0 and budget > 0.0):
        raise Refused(f"the current and the budget are positive, not {current_pa} and {budget}")
    with WriterLock(paths.lock):
        checks, state = preflight(
            backend, profile, paths, command, on_column=on_column, current_pa=current_pa, budget=budget
        )
        failed = [c for c in checks if not c.ok]
        if failed:
            raise Refused("; ".join(f"{c.name}: {c.detail}" for c in failed))
        run_id, record, frames = paths.run_files(command)
        log = EventLog(record)
        book = DoseBook.load(paths.dose, same_place_nm=profile.dose.same_place_nm)
        driver = Driver(
            backend,
            profile,
            book,
            current_pa=current_pa,
            budget=budget,
            command=command,
            run_id=run_id,
            stop=stop,
            sinks=(log, *extra_sinks),
            frames_dir=frames if keep_frames else None,
            map_path=paths.tilt_map,
        )
        config = {
            "current_pa": current_pa,
            "budget_e_per_a2": budget,
            "backend": getattr(backend, "label", "?"),
            "state_at_start": plain(state_dict(state)),
            "costs": what_it_costs(profile, current_pa, state.field_nm),
        }
        try:
            result = driver.run(PLANS[command](profile, driver.progress), config)
        finally:
            log.close()
        result["record"] = str(record)
        return result


__all__ = [
    "DEFAULT_PROFILE",
    "NEEDS",
    "Busy",
    "Check",
    "EventLog",
    "Paths",
    "WriterLock",
    "open_items",
    "preflight",
    "run_command",
    "uses_flucam",
    "what_it_costs",
]
