"""Putting a run together: where its files live, which backends it uses, and the checks before it.

The command line and the window both come through here, so they run the same thing the same way.
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Self

from .backends.ceos import CeosCorrector, Ledger
from .backends.ceos_rpc import CeosRpcError, CeosRpcProtocolError
from .backends.column import AutoScriptColumn, ManualColumn
from .backends.sim import Scenario, SimColumn, SimGateway
from .clock import now
from .driver import Driver, StopSignal
from .engine import TuneConfig, Write, checks_only, one_measurement, quick_or_full
from .errors import Refused, Stopped
from .fine import FineConfig, fine_tune, run_dose, scan_reach
from .offsets import OffsetBook
from .profile import Profile
from .record import EventLog


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "column"


@dataclass(frozen=True)
class Paths:
    """Where one column's state lives: the ledger, the kept offsets, the runs, the writer's lock."""

    root: Path
    ledger: Path
    offsets: Path
    runs: Path
    lock: Path

    @classmethod
    def under(cls, root: Path, *, ledger: Path | None = None) -> Paths:
        root = Path(root)
        return cls(
            root=root,
            ledger=Path(ledger) if ledger else root / "ledger.jsonl",
            offsets=root / "fast_offset.json",
            runs=root / "runs",
            lock=root / "writer.lock",
        )

    @classmethod
    def default_ceos(cls, host: str, port: int, *, ledger: Path | None = None) -> Paths:
        """Keyed by the corrector, not the profile: a renamed profile is the same corrector, with
        the same ledger, caps and writer."""
        return cls.under(Path.home() / ".probetune" / _slug(f"ceos {host} {port}"), ledger=ledger)

    @classmethod
    def default_sim(cls) -> Paths:
        return cls.under(Path.home() / ".probetune" / "sim")

    def for_sim(self) -> Paths:
        """The simulator's own files: its writes never reach the column's ledger or offsets."""
        return Paths.under(self.root / "sim")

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


class WriterBusy(Refused):
    """Another process holds the corrector."""


class WriterLock:
    """One writer at a time. An OS file lock, so a killed process releases it by itself.

    ``wait_s`` rides out a brief hold, such as a status read checking whether the lock is free.
    """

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
                    raise WriterBusy(
                        f"another process is writing to this corrector ({self.path})"
                    ) from exc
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


@dataclass
class Backends:
    """A corrector and a column, ready to drive."""

    corrector: Any
    column: Any
    label: str
    #: Sets the tableau's exposure, for a backend that can. CEOS's gateway cannot.
    set_exposure: Callable[[float], None] | None = None


def _stop_door(stop_file: str | Path | None) -> Callable[[], None] | None:
    """A site's E-stop flag as a door: while the file exists, nothing goes out."""
    if stop_file is None:
        return None
    flag = Path(stop_file)

    def door() -> None:
        if flag.exists():
            raise Stopped(f"the stop file {flag}")

    return door


def open_ceos(
    profile: Profile,
    paths: Paths,
    host: str,
    port: int = 7072,
    *,
    autoscript_host: str | None = None,
    autoscript_port: int = 7521,
    before_call: Callable[[], None] | None = None,
    stop_file: str | Path | None = None,
) -> Backends:
    """The real corrector through its gateway; the blanker through AutoScript if given a host."""
    from .backends.ceos_rpc import call

    def transport(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        return call(host, port, method, params, timeout_s=timeout_s)

    corrector = CeosCorrector(
        profile.policy, transport, Ledger(paths.ledger), before_call=before_call
    )
    door = _stop_door(stop_file)
    if door is not None:
        corrector.add_door(door)
    column = (
        ManualColumn()
        if autoscript_host is None
        else AutoScriptColumn(autoscript_host, autoscript_port)
    )
    return Backends(corrector, column, f"CEOS gateway {host}:{port}")


def open_sim(
    profile: Profile,
    paths: Paths,
    *,
    scenario: str | Path = "sim_acem_reload",
    seed: int | None = None,
    speed: float | None = None,
    exposure_s: float | None = None,
    fresh: bool = False,
    stop_file: str | Path | None = None,
) -> Backends:
    """The simulator, with its own files.

    Its policy is on whatever the profile says: it can move nothing. ``fresh`` starts it from the
    scenario's reload, as if the routine alignment had just been loaded.
    """
    policy = replace(profile.policy, measure="on", writes="on", semantics="compensate", knobs="on")
    column = SimColumn(profile.tableau.field_m)
    gateway = SimGateway(
        Scenario.load(scenario),
        profile,
        column,
        seed=seed,
        exposure_s=exposure_s,
        speed=speed,
        path=paths.root / "sim_state.json",
    )
    if fresh:
        gateway.reload()
    ledger = Ledger(paths.ledger)
    corrector = CeosCorrector(policy, gateway, ledger, before_call=_stop_door(stop_file))
    corrector.clock = gateway.clock  # type: ignore[attr-defined]
    corrector.gateway = gateway  # type: ignore[attr-defined]
    return Backends(corrector, column, "simulator")


@dataclass(frozen=True)
class Check:
    """One line of what is true before a run."""

    name: str
    ok: bool
    detail: str


def preflight(backends: Backends, profile: Profile, *, gui_idle: bool | None = None) -> list[Check]:
    """What can be known without measuring anything. Reads only."""
    out: list[Check] = []
    policy = backends.corrector.policy
    try:
        info = backends.corrector.info()
        out.append(Check("gateway", True, info.summary()))
        out.append(Check("STEM", "stem" in info.mode.casefold(), f"mode {info.mode!r}"))
    except Exception as exc:  # noqa: BLE001 - a line of the report, whatever it was
        out.append(Check("gateway", False, f"{type(exc).__name__}: {exc}"))
    wanted = profile.tableau.field_m
    try:
        got = backends.column.field_of_view_m()
    except Exception as exc:  # noqa: BLE001 - a line of the report, whatever it was
        out.append(Check("field", False, f"{type(exc).__name__}: {exc}"))
    else:
        if wanted is None or got is None:
            out.append(Check("field", True, "not checked: the operator sets it"))
        else:
            ok = abs(got / wanted - 1.0) <= profile.tableau.field_tolerance
            out.append(Check("field", ok, f"{got * 1e9:.1f} nm, wanted {wanted * 1e9:.1f} nm"))
    try:
        blanked = backends.column.is_blanked()
    except Exception as exc:  # noqa: BLE001 - a line of the report, whatever it was
        out.append(Check("blanker", False, f"{type(exc).__name__}: {exc}"))
    else:
        if blanked is None:
            out.append(Check("blanker", True, "not read: the operator holds the beam"))
        else:
            out.append(Check("blanker", True, "closed" if blanked else "open"))
    out.append(Check("measure", policy.measure == "on", f"policy.measure = {policy.measure}"))
    writable = policy.writes == "on" and policy.semantics != "unknown"
    out.append(
        Check(
            "writes",
            writable,
            f"policy.writes = {policy.writes}, semantics = {policy.semantics}",
        )
    )
    if gui_idle is not None:
        out.append(Check("S-CORR GUI idle", gui_idle, "the operator's word"))
    # Said, and never a failure: a site that only ever tunes on Pt keeps it off.
    out.append(Check("stigmator and objective", True, f"policy.knobs = {policy.knobs}"))
    return out


def _require_stem(backends: Backends) -> None:
    """Ask the corrector before the beam opens, not after."""
    try:
        info = backends.corrector.info()
    except (OSError, CeosRpcError, CeosRpcProtocolError) as exc:
        raise Refused(f"the gateway does not answer: {type(exc).__name__}: {exc}") from exc
    if "stem" not in info.mode.casefold():
        raise Refused(f"the corrector reports mode {info.mode!r}; it is measured in STEM only")


def _require_column(backends: Backends, by_hand: bool) -> None:
    if getattr(backends.column, "by_hand", False) and not by_hand:
        raise Refused(
            "there is no connection to the microscope, so this tool cannot blank the beam or read "
            "the field: at the wrong field a tableau's numbers are not the probe's. Give "
            "--autoscript-host, or hold the beam open, set the tableau's field, and say so "
            "(--by-hand, or the window's check box)"
        )


def _refuse_unless_ready(
    backends: Backends, profile: Profile, writes: str, gui_idle: bool, by_hand: bool
) -> None:
    """A tune that cannot finish is refused now, before it spends any dose."""
    policy = backends.corrector.policy
    if policy.measure != "on":
        raise Refused("policy.measure is off: a site turns it on in its local policy file")
    _require_column(backends, by_hand)
    if writes != "dry":
        if policy.writes != "on":
            raise Refused(f"policy.writes is {policy.writes}: a tune needs on (a dry run does not)")
        if policy.semantics == "unknown":
            raise Refused(
                "policy.semantics is unknown: record what the sign test showed before a tune writes"
            )
        planner = profile.planner
        terms = [t for t in (*planner.candidates, "WD", "C1") if t not in planner.never_write]
        uncapped = [t for t in terms if t not in policy.max_step_m or t not in policy.max_total_m]
        if uncapped:
            raise Refused(
                f"no cap for {', '.join(uncapped)} in policy.max_step_m and max_total_m: the tune "
                "would stop partway, having written the others"
            )
        if not gui_idle:
            raise Refused(
                "a tune needs the operator's word that neither the S-CORR GUI nor Sherpa is driving "
                "the corrector (--gui-idle, or the window's check box)"
            )
    _require_stem(backends)


def run_tune(
    backends: Backends,
    profile: Profile,
    paths: Paths,
    cfg: TuneConfig,
    *,
    writes: str = "auto",
    gui_idle: bool = False,
    exposure_confirmed: bool = False,
    by_hand: bool = False,
    approve: Callable[[Write], bool] | None = None,
    sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
    stop: StopSignal | None = None,
    started_by: str = "operator",
) -> dict[str, Any]:
    """One tune, on the record, holding the writer's lock."""
    if writes == "dry" and not cfg.dry_run:
        cfg = replace(cfg, dry_run=True)
    if cfg.dry_run:
        writes = "dry"
    _refuse_unless_ready(backends, profile, writes, gui_idle, by_hand)
    if cfg.exposure_s is not None and backends.set_exposure is None and not exposure_confirmed:
        raise Refused(
            f"this tune expects a tableau exposure of {cfg.exposure_s} s, and this backend cannot "
            "set it: set it in the S-CORR GUI and say so (--exposure-set, or the window's check box)"
        )
    plan = quick_or_full(cfg, profile, OffsetBook(paths.offsets))
    return _run(
        plan, cfg.to_dict(), cfg.mode, backends, profile, paths, cfg.exposure_s,
        writes=writes, gui_idle=gui_idle, approve=approve, sinks=sinks, stop=stop,
        started_by=started_by,
    )


def _refuse_fine_unless_ready(
    backends: Backends, profile: Profile, cfg: FineConfig, gui_idle: bool
) -> None:
    """A fine tune that cannot finish is refused now, before any dose."""
    policy = backends.corrector.policy
    fine = profile.fine
    column = backends.column
    if policy.measure != "on":
        raise Refused("policy.measure is off: a site turns it on in its local policy file")
    if not getattr(column, "can_image", False):
        raise Refused(
            "a fine tune scans the crystal and moves the stigmator and the objective, so it needs "
            "the microscope's client: give --autoscript-host"
        )
    dose = run_dose(profile)
    if dose is None:
        raise Refused("the profile's dose.current_pa is not set, so a run's dose is not known")
    if cfg.dry_run:
        _require_stem(backends)
        return
    if dose > fine.dose_budget_e_per_a2:
        raise Refused(
            f"a run gives the centre of the field {dose:,.0f} e/A^2, past the "
            f"{fine.dose_budget_e_per_a2:,.0f} of fine.dose_budget_e_per_a2"
        )
    if policy.writes != "on":
        raise Refused(f"policy.writes is {policy.writes}: a fine tune needs on")
    if policy.semantics == "unknown":
        raise Refused("policy.semantics is unknown: record what the sign test showed before writing")
    if "A2" not in policy.max_step_m or "A2" not in policy.max_total_m:
        raise Refused("no cap for A2 in the policy")
    if policy.knobs != "on":
        raise Refused("policy.knobs is off: the stigmator and the objective need it on in the local policy")
    if not gui_idle:
        raise Refused(
            "a fine tune needs the operator's word that neither the S-CORR GUI nor Sherpa is driving "
            "the corrector (--gui-idle, or the window's check box)"
        )
    _require_stem(backends)
    # What it may do must fit what the caps have left: better now than with a kick out.
    now_at = math.hypot(*backends.corrector.ledger.outstanding().get("A2", (0.0, 0.0)))
    if now_at + 2 * fine.a2_kick_m > policy.max_total_m["A2"]:
        raise Refused(
            f"A2 stands {now_at * 1e9:.0f} nm on the ledger, and a fit may add "
            f"{2 * fine.a2_kick_m * 1e9:.0f}: past its cap (policy.max_total_m). Reload and rebase"
        )
    stig_reach, focus_reach = scan_reach(profile)
    stig = max(abs(float(v)) for v in column.stigmator())
    if stig + stig_reach > policy.max_stig:
        raise Refused(
            f"the stigmator reads {stig:.5f}, and a run may move it {stig_reach:g}: past "
            f"+-{policy.max_stig:g} (policy.max_stig). Reload the alignment"
        )
    reads = float(column.defocus_m())
    if abs(reads) + focus_reach > policy.max_focus_m:
        raise Refused(
            f"the objective reads {reads * 1e9:+.1f} nm, and a run may move it "
            f"{focus_reach * 1e9:.0f} nm: past +-{policy.max_focus_m * 1e9:.0f} nm "
            "(policy.max_focus_m). Take it up by Z first"
        )


def run_fine(
    backends: Backends,
    profile: Profile,
    paths: Paths,
    cfg: FineConfig | None = None,
    *,
    gui_idle: bool = False,
    sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
    stop: StopSignal | None = None,
    started_by: str = "operator",
) -> dict[str, Any]:
    """A fine tune on the crystal, on the record, holding the writer's lock."""
    cfg = cfg or FineConfig()
    _refuse_fine_unless_ready(backends, profile, cfg, gui_idle)
    return _run(
        fine_tune(cfg, profile), cfg.to_dict(), cfg.mode, backends, profile, paths, None,
        writes="dry" if cfg.dry_run else "auto", gui_idle=gui_idle, approve=None, sinks=sinks,
        stop=stop, started_by=started_by, fine=True,
    )


def run_checks(
    backends: Backends,
    profile: Profile,
    paths: Paths,
    n: int = 3,
    *,
    exposure_s: float | None = None,
    by_hand: bool = False,
    sinks: Iterable[Callable[[dict[str, Any]], None]] = (),
    stop: StopSignal | None = None,
    started_by: str = "operator",
) -> dict[str, Any]:
    """Check Standards alone: they judge the probe and write nothing."""
    _refuse_unless_ready(backends, profile, "dry", False, by_hand)
    plan = checks_only(n, profile, exposure_s)
    config = {"mode": "check", "verify_n": n, "exposure_s": exposure_s}
    return _run(
        plan, config, "check", backends, profile, paths, exposure_s, writes="dry", gui_idle=False,
        approve=None, sinks=sinks, stop=stop, started_by=started_by,
    )


def run_measure(
    backends: Backends,
    profile: Profile,
    paths: Paths,
    kind: str,
    *,
    exposure_s: float | None = None,
    by_hand: bool = False,
    stop: StopSignal | None = None,
    started_by: str = "operator",
) -> dict[str, Any]:
    """One measurement, under the same beam, field and validity checks, and on the record."""
    _refuse_unless_ready(backends, profile, "dry", False, by_hand)
    plan = one_measurement(kind, profile)
    config = {"mode": "measure", "kind": kind, "exposure_s": exposure_s}
    return _run(
        plan, config, "measure", backends, profile, paths, exposure_s, writes="dry", gui_idle=False,
        approve=None, sinks=(), stop=stop, started_by=started_by,
    )


def _run(
    plan: Any,
    config: dict[str, Any],
    label: str,
    backends: Backends,
    profile: Profile,
    paths: Paths,
    exposure_s: float | None,
    *,
    writes: str,
    gui_idle: bool,
    approve: Callable[[Write], bool] | None,
    sinks: Iterable[Callable[[dict[str, Any]], None]],
    stop: StopSignal | None,
    started_by: str,
    fine: bool = False,
) -> dict[str, Any]:
    run_id, path = paths.new_run(label)
    log = EventLog(path)
    driver = Driver(
        backends.corrector,
        backends.column,
        profile,
        writes=writes,
        gui_idle=gui_idle,
        approve=approve,
        sinks=[log, *sinks],
        stop=stop,
        offsets=OffsetBook(paths.offsets),
        run_id=run_id,
        exposure_s=exposure_s,
        started_by=started_by,
        images_dir=path.with_suffix("") if fine else None,
    )
    restore = None
    try:
        with WriterLock(paths.lock):
            if exposure_s is not None and backends.set_exposure is not None:
                backends.set_exposure(exposure_s)
                restore = profile.tableau.reference_exposure_s
            try:
                result = driver.run(plan, {**config, "backend": backends.label})
            finally:
                if restore is not None and backends.set_exposure is not None:
                    backends.set_exposure(restore)
    finally:
        log.close()
    return {**result, "record": str(path), "backend": backends.label}


def undo(
    backends: Backends,
    paths: Paths,
    *,
    every: bool = False,
    gui_idle: bool = False,
    stop: StopSignal | None = None,
    started_by: str = "operator",
) -> list:
    """Take back the newest open write, or all of them. A stop ends the walk between writes."""
    done = []
    with WriterLock(paths.lock):
        while True:
            if stop is not None and stop.engaged():
                break
            entry = backends.corrector.undo(
                gui_idle=gui_idle, why="undo", started_by=started_by
            )
            if entry is None:
                break
            done.append(entry)
            if not every:
                break
    return done


def rebase(backends: Backends, paths: Paths, reason: str) -> dict[str, Any]:
    """Mark the corrector as reloaded: the ledger's earlier writes no longer count."""
    with WriterLock(paths.lock):
        return backends.corrector.ledger.rebase(reason)


__all__ = [
    "Backends",
    "Check",
    "Paths",
    "WriterBusy",
    "WriterLock",
    "open_ceos",
    "open_sim",
    "preflight",
    "rebase",
    "run_checks",
    "run_fine",
    "run_measure",
    "run_tune",
    "undo",
]
