"""The command line: what an agent drives, and what a person can script.

    probetune status  --backend sim
    probetune tune    --backend ceos --host H --autoscript-host H --policy local.toml --gui-idle
    probetune check   --backend ceos --host H --autoscript-host H --policy local.toml -n 3
    probetune fine    --backend ceos --host H --autoscript-host H --policy local.toml --gui-idle
    probetune report  RUN.jsonl [RUN2.jsonl ...] [--figure out.png]
    probetune gui     --backend sim
    probetune gui     --watch RUN.jsonl [--stop-file STOP]

Exit status: 0 the run did what it set out to, 2 it was refused, stopped or failed. ``--json`` prints
the result as one JSON object, for a script.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .backends.ceos_rpc import CeosRpcError, CeosRpcProtocolError
from .backends.sim import random_injection
from .clock import now
from .driver import StopSignal
from .engine import TuneConfig, Write
from .errors import ProbetuneError, Stopped
from .fine import FineConfig
from .offsets import OffsetBook
from .profile import Profile
from .record import RunModel
from .report import compare, figure, landing, run_report, summary_json
from .session import (
    Backends,
    Paths,
    open_ceos,
    open_sim,
    preflight,
    rebase,
    run_checks,
    run_fine,
    run_measure,
    run_tune,
    undo,
)
from .terms import show_value

DEFAULT_PROFILE = "acem_spectra_ultra_300kv"
FAILED = 2


def _add_backend(p: argparse.ArgumentParser, *, required: bool = True) -> None:
    g = p.add_argument_group("where")
    # No default. A command that drifted onto the simulator would report success on nothing, and a
    # rebase or an undo would act on the wrong ledger.
    g.add_argument(
        "--backend", choices=("sim", "ceos"), required=required,
        help="sim: the simulator, which moves nothing. ceos: the corrector, through its gateway",
    )
    g.add_argument("--host", help="the CEOS gateway's address")
    g.add_argument("--port", type=int, default=7072, help="the CEOS gateway's port")
    g.add_argument(
        "--autoscript-host", help="the microscope's AutoScript address; without it the operator "
        "holds the beam and sets the field"
    )
    g.add_argument("--autoscript-port", type=int, default=7521)
    g.add_argument("--profile", default=DEFAULT_PROFILE, help="a profile file or a shipped name")
    g.add_argument("--policy", type=Path, help="a local file that turns the policy on")
    g.add_argument(
        "--response", metavar="ID",
        help="run on this entry of the profile's response file (default: the entry it says is in use)",
    )
    g.add_argument("--state-dir", type=Path, help="where the ledger, offsets and runs live")
    g.add_argument("--ledger", type=Path, help="a ledger kept somewhere else")
    g.add_argument(
        "--stop-file", type=Path,
        help="while this file exists, nothing is sent (default: the policy's stop_file)",
    )
    g.add_argument("--scenario", default="sim_acem_reload", help="--backend sim: the scenario")
    g.add_argument("--seed", type=int, help="--backend sim: the noise's seed")
    g.add_argument("--fresh", action="store_true", help="--backend sim: start from a reload")


def _add_run(p: argparse.ArgumentParser) -> None:
    p.add_argument("--exposure", type=float, help="the tableau's exposure, s")
    p.add_argument(
        "--exposure-set", action="store_true",
        help="the exposure is already set in the S-CORR GUI (the gateway cannot set it)",
    )
    p.add_argument(
        "--by-hand", action="store_true",
        help="no --autoscript-host: the operator holds the beam open and has set the field",
    )
    p.add_argument("--started-by", default="operator", help="who is running this, for the ledger")
    p.add_argument("--json", action="store_true", help="print the result as JSON")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="probetune", description=__doc__.split("\n", 1)[0])
    ap.add_argument("--version", action="version", version=f"probetune {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("status", help="what is true before a run; reads only")
    _add_backend(p)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tune", help="tune the probe")
    _add_backend(p)
    _add_run(p)
    p.add_argument("--mode", choices=("quick", "full"), default="quick")
    p.add_argument("--writes", choices=("auto", "confirm", "dry"), default="auto")
    p.add_argument("--gui-idle", action="store_true",
                   help="the operator's word: neither the S-CORR GUI nor Sherpa drives the corrector")
    p.add_argument("--goal-pm", type=float)
    p.add_argument("--min-gain-pm", type=float)
    p.add_argument("--rounds", type=int)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--quick-rounds", type=int)
    p.add_argument("--verify-n", type=int, help="check Standards after the tune (0: none)")
    p.add_argument("--c1a1-follow", type=int,
                   help="--mode full: this many C1A1 rounds after the first Standard's writes, A1 and C1 only")
    p.add_argument("--c1a1-first", type=int,
                   help="up to this many C1A1 rounds before the first Standard, A1 and C1 only, while A1 is large")
    p.add_argument("--c1a1-min-a1-nm", type=float,
                   help="a C1A1 writes A1 only when it reads A1 at or over this (default 3 nm)")
    p.add_argument("--couplings", action="store_true", default=None,
                   help="plan with the response entry's couplings (what a write moves in other terms)")
    p.add_argument("--measure-offset", action="store_true",
                   help="measure Fast's offset now: needed unless the state came from a reload")
    p.add_argument("--no-stop-at-noise", dest="stop_at_noise", action="store_false", default=None)
    p.add_argument("--no-offset-mean", dest="offset_mean", action="store_false", default=None)
    p.add_argument("--no-converge-on-plan", dest="converge_on_plan", action="store_false",
                   default=None)
    p.add_argument("--confirm-standard", action="store_true", default=None)
    p.add_argument("--offset-s3", action="store_true", default=None)
    p.add_argument("--blind-high", action="store_true", default=None)
    p.add_argument("--inject", metavar="C3=3,S3=1,...",
                   help="--backend sim: add these high orders, um, at random phases, and seal them")

    p = sub.add_parser("fine", help="on the crystal: tune A2, A1 and C1 from the image")
    _add_backend(p)
    p.add_argument("--dry-run", action="store_true", help="one look, and nothing moved")
    p.add_argument(
        "--site-fold", type=int,
        help="the columns' site symmetry, when it is less than the lattice alone allows",
    )
    p.add_argument("--gui-idle", action="store_true",
                   help="the operator's word: neither the S-CORR GUI nor Sherpa drives the corrector")
    p.add_argument("--started-by", default="operator", help="who is running this, for the ledger")
    p.add_argument("--json", action="store_true", help="print the result as JSON")

    p = sub.add_parser("check", help="check Standards: judge the probe, write nothing")
    _add_backend(p)
    _add_run(p)
    p.add_argument("-n", type=int, default=3)

    p = sub.add_parser("measure", help="one measurement, on the record; writes nothing")
    _add_backend(p)
    p.add_argument("kind", choices=("c1a1", "fast", "standard"))
    p.add_argument("--by-hand", action="store_true")

    p = sub.add_parser("ledger", help="what has been sent since the last rebase")
    _add_backend(p)

    p = sub.add_parser("undo", help="take back the newest open write, or all of them")
    _add_backend(p)
    p.add_argument("--all", action="store_true", dest="every")
    p.add_argument("--gui-idle", action="store_true")

    p = sub.add_parser("rebase", help="the corrector was reloaded: forget the writes before now")
    _add_backend(p)
    p.add_argument("reason")

    p = sub.add_parser("report", help="what records say")
    p.add_argument("records", nargs="+", help="record files; wildcards are expanded here")
    p.add_argument("--figure", type=Path, help="also draw D50 against time (needs matplotlib)")
    p.add_argument("--landing", action="store_true", help="also how well the writes landed")

    p = sub.add_parser("gui", help="the window")
    _add_backend(p, required=False)  # --watch needs none: it connects to nothing
    p.add_argument("--watch", type=Path, help="follow this run's record; sends nothing")
    p.add_argument("--speed", type=float, default=60.0, help="--backend sim: how fast time runs")
    return ap


def _stop_file(args: argparse.Namespace, profile: Profile) -> Path | None:
    flag = args.stop_file or profile.policy.stop_file
    return None if flag is None else Path(flag)


def _open(
    args: argparse.Namespace, *, exposure_s: float | None = None
) -> tuple[Profile, Paths, Backends]:
    profile = Profile.load(args.profile, policy=args.policy, response=args.response)
    flag = _stop_file(args, profile)
    if args.backend == "sim":
        if args.host or args.autoscript_host or args.ledger:
            raise ProbetuneError(
                "--backend sim takes no --host, --autoscript-host or --ledger: it touches no column"
            )
        paths = Paths.under(args.state_dir).for_sim() if args.state_dir else Paths.default_sim()
        backends = open_sim(
            profile, paths, scenario=args.scenario, seed=args.seed, exposure_s=exposure_s,
            fresh=args.fresh, stop_file=flag,
        )
        if exposure_s is not None:
            backends.corrector.gateway.seed_offsets(OffsetBook(paths.offsets), exposure_s)
        backends.set_exposure = lambda seconds: None
        return profile, paths, backends
    if not args.host:
        raise ProbetuneError("--backend ceos needs --host")
    if args.state_dir:
        paths = Paths.under(args.state_dir, ledger=args.ledger)
    else:
        paths = Paths.default_ceos(args.host, args.port, ledger=args.ledger)
    backends = open_ceos(
        profile, paths, args.host, args.port, autoscript_host=args.autoscript_host,
        autoscript_port=args.autoscript_port, stop_file=flag,
    )
    return profile, paths, backends


def _tune_config(args: argparse.Namespace) -> TuneConfig:
    changes: dict[str, Any] = {}
    for name, attr in (
        ("goal_pm", "goal_pm"),
        ("min_gain_pm", "min_gain_pm"),
        ("rounds", "rounds"),
        ("max_minutes", "max_minutes"),
        ("quick_rounds", "quick_rounds"),
        ("verify_n", "verify_n"),
        ("c1a1_follow", "c1a1_follow"),
        ("c1a1_first", "c1a1_first"),
        ("couplings", "couplings"),
        ("exposure_s", "exposure"),
        ("stop_at_noise", "stop_at_noise"),
        ("offset_mean", "offset_mean"),
        ("converge_on_plan", "converge_on_plan"),
        ("confirm_standard", "confirm_standard"),
        ("offset_s3", "offset_s3"),
        ("blind_high", "blind_high"),
    ):
        value = getattr(args, attr)
        if value is not None:
            changes[name] = value
    if args.measure_offset:
        changes["measure_offset"] = True
    if args.c1a1_min_a1_nm is not None:
        changes["c1a1_min_a1_m"] = args.c1a1_min_a1_nm * 1e-9
    return TuneConfig.quick(**changes) if args.mode == "quick" else TuneConfig.full(**changes)


def _ask(write: Write) -> bool:
    each = show_value(write.term, write.each)
    pieces = f"{write.pieces} x " if write.pieces > 1 else ""
    answer = input(f"send {write.term} {pieces}{each}? ({write.why}) [y/N] ")
    return answer.strip().lower() in ("y", "yes")


def _say(event: dict[str, Any]) -> None:
    kind = event.get("event")
    if kind == "look":
        shapes = event["shapes"]
        print(
            f"{event['t_min']:5.1f} min  {event['round'] + ' ' + event['tag']:24s} "
            f"m3 {shapes['3']['size']:.3f} R{shapes['3']['coherence']:.2f}  "
            f"m2 {shapes['2']['size']:.3f}  m1 {shapes['1']['size']:.3f}  score {event['score']:.2f}",
            flush=True,
        )
    elif kind == "scan":
        print(
            f"           {event['round']} {event['axis']}: best {event['best']:+.5g} ({event['how']})",
            flush=True,
        )
    elif kind == "fit":
        verdict = "clear" if event["clear"] else "within the drift"
        best = ", ".join(f"{v * 1e9:+.1f}" for v in event["best"])
        print(f"           {event['round']} fit: ({best}) nm, {verdict}", flush=True)
    if kind == "round":
        print(f"{event['t_min']:5.1f} min  {event['round']:8s} D50 {event['d50_pm']:.1f} pm", flush=True)
    elif kind == "write":
        state = "sent" if event.get("sent") else "skipped" if event.get("skipped") else "dry"
        print(f"           {state:7s} {event.get('why')}", flush=True)
    elif kind == "note":
        print(f"           {event.get('text')}", flush=True)
    elif kind == "checks":
        d50s = ", ".join(f"{d:.1f}" for d in event.get("d50s_pm", []))
        print(f"           checks {d50s} pm; mean state {event.get('mean_d50_pm'):.1f} pm", flush=True)


def _finish(result: dict[str, Any], as_json: bool) -> int:
    if as_json:
        print(json.dumps(summary_json(result), default=str))
    else:
        print(f"{result['status']} on {result.get('backend')}: {result.get('reason', '')}")
        print(f"record: {result.get('record')}")
    return 0 if result["status"] == "done" else FAILED


def _interruptible(job: Callable[[], Any], stop: StopSignal) -> Any:
    """Run ``job`` on a thread, so that Ctrl-C reaches the stop at once.

    On Windows a socket call blocking the main thread holds Ctrl-C back until it returns, up to a
    tableau's whole length, with the beam open. The driver's watcher blanks it as soon as the stop is
    engaged, whatever the job is waiting for.
    """
    done: dict[str, Any] = {}
    finished = threading.Event()

    def work() -> None:
        try:
            done["value"] = job()
        except BaseException as exc:  # noqa: BLE001 - raised again on the main thread
            done["error"] = exc
        finally:
            finished.set()

    threading.Thread(target=work, name="probetune-run", daemon=True).start()
    # Not Thread.join: up to Python 3.12 an interrupt landing in it marks a running thread as finished,
    # and the process would leave while the run is still going, perhaps before the beam is blanked.
    while True:
        try:
            if finished.wait(0.2):
                break
        except KeyboardInterrupt:
            stop.request("Ctrl-C")
            print(
                "stopping: the beam blanks now, and nothing more is sent (press Enter if it is asking)",
                file=sys.stderr,
            )
    if "error" in done:
        raise done["error"]
    return done.get("value")


def _cmd_status(args: argparse.Namespace) -> int:
    profile, paths, backends = _open(args)
    checks = preflight(backends, profile)
    if args.json:
        print(json.dumps([c.__dict__ for c in checks]))
    else:
        print(f"{profile.name} on {backends.label}; state in {paths.root}")
        for c in checks:
            print(f"  {'ok ' if c.ok else 'NO '} {c.name}: {c.detail}")
        out = backends.corrector.ledger.outstanding()
        print(f"  ledger: {len(out)} terms outstanding")
    return 0 if all(c.ok for c in checks) else FAILED


def _inject(text: str, backends: Backends, paths: Paths) -> None:
    """Add an unknown high-order state to the simulator, and seal what it was."""
    gateway = getattr(backends.corrector, "gateway", None)
    if gateway is None:
        raise ProbetuneError("--inject is for the simulator: it never writes to a column")
    sizes = {}
    for item in text.split(","):
        term, _, value = item.partition("=")
        sizes[term.strip()] = float(value) * 1e-6
    values = random_injection(sizes)
    gateway.inject(values)
    sealed = paths.root / "injections" / now().strftime("%Y%m%d_%H%M%S.json")
    sealed.parent.mkdir(parents=True, exist_ok=True)
    sealed.write_text(
        json.dumps({k: [v.real, v.imag] for k, v in values.items()}), encoding="utf-8"
    )
    print(f"injected {len(values)} terms at random phases; sealed in {sealed}", file=sys.stderr)


def _cmd_tune(args: argparse.Namespace) -> int:
    cfg = _tune_config(args)
    profile, paths, backends = _open(args, exposure_s=cfg.exposure_s)
    if args.inject:
        _inject(args.inject, backends, paths)
    stop = StopSignal(_stop_file(args, profile))
    result = _interruptible(
        lambda: run_tune(
            backends, profile, paths, cfg, writes=args.writes, gui_idle=args.gui_idle,
            exposure_confirmed=args.exposure_set, by_hand=args.by_hand,
            approve=_ask if args.writes == "confirm" else None,
            sinks=[] if args.json else [_say], stop=stop, started_by=args.started_by,
        ),
        stop,
    )
    return _finish(result, args.json)


def _cmd_fine(args: argparse.Namespace) -> int:
    cfg = FineConfig(dry_run=args.dry_run, site_fold=args.site_fold)
    profile, paths, backends = _open(args)
    gateway = getattr(backends.corrector, "gateway", None)
    if gateway is not None:
        gateway.start_crystal()
    stop = StopSignal(_stop_file(args, profile))
    result = _interruptible(
        lambda: run_fine(
            backends, profile, paths, cfg, gui_idle=args.gui_idle,
            sinks=[] if args.json else [_say], stop=stop, started_by=args.started_by,
        ),
        stop,
    )
    if result.get("left") and not args.json:
        print(
            f"still standing from this run: {result['left']}. Run it again on a fresh area, or "
            "reload the alignment",
            file=sys.stderr,
        )
    return _finish(result, args.json)


def _cmd_check(args: argparse.Namespace) -> int:
    profile, paths, backends = _open(args, exposure_s=args.exposure)
    stop = StopSignal(_stop_file(args, profile))
    result = _interruptible(
        lambda: run_checks(
            backends, profile, paths, args.n, exposure_s=args.exposure, by_hand=args.by_hand,
            sinks=[] if args.json else [_say], stop=stop, started_by=args.started_by,
        ),
        stop,
    )
    return _finish(result, args.json)


def _cmd_measure(args: argparse.Namespace) -> int:
    profile, paths, backends = _open(args)
    kind = {"c1a1": "C1A1", "fast": "Fast", "standard": "Standard"}[args.kind]
    stop = StopSignal(_stop_file(args, profile))
    result = _interruptible(
        lambda: run_measure(backends, profile, paths, kind, by_hand=args.by_hand, stop=stop), stop
    )
    return _finish(result, True)


def _cmd_ledger(args: argparse.Namespace) -> int:
    _, _, backends = _open(args)
    ledger = backends.corrector.ledger
    for entry in ledger.live():
        print(json.dumps(entry, default=str))
    print("outstanding:", {k: list(v) for k, v in ledger.outstanding().items()})
    return 0


def _cmd_undo(args: argparse.Namespace) -> int:
    profile, paths, backends = _open(args)
    stop = StopSignal(_stop_file(args, profile))
    if stop.engaged():
        raise Stopped(stop.engaged())
    done = _interruptible(
        lambda: undo(backends, paths, every=args.every, gui_idle=args.gui_idle, stop=stop), stop
    )
    for entry in done:
        print(f"undid ledger #{entry['undo_of']}: {entry['name']} sent {entry['value_m']}")
    if stop.engaged():
        print(f"stopped after {len(done)} undone: {stop.engaged()}", file=sys.stderr)
        return FAILED
    if not done:
        print("nothing is open")
    return 0


def _cmd_rebase(args: argparse.Namespace) -> int:
    _, paths, backends = _open(args)
    entry = rebase(backends, paths, args.reason)
    print(f"rebased; dropped {sorted(entry['dropped'])}")
    return 0


def _expand(patterns: list[str]) -> list[Path]:
    """Wildcards and ``~`` in a record's path: PowerShell passes them on as they are."""
    out: list[Path] = []
    for pattern in patterns:
        text = os.path.expanduser(pattern)
        if glob.has_magic(text):
            out.extend(Path(p) for p in sorted(glob.glob(text)))
        else:
            out.append(Path(text))
    return out


def _cmd_report(args: argparse.Namespace) -> int:
    records = _expand(args.records)
    if not records:
        raise ProbetuneError(f"no record matches {' '.join(args.records)}")
    models = [(p.stem, RunModel.from_file(p)) for p in records]
    if len(models) == 1:
        print(run_report(models[0][1]))
    else:
        print(compare(models))
    if args.landing:
        print()
        print(landing(m for _, m in models))
    if args.figure:
        goal = float(models[0][1].config.get("goal_pm") or 54.9)
        figure(models, args.figure, goal_pm=goal)
        print(f"figure: {args.figure}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from .gui import launch

    return launch(args)


def main(argv: list[str] | None = None) -> int:
    # Never let a path or a reason a console's code page cannot show end a run's report.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    commands = {
        "status": _cmd_status,
        "tune": _cmd_tune,
        "fine": _cmd_fine,
        "check": _cmd_check,
        "measure": _cmd_measure,
        "ledger": _cmd_ledger,
        "undo": _cmd_undo,
        "rebase": _cmd_rebase,
        "report": _cmd_report,
        "gui": _cmd_gui,
    }
    try:
        return commands[args.command](args)
    except ProbetuneError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return FAILED
    except (OSError, CeosRpcError, CeosRpcProtocolError) as exc:
        print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return FAILED


if __name__ == "__main__":
    raise SystemExit(main())
