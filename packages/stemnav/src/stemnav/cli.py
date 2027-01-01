"""The command line, for an agent: take a reference, point at a pixel, and the stage brings it to the centre.

    stemnav status    --backend sim|column [--policy LOCAL.toml]
    stemnav frame     --backend sim|column --fov-nm F [--out STEM]
    stemnav calibrate --backend sim|column --fov-nm F [--step-um S]
    stemnav goto      --backend sim|column --ref REF.npy (--px U V | --nm DX DY) [--tol-nm T] [--rounds N]
    stemnav report    --backend sim|column [RECORD]

Pixels and offsets are in the reference's frame, AutoACEM's convention: u to the right along the columns, v
down along the rows, from (0, 0) at the top left; --nm DX DY is from the field's centre, DX right and DY down
the picture. Exit status: 0 it did what it set out to, 2 it was refused, stopped or failed. ``--json`` prints
exactly one JSON object, whatever happens; nothing ever asks a question. Every command names its backend:
nothing defaults to a column. To stop a run, create the stop file ``status`` names, or press Ctrl-C.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .backends.column import AutoScriptColumn
from .backends.sim import Scenario, SimColumn
from .driver import StopSignal, plain
from .errors import Refused, StemnavError
from .profile import Profile
from .record import report_text, summary
from .session import (
    DEFAULT_PROFILE,
    Paths,
    policy_checks,
    run_calibrate,
    run_frame,
    run_goto,
    status_report,
    stop_files,
)

OK, FAILED = 0, 2


class _Parser(argparse.ArgumentParser):
    """A usage error is a refusal: with --json it is one JSON object too, and never a prompt."""

    wants_json = False

    def error(self, message: str) -> NoReturn:
        if _Parser.wants_json:
            print(_dumps({"status": "refused", "reason": f"usage: {message}"}))
            raise SystemExit(FAILED)
        super().error(message)


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="stemnav", description=__doc__.split("\n", 1)[0])
    ap.add_argument("--version", action="version", version=f"stemnav {__version__}")
    sub = ap.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def common(name: str, summary_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=summary_, description=summary_)
        # No default. A command that drifted onto the simulator would report success on nothing, and one that
        # drifted onto a column is worse.
        p.add_argument("--backend", choices=("sim", "column"), required=True,
                       help="sim: the simulator, which moves nothing. column: the microscope, by AutoScript")
        p.add_argument("--json", action="store_true", help="print exactly one JSON object")
        p.add_argument("--state-dir", type=Path, help="where runs, references and maps live (~/.stemnav)")
        p.add_argument("--profile", default=DEFAULT_PROFILE, help="a profile by name or path")
        p.add_argument("--policy", type=Path, help="the local policy file that turns a column on")
        p.add_argument("--scenario", type=Path, help="--backend sim: a scenario file ([scenario])")
        p.add_argument("--seed", type=int, help="--backend sim: the noise's seed")
        p.add_argument("--fresh", action="store_true", help="--backend sim: forget its stage and map")
        return p

    common("status", "what is true before a run; reads only, takes no frame and moves nothing")
    p = common("frame", "set the field and take a reference: .npy, .json and .png")
    p.add_argument("--fov-nm", type=float, required=True, help="the field, nm")
    p.add_argument("--out", type=Path, help="the reference's path, without a suffix (default: under state)")
    p = common("calibrate", "measure the stage map: +S in x and back, +S in y and back, each framed")
    p.add_argument("--fov-nm", type=float, required=True, help="the field, nm")
    p.add_argument("--step-um", type=float, help="the test move (default: a quarter of the field, >= 1 um)")
    p = common("goto", "bring a point of a reference to the field's centre, by stage moves checked by frames")
    p.add_argument("--ref", type=Path, required=True, help="a reference that `stemnav frame` took")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--px", type=float, nargs=2, metavar=("U", "V"),
                       help="a pixel of the reference: U right along the columns, V down the rows")
    where.add_argument("--nm", type=float, nargs=2, metavar=("DX", "DY"),
                       help="nm from the reference's centre: DX right, DY down the picture")
    p.add_argument("--tol-nm", type=float, help="done within this of the centre (default: the profile's)")
    p.add_argument("--rounds", type=int, help="at most this many moves (default: the profile's)")
    p = common("report", "what a run's record says: the newest, or the one named")
    p.add_argument("record", nargs="?", type=Path)
    return ap


def _clean(value: Any) -> Any:
    """Strict JSON: a NaN or an infinity is not a number a parser takes."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _dumps(value: dict[str, Any]) -> str:
    return json.dumps(_clean(plain(value)), default=str, allow_nan=False)


def _interruptible(job: Callable[[], Any], stop: StopSignal) -> Any:
    """Run ``job`` on a thread, so that Ctrl-C reaches the stop at once (stemfocus's and zonewalk's).

    On Windows a socket call blocking the main thread holds Ctrl-C back until it returns. The driver's watcher
    blanks as soon as the stop is engaged, whatever the job is waiting for.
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

    threading.Thread(target=work, name="stemnav-run", daemon=True).start()
    # Not Thread.join: up to Python 3.12 an interrupt landing in it marks a running thread as finished,
    # and the process would leave while the run is still going, perhaps before the beam is blanked.
    while True:
        try:
            if finished.wait(0.2):
                break
        except KeyboardInterrupt:
            stop.request("Ctrl-C")
            print("stopping: the beam blanks now, and nothing more goes out", file=sys.stderr)
    if "error" in done:
        raise done["error"]
    return done.get("value")


def _open(args: argparse.Namespace, profile: Profile, paths: Paths) -> Any:
    """The backend. A column only once its local policy allows the command, and never by default."""
    if args.backend == "sim":
        if args.policy is not None:
            raise Refused("--backend sim takes no --policy: it touches no column")
        if args.fresh:
            for path in (paths.sim_state, paths.stage_map):
                path.unlink(missing_ok=True)
        scenario = None if args.scenario is None else Scenario.load(args.scenario)
        return SimColumn.load(paths.sim_state, scenario=scenario, seed=args.seed)
    if args.scenario is not None or args.seed is not None or args.fresh:
        raise Refused("--scenario, --seed and --fresh are the simulator's")
    failed = [c for c in policy_checks(profile, args.command) if not c.ok]
    if failed and args.command != "status":
        # Before a connection is even opened. The run asks again, of the column it then reaches.
        raise Refused("; ".join(f"{c.name}: {c.detail}" for c in failed))
    if not profile.policy.host:
        return None
    try:
        return AutoScriptColumn(
            profile.policy.host, profile.policy.port, timeout_s=profile.policy.call_timeout_s
        )
    except ImportError as exc:
        raise Refused(
            "the AutoScript client is not installed in this environment: it comes with the microscope's "
            "software and is never shipped here"
        ) from exc
    except StemnavError:
        raise
    except Exception as exc:
        raise Refused(f"no connection to {profile.policy.host}:{profile.policy.port}: {exc}") from exc


def _close(args: argparse.Namespace, backend: Any, paths: Paths) -> None:
    if backend is None:
        return
    if args.backend == "sim":
        backend.save(paths.sim_state)
    backend.close()


def _run(args: argparse.Namespace) -> dict[str, Any]:
    paths = Paths.under(args.state_dir, args.backend)
    if args.command == "report":
        record = args.record or paths.newest_record()
        if record is None:
            raise StemnavError(f"no run on the {args.backend} backend has left a record")
        if not Path(record).exists():
            raise StemnavError(f"no record at {record}")
        return {**summary(Path(record)), "report": True}
    profile = Profile.load(args.profile, policy=args.policy)
    on_column = args.backend == "column"
    backend = _open(args, profile, paths)
    try:
        if args.command == "status":
            return status_report(backend, profile, paths, on_column=on_column)
        if backend is None:
            raise Refused("the local policy file gives no host, so nothing was connected")
        stop = StopSignal(stop_files(paths, profile))
        if args.command == "frame":
            job: Callable[[], Any] = lambda: run_frame(
                backend, profile, paths, field_nm=args.fov_nm, on_column=on_column, stop=stop,
                out=args.out, keep_frames=on_column,
            )
        elif args.command == "calibrate":
            job = lambda: run_calibrate(
                backend, profile, paths, field_nm=args.fov_nm, step_um=args.step_um,
                on_column=on_column, stop=stop, keep_frames=on_column,
            )
        else:
            job = lambda: run_goto(
                backend, profile, paths, reference_path=args.ref,
                px=None if args.px is None else tuple(args.px),
                nm=None if args.nm is None else tuple(args.nm),
                tol_nm=args.tol_nm, rounds=args.rounds, on_column=on_column, stop=stop,
                keep_frames=on_column,
            )
        return _interruptible(job, stop)
    finally:
        _close(args, backend, paths)


def _text(result: dict[str, Any]) -> str:
    if result.get("command") == "frame" and result.get("status") == "done":
        return (
            f"done: reference {result.get('reference')}\n  look at {result.get('png')} (pixel for pixel), "
            f"{result.get('px')} px, {result.get('nm_per_px', 0):.3f} nm a pixel, centre "
            f"{result.get('centre_px')}\n  field {result.get('field_nm')} nm, scan rotation "
            f"{result.get('scan_rotation_deg')} deg, stage {result.get('stage_um')}"
        )
    if "checks" in result and "stop_file" in result:
        lines = [f"{result.get('status')}: {result.get('reason')}"]
        lines += [f"  {'ok ' if c['ok'] else 'NO '} {c['name']}: {c['detail']}" for c in result["checks"]]
        lines.append(f"  stop file: {result['stop_file']}")
        for key, value in (result.get("open_limits") or {}).items():
            lines.append(f"  open: {key}: {value}")
        return "\n".join(lines)
    return report_text(result)


def main(argv: list[str] | None = None) -> int:
    # Never let a path or a reason a console's code page cannot show end a run's report.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    given = sys.argv[1:] if argv is None else list(argv)
    _Parser.wants_json = "--json" in given
    try:
        args = _parser().parse_args(given)
    except SystemExit as exc:  # a usage error, said already; or --help
        return int(exc.code or 0)
    real_stdout = sys.stdout
    try:
        # Whatever a vendor's client prints while it runs, stdout carries one object.
        with contextlib.redirect_stdout(sys.stderr if args.json else real_stdout):
            result = _run(args)
    except Refused as exc:
        result = {"status": "refused", "reason": str(exc)}
    except StemnavError as exc:
        result = {"status": "failed", "reason": str(exc)}
    except KeyboardInterrupt:
        result = {"status": "stopped", "reason": "Ctrl-C"}
    except Exception as exc:  # noqa: BLE001 - --json promises one object, whatever went wrong
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    result.setdefault("command", args.command)
    # A report that read its record did what it set out to, whatever the run it reports did.
    ok = bool(result.pop("report", False)) or result.get("status") in ("done", "ready")
    if args.json:
        print(_dumps(result), file=real_stdout)
    else:
        print(_text(result), file=real_stdout if ok else sys.stderr)
    return OK if ok else FAILED


if __name__ == "__main__":
    raise SystemExit(main())
