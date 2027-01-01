"""The command line, for an agent: one command that does it, one that reads status, and a report.

    stemfocus focus   --backend sim
    stemfocus focus   --backend column --policy local.toml [--from coarse|medium|fine]
    stemfocus status  --backend column --policy local.toml
    stemfocus report  --backend column [RECORD]

Exit status: 0 it did what it set out to, 2 it was refused, stopped or failed. ``--json`` prints exactly one
JSON object on stdout. Nothing prompts. Every command names its backend; nothing defaults to a column.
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
from .driver import StopSignal
from .errors import StemfocusError
from .plan import STARTS
from .profile import Profile
from .record import report_text, summary
from .session import Paths, open_column, open_sim, preflight, run_focus, worst_case_frames

DEFAULT_PROFILE = "acem_spectra_ultra_300kv"
DEFAULT_SCENARIO = "sim_pt_cap"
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
    ap = _Parser(prog="stemfocus", description=__doc__.split("\n", 1)[0])
    ap.add_argument("--version", action="version", version=f"stemfocus {__version__}")
    sub = ap.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def common(name: str, summary_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=summary_)
        # No default. A command that drifted onto the simulator would report success on nothing.
        p.add_argument("--backend", choices=("sim", "column"), required=True)
        p.add_argument("--state-dir", type=Path, help="where runs live (default: ~/.stemfocus)")
        p.add_argument("--json", action="store_true", help="print one JSON object, and nothing else")
        return p

    def where(p: argparse.ArgumentParser) -> None:
        p.add_argument("--profile", default=DEFAULT_PROFILE, help="a profile file or a shipped name")
        p.add_argument("--policy", type=Path, help="a local file that turns the policy on")
        p.add_argument("--scenario", help=f"--backend sim: a scenario (default: {DEFAULT_SCENARIO})")
        p.add_argument("--seed", type=int, help="--backend sim: the noise's seed")

    p = common("focus", "bring the probe to near focus")
    where(p)
    p.add_argument(
        "--from", dest="start", choices=STARTS, default="coarse",
        help="coarse: from up to about 2 um of Z off (default). medium: within about 0.7 um. "
        "fine: the objective only, Z does not move",
    )

    p = common("status", "what is true before a run; reads only, takes no frame")
    where(p)
    p.add_argument("--from", dest="start", choices=STARTS, default="coarse")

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
    return json.dumps(_clean(value), default=str, allow_nan=False)


def _interruptible(job: Callable[[], Any], stop: StopSignal) -> Any:
    """Run ``job`` on a thread, so that Ctrl-C reaches the stop at once.

    On Windows a socket call blocking the main thread holds Ctrl-C back until it returns. The driver's
    watcher blanks the beam as soon as the stop is engaged and the socket is free.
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

    threading.Thread(target=work, name="stemfocus-run", daemon=True).start()
    # Not Thread.join: up to Python 3.12 an interrupt landing in it marks a running thread as finished,
    # and the process would leave while the run is still going, perhaps before the beam is blanked.
    while True:
        try:
            if finished.wait(0.2):
                break
        except KeyboardInterrupt:
            stop.request("Ctrl-C")
            print("stopping: the beam closes as soon as the socket is free", file=sys.stderr)
    if "error" in done:
        raise done["error"]
    return done.get("value")


def _open(args: argparse.Namespace) -> tuple[Profile, Any, Paths, StopSignal]:
    """The profile, the column (``None`` when none may be opened) and the run's files."""
    paths = Paths.under(args.state_dir, args.backend)
    profile = Profile.load(args.profile, policy=args.policy)
    if args.backend == "sim":
        if args.policy is not None:
            raise StemfocusError("--backend sim takes no --policy: it touches no column")
        profile, column = open_sim(profile, args.scenario or DEFAULT_SCENARIO, seed=args.seed)
    else:
        if args.scenario is not None or args.seed is not None:
            raise StemfocusError("--backend column takes no --scenario or --seed: they are the simulator's")
        column = None
    flag = profile.policy.stop_file
    stop = StopSignal(paths.stop_file, Path(flag) if flag else None)
    if args.backend == "column":
        reason = stop.engaged()
        if profile.policy.drive == "on" and profile.policy.host and not reason:
            column = open_column(profile)
    return profile, column, paths, stop


def _cmd_focus(args: argparse.Namespace) -> tuple[int, dict[str, Any], str]:
    profile, column, paths, stop = _open(args)
    result = _interruptible(
        lambda: run_focus(column, profile, paths, start=args.start, stop=stop), stop
    )
    code = OK if result.get("status") == "done" else FAILED
    return code, result, _focus_text(result)


def _focus_text(result: dict[str, Any]) -> str:
    return report_text(summary(Path(result["record"])))


def _cmd_status(args: argparse.Namespace) -> tuple[int, dict[str, Any], str]:
    profile, column, paths, stop = _open(args)
    checks, state = preflight(column, profile, stop, args.start)
    ready = all(c.ok for c in checks)
    newest = paths.newest_record()
    out: dict[str, Any] = {
        "status": "ready" if ready else "not ready",
        "backend": args.backend,
        "profile": profile.name,
        "stop_file": str(paths.stop_file),
        "checks": [c.__dict__ for c in checks],
        "column": state,
        "longest_run_frames": len(worst_case_frames(profile, args.start)),
        "last_run": None if newest is None else summary(newest),
    }
    lines = [f"{out['status']}: {profile.name} on {args.backend}; stop file {paths.stop_file}"]
    lines += [f"  {'ok ' if c.ok else 'NO '} {c.name}: {c.detail}" for c in checks]
    if newest is not None:
        last = out["last_run"]
        lines.append(f"  last run: {last.get('status')}: {last.get('reason') or 'near focus'} ({newest})")
    return (OK if ready else FAILED), out, "\n".join(lines)


def _cmd_report(args: argparse.Namespace) -> tuple[int, dict[str, Any], str]:
    record = args.record or Paths.under(args.state_dir, args.backend).newest_record()
    if record is None:
        raise StemfocusError(f"no run on the {args.backend} backend has left a record")
    if not Path(record).exists():
        raise StemfocusError(f"no record at {record}")
    s = summary(Path(record))
    return OK, s, report_text(s)


def main(argv: list[str] | None = None) -> int:
    # Never let a path or a reason a console's code page cannot show end a run's report.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    given = sys.argv[1:] if argv is None else argv
    _Parser.wants_json = "--json" in given
    try:
        args = _parser().parse_args(given)
    except SystemExit as exc:  # a usage error, said already; or --help
        return int(exc.code or 0)
    commands = {"focus": _cmd_focus, "status": _cmd_status, "report": _cmd_report}
    as_json = args.json
    real_stdout = sys.stdout
    try:
        # Whatever a vendor's client prints while it runs, stdout carries one object.
        with contextlib.redirect_stdout(sys.stderr if as_json else real_stdout):
            code, result, text = commands[args.command](args)
    except StemfocusError as exc:
        code, result, text = FAILED, {"status": "refused", "reason": str(exc)}, f"refused: {exc}"
    except Exception as exc:  # noqa: BLE001 - --json promises one object, whatever went wrong
        reason = f"{type(exc).__name__}: {exc}"
        code, result, text = FAILED, {"status": "failed", "reason": reason}, f"failed: {reason}"
    if as_json:
        print(_dumps(result), file=real_stdout)
    else:
        print(text, file=real_stdout if code == OK else sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
