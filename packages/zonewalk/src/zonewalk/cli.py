"""The command line: what an agent drives.

    zonewalk status --backend sim|column [--json]
    zonewalk look   --backend sim|column --current-pa P --budget B [--json]
    zonewalk walk   --backend sim|column --current-pa P --budget B [--json]
    zonewalk centre --backend sim|column --current-pa P --budget B [--json]
    zonewalk tilt   --backend sim|column --current-pa P --budget B [--exposure-s S] [--json]
    zonewalk pole   LOOK.npy [--json]

``look``: where is the zone from here. ``walk``: walk the parked probe to the on-zone patch at fixed tilt,
and leave it blanked on a fresh place in it. ``centre``: bring that place to the field's centre by the stage.
``tilt``: tilt the stage until the Kikuchi pole sits on the disc, by raw FluCam looks with HAADF out, Z and the
field found again after each step. ``pole``: read a raw FluCam look kept in a file; no column, no dose.

Exit status: 0 it did what it set out to, 2 it was refused, stopped or failed. ``--json`` prints exactly one
JSON object, whatever happens; nothing here ever asks a question. To stop a run, create the stop file ``status``
names, or press Ctrl-C: the beam blanks at once and nothing more goes out.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .backends.column import AutoScriptColumn
from .backends.sim import SimColumn
from .driver import StopSignal, plain, state_dict
from .errors import NoPattern, Refused, Stopped, ZonewalkError
from .pole import read_look
from .profile import Profile, ProfileError
from .session import DEFAULT_PROFILE, NEEDS, Paths, open_items, preflight, run_command

#: The longest FluCam exposure a run may ask for: 1 s reads well, and more is dose for nothing.
MAX_EXPOSURE_S = 2.0

FAILED = 2


class _Usage(Exception):
    """A command line that does not parse. It is a refusal, and ``--json`` must say so as JSON."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _Usage(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="zonewalk", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, summary: str, *, dose: bool) -> None:
        p = commands.add_parser(name, help=summary, description=summary)
        # No default. A command that drifted onto the simulator would report success on nothing, and a
        # command that drifted onto a column is worse.
        p.add_argument(
            "--backend", choices=("sim", "column"), required=True,
            help="sim: the simulator, which moves nothing. column: the microscope, through AutoScript",
        )
        p.add_argument("--json", action="store_true", help="print exactly one JSON object")
        p.add_argument("--profile", default=DEFAULT_PROFILE, help="a profile by name or path")
        p.add_argument("--policy", type=Path, help="the local policy file that turns a column on")
        p.add_argument("--state-dir", type=Path, help="where records go; default ~/.zonewalk")
        if dose:
            p.add_argument(
                "--current-pa", type=float, required=True,
                help="the probe current, pA, from the screen: AutoScript cannot read it",
            )
            p.add_argument(
                "--budget", type=float, required=True,
                help="e/A^2 that may land on any one place, this ledger's earlier runs included",
            )
            p.add_argument(
                "--exposure-s", type=float,
                help="a FluCam look's exposure, s; default the profile's. The beam is open about this long",
            )
        p.add_argument("--seed", type=int, help="simulator only")
        p.add_argument("--fresh", action="store_true", help="simulator only: forget its state, ledger and tilt map")

    add("status", "what would be refused, and where things stand. No dose", dose=False)
    add("look", "where is the zone from here: one look where the probe is parked", dose=True)
    add("walk", "walk the parked probe to the on-zone patch, at fixed tilt", dose=True)
    add("centre", "bring the spot under the parked probe to the field's centre, by the stage", dose=True)
    add("tilt", "tilt the stage until the Kikuchi pole sits on the disc, by FluCam looks", dose=True)
    reader = commands.add_parser(
        "pole", help="read a raw FluCam look kept in a file: no column, no dose",
        description="read a raw FluCam look kept in a file (.npy, or the first array of an .npz)",
    )
    reader.add_argument("file", type=Path)
    reader.add_argument("--json", action="store_true", help="print exactly one JSON object")
    reader.add_argument("--profile", default=DEFAULT_PROFILE, help="a profile by name or path, for its scale")
    return parser


def _interruptible(job: Callable[[], Any], stop: StopSignal) -> Any:
    """Run ``job`` on a thread, so that Ctrl-C reaches the stop at once.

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

    threading.Thread(target=work, name="zonewalk-run", daemon=True).start()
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


def _open_sim(args: argparse.Namespace, paths: Paths) -> SimColumn:
    if args.fresh:
        for path in (paths.sim_state, paths.dose, paths.tilt_map):
            path.unlink(missing_ok=True)
    return SimColumn.load(paths.sim_state, seed=args.seed)


def _status(args: argparse.Namespace, profile: Profile, paths: Paths) -> dict[str, Any]:
    on_column = args.backend == "column"
    out: dict[str, Any] = {
        "command": "status",
        "profile": profile.name,
        "stop_file": str(paths.stop_file),
        "open_limits": {k: profile.open[k] for k in profile.unconfirmed()} if on_column else {},
    }
    if on_column and not profile.policy.host:
        out.update(
            status="refused",
            reason="the local policy file gives no host, so nothing was read",
            checks=[],
        )
        return out
    backend: Any = _open_sim(args, paths) if not on_column else AutoScriptColumn(profile)
    try:
        checks, state = preflight(backend, profile, paths, "centre", on_column=on_column)
    finally:
        backend.close()
    failed = [c for c in checks if not c.ok]
    out.update(
        status="refused" if failed else "done",
        reason="; ".join(f"{c.name}: {c.detail}" for c in failed) or "nothing would be refused",
        checks=[c.__dict__ for c in checks],
        state=state_dict(state),
    )
    return out


def _dose_command(args: argparse.Namespace, profile: Profile, paths: Paths) -> dict[str, Any]:
    on_column = args.backend == "column"
    stops = [paths.stop_file, *([Path(profile.policy.stop_file)] if profile.policy.stop_file else [])]
    stop = StopSignal(stops)
    if on_column:
        # Before a connection is even opened. Preflight asks again, of the column it then reaches.
        off = [s for s in NEEDS[args.command] if getattr(profile.policy, s) != "on"]
        if off:
            raise Refused(
                f"policy.{off[0]} is off: the shipped policy is off, and a local policy file turns it on"
            )
        unconfirmed = open_items(args.command, profile)
        if unconfirmed:
            raise Refused(
                "an unknown limit means stop and ask. Not confirmed in the local policy: "
                + ", ".join(unconfirmed)
            )
        backend: Any = AutoScriptColumn(profile)
    else:
        backend = _open_sim(args, paths)
    try:
        return _interruptible(
            lambda: run_command(
                args.command,
                backend,
                profile,
                paths,
                on_column=on_column,
                current_pa=args.current_pa,
                budget=args.budget,
                stop=stop,
            ),
            stop,
        )
    finally:
        if not on_column:
            backend.save(paths.sim_state)
        backend.close()


def _pole(args: argparse.Namespace) -> dict[str, Any]:
    """One look read from a file. Nothing is sent anywhere."""
    profile = Profile.load(args.profile)
    try:
        loaded = np.load(args.file)
    except (OSError, ValueError) as exc:
        raise Refused(f"no look in {args.file}: {exc}") from exc
    if hasattr(loaded, "files"):  # an .npz: its first array
        with loaded:
            frame = loaded[loaded.files[0]]
    else:
        frame = loaded
    try:
        reading = read_look(frame, min_bands=profile.flucam.min_bands, min_support=profile.flucam.min_support)
    except NoPattern as exc:
        return {"command": "pole", "status": "failed", "reason": str(exc), "file": str(args.file)}
    scale = profile.flucam.px_per_deg * max(np.shape(frame)) / 1024.0
    out = {"command": "pole", "file": str(args.file), "look": reading.to_dict(scale)}
    if reading.found:
        off = reading.off_px() or 0.0
        out.update(
            status="done",
            reason=f"the pole is {off:.0f} px from the disc centre, about {off / scale:.2f} deg by the profile's "
            f"scale; {reading.bands} bands meet there",
        )
    else:
        out.update(status="failed", reason=reading.why)
    return out


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "pole":
        return _pole(args)
    if args.backend == "column" and (args.fresh or args.seed is not None):
        raise Refused("--fresh and --seed are for the simulator")
    profile = Profile.load(args.profile, policy=args.policy)
    exposure = getattr(args, "exposure_s", None)
    if exposure is not None:
        if not 0.0 < exposure <= MAX_EXPOSURE_S:
            raise Refused(f"--exposure-s is over 0 and at most {MAX_EXPOSURE_S:g} s, not {exposure}")
        profile = replace(profile, flucam=replace(profile.flucam, exposure_s=exposure))
    paths = Paths.under(args.state_dir, args.backend)
    if args.command == "status":
        return _status(args, profile, paths)
    return _dose_command(args, profile, paths)


def _print_human(result: dict[str, Any]) -> None:
    print(f"{result.get('status')}: {result.get('reason', '')}")
    for check in result.get("checks", []):
        print(f"  {'ok' if check['ok'] else 'NO'}  {check['name']}: {check['detail']}")
    for key, value in result.get("open_limits", {}).items():
        print(f"  open: {key}: {value}")
    if result.get("stop_file"):
        print(f"  stop file: {result['stop_file']}")
    look = result.get("look")
    if look and "verdict" in look:
        print(f"  {look.get('verdict')}: four-fold {look.get('s90')}, pole {look.get('pole_mrad')}")
    elif look:
        print(f"  pole {look.get('pole_px')} px, {look.get('off_deg')} deg; {look.get('bands')} bands")
    pole = result.get("pole")
    if pole:
        print(f"  last look: pole {pole.get('pole_px')} px, {pole.get('off_deg')} deg; {pole.get('bands')} bands")
    if result.get("remaining_deg") is not None:
        print(f"  to the zone by the map: {result['remaining_deg']:.2f} deg; map {result.get('map')}")
    zone = result.get("zone")
    if zone:
        print(f"  best look: {zone.get('best')}")
        print(f"  target: {zone.get('target')}")
    if result.get("bend"):
        print(f"  bend map: {result['bend']}")
    if result.get("dose"):
        print(f"  dose: {result['dose']}")
    if result.get("left"):
        print(f"  left: {result['left']}")
    if result.get("record"):
        print(f"  record: {result['record']}")


def main(argv: list[str] | None = None) -> int:
    # Never let a path or a reason a console's code page cannot show end a run's report.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    arguments = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in arguments
    try:
        result = _run(_parser().parse_args(arguments))
    except _Usage as exc:
        result = {"status": "refused", "reason": f"usage: {exc}"}
    except (Refused, ProfileError) as exc:
        result = {"status": "refused", "reason": str(exc)}
    except Stopped as exc:
        result = {"status": "stopped", "reason": str(exc)}
    except KeyboardInterrupt:
        result = {"status": "stopped", "reason": "Ctrl-C"}
    except (ZonewalkError, OSError) as exc:
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - one JSON object, whatever happens
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    if as_json:
        print(json.dumps(plain(result), default=str))
    else:
        _print_human(result)
    return 0 if result.get("status") == "done" else FAILED


if __name__ == "__main__":
    raise SystemExit(main())
