"""``autoacem tem``: one column action per call, from a shell.

    autoacem tem state                                   read-only dump, logged as an observation
    autoacem tem valves open|close   --why .. --src kind:ref [--src ..] [--expect ..]
    autoacem tem blank on|off        ...
    autoacem tem screen in|out       ...
    autoacem tem beam-diameter METRES                    the Intensity knob
    autoacem tem mag VALUE                               exact label, or a number in the sub-mode
    autoacem tem lens-mode HM|LM
    autoacem tem stage-rel --dx UM --dy UM [--dz UM]     capped per axis (tem.bounds)
    autoacem tem tilt --alpha DEG --beta DEG             absolute, capped
    autoacem tem tilt-comp --alpha DEG --beta DEG        tilt + the calibrated stage correction
    autoacem tem beam-shift --dx UM --dy UM              relative (the trackball), capped
    autoacem tem image-shift --dx UM --dy UM             relative; undo it afterwards
    autoacem tem stig-cond --dx V --dy V                 relative condenser stigmator
    autoacem tem beam-tilt --dx V --dy V                 relative beam tilt
    autoacem tem aperture SA|objective|C1|C2|C3 SIZE|out
    autoacem tem aperture-pos SA|objective|.. --dx UM --dy UM
    autoacem tem projector diffraction|imaging
    autoacem tem beamstop in|half|out
    autoacem tem camera-length MM                        nearest preset; diffraction only
    autoacem tem spot N                                  the spot number
    autoacem tem focus --dz UM | --to UM                 a step, or a target in capped steps
    autoacem tem diff-shift --dx R --dy R | --to X Y     image_tilt, radians: a step or a target
    autoacem tem stem-focus --dz NM | --to NM            STEM only: the objective defocus, nm
    autoacem tem stem-stig --dx V --dy V                 STEM only: the condenser stigmator
    autoacem tem acquire Flucam --exposure S [--binning B] [--unblank]
                         [--frames N] [--throwaway S]    N frames in one call, all saved
    autoacem tem centre-on --frame F --u U --v V [--look S] [--unblank]
                                                         a pixel of a saved image to the centre
    autoacem tem optical-mode tem|stem                   valves closed first; re-blanks after
    autoacem tem detector NAME in|out                    a whole STEM detector, e.g. HAADF
    autoacem tem haadf-gain GAIN                         the offset is left alone
    autoacem tem park X Y                                STEM: the blanked probe to (X, Y) of
                                                         the field: column/width, row/height
    autoacem tem stem-fov NM                             STEM: the scan's field of view

    autoacem tem note KIND WHAT --why .. --src ..        a log entry (observe/plan/verify/...)
    autoacem tem frame LABEL [--settle]                  grab and log a frame
    autoacem tem report                                  runs/<date>/report.md
    autoacem tem preflight                               read-only start-of-session check
    autoacem tem estop-report                            grade the operator's E-stop drill
    autoacem tem tiltcomp add|fit|show|reset|predict|mark
    autoacem tem commands [--json]                       the command table and its schemas

The config comes from ``--config`` or ``AUTOACEM_CONFIG``. Exit 0 on success,
2 on a refusal or a failure — with a FAILED banner on stderr: the column did
NOT change as asked, so no frame after it shows a new state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import AutoAcemError
from .commands import COMMANDS, command_schemas
from .journal import KINDS, VERDICTS

if TYPE_CHECKING:
    from ..config import SiteConfig
    from .runner import TemSession

# The runner, the driver and the frame analysis are imported where a command
# runs, not here: building the top-level parser must not load them.

FAILED_EXIT = 2

#: Positional words per command, in order: ``aperture SA 40``.
_POSITIONAL: dict[str, tuple[str, ...]] = {
    "valves": ("state",),
    "blank": ("state",),
    "screen": ("state",),
    "beam-diameter": ("metres",),
    "mag": ("value",),
    "spot": ("index",),
    "lens-mode": ("mode",),
    "aperture": ("mechanism", "size"),
    "aperture-pos": ("mechanism",),
    "projector": ("mode",),
    "beamstop": ("position",),
    "camera-length": ("mm",),
    "acquire": ("camera",),
    "optical-mode": ("mode",),
    "detector": ("detector", "state"),
    "haadf-gain": ("gain",),
    "park": ("x", "y"),
    "stem-fov": ("nm",),
}


def _print(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    print(text.encode(encoding, errors="replace").decode(encoding), file=stream, flush=True)


def _banner(what: str, why: str, changed: str = "no") -> None:
    """The failure line nobody can miss: an unchanged frame must not be read as the new state."""
    if changed == "no":
        tail = "Nothing reached the column: it did NOT change."
    else:
        tail = (
            "The column MAY HAVE CHANGED before this failed: run `autoacem tem state` and "
            "look before anything else."
        )
    _print(f"\nFAILED: {what}: {why}\n{tail} Read this before interpreting any frame.", err=True)


def _load(args: argparse.Namespace) -> SiteConfig:
    from ..config import load_config

    path = getattr(args, "sub_config", None) or args.config or os.environ.get("AUTOACEM_CONFIG")
    if not path:
        raise SystemExit("autoacem tem: give --config PATH or set AUTOACEM_CONFIG")
    return load_config(path)


def _finite(text: str) -> float:
    """An argparse float that refuses NaN and infinity: `abs(nan) > cap` is False."""
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number")
    return value


def _add_config(p: argparse.ArgumentParser) -> None:
    # Its own dest: a sub-parser default of the parent's dest would overwrite
    # a --config given before the command.
    p.add_argument("--config", dest="sub_config", default=None, metavar="PATH")


def _add_provenance(p: argparse.ArgumentParser) -> None:
    _add_config(p)
    p.add_argument("--why", default="", help="the reason, in your words, now")
    p.add_argument(
        "--src",
        action="append",
        default=[],
        metavar="KIND:REF",
        help="where the reason came from: guide|screen|user|repo|knowledge, then a reference",
    )
    p.add_argument("--expect", default="", help="what should be seen afterwards")


def add_parser(sub: Any) -> None:
    """Register ``autoacem tem`` on the top-level CLI's subparsers."""
    tem = sub.add_parser(
        "tem",
        help="the TEM command surface: one bounded, logged column action per call",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    tem.add_argument(
        "--config", default=None, metavar="PATH", help="site config (or AUTOACEM_CONFIG)"
    )
    tsub = tem.add_subparsers(dest="tem_command", required=True)

    state = tsub.add_parser("state", help="read the whole TEM state (read-only)")
    _add_provenance(state)

    for name, command in COMMANDS.items():
        p = tsub.add_parser(name, help=command.summary)
        fields = command.params.model_fields
        for word in _POSITIONAL.get(name, ()):
            p.add_argument(word, help=fields[word].description)
        if "dx_um" in fields or "dx" in fields:
            p.add_argument("--dx", type=float, default=0.0)
            p.add_argument("--dy", type=float, default=0.0)
        if "dz_um" in fields or "dz_nm" in fields:
            p.add_argument("--dz", type=float, default=0.0)
        if "to" in fields:
            p.add_argument(
                "--to", nargs=2, type=_finite, default=None, metavar=("X", "Y"),
                help="an absolute target, reached in steps under the cap",
            )
        if "to_um" in fields or "to_nm" in fields:
            p.add_argument(
                "--to", type=_finite, default=None, metavar="UM" if "to_um" in fields else "NM",
                help="an absolute target, reached in steps under the cap",
            )
        if "alpha_deg" in fields:
            p.add_argument("--alpha", type=float, default=None)
            p.add_argument("--beta", type=float, default=None)
        if "exposure_s" in fields:
            p.add_argument("--exposure", type=float, default=1.0, help="seconds")
            p.add_argument("--binning", type=int, default=1)
        if "unblank" in fields:
            p.add_argument(
                "--unblank", action="store_true", help="open the beam for the exposure only"
            )
        if "frames" in fields:
            p.add_argument("--frames", type=int, default=1, help="exposures in this one call")
        if "throwaway_s" in fields:
            p.add_argument(
                "--throwaway", type=_finite, default=0.0, metavar="S",
                help="a first exposure, discarded, seconds (afterglow); 0 = none",
            )
        if "frame" in fields:
            p.add_argument("--frame", required=True, help="the saved image the pixel is on")
            p.add_argument("--u", type=_finite, required=True, help="its column")
            p.add_argument("--v", type=_finite, required=True, help="its row")
        if "look_s" in fields:
            p.add_argument(
                "--look", type=_finite, default=0.0, metavar="S",
                help="a frame after the move, seconds; 0 = none",
            )
        _add_provenance(p)
        p.add_argument("--saw", default="", help="what you saw, if you already know")
        p.add_argument("--no-frames", action="store_true", help="skip the before/after frames")

    note = tsub.add_parser("note", help="add a step-log entry without touching the column")
    note.add_argument("kind", choices=KINDS)
    note.add_argument("what")
    _add_provenance(note)
    note.add_argument("--saw", default="")
    note.add_argument("--verdict", default="n/a", choices=VERDICTS)
    note.add_argument("--frame", action="append", default=[])
    note.add_argument("--t", default=None, help="timestamp, for a backfilled entry")
    note.add_argument("--backfilled", action="store_true")

    frame = tsub.add_parser("frame", help="grab a frame (optionally once the view is still)")
    _add_config(frame)
    frame.add_argument("label")
    frame.add_argument("--settle", action="store_true")
    frame.add_argument("--saw", default="")

    _add_config(tsub.add_parser("report", help="write runs/<date>/report.md"))
    _add_config(tsub.add_parser("preflight", help="read-only start-of-session self-check"))
    estop = tsub.add_parser("estop-report", help="grade the operator's E-stop drill")
    _add_config(estop)
    estop.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the entry")

    tc = tsub.add_parser("tiltcomp", help="tilt-compensation calibration")
    tcs = tc.add_subparsers(dest="tiltcomp_command", required=True)
    add = tcs.add_parser("add", help="record one calibration point (reads the column)")
    _add_config(add)
    add.add_argument("--px", nargs=2, type=_finite, required=True, metavar=("X", "Y"))
    add.add_argument("--z-um", type=_finite, default=None)
    add.add_argument("--scale", type=_finite, default=None, help="px/um override")
    add.add_argument("--note", default="")
    for name in ("fit", "show", "reset"):
        _add_config(tcs.add_parser(name))
    pr = tcs.add_parser("predict")
    _add_config(pr)
    pr.add_argument("--alpha", type=_finite, required=True)
    pr.add_argument("--beta", type=_finite, required=True)
    pr.add_argument("--from-alpha", type=_finite, default=None)
    pr.add_argument("--from-beta", type=_finite, default=None)
    mk = tcs.add_parser("mark", help="draw a cross at a FluCam-crop pixel of a frame")
    _add_config(mk)
    mk.add_argument("frame")
    mk.add_argument("--px", nargs=2, type=float, required=True, metavar=("X", "Y"))

    cmds = tsub.add_parser("commands", help="list the commands (and their schemas)")
    cmds.add_argument("--json", action="store_true")


def _params(args: argparse.Namespace, name: str) -> dict[str, Any]:
    raw: dict[str, Any] = {word: getattr(args, word) for word in _POSITIONAL.get(name, ())}
    fields = COMMANDS[name].params.model_fields
    if "dx_um" in fields:
        raw.update(dx_um=args.dx, dy_um=args.dy)
    elif "dx" in fields:
        raw.update(dx=args.dx, dy=args.dy)
    if "dz_um" in fields:
        raw["dz_um"] = args.dz
    if "dz_nm" in fields:
        raw["dz_nm"] = args.dz
    if "to" in fields and args.to is not None:
        raw["to"] = tuple(args.to)
    if "to_um" in fields and args.to is not None:
        raw["to_um"] = args.to
    if "to_nm" in fields and args.to is not None:
        raw["to_nm"] = args.to
    if "alpha_deg" in fields:
        raw.update(alpha_deg=args.alpha, beta_deg=args.beta)
    if "exposure_s" in fields:
        raw.update(exposure_s=args.exposure, binning=args.binning)
    if "unblank" in fields:
        raw["unblank"] = args.unblank
    if "frames" in fields:
        raw["frames"] = args.frames
    if "throwaway_s" in fields:
        raw["throwaway_s"] = args.throwaway
    if "frame" in fields:
        raw.update(frame=args.frame, u=args.u, v=args.v)
    if "look_s" in fields:
        raw["look_s"] = args.look
    return raw


def _cmd_action(args: argparse.Namespace, session: TemSession) -> int:
    from .runner import MissingProvenance, run_action

    name = args.tem_command
    try:
        outcome = run_action(
            session,
            name,
            _params(args, name),
            why=args.why,
            src=args.src,
            expect=args.expect,
            saw=args.saw,
            cmd_line=" ".join(sys.argv[1:]),
            frames=not args.no_frames,
        )
    except MissingProvenance as exc:
        _banner(name, str(exc))
        return FAILED_EXIT
    for warning in outcome.warnings:
        _print(f"WARNING: {warning}")
    entry = outcome.entry
    if not outcome.ok:
        _banner(entry["what"], outcome.result, outcome.column_changed or "maybe")
        _print(f"log #{entry['seq']} ({session.journal.path})", err=True)
        return FAILED_EXIT
    _print(f"RESULT: {outcome.result}")
    frames = ", ".join(entry["frames"]) or "none"
    _print(f"log #{entry['seq']} in {session.journal.path}; frames: {frames}")
    return 0


def _cmd_state(args: argparse.Namespace, session: TemSession) -> int:
    from .runner import read_state

    state = read_state(session, why=args.why, src=args.src or None)
    _print(json.dumps(state.model_dump(mode="json"), indent=1))
    if session.registration:
        _print(f"({session.registration})")
    return 0


def _cmd_preflight(session: TemSession) -> int:
    from .preflight import gather, write_report

    checks, state = gather(session)
    result = {
        "state": None if state is None else state.model_dump(mode="json"),
        "checks": checks,
    }
    report = write_report(session.journal, result)
    mark = {True: "OK  ", False: "FAIL", None: "--  "}
    for check in checks:
        _print(f"{mark[check['ok']]} {check['name']}: {check['detail']}")
    _print(f"report: {report}")
    fails = [c for c in checks if c["ok"] is False]
    session.journal.add(
        "observe",
        "Preflight self-check (read-only)",
        why="start-of-session check",
        src=["repo:autoacem tem preflight"],
        saw="; ".join(
            f"{c['name']}: {'FAIL ' if c['ok'] is False else ''}{c['detail']}" for c in checks
        ),
        verdict="unexpected" if fails else "ok",
    )
    return 1 if fails else 0


def _cmd_estop_report(args: argparse.Namespace, session: TemSession) -> int:
    from .preflight import grade_estop

    ok, message = grade_estop(session.journal, wait_s=args.wait)
    _print(message)
    session.journal.add(
        "verify",
        "E-stop live drill graded from the E-stop's own log entry",
        why="a dry test does not show that the E-stop blanks the beam in time",
        src=["repo:autoacem tem estop-report", "user:operator pressed STOP for the drill"],
        expect="beam blank sent < 1.0 s after the press, read back True",
        saw=message,
        verdict="ok" if ok else "failed",
    )
    return 0 if ok else 1


def _read_for_calibration(session: TemSession) -> dict[str, Any]:
    mic = session.microscope
    stage = mic.get_stage()
    mag = mic.get_magnification()
    return {
        "alpha": round(math.degrees(stage.alpha or 0.0), 3),
        "beta": round(math.degrees(stage.beta or 0.0), 3),
        "stage_um": [round((v or 0.0) * 1e6, 3) for v in (stage.x, stage.y, stage.z)],
        "mag": mag.label,
        "nominal": float(mag.nominal),
    }


def _cmd_tiltcomp(args: argparse.Namespace, session: TemSession) -> int:
    from .tiltcomp import CalibrationStore, fit, mark, model_usable, predict, scale_for

    store = CalibrationStore(session.journal)
    config = session.tem.tilt_comp
    data = store.load()
    sub = args.tiltcomp_command
    if sub == "add":
        here = _read_for_calibration(session)
        point = {
            **here,
            "px": list(args.px),
            "px_per_um": args.scale or scale_for(here["nominal"], config),
            "z_um": args.z_um,
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": args.note,
        }
        if data["points"] and data["points"][0]["mag"] != point["mag"]:
            _banner(
                "tiltcomp add",
                f"the calibration started at {data['points'][0]['mag']}, "
                f"the column is at {point['mag']}",
            )
            return FAILED_EXIT
        data["points"].append(point)
        data["model"] = None
        store.save(data)
        _print(
            f"point {len(data['points'])}: alpha {point['alpha']}, beta {point['beta']}, "
            f"px {point['px']}, stage {point['stage_um']}, {point['mag']} "
            f"({point['px_per_um']:.0f} px/um)"
        )
        session.journal.add(
            "observe",
            f"Tilt-compensation calibration point {len(data['points'])}",
            src=["repo:autoacem tem tiltcomp add"],
            saw=json.dumps(point),
        )
        return 0
    if sub == "fit":
        data["model"] = fit(data["points"])
        store.save(data)
        _print(json.dumps(data["model"], indent=1))
        usable = model_usable(data["model"], config)
        session.journal.add(
            "verify",
            "Tilt-compensation model fitted",
            src=["repo:autoacem tem tiltcomp fit"],
            saw=json.dumps(data["model"]),
            verdict="ok" if usable else "unexpected",
        )
        return 0 if usable else 1
    if sub == "show":
        _print(json.dumps(data, indent=1))
        return 0
    if sub == "reset":
        kept = store.reset()
        _print(f"new calibration started{f'; the old one is {kept.name}' if kept else ''}")
        return 0
    if sub == "predict":
        if args.from_alpha is None or args.from_beta is None:
            here = _read_for_calibration(session)
            a0, b0 = here["alpha"], here["beta"]
        else:
            a0, b0 = args.from_alpha, args.from_beta
        out = predict(a0, b0, args.alpha, args.beta, data.get("model"), config)
        _print(json.dumps({"from": [a0, b0], "to": [args.alpha, args.beta], **out}))
        return 0
    out_path = session.journal.run_dir() / "frames" / "_mark.png"
    mark(Path(args.frame), *args.px, box=session.tem.vnc.flucam_box, out=out_path)
    _print(f"{out_path} - look at it before 'add'")
    return 0


def _cmd_frame(args: argparse.Namespace, session: TemSession) -> int:
    from .observe import frame_warnings

    seen = session.grab(args.label, settle=args.settle)
    warnings = frame_warnings([seen.info])
    session.journal.add(
        "observe",
        f"UI frame: {args.label}",
        src=[f"screen:{seen.path}"] if seen.path else ["repo:autoacem tem frame"],
        saw=args.saw,
        frames=[seen.path] if seen.path else [],
        frame_info=[seen.info],
        **({"frame_warnings": warnings} if warnings else {}),
    )
    _print(f"{seen.path} {json.dumps(seen.info)}")
    for warning in warnings:
        _print(f"WARNING: {warning}")
    return 0 if seen.path else 1


def run(args: argparse.Namespace) -> int:
    """Dispatch ``autoacem tem ...``; a refusal or failure exits 2 with a banner."""
    sub = args.tem_command
    if sub == "commands":
        if args.json:
            _print(json.dumps(command_schemas(), indent=1))
        else:
            for name, command in COMMANDS.items():
                tag = " [TEM mode]" if command.optics else " [STEM mode]" if command.stem else ""
                _print(f"{name:14s} {command.summary}{tag}")
        return 0
    from .door import EStopEngaged
    from .runner import TemSession

    session = TemSession(_load(args))
    try:
        if sub == "note":
            entry = session.journal.add(
                args.kind,
                args.what,
                args.why,
                args.src,
                args.expect,
                args.saw,
                args.verdict,
                args.frame,
                t=args.t,
                backfilled=args.backfilled,
            )
            _print(f"#{entry['seq']} {entry['kind']}: {entry['what']}")
            return 0
        if sub == "report":
            _print(str(session.journal.report()))
            return 0
        if sub == "frame":
            return _cmd_frame(args, session)
        if sub == "state":
            return _cmd_state(args, session)
        if sub == "preflight":
            return _cmd_preflight(session)
        if sub == "estop-report":
            return _cmd_estop_report(args, session)
        if sub == "tiltcomp":
            return _cmd_tiltcomp(args, session)
        return _cmd_action(args, session)
    except (EStopEngaged, AutoAcemError, ValueError) as exc:
        _banner(sub, f"{type(exc).__name__}: {exc}")
        return FAILED_EXIT
    except Exception as exc:  # noqa: BLE001 - loud, never a bare traceback and exit 1
        _banner(sub, f"{type(exc).__name__}: {exc}", "maybe" if sub in COMMANDS else "no")
        return FAILED_EXIT
    finally:
        session.close()


__all__ = ["FAILED_EXIT", "add_parser", "run"]
