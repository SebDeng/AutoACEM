"""``autoacem trial``: the trial's steps, one per call, behind the phase table (DESIGN §3.34).

    autoacem trial new N --session PATH [--driver WHO] --src KIND:REF   a trial's record
    autoacem trial phase NAME --why .. --src ..  [--override REASON]   the phase it is in
    autoacem trial status                                              read-only
    autoacem trial reset | flash | start | look-lm | to-stem | close --src ..
    autoacem trial centre-lm U V NM_PER_PX --src ..
    autoacem trial mag-lm MAG [BEAM_M] --src ..
    autoacem trial lamella "what you saw" --src ..
    autoacem trial park X Y --src ..                 X, Y: a saved frame's (u/W, v/H)
    autoacem trial frame FOV_NM --src ..             a STEM reference (stemnav)
    autoacem trial goto REF (--px U V | --nm DX DY) --src ..
    autoacem trial focus-pt [--from coarse|medium|fine] --src ..      (stemfocus)
    autoacem trial tune-probe | tune-ladder | reload-pt --src ..       (probetune)
    autoacem trial tilt-zone [--current-pa PA] --src ..               (zonewalk)
    autoacem trial look-here X Y [--current-pa PA] --src ..
    autoacem trial place-field LX LY [--back NM] --src ..
    autoacem trial height CU CV --src ..            CU, CV: a patch on the lamella, raw look px
    autoacem trial image-field --src ..              the image chain, then the judge

The config comes from ``--config`` or ``AUTOACEM_CONFIG``; the authority from ``--src`` (repeat
it) or ``AUTOACEM_SRC``, and every action a step makes carries it. A step prints its lines, then
its result as one JSON line, last. Exit 0 when the step ended ok, 2 on a stop, a refusal or a
failure. Every step but ``close`` needs a current trial, and runs only in a phase that allows it.
The steps that call a standalone tool need its section under ``trial:``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..errors import AutoAcemError
from ..tem.journal import Journal, parse_src
from . import height, steps, tool_steps
from .context import StepFailed, ToolReply, TrialContext
from .image import step as image_step
from .phases import PHASES, PhaseRefused, check_change, check_step
from .record import TrialRecord, TrialRefused, current, write_pointer
from .results import NewResult, PhaseResult, StepResult
from .tools import ToolRefused

FAILED_EXIT = 2


def _goto(ctx: TrialContext, a: argparse.Namespace) -> StepResult:
    px = None if a.px is None else (a.px[0], a.px[1])
    nm = None if a.nm is None else (a.nm[0], a.nm[1])
    return tool_steps.goto(ctx, a.ref, px=px, nm=nm)


#: The steps, and how each is called from its parsed arguments.
STEPS: dict[str, Callable[[TrialContext, argparse.Namespace], StepResult]] = {
    "reset": lambda ctx, a: steps.reset(ctx),
    "flash": lambda ctx, a: steps.flash(ctx),
    "start": lambda ctx, a: steps.start(ctx),
    "look-lm": lambda ctx, a: steps.look_lm(ctx),
    "centre-lm": lambda ctx, a: steps.centre_lm(ctx, a.u, a.v, a.nm_per_px),
    "mag-lm": lambda ctx, a: steps.mag_lm(ctx, a.mag, a.beam_m),
    "lamella": lambda ctx, a: steps.lamella(ctx, a.note),
    "to-stem": lambda ctx, a: steps.to_stem(ctx),
    "park": lambda ctx, a: steps.park(ctx, a.x, a.y),
    "close": lambda ctx, a: steps.close(ctx),
    # The steps that call a standalone tool.
    "frame": lambda ctx, a: tool_steps.frame(ctx, a.fov_nm),
    "goto": _goto,
    "focus-pt": lambda ctx, a: tool_steps.focus_pt(ctx, a.start),
    "tune-probe": lambda ctx, a: tool_steps.tune_probe(ctx),
    "tune-ladder": lambda ctx, a: tool_steps.tune_ladder(ctx),
    "reload-pt": lambda ctx, a: tool_steps.reload_pt(ctx),
    "tilt-zone": lambda ctx, a: tool_steps.tilt_zone(ctx, a.current_pa),
    "look-here": lambda ctx, a: tool_steps.look_here(ctx, a.x, a.y, a.current_pa),
    "place-field": lambda ctx, a: tool_steps.place_field(ctx, a.lx, a.ly, a.back),
    # The height and the image chain.
    "height": lambda ctx, a: height.height(ctx, a.cu, a.cv),
    "image-field": lambda ctx, a: image_step.image_field(ctx),
}

_HELP = {
    "reset": "before the clock: blanked, valves closed, tilts and stage to 0, TEM, HAADF out",
    "flash": "flash the gun (L3), valves closed and left closed; a failed flash is a stop",
    "start": "T0: the reload, the TEM register, the lowest LM, valves open, the first look",
    "look-lm": "one FluCam look with the beam open for its exposure only",
    "centre-lm": "bring pixel (U, V) of the last look to the centre",
    "mag-lm": "another LM magnification (and beam), blanked, and a look",
    "lamella": "the lamella is found: record where the stage is and what was seen",
    "to-stem": "valves closed, HM, the STEM register, STEM, HAADF in, the gain, valves open",
    "park": "rest the blanked probe at (X, Y) of the field, a saved frame's (u/W, v/H)",
    "close": "blanked, valves closed, read back; allowed in every phase and with no trial",
    "frame": "a STEM reference (stemnav): the PNG to read and the .npy for goto",
    "goto": "bring a pixel of a reference, or an offset in nm, to the centre (stemnav)",
    "focus-pt": "on the Pt: the probe current, then near focus (stemfocus)",
    "tune-probe": "the tableau's exposure, a C1A1 gate, the full tune with one check (probetune)",
    "tune-ladder": "tune, retune, reload and tune twice; then a person",
    "reload-pt": "the alignment again, the ledger rebased, then near focus here",
    "tilt-zone": "tilt to the zone by FluCam looks (zonewalk); says where the look spot is",
    "look-here": "one parked look at (X, Y), a saved frame's (u/W, v/H) (zonewalk)",
    "place-field": "a fresh field beside the look spot at (LX, LY) nm (stemnav)",
    "height": "alpha +-10 pairs on raw looks at two heights, the move, and a check",
    "image-field": "the lattice, the 2 nm pass, the columns, the stack, then the judge",
}


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number")
    return value


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", dest="sub_config", default=None, metavar="PATH")
    p.add_argument(
        "--src",
        action="append",
        default=[],
        metavar="KIND:REF",
        help="the authority for every action this step makes (or AUTOACEM_SRC)",
    )
    p.add_argument("--trial", default=None, metavar="PATH", help="a trial record, not the current")


def add_parser(sub: Any) -> None:
    """Register ``autoacem trial`` on the top-level CLI's subparsers."""
    trial = sub.add_parser(
        "trial",
        help="the trial's steps: one per call, in its phase, logged",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    trial.add_argument("--config", default=None, metavar="PATH", help="site config")
    tsub = trial.add_subparsers(dest="trial_command", required=True)

    new = tsub.add_parser("new", help="start a trial's record in a work session")
    new.add_argument("number", type=int)
    new.add_argument("--session", required=True, metavar="PATH", help="the work session")
    new.add_argument("--driver", default="", help="who drives it")
    new.add_argument("--phase", default="start", help="the phase it starts in")
    _common(new)

    phase = tsub.add_parser("phase", help="set the trial's phase (the workflow does, per phase)")
    phase.add_argument("name")
    phase.add_argument("--why", default="", help="the reason")
    phase.add_argument("--override", default="", help="the reason for a change out of order")
    _common(phase)

    status = tsub.add_parser("status", help="the current trial and its phase (read-only)")
    _common(status)

    rehearsal = tsub.add_parser(
        "rehearse",
        help="a whole trial on the twin, start to finish, in one process (twin only)",
    )
    rehearsal.add_argument("--session", required=True, metavar="PATH", help="the work session")
    rehearsal.add_argument("--number", type=int, default=1, help="the trial's number")
    rehearsal.add_argument("--driver", default="rehearsal", help="who drives it")
    rehearsal.add_argument(
        "--lamella", type=int, default=0, help="which of the twin's lamellae (default: the first)"
    )
    rehearsal.add_argument(
        "--start-seed",
        type=int,
        default=None,
        metavar="N",
        help="begin in a start state another user might leave, drawn from seed N (DESIGN §3.39); "
        "without it the twin begins from its own fixed state",
    )
    rehearsal.add_argument(
        "--weather",
        metavar="PATH",
        default=None,
        help="the column's weather on the twin, an overlay (configs/twin-weather.yaml); "
        "without it the world holds still",
    )
    _common(rehearsal)

    for name in STEPS:
        p = tsub.add_parser(name, help=_HELP[name])
        if name == "centre-lm":
            p.add_argument("u", type=_finite)
            p.add_argument("v", type=_finite)
            p.add_argument("nm_per_px", type=_finite, help="the look's scale, nm a pixel")
        elif name == "mag-lm":
            p.add_argument("mag")
            p.add_argument("beam_m", nargs="?", type=_finite, default=None, help="beam, metres")
        elif name == "lamella":
            p.add_argument("note", help="what you saw")
        elif name in ("park", "look-here"):
            p.add_argument("x", type=_finite, help="u/W of a saved frame")
            p.add_argument("y", type=_finite, help="v/H of a saved frame")
        elif name == "frame":
            p.add_argument("fov_nm", type=_finite, help="the field, nm")
        elif name == "goto":
            p.add_argument("ref", help="a reference .npy that frame took")
            where = p.add_mutually_exclusive_group(required=True)
            where.add_argument("--px", type=_finite, nargs=2, metavar=("U", "V"))
            where.add_argument("--nm", type=_finite, nargs=2, metavar=("DX", "DY"))
        elif name == "focus-pt":
            p.add_argument(
                "--from",
                dest="start",
                choices=("coarse", "medium", "fine"),
                default=None,
                help="where near focus starts (default: trial.focus_from)",
            )
        elif name == "height":
            p.add_argument("cu", type=int, help="a patch on the lamella: column of the raw look")
            p.add_argument("cv", type=int, help="and its row")
        elif name == "place-field":
            p.add_argument("lx", type=_finite, help="the look spot, nm from the field's centre")
            p.add_argument("ly", type=_finite)
            p.add_argument("--back", type=_finite, default=None, help="nm (trial.place_back_nm)")
        if name in ("tilt-zone", "look-here"):
            p.add_argument(
                "--current-pa", type=_finite, default=None, help="pA (trial.zone_current_pa)"
            )
        _common(p)


def _print(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    print(text.encode(encoding, errors="replace").decode(encoding), file=stream, flush=True)


def _show(result: StepResult) -> int:
    for line in result.lines:
        _print(line)
    if result.status != "ok":
        tail = {"no": "Nothing reached the column: it did NOT change."}.get(
            result.column_changed or "",
            "The column MAY HAVE CHANGED: run `autoacem tem state` and look before anything else."
            if result.column_changed == "maybe"
            else "",
        )
        _print(f"{result.status.upper()}: {result.step}: {result.reason} {tail}".rstrip(), err=True)
    _print(result.model_dump_json())
    return 0 if result.status == "ok" else FAILED_EXIT


def _src(args: argparse.Namespace) -> list[str]:
    src = list(getattr(args, "src", []) or [])
    if not src and os.environ.get("AUTOACEM_SRC"):
        src = [os.environ["AUTOACEM_SRC"]]
    return src


def _record(args: argparse.Namespace, root: Path) -> TrialRecord | None:
    if getattr(args, "trial", None):
        return TrialRecord(Path(args.trial))
    return current(root)


def run_step(
    name: str,
    args: argparse.Namespace,
    config: Any,
    *,
    session: Any = None,
    gui: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    call_tool: Callable[[str, list[str]], ToolReply] | None = None,
) -> StepResult:
    """One step: the record, the phase, the authority, then the step; never raises."""
    root = Journal(config.tem.journal_root).root
    src = _src(args)
    try:
        record = _record(args, root)
        if record is None and name != "close":
            raise TrialRefused(
                f"{name}: no current trial here (autoacem trial new N --session PATH)"
            )
        phase = None if record is None else record.phase
        try:
            check_step(phase, name)
        except PhaseRefused as exc:
            if record is not None:
                record.refused(name, phase, str(exc))
            raise
        if not src:
            raise TrialRefused(f"{name} needs --src (or AUTOACEM_SRC): the authority for it")
        parse_src(src)
    except (TrialRefused, PhaseRefused, ValueError) as exc:
        return StepResult(step=name, status="refused", reason=str(exc), column_changed="no")
    ctx = TrialContext(
        config, src=src, record=record, session=session, gui=gui, sleep=sleep, call_tool=call_tool
    )
    try:
        return STEPS[name](ctx, args)
    except ToolRefused as exc:
        changed = "maybe" if ctx.changed else "no"
        return StepResult(step=name, status="refused", reason=str(exc), column_changed=changed)
    except StepFailed as exc:
        changed = "maybe" if ctx.changed else (exc.column_changed or "no")
        return StepResult(step=name, status="failed", reason=str(exc), column_changed=changed)
    except Exception as exc:  # noqa: BLE001 - one result, whatever broke (autoacem's own or not)
        return StepResult(
            step=name,
            status="failed",
            reason=f"{type(exc).__name__}: {exc}",
            column_changed="maybe" if ctx.changed else "no",
        )
    finally:
        ctx.close()


def new_trial(args: argparse.Namespace, config: Any) -> StepResult:
    from ..session import Session

    src = _src(args)
    try:
        if not src:
            raise TrialRefused("new needs --src (or AUTOACEM_SRC): the authority for the trial")
        parse_src(src)
        if args.phase not in PHASES:
            raise PhaseRefused(f"no phase {args.phase!r}; the phases are {', '.join(PHASES)}")
        session = Session.open(args.session)
        try:
            folder = session.internal / "trials"
            door = session.door
        finally:
            session.close()
        driver = args.driver or "unnamed"
        record = TrialRecord.create(folder, args.number, driver, src=src, phase=args.phase)
        root = Journal(config.tem.journal_root).root
        write_pointer(root, record, door)
    except (AutoAcemError, ValueError) as exc:
        return StepResult(step="new", status="refused", reason=str(exc), column_changed="no")
    return NewResult(
        step="new",
        lines=[f"trial {args.number}, {driver}", f"record: {record.path}"],
        number=args.number,
        record=str(record.path),
        phase=args.phase,
    )


def set_phase(args: argparse.Namespace, config: Any) -> StepResult:
    root = Journal(config.tem.journal_root).root
    src = _src(args)
    try:
        record = _record(args, root)
        if record is None:
            raise TrialRefused("phase: no current trial here (autoacem trial new N ...)")
        if not src or not args.why.strip():
            raise TrialRefused("phase needs --why and --src")
        parse_src(src)
        previous = record.phase
        check_change(previous, args.name, args.override)
        why = args.why if not args.override else f"{args.why} (override: {args.override})"
        record.set_phase(args.name, previous=previous, why=why, src=src)
    except (AutoAcemError, ValueError) as exc:
        return StepResult(step="phase", status="refused", reason=str(exc), column_changed="no")
    return PhaseResult(
        step="phase", lines=[f"phase {previous} -> {args.name}"], phase=args.name, previous=previous
    )


def status(args: argparse.Namespace, config: Any) -> StepResult:
    from .phases import ALWAYS, STEPS_BY_PHASE

    record = _record(args, Journal(config.tem.journal_root).root)
    if record is None:
        return StepResult(step="status", lines=["no current trial"])
    phase = record.phase
    allowed = sorted(STEPS_BY_PHASE.get(phase or "", frozenset()) | ALWAYS)
    return StepResult(
        step="status",
        lines=[
            f"trial {record.number}: {record.path}",
            f"phase {phase}: {', '.join(allowed)}",
        ],
    )


def _rehearse(args: argparse.Namespace, config: Any) -> int:
    """A whole trial on the twin: each step's line as it ends, then one JSON object."""
    import json

    from ..adapters.twin_weather import with_weather
    from .rehearse import RehearsalRefused, rehearse

    try:
        if args.weather:
            try:
                config = with_weather(config, args.weather)
            except (OSError, TypeError, ValueError) as exc:
                raise RehearsalRefused(f"the weather {args.weather}: {exc}") from exc
        done = rehearse(
            config,
            Path(args.session),
            number=args.number,
            driver=args.driver,
            src=_src(args) or None,
            say=lambda line: _print(line, err=True),
            lamella=args.lamella,
            start_seed=args.start_seed,
        )
    except RehearsalRefused as exc:
        _print(f"REFUSED: rehearse: {exc}", err=True)
        _print(json.dumps({"status": "refused", "reason": str(exc)}))
        return FAILED_EXIT
    _print(json.dumps(done.to_dict()))
    return 0 if done.ok else FAILED_EXIT


def run(args: argparse.Namespace) -> int:
    """Dispatch ``autoacem trial ...``."""
    from ..config import load_config

    path = getattr(args, "sub_config", None) or args.config or os.environ.get("AUTOACEM_CONFIG")
    if not path:
        raise SystemExit("autoacem trial: give --config PATH or set AUTOACEM_CONFIG")
    config = load_config(path)
    name = args.trial_command
    if name == "new":
        return _show(new_trial(args, config))
    if name == "phase":
        return _show(set_phase(args, config))
    if name == "rehearse":
        return _rehearse(args, config)
    if name == "status":
        return _show(status(args, config))
    return _show(run_step(name, args, config))


__all__ = ["FAILED_EXIT", "STEPS", "add_parser", "new_trial", "run", "run_step", "set_phase"]
