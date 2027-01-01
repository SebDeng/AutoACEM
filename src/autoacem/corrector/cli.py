"""``autoacem corrector``: one bounded, logged corrector call per invocation (DESIGN §3.31).

    autoacem corrector info                                     getInfo (read-only)
    autoacem corrector measure --why .. --src kind:ref          measureC1A1 (policy.measure)
    autoacem corrector tableau --type T --angle A --why ..
                                                                acquireTableau (policy.measure)
    autoacem corrector nudge NAME --nm X [Y] --gui-idle --why .. --src ..
                                                                correctAberration, one bounded value
    autoacem corrector nudge WD --mrad X Y --gui-idle ..        the same for WD, an angle
    autoacem corrector undo [--all] --gui-idle --why .. --src ..
                                                                the inverse of the last open write
    autoacem corrector ledger                                   what is outstanding, per name
    autoacem corrector rebase --why .. --src ..                 after an alignment reload: count from here

The config's ``corrector:`` block says where the gateway is and what is
allowed (``corrector.policy``). Its ``tem:`` block gives the E-stop flag, the PID
folder and the step log, the same ones ``autoacem tem`` uses, so one day's log
carries both. ``--nm`` is the wire's own value, in nanometres (``--mrad`` for
``WD``): what ``correctAberration`` receives, before anyone knows which way it acts. Every
measurement's whole reply is saved beside the log. Exit 0 on success, 2 on a
refusal or a failure, with a banner on stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from ..errors import AutoAcemError
from ..tem.cli import _add_config, _add_provenance, _finite, _load, _print
from ..tem.journal import parse_src
from .client import WRITABLE, Corrector, CorrectorRefused, Ledger, Measurement

FAILED_EXIT = 2
_WRITES = ("nudge", "undo")
#: changes what the ledger counts, not the corrector: provenance like a write, no call sent
_ACCOUNTS = ("rebase",)


def add_parser(sub: Any) -> None:
    """Register ``autoacem corrector`` on the top-level CLI's subparsers."""
    corrector = sub.add_parser(
        "corrector",
        help="the probe corrector through CEOS's gateway: measure, nudge, undo, logged",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    corrector.add_argument(
        "--config", default=None, metavar="PATH", help="site config (or AUTOACEM_CONFIG)"
    )
    csub = corrector.add_subparsers(dest="corrector_command", required=True)
    for name, text in (("info", "getInfo, read-only"), ("ledger", "the outstanding writes")):
        _add_config(csub.add_parser(name, help=text))
    _add_provenance(csub.add_parser("measure", help="measureC1A1: CEOS's quick C1/A1"))
    tableau = csub.add_parser("tableau", help="acquireTableau: the full measurement")
    _add_provenance(tableau)
    tableau.add_argument(
        "--type", dest="tab_type", required=True, choices=("Fast", "Standard", "Enhanced")
    )
    tableau.add_argument("--angle", type=_finite, required=True, help="the outer tilt, mrad")
    nudge = csub.add_parser("nudge", help="correctAberration: one bounded value")
    _add_provenance(nudge)
    nudge.add_argument("name", choices=WRITABLE)
    size = nudge.add_mutually_exclusive_group(required=True)
    size.add_argument("--nm", nargs="+", type=_finite, metavar="V", help="x [y], nanometres")
    size.add_argument("--mrad", nargs="+", type=_finite, metavar="V", help="x [y], mrad (WD)")
    _add_provenance(csub.add_parser(
        "rebase", help="the corrector was reloaded from a saved alignment: count and undo only from here"
    ))
    undo = csub.add_parser("undo", help="send the inverse of the last write still open")
    _add_provenance(undo)
    undo.add_argument("--all", action="store_true", help="every open write, newest first")
    for p in (nudge, undo):
        p.add_argument(
            "--gui-idle",
            action="store_true",
            help="the operator's word: neither the S-CORR GUI nor Sherpa is driving the corrector",
        )


def _transport(config: Any, root: Path) -> Any:
    block = config.corrector
    if block.kind == "fake":
        from .fake import FakeGateway

        return FakeGateway(path=root / "corrector-fake-state.json")
    from ..adapters.ceos_rpc import call

    def transport(method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        return call(block.host, block.port, method, params, timeout_s=timeout_s)

    return transport


def _save(journal: Any, measurement: Measurement) -> Path:
    folder = journal.run_dir() / "corrector"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%H%M%S')}_{measurement.method}.json"
    n = 2
    while path.exists():
        path = folder / f"{time.strftime('%H%M%S')}_{measurement.method}_{n}.json"
        n += 1
    record = {
        "method": measurement.method,
        "params": measurement.params,
        "elapsed_s": measurement.elapsed_s,
        "coefficients_m": {k: list(v) for k, v in measurement.coefficients.items()},
        "raw": measurement.raw,
    }
    path.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return path


def _unit(name: str) -> tuple[float, str]:
    """The display scale of a ledger value: WD is an angle (radians), the rest metres."""
    return (1e3, "mrad") if name == "WD" else (1e9, "nm")


def _entry_text(entry: dict[str, Any]) -> str:
    f, unit = _unit(entry["name"])
    x, y = (v * f + 0.0 for v in entry["value_m"])  # + 0.0: no "-0.00" for an undone zero
    undo = f", undoing #{entry['undo_of']}" if entry.get("undo_of") is not None else ""
    change = entry.get("change_m")
    implied = (
        "change unknown (semantics unknown)"
        if change is None
        else f"change ({change[0] * f:+.2f}, {change[1] * f:+.2f}) {unit}"
    )
    reply = entry["result"]
    failed = f" FAILED: {reply['error']}" if isinstance(reply, dict) and "error" in reply else ""
    return (
        f"ledger #{entry['seq']}: {entry['name']} sent ({x:+.2f}, {y:+.2f}) {unit}{undo}; "
        f"{implied}{failed}"
    )


def _outstanding_text(ledger: Ledger) -> str:
    open_ = ledger.outstanding()
    if not open_:
        return "nothing outstanding: every write has been undone"
    parts = []
    for name, (x, y) in open_.items():
        f, unit = _unit(name)
        parts.append(f"{name} ({x * f:+.2f}, {y * f:+.2f}) {unit} |{math.hypot(x, y) * f:.2f}|")
    return "outstanding (sent, not undone): " + ", ".join(parts)


def _do(sub: str, args: argparse.Namespace, corrector: Corrector) -> tuple[str, Measurement | None]:
    """Run one subcommand; return its result line and the measurement it took, if any."""
    if sub == "info":
        return corrector.info().summary(), None
    if sub == "ledger":
        return _outstanding_text(corrector.ledger), None
    if sub in ("measure", "tableau"):
        m = (
            corrector.measure_c1a1()
            if sub == "measure"
            else corrector.tableau(args.tab_type, float(args.angle))
        )
        return f"{m.method} in {m.elapsed_s:.1f} s: {m.summary()}", m
    if sub == "rebase":
        entry = corrector.ledger.rebase(args.why)
        dropped = ", ".join(entry["dropped"]) or "nothing"
        return f"ledger #{entry['seq']}: rebased (dropped {dropped}); nothing outstanding", None
    if sub == "nudge":
        given, scale = (args.mrad, 1e-3) if args.mrad is not None else (args.nm, 1e-9)
        if (args.name == "WD") != (args.mrad is not None):
            raise CorrectorRefused("WD is an angle, given in --mrad; every other name in --nm")
        if len(given) > 2:
            raise CorrectorRefused("--nm and --mrad take x, or x and y")
        values = [v * scale for v in given]
        value = (values[0], values[1] if len(values) == 2 else 0.0)
        entry = corrector.nudge(args.name, value, gui_idle=args.gui_idle)
        return _entry_text(entry) + "; " + _outstanding_text(corrector.ledger), None
    lines = []  # undo
    while True:
        entry = corrector.undo(gui_idle=args.gui_idle)
        if entry is None:
            break
        lines.append(_entry_text(entry))
        if not args.all:
            break
    if not lines:
        return "nothing to undo: no write is open", None
    return "; ".join(lines) + "; " + _outstanding_text(corrector.ledger), None


def _failure_tail(corrector: Corrector) -> tuple[str, str]:
    """What the column may have done before a failure: the journal's word and the banner's."""
    sent = [c["method"] for c in corrector.calls if c["method"] != "getInfo"]
    if "correctAberration" in sent:
        return "maybe", (
            "The corrector MAY HAVE CHANGED: measure before anything else (the ledger books "
            "the write as sent)."
        )
    if sent:
        return "no", "No write was sent; the measurement may have scanned the column."
    return "no", "Nothing reached the corrector: it did NOT change."


def run(args: argparse.Namespace) -> int:
    """Dispatch ``autoacem corrector ...``; a refusal or failure exits 2 with a banner."""
    from ..tem.door import Door, EStopEngaged
    from ..tem.journal import Journal

    sub = args.corrector_command
    config = _load(args)
    if config.corrector is None:
        _print(
            "\nFAILED: corrector: the config has no corrector: block", err=True
        )
        return FAILED_EXIT
    journal = Journal(config.tem.journal_root)
    door = Door(config.tem.stop_flag, config.tem.pid_dir)
    corrector = Corrector(
        config.corrector.policy,
        _transport(config, journal.root),
        Ledger(journal.root / "corrector-ledger.jsonl"),
        timeout_s=config.corrector.timeout_s,
        before_call=door.check,
    )
    why, src = getattr(args, "why", ""), getattr(args, "src", [])
    expect = getattr(args, "expect", "")
    what = f"corrector {sub}" + (
        f" {args.name} {' '.join(f'{v:g}' for v in (args.mrad or args.nm))} "
        f"{'mrad' if args.mrad else 'nm'}"
        if sub == "nudge"
        else ""
    )
    kind = "act" if sub in _WRITES + _ACCOUNTS else "observe"
    logged = {"cmd": f"autoacem {what}", "tool": "autoacem corrector"}
    try:
        if sub in _WRITES + _ACCOUNTS and (not why.strip() or not src):
            raise CorrectorRefused(f"corrector {sub} needs --why and at least one --src")
        parse_src(src)
        if sub != "ledger":  # a local file: readable under the E-stop, when it matters most
            door.check()
            door.register()
            door.watch()
        result, measurement = _do(sub, args, corrector)
    except (EStopEngaged, AutoAcemError, ValueError, OSError) as exc:
        changed, tail = _failure_tail(corrector)
        journal.add(
            kind, what, why, src, expect, verdict="failed",
            result=f"{type(exc).__name__}: {exc}", steps=corrector.calls,
            column_changed=changed, **logged,
        )
        _print(f"\nFAILED: {what}: {type(exc).__name__}: {exc}\n{tail}", err=True)
        return FAILED_EXIT
    finally:
        door.close()
    # The whole reply, beside the log: its shape may differ between installations.
    data = []
    if measurement is not None:
        data.append(str(_save(journal, measurement).relative_to(journal.run_dir())))
    entry = journal.add(
        kind, what, why, src, expect, verdict="unverified" if kind == "act" else "n/a",
        result=result, steps=corrector.calls, data=data, **logged,
    )
    _print(f"#{entry['seq']} {result}" + (f" -> {', '.join(data)}" if data else ""))
    return 0


__all__ = ["FAILED_EXIT", "add_parser", "run"]
