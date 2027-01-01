"""Start-of-session self-check: is the column, the safety chain and the screen as we left it?

Read-only. Run it at the start of every session, so that a column in an unusual
state is known before time is invested. It also runs inside ``autoacem doctor
--tem``.

Each check is ``{"name", "ok", "detail"}`` with ``ok`` True, False, or None
("cannot tell" / "a state, not a fault").

The E-stop drill is graded from the E-stop window's own log entry
(``estop_report``): pass = the beam blank was sent under 1 s after the press and
read back True. Do not start the drill from here — the E-stop's sweep kills
agent processes. Ask the operator to press STOP, wait until they say so, then
grade.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..instrument.microscope import DETECTOR_INSERTED
from ..instrument.types import TemState
from .door import Door
from .journal import Journal
from .observe import Observer

if TYPE_CHECKING:
    from .runner import TemSession

Check = dict[str, Any]

#: The E-stop window's log line for its blank, and its read-back.
_BLANK_RE = re.compile(r"\[\+(\d+(?:\.\d+)?) s\] beam blank sent")
_READ_RE = re.compile(r"is_beam_blanked = (True|False)")
#: A drill passes when the blank was sent within this long of the press.
ESTOP_BLANK_LIMIT_S = 1.0


def _near(a: Any, b: Any, tol: float) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def load_facts(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def column_checks(state: TemState, facts: dict[str, Any] | None) -> list[Check]:
    """The column against the site's facts (holder, apertures, saved values, stage)."""
    out: list[Check] = []
    for field, message in state.unread.items():
        out.append({"name": f"read {field}", "ok": None, "detail": f"could not read: {message}"})
    out.append({"name": "column valves", "ok": None, "detail": f"{state.column_valves}"})
    out.append({"name": "beam blanked", "ok": None, "detail": f"{state.blanked}"})
    out.append(
        {
            "name": "optical mode",
            "ok": None,
            "detail": f"{state.optical_mode}, "
            f"projector {state.projector_mode}, "
            f"{state.magnification.label if state.magnification else 'magnification unread'}",
        }
    )
    if not facts:
        out.append({"name": "site facts", "ok": None, "detail": "tem.site_facts not configured"})
        return out
    column = facts.get("column", {})
    if "holder" in column:
        out.append(
            {
                "name": "holder",
                "ok": state.holder == column["holder"],
                "detail": f"{state.holder} (expected {column['holder']})",
            }
        )
    for mechanism in ("C1", "C2", "C3"):
        want = facts.get("apertures", {}).get(mechanism)
        if want is None:
            continue
        got = state.apertures.get(mechanism)
        ok = got is not None and got.state == DETECTOR_INSERTED and got.selected == str(want)
        seen = "unread" if got is None else f"{got.state}: {got.selected}"
        out.append(
            {"name": f"aperture {mechanism}", "ok": ok, "detail": f"{seen} (expected {want})"}
        )
    saved = facts.get("saved_values", {})
    tilt = state.deflectors.get("beam_tilt")
    if tilt is not None and "beam_tilt" in saved:
        out.append(
            {
                "name": "beam tilt = saved value",
                "ok": _near(tilt, saved["beam_tilt"], 0.002),
                "detail": f"({tilt[0]:.5f}, {tilt[1]:.5f}) vs saved {saved['beam_tilt']} "
                "(restore it if a test moved it)",
            }
        )
    shift = state.deflectors.get("image_shift")
    if shift is not None:
        um = (shift[0] * 1e6, shift[1] * 1e6)
        out.append(
            {
                "name": "image shift = 0",
                "ok": _near(um, (0.0, 0.0), 0.01),
                "detail": f"({um[0]:.3f}, {um[1]:.3f}) um (an image-shift control left in place?)",
            }
        )
    out.extend(_stage_check(state, facts))
    return out


def _stage_check(state: TemState, facts: dict[str, Any]) -> list[Check]:
    known = facts.get("known_positions_valid_if_holder_unchanged", {})
    stage = state.stage
    if stage is None or stage.x is None or stage.y is None or not known:
        return []
    x, y = stage.x * 1e6, stage.y * 1e6
    here = f"x {x:.2f}, y {y:.2f} um"
    if stage.z is not None:
        here += f", z {stage.z * 1e6:.2f} um"
    if stage.alpha is not None:
        here += f", a {math.degrees(stage.alpha):.2f}"
    if stage.beta is not None:
        here += f", b {math.degrees(stage.beta):.2f} deg"
    places = {k: v for k, v in known.items() if isinstance(v, dict) and "x_um" in v}
    if not places:
        return []
    name, place = min(
        places.items(), key=lambda kv: math.dist((x, y), (kv[1]["x_um"], kv[1]["y_um"]))
    )
    distance = math.dist((x, y), (place["x_um"], place["y_um"]))
    if distance >= 20:
        verdict, ok = "stage elsewhere: ask the operator what changed", None
    elif name == "day_start_stage":
        verdict = (
            "near (0,0): holder probably re-inserted or stage reset; known positions are "
            "first guesses only"
        )
        ok = None
    else:
        verdict, ok = (
            f"{distance:.1f} um from {name}: holder probably unchanged, known positions usable",
            True,
        )
    return [{"name": "stage vs known positions", "ok": ok, "detail": f"{here}: {verdict}"}]


def safety_checks(door: Door, marker: str, *, on_column: bool) -> list[Check]:
    """The STOP flag is configured and absent; the E-stop window is running."""
    out: list[Check] = []
    if door.stop_flag is None:
        out.append(
            {
                "name": "STOP flag configured",
                "ok": False if on_column else None,
                "detail": "tem.stop_flag is not set: the operator's E-stop cannot refuse this tool",
            }
        )
    else:
        engaged = door.engaged()
        detail = "absent"
        if engaged:
            try:
                detail = door.stop_flag.read_text(encoding="utf-8").strip()
            except OSError:
                detail = "present (unreadable)"
        out.append({"name": "STOP flag absent", "ok": not engaged, "detail": detail})
    try:
        import psutil

        running = [
            p.info["pid"]
            for p in psutil.process_iter(["pid", "cmdline"])
            if marker in " ".join(p.info.get("cmdline") or [])
        ]
        out.append(
            {
                "name": "E-stop window running",
                "ok": bool(running) if on_column else (bool(running) or None),
                "detail": f"pids {running}" if running else f"no process matching {marker!r}",
            }
        )
    except Exception as exc:  # noqa: BLE001 - a self-check reports what it cannot tell
        out.append({"name": "E-stop window running", "ok": None, "detail": f"cannot tell: {exc}"})
    return out


def screen_check(observer: Observer) -> list[Check]:
    try:
        seen = observer.grab("preflight")
    except Exception as exc:  # noqa: BLE001
        return [{"name": "UI frame usable", "ok": False, "detail": f"cannot grab: {exc}"}]
    if seen.path is None:
        return [{"name": "UI frame", "ok": None, "detail": str(seen.info.get("note", "no frame"))}]
    info = seen.info
    return [
        {
            "name": "UI frame usable",
            "ok": bool(info.get("ui_visible")),
            "detail": f"{seen.path}: display {info.get('display')}, signal {info.get('signal')}",
        }
    ]


def gather(session: TemSession) -> tuple[list[Check], TemState | None]:
    """Every preflight check against this session's column, door and observer."""
    from ..errors import AutoAcemError
    from .runner import read_state

    on_column = session.backend != "twin"
    checks = safety_checks(session.door, session.tem.estop_marker, on_column=on_column)
    state = None
    try:
        state = read_state(
            session, why="start-of-session check", src=["repo:autoacem tem preflight"]
        )
        checks += column_checks(state, load_facts(session.tem.site_facts))
    except AutoAcemError as exc:
        checks.append(
            {"name": "column read", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        )
    checks += screen_check(session.observer)
    return checks, state


def write_report(journal: Journal, result: dict[str, Any]) -> Path:
    """``runs/<date>/preflight_<time>.json`` and ``.md``; returns the markdown path."""
    folder = journal.run_dir()
    stamp = time.strftime("%H%M%S")
    (folder / f"preflight_{stamp}.json").write_text(
        json.dumps(result, indent=1, default=str), encoding="utf-8"
    )
    mark = {True: "OK", False: "FAIL", None: "--"}
    lines = [f"# Preflight {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines += [f"- **{mark[c['ok']]}** {c['name']}: {c['detail']}" for c in result["checks"]]
    lines += ["", "```json", json.dumps(result.get("state"), indent=1, default=str), "```"]
    out = folder / f"preflight_{stamp}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def grade_estop(journal: Journal, *, wait_s: float = 60.0, poll_s: float = 1.0) -> tuple[bool, str]:
    """Grade the latest 'E-STOP pressed' entry the E-stop window wrote to the journal."""
    t0 = time.monotonic()
    entry = None
    while True:
        pressed = [
            e
            for e in journal.entries()
            if e.get("kind") == "estop" and "pressed" in str(e.get("what", ""))
        ]
        if pressed:
            entry = pressed[-1]
            break
        if time.monotonic() - t0 >= wait_s:
            return False, f"no 'E-STOP pressed' entry in {journal.path} after {wait_s:.0f} s"
        time.sleep(poll_s)
    result = str(entry.get("result", ""))
    blank, readback = _BLANK_RE.search(result), _READ_RE.search(result)
    if not blank:
        return False, (
            f"entry #{entry['seq']} at {entry['t']} has no blank timing (an old E-stop?): "
            f"{result[:200]}"
        )
    blank_s = float(blank.group(1))
    read = (readback.group(1) == "True") if readback else None
    ok = blank_s < ESTOP_BLANK_LIMIT_S and read is True
    return ok, (
        f"E-stop drill {'PASSED' if ok else 'FAILED'}: blank sent {blank_s:.2f} s after the press "
        f"(entry #{entry['seq']}); read back is_beam_blanked = {read}"
    )


__all__ = [
    "ESTOP_BLANK_LIMIT_S",
    "column_checks",
    "gather",
    "grade_estop",
    "load_facts",
    "safety_checks",
    "screen_check",
    "write_report",
]
