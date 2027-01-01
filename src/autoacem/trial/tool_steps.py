"""The trial's steps that call the standalone tools.

Each step prints its lines and writes one record row. Its numbers come from ``trial:`` in the
site config (``TrialConfig``).

* A tool runs in this process through ``tools`` (its own ``main`` with ``--json``), behind the
  door, with one step-log entry per call; its result is read as fields, never as text.
* A tool's column needs its policy to name the E-stop flag; its simulator runs only on the twin.
* ``tune-probe`` sets the tableau's exposure back even when the tune breaks off.
* ``tilt-zone``'s last look comes from its own run's frames, never the newest file in a folder.
* ``look-here`` takes a saved frame's fractions, ``(u/W, v/H)``, as ``park`` does.
* ``tune-ladder`` stops when a tune is refused or fails outright (the tool did not run, or
  broke); a tune that ran and missed climbs the ladder.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .context import StepFailed, TrialContext
from .record import now
from .results import (
    FocusResult,
    FrameResult,
    GotoResult,
    LadderResult,
    LookHereResult,
    PlaceResult,
    ReloadResult,
    TiltResult,
    TuneResult,
)
from .steps import park, reload_alignment
from .tools import ToolReply

#: A tool's status, as a step's.
_STATUS = {"done": "ok", "refused": "refused", "failed": "failed"}


def _status(reply: ToolReply) -> str:
    return _STATUS.get(reply.status, "stop")


def _changed(ctx: TrialContext, status: str) -> str | None:
    if status == "ok":
        return None
    return "maybe" if ctx.changed else "no"


def _r(value: Any, digits: int) -> float | None:
    """Rounded, or ``None`` when there is no number (a field a failed run did not give)."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return round(out, digits) if math.isfinite(out) else None


def _scaled(value: Any, factor: float) -> float | None:
    """``value * factor``, unrounded, or ``None`` when there is none."""
    if value is None:
        return None
    try:
        out = float(value) * factor
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _mag(value: Any) -> float:
    """A term's size: ``|(re, im)|``, or ``|x|`` for a real one."""
    if value is None:
        return 0.0
    if isinstance(value, (list, tuple)):
        if len(value) >= 2:
            return math.hypot(float(value[0]), float(value[1]))
        return abs(float(value[0])) if value else 0.0
    return abs(float(value))


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _num(value: float) -> str:
    """A number as an argument, exactly: ``repr`` of the float, never rounded by a format."""
    return repr(float(value))


# -- the Pt: frames, moves, near focus -------------------------------------------------------


def frame(ctx: TrialContext, fov_nm: float) -> FrameResult:
    """A STEM reference: the PNG to read and the .npy to pass to ``goto``."""
    ctx.need("stemnav")
    r = ctx.tool("stemnav", "frame", f"a STEM reference, {fov_nm:g} nm", ["--fov-nm", _num(fov_nm)])
    d = r.result
    status = _status(r)
    px = d.get("px")
    return FrameResult(
        step="frame",
        status=status,
        reason="" if r.done else r.reason,
        column_changed=_changed(ctx, status),
        lines=[
            (
                f"frame: {r.status} {r.reason} structure {_r(d.get('structure'), 3)} "
                f"rot {d.get('scan_rotation_deg')} nm/px {_r(d.get('nm_per_px'), 2)}"
            ),
            f"ref: {d.get('reference')}",
            f"png: {d.get('png')}",
        ],
        tool_status=r.status,
        record=r.record,
        reference=d.get("reference"),
        png=d.get("png"),
        px=(int(px[0]), int(px[1])) if px else None,
        nm_per_px=_r(d.get("nm_per_px"), 6),
        field_nm=_r(d.get("field_nm"), 3),
        structure=_r(d.get("structure"), 4),
        scan_rotation_deg=_r(d.get("scan_rotation_deg"), 4),
    )


def goto(
    ctx: TrialContext,
    reference: str,
    *,
    px: tuple[float, float] | None = None,
    nm: tuple[float, float] | None = None,
) -> GotoResult:
    """Bring pixel ``px`` of a reference, or ``nm`` from its centre, to the centre, every move checked."""
    if (px is None) == (nm is None):
        raise StepFailed("goto takes a pixel (--px U V) or an offset (--nm DX DY), one of them", "no")
    ctx.need("stemnav")
    if px is not None:
        args = ["--ref", str(reference), "--px", _num(px[0]), _num(px[1])]
        why = f"pixel ({px[0]:g}, {px[1]:g}) of the reference to the centre"
    else:
        assert nm is not None
        args = ["--ref", str(reference), "--nm", _num(nm[0]), _num(nm[1])]
        why = f"({nm[0]:g}, {nm[1]:g}) nm from the reference's centre to the centre"
    r = ctx.tool("stemnav", "goto", why, args)
    status = _status(r)
    return GotoResult(
        step="goto",
        status=status,
        reason="" if r.done else r.reason,
        column_changed=_changed(ctx, status),
        lines=[f"goto: {r.status} | {r.reason}"],
        tool_status=r.status,
        record=r.record,
        reference=str(reference),
        px=px,
        nm=nm,
        arrived=r.result.get("arrived"),
    )


def focus_pt(ctx: TrialContext, start: str | None = None) -> FocusResult:
    """On the Pt: the probe current, then near focus. The whole field must be on the Pt."""
    cfg = ctx.trial
    start = start or cfg.focus_from
    ctx.need("stemfocus")
    t = now()
    ctx.tem("blank", "probe current", state="off")
    try:
        # The first read after unblanking can be far too low, so it is not used.
        ctx.sleep(cfg.current_settle_s)
        state = ctx.state("probe current")
    finally:
        ctx.tem("blank", "after the probe current", state="on")
    current = state.screen_current_a
    pa = None if current is None else round(current * 1e12, 2)
    r = ctx.tool("stemfocus", "focus", "near focus on the Pt", ["--from", start])
    stands = r.result.get("stands") or {}
    near = stands.get("near_focus")
    objective_nm = _scaled(stands.get("objective_m"), 1e9)
    z_um = _scaled(stands.get("z_m"), 1e6)
    rulers_nm = _scaled(r.result.get("rulers_differ_m"), 1e9)
    frames = stands.get("frames")
    ctx.log(
        "focus",
        t,
        {
            "probe_pa": pa,
            "near": near,
            "objective_nm": objective_nm,
            "z_um": z_um,
            "rulers_nm": rulers_nm,
        },
    )
    status = _status(r)
    reason = "" if r.done else r.reason
    if status == "ok" and near is False:
        status, reason = "stop", f"not near focus: {r.reason}"
    return FocusResult(
        step="focus-pt",
        status=status,
        reason=reason,
        column_changed=_changed(ctx, status),
        lines=[
            f"probe current: {pa} pA",
            f"focus: {r.status} near {near} objective {_r(objective_nm, 1)} nm "
            f"Z {_r(z_um, 3)} um rulers {_r(rulers_nm, 1)} nm frames {frames} {r.reason}".rstrip(),
        ],
        tool_status=r.status,
        record=r.record,
        start=start,
        probe_pa=pa,
        near=near,
        objective_nm=objective_nm,
        z_um=z_um,
        rulers_nm=rulers_nm,
        frames=frames,
    )


# -- the tune ---------------------------------------------------------------------------------


def _set_exposure(ctx: TrialContext, seconds: float, why: str) -> str:
    out = ctx.gui_do(
        f"tableau exposure {seconds:g} s", why, "act", lambda g: g.set_tableau_exposure(seconds)
    )
    return f"tableau exposure {out.now}"


def _rounds(record: str | None) -> list[dict[str, Any]]:
    """Each round's D50 and A1 from the tune's own record (its ``round`` events)."""
    if not record or not Path(record).is_file():
        return []
    out = []
    for line in Path(record).read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") == "round":
            out.append(
                {
                    "r": event.get("round"),
                    "d50": _r(event.get("d50_pm"), 1),
                    "a1": _r(_mag((event.get("state") or {}).get("A1")) * 1e9, 2),
                }
            )
    return out


def _gate_and_tune(ctx: TrialContext, lines: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The C1A1 gate and, if it passes, the full tune: the result's fields and the record row."""
    cfg = ctx.trial
    m = ctx.tool(
        "probetune",
        "measure",
        "the C1A1 gate: is near focus good enough to tune",
        ["c1a1"],
        kind="observe",
    )
    if not m.done:
        lines.append(f"gate: the measurement {m.status}: {m.reason}")
        status = _status(m)
        return (
            {"status": status, "reason": f"the gate's measurement: {m.reason}",
             "tool_status": m.status, "record": m.record},
            {"refused": f"the gate's measurement {m.status}"},
        )
    state = m.result.get("state") or {}
    fwhm = state.get("FWHM")
    fw = _r(fwhm[0], 2) if fwhm else None
    c1 = _scaled((state.get("C1") or [None])[0], 1e9)
    a1 = _mag(state.get("A1")) * 1e9
    lines.append(
        f"gate: FWHM {fw} px C1 {_r(c1, 2)} nm A1 {_r(a1, 2)} nm "
        f"D50 {_r(m.result.get('final_d50_pm'), 1)} pm"
    )
    lo, hi = cfg.gate_fwhm_px
    if fw is None or fw < lo or fw > hi:
        reason = (
            f"the probe is {fw} px, outside {lo:g}-{hi:g}: near focus is not good enough, "
            "and no tune was run"
        )
        lines.append(f"STOP: {reason}")
        return (
            {"status": "stop", "reason": reason, "gated": True, "gate_fwhm_px": fw,
             "tool_status": m.status, "record": m.record},
            {"refused": f"probe {fw} px"},
        )
    args = ["--mode", "full"]
    if cfg.tune_c1a1_follow is not None:
        args += ["--c1a1-follow", str(cfg.tune_c1a1_follow)]
    args += [
        "--goal-pm", _num(cfg.goal_pm),
        "--writes", "auto",
        "--verify-n", str(cfg.tune_verify_n),
        "--gui-idle",
        "--exposure-set",
    ]
    d = ctx.tool("probetune", "tune", "the full tune, with one check", args)
    res = d.result
    checks = res.get("checks") if isinstance(res.get("checks"), dict) else {}
    lines.append(
        f"tune: {d.status} | {d.reason} | standards {res.get('standard')} writes "
        f"{res.get('writes')} minutes {_r(res.get('minutes'), 2)} check "
        f"{_r(checks.get('d50_pm'), 1)} pm"
    )
    rounds = _rounds(d.record)
    lines.append("; ".join(f"{x['r']} {x['d50']} pm A1 {x['a1']} nm" for x in rounds))
    goal = "goal reached" in d.reason
    status = "ok" if goal else _status(d) if d.status in ("refused", "failed") else "stop"
    fields = {
        "status": status,
        "reason": "" if goal else d.reason,
        "tool_status": d.status,
        "record": d.record,
        "gate_fwhm_px": fw,
        "goal": goal,
        "never_writes": "never writes" in d.reason,
        "standards": res.get("standard"),
        "writes": res.get("writes"),
        "minutes": res.get("minutes"),
        "check_pm": checks.get("d50_pm"),
        "run": res.get("run"),
        "rounds": rounds,
    }
    row = {
        "status": d.status,
        "reason": d.reason,
        "standards": res.get("standard"),
        "writes": res.get("writes"),
        "minutes": res.get("minutes"),
        "check_pm": checks.get("d50_pm"),
        "run": res.get("run"),
        "gate_fwhm": fw,
        "rounds": rounds,
    }
    return fields, row


def tune_probe(ctx: TrialContext) -> TuneResult:
    """The tableau at the tune's exposure, a C1A1 gate, the full tune with one check, and back."""
    cfg = ctx.trial
    ctx.need("probetune")
    t = now()
    lines = [_set_exposure(ctx, cfg.tune_exposure_s, "the tune's tableau exposure")]
    restored = False
    try:
        fields, row = _gate_and_tune(ctx, lines)
    finally:
        try:
            lines.append(_set_exposure(ctx, cfg.tableau_exposure_s, "the tableau back after the tune"))
            restored = True
        except Exception as exc:  # noqa: BLE001 - said, and never hides why the tune broke off
            lines.append(f"tableau exposure NOT set back to {cfg.tableau_exposure_s:g} s: {exc}")
    ctx.log("tune", t, row)
    status = fields.pop("status")
    return TuneResult(
        step="tune-probe",
        status=status,
        column_changed=_changed(ctx, status),
        lines=lines,
        exposure_restored=restored,
        **fields,
    )


def reload_pt(ctx: TrialContext) -> ReloadResult:
    """The alignment again (the corrector with it), the ledger rebased, then near focus here."""
    ctx.need("stemfocus")
    t = now()
    line = reload_alignment(ctx, "the tune ladder: a reload after two missed tunes")
    mine, ctx.actions = ctx.actions, []
    focus = focus_pt(ctx, "medium")
    ctx.actions = mine
    ctx.log("reload", t, {})
    return ReloadResult(
        step="reload-pt",
        status=focus.status,
        reason=focus.reason,
        column_changed=focus.column_changed,
        lines=[line, *focus.lines],
        alignment=ctx.trial.alignment,
        focus=focus,
    )


#: The ladder: retune first; if that fails, reload the alignment and tune, twice; then a person.
LADDER: tuple[str, ...] = ("tune", "retune", "reload", "reload")


def tune_ladder(ctx: TrialContext) -> LadderResult:
    """Tune, retune, reload and tune, reload and tune; then a person."""
    ctx.need("probetune", "stemfocus")
    t = now()
    i, tries, lines = 0, [], []
    while i < len(LADDER):
        step = LADDER[i]
        if step == "reload":
            lines += reload_pt(ctx).lines
        tune = tune_probe(ctx)
        lines += tune.lines
        if tune.status in ("refused", "failed"):
            tries.append(f"{step}: {tune.status}")
            ctx.log("ladder", t, {"tries": tries, "person": True})
            reason = f"the {step} was {tune.status}: {tune.reason}; a person is needed"
            lines.append(f"LADDER STOP: {reason}")
            return LadderResult(
                step="tune-ladder",
                status=tune.status,
                reason=reason,
                column_changed=_changed(ctx, tune.status),
                lines=lines,
                tries=tries,
                person=True,
            )
        outcome = "goal" if tune.goal else "gate" if tune.gated else "missed"
        tries.append(f"{step}: {outcome}")
        if tune.goal:
            ctx.log("ladder", t, {"tries": tries})
            lines.append(f"LADDER DONE after {i + 1} tune(s): {'; '.join(tries)}")
            return LadderResult(step="tune-ladder", lines=lines, tries=tries)
        if tune.gated and step != "reload":
            # The gate refused: focus again before the next step.
            lines += focus_pt(ctx, "fine").lines
        # A stop on the terms the tune never writes skips the retune: a retune writes neither,
        # a reload resets both.
        i = 2 if tune.never_writes and i < 2 else i + 1
    ctx.log("ladder", t, {"tries": tries, "person": True})
    reason = f"two tunes and two reloads missed the goal ({'; '.join(tries)}): a person is needed"
    lines.append(f"LADDER STOP: {reason}")
    return LadderResult(
        step="tune-ladder",
        status="stop",
        reason=reason,
        column_changed=_changed(ctx, "stop"),
        lines=lines,
        tries=tries,
        person=True,
    )


# -- the zone ---------------------------------------------------------------------------------


def _dose_args(ctx: TrialContext, current_pa: float | None) -> list[str]:
    cfg = ctx.trial
    pa = cfg.zone_current_pa if current_pa is None else current_pa
    return ["--current-pa", _num(pa), "--budget", _num(cfg.zone_budget_e_per_a2)]


def _last_tilt_look(record: str | None) -> str | None:
    """The run's last tilt look: the highest ``_tiltN.npy`` in its own frames folder."""
    if not record:
        return None
    path = Path(record)
    folder = path.with_name(f"{path.stem}_frames")
    if not folder.is_dir():
        return None
    looks = []
    for f in folder.glob("*_tilt*.npy"):
        found = re.search(r"_tilt(\d+)\.npy$", f.name)
        if found:
            looks.append((int(found.group(1)), f))
    return str(max(looks)[1]) if looks else None


def tilt_zone(ctx: TrialContext, current_pa: float | None = None) -> TiltResult:
    """zonewalk's tilt, the probe parked on thin crystal first. Says where the look spot is."""
    ctx.need("zonewalk")
    t = now()
    r = ctx.tool(
        "zonewalk", "tilt", "tilt the stage to the zone by FluCam looks", _dose_args(ctx, current_pa)
    )
    d = r.result
    left = d.get("left") or {}
    tilt = left.get("tilt_deg") or {}
    stage = left.get("stage_um") or {}
    spot = left.get("probe_from_field_centre_nm")
    path = d.get("path") or []
    steps = d.get("steps") or []
    dose = d.get("dose") or {}
    spot_text = ", ".join(f"{v:.1f}" for v in spot) if spot else "None"
    lines = [
        f"tilt: {r.status} | {r.reason}",
        "; ".join(
            f"{p.get('label')}: {p.get('off_deg')} deg, {p.get('bands')} bands, "
            f"mask {p.get('inner_radii')}, four-fold {p.get('fourfold')}"
            for p in path
        ),
        "z scans: "
        + "; ".join(
            f"{_r(z.get('predicted_um'), 1)} -> {_r(z.get('moved_um'), 1)} "
            f"peak {_r(z.get('peak_over_least'), 2)}"
            for z in d.get("z_scans") or []
        ),
        (
            f"left: alpha {_r(tilt.get('alpha'), 2)} beta {_r(tilt.get('beta'), 2)} "
            f"Z {_r(stage.get('z'), 2)} look spot from the field's centre {spot_text} nm"
        ),
    ]
    last = _last_tilt_look(r.record)
    if last:
        lines.append(f"last look: {last}")
    ctx.log(
        "tilt",
        t,
        {
            "status": r.status,
            "reason": r.reason,
            "zone": d.get("zone_at_deg"),
            "remaining_deg": d.get("remaining_deg"),
            "steps": len(steps),
            "alpha": tilt.get("alpha"),
            "beta": tilt.get("beta"),
            "z_um": stage.get("z"),
            "looks": dose.get("looks"),
            "frames": dose.get("frames"),
            "path": [p.get("off_deg") for p in path],
            "misses": [s.get("miss") for s in steps],
            "record": r.record,
            "look_spot": spot,
        },
    )
    status = _status(r)
    return TiltResult(
        step="tilt-zone",
        status=status,
        reason="" if r.done else r.reason,
        column_changed=_changed(ctx, status),
        lines=lines,
        tool_status=r.status,
        record=r.record,
        zone_at_deg=d.get("zone_at_deg"),
        remaining_deg=_r(d.get("remaining_deg"), 4),
        alpha_deg=_r(tilt.get("alpha"), 4),
        beta_deg=_r(tilt.get("beta"), 4),
        z_um=_r(stage.get("z"), 4),
        look_spot_nm=(float(spot[0]), float(spot[1])) if spot else None,
        last_look=last,
    )


def look_here(
    ctx: TrialContext, x: float, y: float, current_pa: float | None = None
) -> LookHereResult:
    """One parked look at (x, y), a saved frame's (u/W, v/H): bands and a pole, or a halo."""
    ctx.need("zonewalk")
    park(ctx, x, y)
    r = ctx.tool(
        "zonewalk",
        "look",
        f"one parked look at ({x:g}, {y:g}): is there crystal here",
        _dose_args(ctx, current_pa),
    )
    look = r.result.get("look") or {}
    if look.get("pole_px") is not None:
        pole = "({}, {}) px".format(*look["pole_px"])
    elif look.get("pole_mrad") is not None:
        pole = "({}, {}) mrad".format(*look["pole_mrad"])
    else:
        pole = "none"
    off = look.get("off_deg", look.get("pole_off_deg"))
    fourfold = look.get("fourfold_at_pole")
    line = (
        f"look ({x:g}, {y:g}): {r.status} | {r.reason} | verdict {look.get('verdict')}, "
        f"bands {_r(look.get('bands'), 3)} pole {pole} off {_r(off, 2)} deg"
        + ("" if fourfold is None else f" four-fold at pole {fourfold}")
        + f" | {r.record}"
    )
    status = _status(r)
    return LookHereResult(
        step="look-here",
        status=status,
        reason="" if r.done else r.reason,
        column_changed=_changed(ctx, status),
        lines=[line],
        tool_status=r.status,
        record=r.record,
        x=x,
        y=y,
        look=look,
    )


# -- the field --------------------------------------------------------------------------------


def place_field(
    ctx: TrialContext, lx: float, ly: float, back_nm: float | None = None
) -> PlaceResult:
    """A fresh field beside the look spot at (lx, ly) nm: back toward the centre on each axis."""
    cfg = ctx.trial
    ctx.need("stemnav")
    t = now()
    back = cfg.place_back_nm if back_nm is None else back_nm
    tx, ty = lx - _sign(lx) * back, ly - _sign(ly) * back
    f = ctx.tool(
        "stemnav",
        "frame",
        "a reference for the fresh field",
        ["--fov-nm", _num(cfg.place_field_nm)],
    )
    common = {
        "step": "place-field",
        "look_spot_nm": (lx, ly),
        "target_nm": (tx, ty),
    }
    if not f.done:
        ctx.log("place", t, {"status": f.status, "reason": f.reason, "target_nm": [tx, ty]})
        status = _status(f)
        return PlaceResult(
            **common,
            status=status,
            reason=f"the reference frame: {f.reason}",
            column_changed=_changed(ctx, status),
            lines=[f"frame: {f.status} | {f.reason}"],
            tool_status=f.status,
            record=f.record,
        )
    reference = str(f.result.get("reference"))
    g = ctx.tool(
        "stemnav",
        "goto",
        f"the fresh field, ({tx:g}, {ty:g}) nm from the centre",
        ["--ref", reference, "--nm", _num(tx), _num(ty)],
    )
    ctx.log("place", t, {"status": g.status, "reason": g.reason, "target_nm": [tx, ty]})
    status = _status(g)
    return PlaceResult(
        **common,
        status=status,
        reason="" if g.done else g.reason,
        column_changed=_changed(ctx, status),
        lines=[f"goto: {g.status} | {g.reason}"],
        tool_status=g.status,
        record=g.record,
        reference=reference,
        arrived=g.result.get("arrived"),
    )


__all__ = [
    "LADDER",
    "focus_pt",
    "frame",
    "goto",
    "look_here",
    "place_field",
    "reload_pt",
    "tilt_zone",
    "tune_ladder",
    "tune_probe",
]
