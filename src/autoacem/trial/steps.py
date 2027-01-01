"""The trial's steps that use only ``autoacem tem`` and the GUI.

Each step gives its reason on each action and writes one record row. Its numbers come from
``trial:`` in the site config (``TrialConfig``).

* The optical-mode command refuses with the valves open and blanks again if the switch
  unblanked.
* The GUI calls go through ``adapters.gui``, behind the E-stop.
* ``look-lm`` returns the PNG of the frame it took, never the newest file in a folder.
* ``centre-lm`` turns a pixel into a stage move with ``tem.stage_to_image``, the convention
  ``autoacem tem centre-on`` uses.
* ``park`` takes a saved frame's fractions, ``(u/W, v/H)``, with no row flip by hand: the
  adapter turns the row.
* ``close`` reads valves, vacuum and blanker with ``autoacem tem state``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..adapters.gui import GuiFailed, GuiNeedsPerson, GuiRefused
from .context import TrialContext
from .record import hms, now
from .results import (
    CentreResult,
    CloseResult,
    FlashResult,
    LamellaResult,
    LookResult,
    MagResult,
    ParkResult,
    ResetResult,
    StartResult,
    StemResult,
)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


def _um(value: float | None) -> float:
    return 0.0 if value is None else 1e6 * float(value)


# -- before the clock -----------------------------------------------------------------------


def reset(ctx: TrialContext) -> ResetResult:
    """Alpha, beta, Z and x, y back to the stage's origin, TEM, HAADF out, valves closed."""
    t, cfg = now(), ctx.trial
    ctx.tem("blank", "reset before a trial", state="on")
    ctx.tem("valves", "reset before a trial", state="close")
    ctx.tem("tilt", "reset: alpha to 0", alpha_deg=0.0)
    ctx.tem("tilt", "reset: beta to 0", beta_deg=0.0)
    stage = ctx.state("reset: where the stage is").stage
    dz = -_um(stage.z if stage else None)
    if abs(dz) > cfg.reset_z_tolerance_um:
        ctx.tem("stage-rel", "reset: Z to 0", dz_um=round(dz, 2))
    moves, step = 0, ctx.stage_step_um()
    for _ in range(cfg.reset_moves):
        stage = ctx.state("reset: where the stage is").stage
        dx, dy = -_um(stage.x if stage else None), -_um(stage.y if stage else None)
        if abs(dx) < cfg.reset_tolerance_um and abs(dy) < cfg.reset_tolerance_um:
            break
        ctx.tem(
            "stage-rel",
            "reset: toward the stage's origin",
            dx_um=round(_clamp(dx, step), 1),
            dy_um=round(_clamp(dy, step), 1),
        )
        moves += 1
    stage = ctx.state("reset: where the stage is").stage
    where = (_um(stage.x), _um(stage.y), _um(stage.z)) if stage else None
    detector = ctx.tem("detector", "reset before a trial", detector=cfg.haadf, state="out")
    mode = ctx.tem("optical-mode", "reset before a trial", mode="tem")
    ctx.tem("blank", "re-blank after the switch", state="on")
    panel = ctx.gui_do("the gun panel", "reset: the gun", "observe", lambda g: g.gun_panel())
    gun = panel.text()
    ctx.log("reset", t, {"gun": gun, "advised": panel.advised_raw})
    return ResetResult(
        step="reset",
        lines=[detector.result, mode.result, f"gun: {gun} | advised bit: {panel.advised_raw}"],
        gun=gun,
        advised=panel.advised_raw,
        stage_um=where,
        moves=moves,
    )


def flash(ctx: TrialContext) -> FlashResult:
    """Flash the gun when it is advised, the valves closed and left so."""
    t = now()
    ctx.gui_do("wait for L3", "a flash is L3", "observe", lambda g: g.wait_for_level())
    ctx.tem("blank", "before a flash", state="on")
    ctx.tem("valves", "a flash needs the column valves closed", state="close")
    try:
        ctx.gui_do("flash the gun", "the gun advises a flash", "act", lambda g: g.flash_gun())
    except (GuiFailed, GuiRefused, GuiNeedsPerson) as exc:
        # A failed flash must not pass for a flash: it is a stop, said so.
        line = f"FLASH DID NOT RUN: {exc}"
        ctx.log("flash", t, {"ran": False, "out": str(exc)})
        return FlashResult(step="flash", status="stop", reason=str(exc), lines=[line], ran=False)
    ctx.sleep(ctx.trial.flash_settle_s)
    panel = ctx.gui_do("the gun panel", "the gun after a flash", "observe", lambda g: g.gun_panel())
    gun = panel.text()
    ctx.log("flash", t, {"gun": gun, "advised": panel.advised_raw})
    return FlashResult(
        step="flash",
        lines=[
            "gun_flash: success",
            f"after the flash, a minute on: {gun} | advised bit: {panel.advised_raw}",
        ],
        ran=True,
        gun=gun,
        advised=panel.advised_raw,
    )


# -- the clock starts at start --------------------------------------------------------------


def reload_alignment(ctx: TrialContext, why: str) -> str:
    """The alignment file again (the corrector with it), then the ledger rebased.

    Every write before the reload is gone, so the caps and undo count from here.
    """
    alignment = ctx.trial.alignment
    ctx.gui_do("wait for L3", "the reload is L3", "observe", lambda g: g.wait_for_level())
    done = ctx.gui_do(
        f"reload {alignment}", why, "act", lambda g: g.load_alignment(alignment)
    )
    ledger = ctx.rebase(f"{alignment} reloaded: {why}")
    return f"reload: {alignment} {done.status}; ledger #{ledger['seq']} rebased"


def start(ctx: TrialContext) -> StartResult:
    """The reload, the TEM register, the lowest LM, valves open, the first look. T0 is now.

    Only in vacuum Ready: it reads the vacuum before it changes anything, and stops with
    nothing changed when the vacuum reads anything else (DESIGN §3.37).
    """
    before = ctx.state("before a start: the vacuum")
    if str(before.vacuum).strip().lower() != "ready":
        reason = (
            f"the vacuum reads {before.vacuum!r}, not Ready: a trial starts only in vacuum Ready. "
            "Nothing was changed and the valves stay as they are"
        )
        return StartResult(
            step="start", status="stop", reason=reason, lines=[f"STOP: {reason}"],
            column_changed="no",
        )  # fmt: skip
    t, cfg = now(), ctx.trial
    lines = [f"T0 {hms(t)}"]
    lines.append(reload_alignment(ctx, "trial: the fresh alignment"))
    ctx.gui_do(
        f"load the FEG register {cfg.register_tem}",
        "the TEM register",
        "act",
        lambda g: g.load_feg_register(cfg.register_tem),
    )
    dialogs = ctx.gui_do("the dialogs", "after the register", "observe", lambda g: g.dialogs())
    lines.append(f"dialogs: {dialogs}")
    ctx.tem("blank", "before the lens changes", state="on")
    ctx.tem("lens-mode", "the lowest LM", mode="LM")
    ctx.tem("mag", "the lowest LM", value=cfg.lm_mag)
    beam = f"{cfg.lm_beam_m * 1e3:g} mm at LM {cfg.lm_mag}x"
    ctx.tem("beam-diameter", beam, metres=cfg.lm_beam_m)
    ctx.tem("blank", "re-blank after the lens change", state="on")
    ctx.tem("valves", "vacuum read Ready before the start, beam blanked", state="open")
    opened = hms(now())
    lines.append(f"valves open {opened}")
    ctx.log("t0", t, {"valves_open": opened})
    ctx.actions = []
    look = look_lm(ctx)
    return StartResult(
        step="start",
        lines=lines + look.lines,
        t0=hms(t),
        t0_at=t.isoformat(timespec="seconds"),
        valves_open=opened,
        dialogs=dialogs,
        look=look,
    )


def look_lm(ctx: TrialContext) -> LookResult:
    """One look with the beam open for its exposure only; the PNG to read and its scale."""
    return look(ctx, "a look")


def look(ctx: TrialContext, why: str) -> LookResult:
    """One FluCam look for ``why``: the raw counts (.npy), the PNG and the scale it was saved with."""
    cfg = ctx.trial
    out = ctx.tem(
        "acquire", why, camera=cfg.look_camera, exposure_s=cfg.look_exposure_s, unblank=True
    )
    pngs = [str(f) for f in out.entry.get("frames", []) if str(f).endswith(".png")]
    if not pngs:
        return LookResult(step="look-lm", status="failed", reason="the look saved no frame")
    run = Path(ctx.journal.run_dir())
    png = run / pngs[-1]
    npy = png.with_suffix(".npy")
    size: tuple[int, int] | None = None
    scale: float | None = None
    meta = png.with_suffix(".json")
    if meta.is_file():
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("pixel_size_m"):
            scale = float(info["pixel_size_m"]) * 1e9
    if npy.is_file():
        shape = np.load(npy, mmap_mode="r").shape
        size = (int(shape[1]), int(shape[0]))
    return LookResult(
        step="look-lm",
        lines=[f"RESULT {out.result}", f"png: {png}"],
        png=str(png),
        npy=str(npy),
        size_px=size,
        nm_per_px=scale,
    )


def centre_lm(ctx: TrialContext, u: float, v: float, nm_per_px: float) -> CentreResult:
    """Bring pixel (u, v) of the last look to the centre, in steps under the stage's cap."""
    cfg = ctx.trial
    centre = cfg.look_px / 2.0
    um = nm_per_px / 1000.0
    # The picture must move by (centre - u, centre - v) pixels; a stage move along +x and +y
    # moves it by the rows of tem.stage_to_image (+X left, +Y down on this column).
    m = np.asarray(ctx.config.tem.stage_to_image, dtype=float)
    dx, dy = (float(c) for c in np.linalg.solve(m.T, [(centre - u) * um, (centre - v) * um]))
    step, moves = ctx.stage_step_um(), 0
    moved = [0.0, 0.0]
    tol = cfg.centre_tolerance_um
    while moves < cfg.centre_moves and (abs(dx) > tol or abs(dy) > tol):
        sx, sy = _clamp(dx, step), _clamp(dy, step)
        ctx.tem(
            "stage-rel",
            f"the feature at ({u:g}, {v:g}) to the centre",
            dx_um=round(sx, 2),
            dy_um=round(sy, 2),
        )
        dx, dy = dx - sx, dy - sy
        moved = [moved[0] + sx, moved[1] + sy]
        moves += 1
    return CentreResult(
        step="centre-lm",
        lines=[f"moved for pixel ({u:g}, {v:g})"],
        u=u,
        v=v,
        moves=moves,
        moved_um=(round(moved[0], 3), round(moved[1], 3)),
    )


def mag_lm(ctx: TrialContext, mag: str, beam_m: float | None = None) -> MagResult:
    """Another LM magnification, the beam with it if given, blanked, and a look."""
    ctx.tem("mag", f"LM {mag}", value=str(mag))
    if beam_m:
        ctx.tem("beam-diameter", f"beam for LM {mag}", metres=beam_m)
    ctx.tem("blank", "re-blank after the lens change", state="on")
    look = look_lm(ctx)
    return MagResult(step="mag-lm", lines=look.lines, mag=str(mag), beam_m=beam_m, look=look)


def lamella(ctx: TrialContext, note: str) -> LamellaResult:
    """The lamella is found: where the stage is, and what was seen."""
    t = now()
    stage = ctx.state("the lamella: where the stage is").stage
    x = None if stage is None or stage.x is None else round(_um(stage.x), 2)
    y = None if stage is None or stage.y is None else round(_um(stage.y), 2)
    ctx.log("lamella", t, {"note": note, "x_um": x, "y_um": y})
    line = f"lamella: x {x} y {y} um"
    return LamellaResult(step="lamella", lines=[line], x_um=x, y_um=y, note=note)


def to_stem(ctx: TrialContext) -> StemResult:
    """Valves closed, HM, the STEM register, STEM, HAADF in, the configured gain, valves open."""
    t, cfg = now(), ctx.trial
    ctx.tem("blank", "before the register and the mode switch", state="on")
    ctx.tem("valves", "LM->HM, register Set and mode switch unblank", state="close")
    ctx.tem("lens-mode", "out of LM", mode="HM")
    ctx.gui_do("wait for L3", "the register is L3", "observe", lambda g: g.wait_for_level())
    ctx.gui_do(
        f"load the FEG register {cfg.register_stem}",
        "the STEM register",
        "act",
        lambda g: g.load_feg_register(cfg.register_stem),
    )
    mode = ctx.tem("optical-mode", "TEM to STEM", mode="stem")
    ctx.tem("blank", "re-blank after the Set and the switch", state="on")
    dialogs = ctx.gui_do("the dialogs", "after the register", "observe", lambda g: g.dialogs())
    haadf = ctx.tem("detector", "HAADF in for STEM", detector=cfg.haadf, state="in")
    gain = ctx.tem("haadf-gain", "the facility's gain", gain=cfg.haadf_gain)
    ctx.tem("valves", "STEM set, blanked", state="open")
    ctx.log("stem", t, {})
    return StemResult(
        step="to-stem",
        lines=[mode.result, f"dialogs: {dialogs}", haadf.result, gain.result],
        dialogs=dialogs,
        gain=cfg.haadf_gain,
    )


def park(ctx: TrialContext, x: float, y: float) -> ParkResult:
    """Rest the blanked probe at (x, y) of the field: a saved frame's (u/W, v/H)."""
    out = ctx.tem("park", "the look spot", x=x, y=y)
    return ParkResult(step="park", lines=[out.result], x=x, y=y)


def close(ctx: TrialContext) -> CloseResult:
    """Blanked, valves closed, and the state read back. Allowed in every phase."""
    ctx.tem("blank", "end of a trial", state="on")
    ctx.tem("valves", "end of a trial", state="close")
    s = ctx.state("end of a trial: is the column closed")
    return CloseResult(
        step="close",
        lines=[f"valves {s.column_valves} vacuum {s.vacuum} blanked {s.blanked}"],
        valves=s.column_valves,
        vacuum=s.vacuum,
        blanked=s.blanked,
    )


__all__ = [
    "centre_lm",
    "close",
    "flash",
    "lamella",
    "look",
    "look_lm",
    "mag_lm",
    "park",
    "reload_alignment",
    "reset",
    "start",
    "to_stem",
]
