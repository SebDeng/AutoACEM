"""A whole trial on the twin, start to finish, in one process (DESIGN §3.35, piece 7).

``autoacem trial <step>`` is one step a call, and on the column each call meets the same
column. On the twin each call builds a new twin, so a trial cannot be run there one call at a
time. A rehearsal is one twin and every step of a trial against it, in the trial's order, through
the same ``run_step`` a call goes through: the record, the phases, the step log, the four tools.
The tools run on the twin (``twin_tools``), so what one step leaves is what the next finds:
a focus that was not found is a tune that cannot be read, a zone that was not reached is an
image with no atoms.

**Who decides.** A trial's steps are told where to act by someone looking at pictures: which
pixel of the look is the lamella, where on the frame the Pt cap is. Here that someone is
:class:`Operator`, and it does not look: it knows the specimen from the twin's truth and says
where each thing is on the frame it was just handed, by the frame's own geometry. So a
rehearsal tests the steps, the tools and the twin's world, and tests no one's eyes. An operator
that looks, a person or a model, takes the same seat; a model in it has to be told it is on
the twin.

**Where the operator points:** on the 1150x look, the window, for ``height``; on the 11 um frame,
the Pt cap a few hundred nm inside its straight interface, for ``focus-pt``; on the 5.56 um frame,
the window 0.67 um from that interface and 1.9 um along it from the corner with the post, for the
park and the tilt. The lamella index says which of the twin's lamellae.

**What stands in.** The twin is not the column, so a rehearsal does one thing by hand and says
so in its result (``stand_ins``): it puts the fluorescent screen in, which on the column is in
throughout. The eucentric height is the trial's own ``height`` step, and the trial ends with
``image-field`` and its judge.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..adapters import twin_start
from ..adapters.twin import TwinMicroscope
from ..config import SiteConfig, create_microscope
from ..errors import AutoAcemError
from ..session import Session
from ..tem.runner import TemSession
from . import cli, tools, twin_tools


class RehearsalRefused(AutoAcemError):
    """A rehearsal that cannot start: not a twin, or no lamella on it."""


class _OneTwin(TemSession):
    """One twin for the whole trial: a step closes its door, not the twin."""

    def close(self) -> None:
        self.door.close()


@dataclass
class Rehearsal:
    """What a rehearsal did: each step's outcome, and the twin's truth at the end."""

    record: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    stand_ins: list[str] = field(default_factory=list)
    truth: dict[str, Any] = field(default_factory=dict)
    stopped_at: str | None = None

    @property
    def ok(self) -> bool:
        return self.stopped_at is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.ok else "failed",
            "stopped_at": self.stopped_at,
            "record": self.record,
            "steps": self.steps,
            "stand_ins": self.stand_ins,
            "truth": self.truth,
        }


class Operator:
    """Where things are, from the twin's truth: the seat a person or a model takes on the
    column. It answers in the terms a step takes, a pixel of the frame the step was given, and
    it points where a person should."""

    def __init__(self, twin: TwinMicroscope, lamella: int = 0) -> None:
        parts = getattr(twin._sample, "lamella_parts", None)
        if parts is None:
            raise RehearsalRefused(
                "the twin's sample has no lamella to run a trial on: the config needs "
                "`sample: half_grid` and a `lamella:` block (configs/twin-trial.yaml)"
            )
        every = parts()
        if not 0 <= lamella < len(every):
            raise RehearsalRefused(
                f"the twin has {len(every)} lamellae; there is no lamella {lamella}"
            )
        self.twin = twin
        self.part = every[lamella]
        self.box = twin._sample.lamella_boxes[lamella]
        #: Which way the lamella reaches from its post: on a right flank (+1) the post is at
        #: the box's left edge, on a left flank (-1) at its right.
        self.flank = float(twin._sample._lamella_side[lamella])

    @staticmethod
    def _mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    @property
    def lamella(self) -> tuple[float, float]:
        return self._mid(self.box)

    def _beside_interface(self, depth_m: float) -> tuple[float, float]:
        """A point ``depth_m`` from the cap's straight interface (positive: into the cap), a
        set distance along it from the window's corner at the post."""
        wx0, _, wx1, wy1 = self.part["window"]
        _, cy0, _, cy1 = self.part["cap"]
        # Which way is the cap from the window, in stage y, and which end is the post's.
        up = 1.0 if cy0 >= wy1 - 1e-12 else -1.0
        interface = cy0 if up > 0 else cy1
        post_left = self.flank > 0
        along = wx0 + self.ALONG_FROM_CORNER_M if post_left else wx1 - self.ALONG_FROM_CORNER_M
        return (along, interface + up * depth_m)

    #: Where each spot goes. The cap: a few hundred nm inside its interface, so a whole 247 nm
    #: field is on it. The window: 0.5 to 1 um from the Pt, so a corner of the window stays in
    #: the field, and 1.9 um along the interface from the corner with the post.
    CAP_DEPTH_M = 0.4e-6
    WINDOW_DEPTH_M = 0.67e-6
    ALONG_FROM_CORNER_M = 1.9e-6

    @property
    def cap(self) -> tuple[float, float]:
        return self._beside_interface(self.CAP_DEPTH_M)

    @property
    def window(self) -> tuple[float, float]:
        return self._beside_interface(-self.WINDOW_DEPTH_M)

    def on_lm_look(self, place: tuple[float, float], size_px: tuple[int, int], nm_per_px: float) -> tuple[float, float]:
        """The pixel of a place on the specimen in an LM look, by how the twin's camera is
        turned against the stage. The step that acts on it uses the site's own calibration
        (``tem.stage_to_image``): if the two disagree the place does not come to the centre."""
        twin = self.twin
        optics = twin._config.tem.optics
        angle = optics.image_rotation_rad.get(twin.get_magnification().label, 0.0)
        c, s = math.cos(angle), math.sin(angle)
        to_camera = np.array([[c, -s], [s, c]]) @ np.asarray(optics.stage_to_camera, dtype=float)
        here = np.array([float(twin._stage.x or 0.0), float(twin._stage.y or 0.0)])
        offset = to_camera @ (np.asarray(place) - here) / (nm_per_px * 1e-9)
        return (size_px[0] / 2.0 + float(offset[0]), size_px[1] / 2.0 + float(offset[1]))

    def on_stem_frame(self, place: tuple[float, float], size_px: int, field_m: float) -> tuple[float, float]:
        """The pixel of a place on the specimen in a STEM frame of the present field: x along
        the columns and y down the rows, about the point under the axis."""
        here = self.twin.stage_pose()
        px = field_m / size_px
        return (size_px / 2.0 + (place[0] - here.x_m) / px, size_px / 2.0 + (place[1] - here.y_m) / px)


def _with_state_dirs(config: SiteConfig, root: Path) -> SiteConfig:
    """Each tool keeps its runs and references somewhere, and the steps keep a journal; for a
    rehearsal, all of it under its session, so that it leaves nothing where it was started."""
    config = config.model_copy(
        update={"tem": config.tem.model_copy(update={"journal_root": root.parent / "journal"})}
    )
    trial = config.trial
    changed = {}
    for name in tools.TOOLS:
        tool = getattr(trial, name, None)
        if tool is not None and tool.state_dir is None:
            changed[name] = tool.model_copy(update={"state_dir": root / name})
    if not changed:
        return config
    return config.model_copy(update={"trial": trial.model_copy(update=changed)})


def rehearse(
    config: SiteConfig,
    session_dir: Path,
    *,
    number: int = 1,
    driver: str = "rehearsal",
    src: list[str] | None = None,
    say: Callable[[str], None] | None = None,
    lamella: int = 0,
    start_seed: int | None = None,
) -> Rehearsal:
    """Run a whole trial on the twin ``config`` describes, in the work session ``session_dir``
    (made if it is not there). Stops at the first step that does not end ``ok``. With
    ``start_seed`` the twin begins as another user might leave it (``twin_start``, DESIGN §3.39);
    without it, from the twin's own fixed state."""
    if config.backend.kind != "twin":
        raise RehearsalRefused(
            f"a rehearsal runs on the twin only; this site's backend is {config.backend.kind}"
        )
    say = say or (lambda line: None)
    src = src or ["user:rehearsal on the twin, with an operator that reads the twin's truth"]
    session_dir = Path(session_dir)
    if not (session_dir / ".autoacem").exists():
        Session.create(session_dir, name=session_dir.name, operator=driver, site=config.name).close()
    config = _with_state_dirs(config, session_dir / ".autoacem" / "tools")
    twin = create_microscope(config)
    if not isinstance(twin, TwinMicroscope):
        raise RehearsalRefused(f"the microscope built is a {type(twin).__name__}, not the twin")
    if start_seed is not None:
        twin_start.begin(twin, start_seed)
    operator = Operator(twin, lamella)
    call_tool = twin_tools.caller(twin)
    out = Rehearsal()

    def ns(**kw: Any) -> argparse.Namespace:
        kw.setdefault("src", src)
        kw.setdefault("trial", None)
        return argparse.Namespace(**kw)

    def note(name: str, status: str, reason: str, started: float, **more: Any) -> None:
        row = {"step": name, "status": status, "reason": reason, "wall_s": round(time.monotonic() - started, 2), **more}
        out.steps.append(row)
        say(f"{name}: {status}" + (f" | {reason}" if reason else ""))
        if status != "ok" and out.stopped_at is None:
            out.stopped_at = name

    def step(name: str, **kw: Any) -> Any:
        if not out.ok:
            return None
        started = time.monotonic()
        result = cli.run_step(
            name,
            ns(**kw),
            config,
            session=_OneTwin(config, microscope=twin, hard_exit=False),
            sleep=lambda seconds: None,
            call_tool=call_tool,
        )
        weather = {"weather_nm": _weather_nm(twin)} if twin.weather_state() else {}
        note(name, result.status, result.reason or "", started, twin_s=round(float(twin.twin_time_s), 1), **weather)
        return result if result.status == "ok" else None

    def phase(name: str) -> None:
        if not out.ok:
            return
        started = time.monotonic()
        result = cli.set_phase(ns(name=name, why="the rehearsal's next phase", override=""), config)
        if result.status != "ok":
            note(f"phase {name}", result.status, result.reason or "", started)

    def stand_in(what: str) -> None:
        out.stand_ins.append(what)
        say(f"stand-in: {what}")

    started = time.monotonic()
    new = cli.new_trial(ns(number=number, session=str(session_dir), driver=driver, phase="start"), config)
    note("new", new.status, new.reason or "", started)
    out.record = getattr(new, "record", None)

    # -- start -------------------------------------------------------------------------------
    twin.set_screen_inserted(True)
    stand_in("the fluorescent screen put in by hand: on the column it is in throughout")
    step("reset")
    step("flash")
    look = getattr(step("start"), "look", None)

    # -- lamella: centre it at each LM magnification on the way up ----------------------------
    phase("lamella")
    for mag, beam_m in ((None, None), ("460", 1.5e-4), ("1150", None)):
        if mag is not None:
            look = getattr(step("mag-lm", mag=mag, beam_m=beam_m), "look", None)
        if look is None or not out.ok:
            break
        u, v = operator.on_lm_look(operator.lamella, look.size_px, look.nm_per_px)
        step("centre-lm", u=u, v=v, nm_per_px=look.nm_per_px)
    step("lamella", note="the rehearsal's lamella: the operator knows it from the twin's truth")
    if look is not None and out.ok:
        # A patch on the window: the bend contours.
        cu, cv = operator.on_lm_look(operator.window, look.size_px, look.nm_per_px)
        step("height", cu=round(cu), cv=round(cv))

    # -- the Pt cap: there, and near focus ----------------------------------------------------
    phase("pt")
    step("to-stem")
    frame = step("frame", fov_nm=11000.0)
    if frame is not None:
        size = int(np.load(frame.reference, mmap_mode="r").shape[0])
        u, v = operator.on_stem_frame(operator.cap, size, 11000e-9)
        step("goto", ref=frame.reference, px=[u, v], nm=None)
    step("focus-pt", start="coarse")

    # -- the corrector ------------------------------------------------------------------------
    phase("tune")
    step("tune-probe")

    # -- the zone: onto thin crystal, park, tilt -----------------------------------------------
    phase("zone")
    frame = step("frame", fov_nm=5560.0)
    if frame is not None:
        size = int(np.load(frame.reference, mmap_mode="r").shape[0])
        u, v = operator.on_stem_frame(operator.window, size, 5560e-9)
        step("goto", ref=frame.reference, px=[u, v], nm=None)
    step("park", x=0.5, y=0.5)
    tilt = step("tilt-zone", current_pa=None)

    # -- the field for the image ---------------------------------------------------------------
    phase("image")
    spot = getattr(tilt, "look_spot_nm", None)
    if spot is not None:
        step("place-field", lx=spot[0], ly=spot[1], back=None)
    step("image-field")
    phase("close")
    step("close")

    out.truth = _truth(twin)
    return out


def _truth(twin: TwinMicroscope) -> dict[str, Any]:
    """Where the twin's world stands: what a rehearsal's steps are judged against."""
    off = twin.zone_truth()
    pose = twin.stage_pose()
    held = twin.corrector_state() or {}
    account = twin.dose_account()
    kinds: dict[str, int] = {}
    for event in account:
        kinds[event.kind] = kinds.get(event.kind, 0) + 1
    return {
        "provenance": twin.provenance(),
        "off_zone_deg": None if off is None else [round(off[0], 3), round(off[1], 3)],
        "off_zone_total_deg": None if off is None else round(math.hypot(*off), 3),
        "stage_tilt_deg": [round(math.degrees(pose.alpha_rad), 3), round(math.degrees(pose.beta_rad), 3)],
        "height_error_nm": round(pose.height_error_m * 1e9, 1),
        "probe_defocus_nm": round(twin._probe_defocus_m() * 1e9, 1),
        "corrector_nm": {k: [round(v[0] * 1e9, 2), round(v[1] * 1e9, 2)] for k, v in held.items() if k != "WD"},
        "dose_events": kinds,
        "twin_minutes": round(float(twin.twin_time_s) / 60.0, 1),
        "weather_nm": _weather_nm(twin),
        "doors": twin.door_log(),
    }


def _weather_nm(twin: TwinMicroscope) -> dict[str, list[float]]:
    """What the weather adds to the probe now (DESIGN §3.36), nm; empty without weather."""
    return {k: [round(v[0] * 1e9, 2), round(v[1] * 1e9, 2)] for k, v in twin.weather_state().items()}


__all__ = ["Operator", "Rehearsal", "RehearsalRefused", "rehearse"]
