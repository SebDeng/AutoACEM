"""The TEM command surface: one column action per command, bounded, as a plan.

Each command is a :class:`TemCommand`: a name, a pydantic ``Params`` model and a
plan. The Params models are what an MCP layer will reflect into tool schemas
under an allowlist (DESIGN §1, item 4); nothing here depends on how a command
is called.

The policy that is not the column's lives here, above the adapter, so the
twin and the column share it:

* a magnification asked for by NUMBER stays in the current sub-mode (LM / SA /
  Mh), because the nearest number may belong to another lens configuration;
  changing sub-mode takes the exact label;
* a camera length is refused unless the projector is in diffraction and the
  screen is in (with it out, a shorter one could shrink the 000 onto the Ceta),
  and the nearest preset is chosen from the column's own list;
* a pattern goes to the Ceta only at a screen current measured at or below the
  configured cap, with the screen lifted for the exposures alone;
* the optics controls (lenses, intensity, deflectors, projector, camera
  length) are refused outside TEM mode, so the TEM surface cannot move a STEM
  probe the STEM recipes own;
* every step and tilt is capped by ``tem.bounds`` in the site config, checked
  by the plan driver before the wire;
* an absolute target for a relative control (``diff-shift --to``, ``focus
  --to``) is reached in steps under the cap, read back after each, and stops
  with the read-back beside the target: a relative "back" step after a refused
  one would leave the set point off without a word;
* the optical mode switches only with the column valves closed, and the beam
  is blanked again if the switch opened it, which a mode switch can do;
* the paused STEM probe is parked only blanked: an open beam is blanked first.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..errors import RecipeError
from ..instrument.microscope import (
    DETECTOR_INSERTED,
    DETECTOR_RETRACTED,
    VALVES_CLOSED,
    is_ceta,
    label_key,
)
from ..instrument.types import CameraLength, CameraSettings, Frame, Magnification, StagePosition
from ..plans.messages import (
    AcquireCamera,
    Axis,
    Blank,
    Deflect,
    InsertDetector,
    Intent,
    Mark,
    Move,
    Plan,
    ReadBlanker,
    ReadDetector,
    ReadStage,
    ReadTem,
    SetTem,
    StageBound,
    Stopped,
)
from ..plans.steps import scoped

if TYPE_CHECKING:
    from ..config import TemSurfaceConfig


class TemRefused(RecipeError):
    """A command refused before anything reached the column."""


class TemFailed(RecipeError):
    """The column did not do what was asked (read back differs).

    ``frames`` carries the exposures taken before the failure, so the runner can
    still save the counts the dose paid for; ``cards`` what it can still draw
    (a ``Card`` index points into ``frames``).
    """

    def __init__(
        self,
        message: str,
        frame: Frame | None = None,
        frames: tuple[Frame, ...] = (),
        cards: tuple[Card, ...] = (),
    ) -> None:
        super().__init__(message)
        self.frames = (*frames, frame) if frame is not None else tuple(frames)
        self.cards = tuple(cards)


# -- parameters ----------------------------------------------------------------

Mechanism = Literal["C1", "C2", "C3", "objective", "SA"]


class _Params(BaseModel):
    # No NaN or infinity anywhere: `abs(nan) > cap` is False, so a bound written
    # as a comparison would let one through to the column.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ValvesParams(_Params):
    state: Literal["open", "close"]


class BlankParams(_Params):
    state: Literal["on", "off"]


class ScreenParams(_Params):
    state: Literal["in", "out"]


class BeamDiameterParams(_Params):
    metres: float = Field(gt=0.0, description="the Intensity knob's beam diameter, metres")


class FocusParams(_Params):
    dz_um: float = Field(default=0.0, description="focus step, micrometres (relative)")
    to_um: float | None = Field(
        default=None, description="an absolute defocus target, micrometres, instead of a step"
    )

    @model_validator(mode="after")
    def _step_or_target(self) -> FocusParams:
        if self.to_um is not None and self.dz_um:
            raise ValueError("give a step (--dz) or a target (--to), not both")
        return self


class StemFocusParams(_Params):
    dz_nm: float = Field(default=0.0, description="STEM objective-defocus step, nanometres")
    to_nm: float | None = Field(
        default=None, description="an absolute STEM defocus target, nanometres, instead of a step"
    )

    @model_validator(mode="after")
    def _step_or_target(self) -> StemFocusParams:
        if self.to_nm is not None and self.dz_nm:
            raise ValueError("give a step (--dz) or a target (--to), not both")
        return self


class SpotParams(_Params):
    index: int = Field(ge=1, le=11, description="the spot number (1 = the most current)")


class MagParams(_Params):
    value: str = Field(
        description="an exact label ('SA 46000 x') or a number, which stays in the current sub-mode"
    )


class LensModeParams(_Params):
    mode: Literal["HM", "LM"]


class StageRelParams(_Params):
    dx_um: float = 0.0
    dy_um: float = 0.0
    dz_um: float = 0.0

    @model_validator(mode="after")
    def _moves(self) -> StageRelParams:
        if not (self.dx_um or self.dy_um or self.dz_um):
            raise ValueError("a relative stage move needs a non-zero dx, dy or dz")
        return self


class TiltParams(_Params):
    alpha_deg: float | None = None
    beta_deg: float | None = None

    @model_validator(mode="after")
    def _tilts(self) -> TiltParams:
        if self.alpha_deg is None and self.beta_deg is None:
            raise ValueError("give --alpha and/or --beta")
        return self


class ShiftParams(_Params):
    dx_um: float = 0.0
    dy_um: float = 0.0


class VendorStepParams(_Params):
    dx: float = 0.0
    dy: float = 0.0


class DiffShiftParams(VendorStepParams):
    to: tuple[float, float] | None = Field(
        default=None, description="an absolute image_tilt target (x, y), radians, instead of a step"
    )

    @model_validator(mode="after")
    def _step_or_target(self) -> DiffShiftParams:
        if self.to is not None and (self.dx or self.dy):
            raise ValueError("give a step (--dx/--dy) or a target (--to), not both")
        return self


class ApertureParams(_Params):
    mechanism: Mechanism
    size: str = Field(description="the aperture's name (its size, e.g. '40'), or 'out'")


class AperturePosParams(_Params):
    mechanism: Mechanism
    dx_um: float = 0.0
    dy_um: float = 0.0


class ProjectorParams(_Params):
    mode: Literal["diffraction", "imaging"]


class BeamStopParams(_Params):
    position: Literal["in", "half", "out"]


class CameraLengthParams(_Params):
    mm: float = Field(gt=0.0, description="camera length, mm; the nearest preset is used")


class AcquireParams(_Params):
    camera: Literal["Flucam", "BM-Ceta"] = "Flucam"
    exposure_s: float = Field(default=1.0, gt=0.0, le=60.0, description="exposure, seconds")
    binning: int = Field(default=1, ge=1, le=8)
    #: Open the beam for the exposure only. The blanker is a scoped axis, so
    #: the driver puts it back on success, failure and a stop alike.
    unblank: bool = False
    #: Exposures in this one call, each through its own scoped unblank, every one
    #: saved: a call per frame costs several times the exposure it takes.
    frames: int = Field(default=1, ge=1, le=30)
    #: A first exposure that is taken and discarded, seconds, to flush the
    #: screen's afterglow after imaging (half-life ~12 s); 0 = none.
    #: Asked for explicitly, never inferred from the column's history.
    throwaway_s: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("binning")
    @classmethod
    def _power_of_two(cls, value: int) -> int:
        # AutoScript's sizes are powers of two from 128: 1024 // 3 is no size,
        # and the vendor would refuse it only after an --unblank opened the beam.
        if value not in (1, 2, 4, 8):
            raise ValueError("binning is 1, 2, 4 or 8")
        return value

    @model_validator(mode="after")
    def _beam_time(self) -> AcquireParams:
        total = self.frames * self.exposure_s + self.throwaway_s
        if total > _MAX_CALL_EXPOSURE_S:
            raise ValueError(
                f"{total:g} s of exposure in one call; a call takes at most "
                f"{_MAX_CALL_EXPOSURE_S:g} s, as one exposure does"
            )
        return self


class CentreOnParams(_Params):
    frame: str = Field(
        description="a saved image frame: its .npy or .json, or the stem a RESULT line printed"
    )
    u: float = Field(description="the pixel's column on that frame")
    v: float = Field(description="the pixel's row on that frame")
    look_s: float = Field(
        default=0.0, ge=0.0, le=10.0, description="a look after the move, seconds; 0 = none"
    )
    #: Open the beam for the look only, as ``acquire --unblank`` does.
    unblank: bool = False


class OpticalModeParams(_Params):
    mode: Literal["tem", "stem"]


class DetectorParams(_Params):
    detector: str = Field(description="a whole STEM detector as the column names it, e.g. 'HAADF'")
    state: Literal["in", "out"]


class HaadfGainParams(_Params):
    gain: float = Field(description="the HAADF detector's gain; the column's API takes 0-81")


#: How near the field's edge the paused probe may rest, as a fraction of the field.
_PARK_EDGE = 0.03


class ParkParams(_Params):
    x: float = Field(
        ge=_PARK_EDGE, le=1.0 - _PARK_EDGE, description="column / width of a saved frame"
    )
    y: float = Field(
        ge=_PARK_EDGE, le=1.0 - _PARK_EDGE, description="row / height of a saved frame (0 = top)"
    )


class StemFovParams(_Params):
    nm: float = Field(gt=0.0, description="the STEM scan's field of view, nanometres")


#: The most exposure one call may ask for, seconds: what one exposure could ask
#: for before a call could take several.
_MAX_CALL_EXPOSURE_S = 60.0
#: How close a ``--to`` must land, as a fraction of the control's step cap.
_TO_TOLERANCE = 0.02


# -- policy ----------------------------------------------------------------------


def _as_number(value: str) -> float | None:
    text = value.strip().lower().rstrip("x").strip().replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None
    return number if number > 0 else None


def choose_magnification(
    value: str, current: Magnification | None, table: list[Magnification]
) -> tuple[Magnification, str]:
    """The magnification to set for ``value``, and a note for the operator.

    A label must match exactly (spaces and case aside). A number picks the
    nearest nominal within the current sub-mode, and the note names the nearest
    one anywhere when that differs, so the agent can ask for it by label.
    """
    if not table:
        raise TemRefused("the column offers no magnifications (is it in TEM imaging?)")
    number = _as_number(value)
    if number is None:
        key = label_key(value)
        for row in table:
            if label_key(row.label) == key:
                return row, ""
        raise TemRefused(
            f"no magnification labelled {value!r}; the column offers "
            + ", ".join(m.label for m in table)
        )

    def nearest(rows: list[Magnification]) -> Magnification:
        return min(rows, key=lambda m: abs(math.log(m.nominal / number)))

    def sub_mode(m: Magnification) -> str:
        # The label's prefix ("SA 46000 x" -> "SA") when the column leaves the
        # field empty, as it may for every value but the current one.
        return (m.sub_mode or m.label.split()[0]).casefold()

    pool = [m for m in table if current is not None and sub_mode(m) == sub_mode(current)]
    if not pool:
        where = "unknown" if current is None else repr(current.label)
        raise TemRefused(
            f"the current magnification is {where}, so its sub-mode cannot be kept; ask for an "
            "exact label"
        )
    target, anywhere = nearest(pool), nearest(table)
    note = ""
    if anywhere.label != target.label:
        note = (
            f"; stayed in {current.sub_mode or current.label.split()[0]}: the nearest overall "
            f"is {anywhere.label!r}, ask for that exact label to change sub-mode"
        )
    return target, note


def choose_camera_length(mm: float, presets: list[CameraLength]) -> CameraLength:
    if not presets:
        raise TemRefused("the column offers no camera lengths (is the projector in diffraction?)")
    wanted = mm * 1e-3
    return min(presets, key=lambda c: abs(math.log(c.nominal_m / wanted)))


# -- the commands ----------------------------------------------------------------


@dataclass(frozen=True)
class SavedFrame:
    """A frame the runner saved earlier, as a plan may know it: its geometry and
    where the column was, never its file (plans hold no files)."""

    path: str
    width: int
    height: int
    #: Metres per pixel at the specimen; 0 for a diffraction pattern.
    pixel_size_m: float
    binning: int
    stage: StagePosition


#: A mark the runner draws on a card: (column, row, kind).
CardMark = tuple[float, float, Literal["pick", "centre"]]


@dataclass(frozen=True)
class Card:
    """A frame drawn with marks, for the checkpoint: the runner renders it.

    ``source`` is the index of a frame in the command's ``Outcome.frames``, or a
    :class:`SavedFrame` path.
    """

    source: int | str
    marks: tuple[CardMark, ...]
    tag: str


@dataclass(frozen=True)
class Outcome:
    """What a command returns when it has more than one line to say: the line,
    the frames the runner saves, and the cards it draws."""

    text: str
    frames: tuple[Frame, ...] = ()
    cards: tuple[Card, ...] = ()


@dataclass
class CommandEnv:
    """What a command's plan may know besides its parameters."""

    config: TemSurfaceConfig
    #: The tilt-compensation calibration (``tiltcomp.json``), for ``tilt-comp``.
    calibration: dict[str, Any] = field(default_factory=dict)
    #: The frame a command picks on (``centre-on``), loaded by the runner.
    frame: SavedFrame | None = None


@dataclass(frozen=True)
class TemCommand:
    name: str
    summary: str
    params: type[_Params]
    plan: Callable[[Any, CommandEnv], Plan[Any]]
    describe: Callable[[Any], str]
    #: A TEM-mode optics control: refused unless the column is in TEM.
    optics: bool = False
    #: A STEM-mode control: refused unless the column is in STEM. The probe's focus and
    #: stigmator; the STEM recipes still own the scan.
    stem: bool = False
    #: The acquisitions and the seconds of exposure the parameters ask for, which
    #: the runner hands to the plan driver as its budgets: a backstop the driver
    #: enforces, whatever the plan does. ``None``: no budget.
    budget: Callable[[Any], tuple[int, float]] | None = None
    #: The runner loads ``params.frame`` into ``CommandEnv.frame``.
    needs_frame: bool = False


def _stage_bound(env: CommandEnv) -> StageBound:
    bounds = env.config.bounds
    return StageBound(
        max_step_m=bounds.max_stage_step_um * 1e-6,
        max_tilt_rad=math.radians(bounds.max_tilt_deg),
        reason="tem.bounds in the site config",
    )


def _pair(result: dict[str, tuple[float, float]], scale: float, digits: int) -> str:
    (bx, by), (ax, ay) = result["before"], result["after"]
    return (
        f"({bx * scale:.{digits}f}, {by * scale:.{digits}f}) -> "
        f"({ax * scale:.{digits}f}, {ay * scale:.{digits}f})"
    )


def _vacuum_is_ready(word: Any) -> bool:
    """The column's vacuum word is ``Ready``: the one word of it known to mean so."""
    return str(word).strip().lower() == "ready"


def _valves(p: ValvesParams, env: CommandEnv) -> Plan[str]:
    """Open or close the column valves. Opening needs the vacuum to read ``Ready``.

    Start an automated run only in vacuum state Ready, and on a vacuum warning close the
    valves first. The vacuum is read here, so that no caller opens them on its word alone
    (DESIGN §3.37). Closing is never refused.
    """
    if p.state == "open":
        vacuum = yield ReadTem("vacuum")
        if not _vacuum_is_ready(vacuum):
            raise TemRefused(
                f"the vacuum reads {vacuum!r}, not Ready: the column valves open only in vacuum "
                "Ready. Nothing was changed; recovering the vacuum is a person's"
            )
    yield SetTem("column_valves", p.state == "open")
    state = yield ReadTem("column_valves")
    return f"column valves {state}"


def _blank(p: BlankParams, env: CommandEnv) -> Plan[str]:
    want = p.state == "on"
    yield Blank(blanked=want)
    blanked = yield ReadBlanker()
    if bool(blanked) != want:
        raise TemFailed(f"asked to {'blank' if want else 'unblank'}; is_beam_blanked = {blanked}")
    return f"is_beam_blanked = {blanked}"


def _screen(p: ScreenParams, env: CommandEnv) -> Plan[str]:
    yield SetTem("screen", p.state == "in")
    state = yield ReadTem("screen")
    return f"screen {state}"


def _beam_diameter(p: BeamDiameterParams, env: CommandEnv) -> Plan[str]:
    yield SetTem("beam_diameter", p.metres)
    now = float((yield ReadTem("beam_diameter")))
    clipped = "" if math.isclose(now, p.metres, rel_tol=1e-3) else "; the column clipped it"
    return f"beam_diameter = {now:.4g} m (asked {p.metres:.4g} m){clipped}"


def _focus(p: FocusParams, env: CommandEnv) -> Plan[str]:
    bounds = env.config.bounds
    return (
        yield from _defocus(
            p.dz_um, p.to_um, bounds.max_focus_step_um, bounds.max_focus_travel_um,
            scale=1e6, unit="um", verb="focus", travel_name="max_focus_travel_um", digits=3,
        )
    )


def _stem_focus(p: StemFocusParams, env: CommandEnv) -> Plan[str]:
    bounds = env.config.bounds
    return (
        yield from _defocus(
            p.dz_nm, p.to_nm, bounds.max_stem_focus_step_nm, bounds.max_stem_focus_travel_nm,
            scale=1e9, unit="nm", verb="stem-focus", travel_name="max_stem_focus_travel_nm",
            digits=2,
        )
    )


def _defocus(
    dz: float,
    to: float | None,
    cap: float,
    travel_cap: float,
    *,
    scale: float,
    unit: str,
    verb: str,
    travel_name: str,
    digits: int,
) -> Plan[str]:
    """A defocus step, or a target reached in capped steps, read back after each.

    In the command's own unit (``scale`` units per metre). TEM writes the TEM focus and STEM
    the objective, the operator's knob: the adapter picks by the mode.
    """
    d = digits
    if to is None:
        if not math.isfinite(dz) or abs(dz) > cap:
            raise TemRefused(
                f"a {dz:+g} {unit} focus step exceeds the {cap:g} {unit} cap (tem.bounds)"
            )
        before = float((yield ReadTem("defocus")))
        yield SetTem("defocus", before + dz / scale)
        now = float((yield ReadTem("defocus")))
        return f"defocus {before * scale:+.{d}f} -> {now * scale:+.{d}f} {unit}"
    # An absolute target: read, split under the cap, read back after each step.
    start = float((yield ReadTem("defocus"))) * scale
    if not math.isfinite(start):
        raise TemFailed(f"the defocus reads {start} {unit}, not a number; nothing was moved")
    travel = to - start
    if not abs(travel) <= travel_cap:
        raise TemRefused(
            f"{verb} --to {to:+g} {unit} is {travel:+.{d}f} {unit} from where it reads "
            f"({start:+.{d}f} {unit}), beyond the {travel_cap:g} {unit} of one --to "
            f"(tem.bounds.{travel_name}); nothing was moved"
        )
    n = _steps(abs(travel), cap)
    now = start
    for i in range(n):
        step = (to - now) / (n - i)
        if not abs(step) <= cap:
            raise TemFailed(
                f"{verb} --to stopped after {i} of {n} steps: the defocus reads {now:+.{d}f} "
                f"{unit} and the next step ({step:+.{d}f} {unit}) would exceed the {cap:g} {unit} "
                "cap: the column is not following"
            )
        try:
            yield SetTem("defocus", (now + step) / scale)
        except Stopped:
            raise
        except Exception as exc:
            here = float((yield ReadTem("defocus"))) * scale
            raise TemFailed(
                f"{verb} --to stopped after {i} of {n} steps: the defocus reads {here:+.{d}f} "
                f"{unit}, the target is {to:+.{d}f} {unit} ({type(exc).__name__}: {exc}). Give "
                "--to again from here, never a relative step back"
            ) from exc
        now = float((yield ReadTem("defocus"))) * scale
    if not abs(now - to) <= _TO_TOLERANCE * cap:
        raise TemFailed(
            f"{verb} --to: the defocus reads {now:+.{d}f} {unit} after {n} steps, the target is "
            f"{to:+.{d}f} {unit}"
        )
    return f"defocus {start:+.{d}f} -> {now:+.{d}f} {unit} (target {to:+.{d}f}, {_n_steps(n)})"


def _steps(distance: float, cap: float) -> int:
    """How many equal steps cover ``distance``, each under the cap by the ``--to``
    tolerance, so a read-back's rounding cannot carry one past it: split at the cap
    itself, a whole number of caps failed one time in three."""
    if not distance > 0.0:
        return 0
    return math.ceil(distance / (cap * (1.0 - _TO_TOLERANCE)))


def _n_steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def _pair_of(value: Any) -> tuple[float, float]:
    x, y = value
    return float(x), float(y)


def _deflect_to(
    target: str,
    goal: tuple[float, float],
    *,
    cap: float,
    travel: float,
    cap_field: str,
    travel_field: str,
    digits: int,
) -> Plan[str]:
    """Take a relative deflector to an absolute ``goal``, vendor units in and out.

    Read; refuse a ``goal`` beyond ``travel`` before anything moves; split the
    way into equal steps under ``cap``, each recomputed from the last read-back
    so the steps cannot add up past the goal; on a refusal or failure, stop and
    report the read-back beside the target. A second ``--to`` from wherever it
    stopped is then the way on, never a relative step back, which would leave the
    deflector off its set point.
    """

    def fmt(pair: tuple[float, float]) -> str:
        return f"({pair[0]:.{digits}f}, {pair[1]:.{digits}f})"

    start = _pair_of((yield ReadTem("deflector", target)))
    if not all(math.isfinite(v) for v in start):
        raise TemFailed(f"{target} reads {start}, not a number; nothing was moved")
    want = (goal[0] - start[0], goal[1] - start[1])
    far = max(abs(want[0]), abs(want[1]))
    if not far <= travel:
        raise TemRefused(
            f"{target} --to {fmt(goal)} is {fmt(want)} from where it reads {fmt(start)}, beyond "
            f"the {travel:g} of one --to (tem.bounds.{travel_field}); nothing was moved"
        )
    n = _steps(far, cap)
    now = start
    for i in range(n):
        left = n - i
        dx, dy = (goal[0] - now[0]) / left, (goal[1] - now[1]) / left
        try:
            result = yield Deflect(target, dx, dy, max_step=cap, reason=f"tem.bounds.{cap_field}")
        except Stopped:
            raise
        except Exception as exc:
            here = _pair_of((yield ReadTem("deflector", target)))
            raise TemFailed(
                f"{target} --to stopped after {i} of {n} steps: it reads {fmt(here)}, the "
                f"target is {fmt(goal)} ({type(exc).__name__}: {exc}). Give --to again from "
                "here, never a relative step back"
            ) from exc
        now = _pair_of(result["after"])
    tol = _TO_TOLERANCE * cap
    if not (abs(now[0] - goal[0]) <= tol and abs(now[1] - goal[1]) <= tol):  # NaN fails
        raise TemFailed(
            f"{target} --to: it reads {fmt(now)} after {n} steps, the target is {fmt(goal)}"
        )
    return f"{target} {fmt(start)} -> {fmt(now)} (target {fmt(goal)}, {_n_steps(n)})"


def _diff_shift(p: DiffShiftParams, env: CommandEnv) -> Plan[str]:
    if p.to is None:
        return (yield from _DIFF_SHIFT_STEP(p, env))
    bounds = env.config.bounds
    return (
        yield from _deflect_to(
            "image_tilt",
            p.to,
            cap=bounds.max_image_tilt_step,
            travel=bounds.max_image_tilt_travel,
            cap_field="max_image_tilt_step",
            travel_field="max_image_tilt_travel",
            digits=5,
        )
    )


def _spot(p: SpotParams, env: CommandEnv) -> Plan[str]:
    yield SetTem("spot_size_index", p.index)
    now = int((yield ReadTem("spot_size_index")))
    if now != p.index:
        raise TemFailed(f"asked for spot {p.index}; it reads {now}")
    return f"spot_size_index = {now}"


def _mag(p: MagParams, env: CommandEnv) -> Plan[str]:
    table = yield ReadTem("magnifications")
    current = yield ReadTem("magnification")
    target, note = choose_magnification(p.value, current, list(table))
    yield SetTem("magnification", target.label)
    now = yield ReadTem("magnification")
    return f"magnification = {now.label} (asked {p.value}){note}"


def _lens_mode(p: LensModeParams, env: CommandEnv) -> Plan[str]:
    yield SetTem("objective_lens_mode", p.mode)
    lens = yield ReadTem("objective_lens_mode")
    mag = yield ReadTem("magnification")
    return f"objective_lens_mode = {lens}; magnification = {mag.label}"


def _stage_rel(p: StageRelParams, env: CommandEnv) -> Plan[str]:
    offsets = {
        axis: value * 1e-6
        for axis, value in (("x", p.dx_um), ("y", p.dy_um), ("z", p.dz_um))
        if value
    }
    yield Move(position=StagePosition(**offsets), relative=True, bound=_stage_bound(env))
    now = yield ReadStage()
    return f"stage now x={now.x * 1e6:.2f} y={now.y * 1e6:.2f} z={now.z * 1e6:.2f} um"


def _tilt(p: TiltParams, env: CommandEnv) -> Plan[str]:
    from .tiltcomp import tilt_one_axis_at_a_time

    before = yield ReadStage()
    yield from tilt_one_axis_at_a_time(before, p.alpha_deg, p.beta_deg, _stage_bound(env))
    now = yield ReadStage()

    def deg(value: float | None) -> str:
        return "n/a" if value is None else f"{math.degrees(value):.2f}"

    return f"tilt now a={deg(now.alpha)} b={deg(now.beta)} deg"


def _tilt_comp(p: TiltParams, env: CommandEnv) -> Plan[dict[str, Any]]:
    from .tiltcomp import plan_tilt_comp

    return (
        yield from plan_tilt_comp(
            p.alpha_deg, p.beta_deg, env.calibration, env.config.bounds, env.config.tilt_comp
        )
    )


def _deflector(target: str, cap_field: str, *, metres: bool, digits: int) -> Callable:
    """The plan for one TEM deflector step: micrometres in for the shifts
    (metres on the wire), vendor units in and out for tilt and stigmator."""

    def plan(p: Any, env: CommandEnv) -> Plan[str]:
        scale = 1e-6 if metres else 1.0
        dx, dy = (p.dx_um, p.dy_um) if metres else (p.dx, p.dy)
        cap = getattr(env.config.bounds, cap_field)
        result = yield Deflect(
            target,
            dx * scale,
            dy * scale,
            max_step=cap * scale,
            reason=f"tem.bounds.{cap_field}",
            unit="um" if metres else "",
            unit_scale=1.0 / scale,
        )
        return f"{target} {_pair(result, 1.0 / scale, digits)}{' um' if metres else ''}"

    return plan


def _aperture(p: ApertureParams, env: CommandEnv) -> Plan[str]:
    name = None if p.size.strip().lower() == "out" else p.size.strip()
    if name is not None:
        before = yield ReadTem("aperture", p.mechanism)
        if before.available and name not in before.available:
            raise TemRefused(
                f"no {p.mechanism} aperture named {name!r}; it has {list(before.available)}"
            )
    yield SetTem("aperture", name, target=p.mechanism)
    state = yield ReadTem("aperture", p.mechanism)
    selected = f", {state.selected}" if state.state == DETECTOR_INSERTED else ""
    return f"{p.mechanism}: {state.state}{selected}"


def _aperture_pos(p: AperturePosParams, env: CommandEnv) -> Plan[str]:
    state = yield ReadTem("aperture", p.mechanism)
    if state.state != DETECTOR_INSERTED:
        raise TemRefused(
            f"the {p.mechanism} aperture is {state.state}: insert one before adjusting its position"
        )
    cap = env.config.bounds.max_aperture_step_um * 1e-6
    result = yield Deflect(
        f"aperture.{p.mechanism}",
        p.dx_um * 1e-6,
        p.dy_um * 1e-6,
        max_step=cap,
        reason="tem.bounds.max_aperture_step_um",
        unit="um",
        unit_scale=1e6,
    )
    return f"{p.mechanism} ({state.selected}) position {_pair(result, 1e6, 2)} um"


def _projector(p: ProjectorParams, env: CommandEnv) -> Plan[str]:
    yield SetTem("projector_mode", p.mode)
    mode = yield ReadTem("projector_mode")
    return f"projector_mode = {mode}"


def _beamstop(p: BeamStopParams, env: CommandEnv) -> Plan[str]:
    position = {"in": "inserted", "half": "half", "out": "retracted"}[p.position]
    yield SetTem("beam_stop", position)
    state = yield ReadTem("beam_stop")
    return f"beam stop {state}"


def _camera_length(p: CameraLengthParams, env: CommandEnv) -> Plan[str]:
    projector = yield ReadTem("projector_mode")
    if projector != "diffraction":
        raise TemRefused(
            f"the projector is in {projector}: camera lengths exist only in "
            "diffraction. Switch first (autoacem tem projector diffraction), "
            "then set the camera length"
        )
    if (yield ReadTem("screen")) != DETECTOR_INSERTED:
        raise TemRefused(
            "the fluorescent screen is out: a camera-length change could shrink the 000 onto "
            "the Ceta below it. Insert it first (autoacem tem screen in)"
        )
    presets = yield ReadTem("camera_lengths")
    target = choose_camera_length(p.mm, list(presets))
    yield SetTem("camera_length", target.nominal_m)
    now = yield ReadTem("camera_length")
    return f"camera_length = {target.label} ({now * 1e3:g} mm; asked {p.mm:g} mm)"


def _acquire(p: AcquireParams, env: CommandEnv) -> Plan[Frame | list[Frame]]:
    """Exposures, the image or the pattern as the projector says (DESIGN §3.29).

    One rule is checked here first, above the adapter, and again in
    every backend: a pattern goes to the Ceta only at a measured low current.
    See ``_ceta_ready``.

    One call takes ``frames`` exposures, after a discarded ``throwaway_s``
    one when asked; with ``unblank`` each goes through its own scoped unblank.
    The column's conditions, read once before them, go into every frame's
    sidecar, so a frame taken with ``image_tilt`` off its set point says so. One
    frame comes back as a ``Frame``, several as a list.
    """
    projector = yield ReadTem("projector_mode")
    ceta_pattern = is_ceta(p.camera) and projector != "imaging"
    settings = CameraSettings(camera=p.camera, exposure_s=p.exposure_s, binning=p.binning)
    if ceta_pattern:
        current = yield from _ceta_ready(p, env, str(projector))
        conditions = yield from _conditions(str(projector))
        conditions["screen_current_a"] = current
        conditions["ceta_cap_a"] = env.config.ceta_diffraction.max_screen_current_a
        frames = yield from _exposures(p, settings, conditions, True, True)
        # The recording order ends with the screen back in. After a
        # failure it stays out, with the beam blanked.
        yield SetTem("screen", True)
        return frames
    was_blanked = False
    if p.unblank:
        # Everything that can refuse is checked before the beam opens.
        if is_ceta(p.camera):
            raise TemRefused(
                "--unblank is for the FluCam only: the Ceta is not read through AutoScript on "
                "this column, and a refusal would come with the beam open"
            )
        # The FluCam films the fluorescent screen; with the screen out the beam goes on to
        # the Ceta below it.
        screen = yield ReadTem("screen")
        if screen != DETECTOR_INSERTED:
            raise TemRefused(
                f"the fluorescent screen reads {screen!r}: the FluCam films the screen, and "
                "without it the beam reaches the Ceta. Insert it first (autoacem tem screen in)"
            )
        was_blanked = bool((yield ReadTem("blanked")))
    conditions = yield from _conditions(str(projector))
    return (yield from _exposures(p, settings, conditions, p.unblank, was_blanked))


def _ceta_ready(p: AcquireParams, env: CommandEnv, projector: str) -> Plan[float]:
    """Measure the screen current and lift the screen, for a pattern on the Ceta.

    The cap is ``tem.ceta_diffraction``'s, a few pA on the screen. The FluCam's
    afterglow can hide a weak pattern, which is why the Ceta is allowed at all.
    Everything that can refuse is checked with the beam blanked: the policy,
    ``--unblank``, a blanked beam and no throwaway first. The beam then opens for the
    reading alone, with the screen in; above the cap the command stops there, screen in
    and beam blanked. At or below it, the screen comes out and the beam opens only for
    each exposure, so it is blanked while the exposure changes. Returns the reading,
    amperes. The adapter keeps its own copy of the reading and refuses a pattern on the
    Ceta without it (``CetaPermit``).
    """
    policy = env.config.ceta_diffraction
    if policy.mode != "low_current":
        raise TemRefused(
            f"the projector is in {projector}: SAED is never recorded on the Ceta here, only "
            "on the FluCam. The site config may allow it at a measured low current: "
            "tem.ceta_diffraction.mode: low_current"
        )
    if not p.unblank:
        raise TemRefused(
            "a pattern on the Ceta runs only with --unblank: the beam opens for the "
            "screen-current reading and for each exposure, and is blanked in between"
        )
    if p.throwaway_s:
        raise TemRefused(
            "--throwaway is for the FluCam's afterglow; the Ceta does not film the phosphor, "
            "and a discarded frame would only spend dose"
        )
    if not bool((yield ReadTem("blanked"))):
        raise TemRefused(
            "the beam is open: blank it first (autoacem tem blank on). A pattern on the Ceta "
            "starts blanked, so the beam opens only for the reading and the exposures"
        )
    if (yield ReadTem("screen")) != DETECTOR_INSERTED:
        yield SetTem("screen", True)

    def reading() -> Plan[float]:
        yield Blank(blanked=False)
        return float((yield ReadTem("screen_current")))

    current = yield from scoped("screen-current reading", (Axis.blanker(restore="step"),), reading)
    if not bool((yield ReadTem("blanked"))):
        raise TemFailed(
            "the beam did not blank again after the screen-current reading: blank it now"
        )
    cap = policy.max_screen_current_a
    if not (math.isfinite(current) and current >= 0.0):
        raise TemFailed(f"the screen current read {current!r}, not a current; the screen stays in")
    if current > cap:
        raise TemRefused(
            f"the screen current reads {current * 1e12:.2f} pA, above the {cap * 1e12:g} pA "
            "cap for a pattern on the Ceta (tem.ceta_diffraction). Lower it, spot "
            "number and gun lens up, and ask again. The "
            "screen stays in and the beam blanked"
        )
    yield SetTem("screen", False)
    return current


def _exposures(
    p: AcquireParams,
    settings: CameraSettings,
    conditions: dict[str, Any],
    unblank: bool,
    was_blanked: bool,
) -> Plan[Frame | list[Frame]]:
    """The optional throwaway, then ``p.frames`` exposures, each dressed with ``conditions``."""
    if p.throwaway_s:
        flush = CameraSettings(camera=p.camera, exposure_s=p.throwaway_s, binning=p.binning)
        yield Mark("throwaway exposure")
        try:
            yield from _expose(flush, unblank, was_blanked)
        except TemFailed as exc:  # never meant as a record: its counts are not kept
            raise TemFailed(f"{exc} (the throwaway; its frame is not kept)") from exc

    def dressed(frame: Frame, i: int) -> Frame:
        extra = {**frame.metadata.extra, "conditions": conditions}
        if p.frames > 1:
            extra["series"] = {"index": i + 1, "of": p.frames}
        return Frame(frame.data, frame.metadata.model_copy(update={"extra": extra}))

    frames: list[Frame] = []
    for i in range(p.frames):
        try:
            # A stop lands here, between frames and before the next unblank: a Mark
            # can be interrupted, the scope and the blank cannot.
            yield Mark("exposure", index=i + 1, total=p.frames)
            frame = yield from _expose(settings, unblank, was_blanked)
        except TemFailed as exc:  # the beam did not blank again: every frame is kept
            raise TemFailed(
                str(exc), frames=(*frames, *(dressed(f, i) for f in exc.frames))
            ) from exc
        except Exception as exc:  # a stop included: the dose is spent, keep its counts
            if not frames:
                raise
            raise TemFailed(
                f"exposure {i + 1} of {p.frames} did not complete ({type(exc).__name__}: {exc})",
                frames=tuple(frames),
            ) from exc
        frames.append(dressed(frame, i))
    return frames[0] if p.frames == 1 else frames


#: The controls a frame depends on that the vendor's frame metadata does not
#: carry, read for its sidecar. Not the whole state: that is ~40 vendor reads
#: per call.
_CONDITIONS: tuple[tuple[str, str | None], ...] = (
    ("spot_size_index", None),
    ("beam_diameter", None),
    ("beam_stop", None),
    ("defocus", None),
    ("deflector", "image_tilt"),
    ("deflector", "beam_shift"),
    ("deflector", "beam_tilt"),
    ("aperture", "SA"),
)


def _conditions(projector: str) -> Plan[dict[str, Any]]:
    """The column's conditions for the sidecar, one read each; a read that fails is
    named under ``unread`` instead of failing the exposure."""
    lens = "camera_length" if projector == "diffraction" else "magnification"
    out: dict[str, Any] = {"projector_mode": projector}
    unread: dict[str, str] = {}
    for item, arg in (*_CONDITIONS, (lens, None)):
        key = item if arg is None else f"{item}.{arg}"
        try:
            value = yield ReadTem(item, arg)
        except Stopped:
            raise
        except Exception as exc:  # noqa: BLE001 - one failed read is named, not fatal
            unread[key] = f"{type(exc).__name__}: {exc}"
            continue
        out[key] = _jsonable(value)
    if unread:
        out["unread"] = unread
    return out


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _expose(settings: CameraSettings, unblank: bool, was_blanked: bool) -> Plan[Frame]:
    """One exposure; with ``unblank``, the beam open for it only."""
    if not unblank:
        return (yield AcquireCamera(settings, purpose="witness"))

    def exposure() -> Plan[Frame]:
        yield Blank(blanked=False)
        return (yield AcquireCamera(settings, purpose="witness"))

    frame = yield from scoped("unblanked exposure", (Axis.blanker(restore="step"),), exposure)
    # Read the blanker after every acquisition: the scope's restore can fail,
    # and the driver only records that. A beam found open stays open, on purpose.
    try:
        blanked = bool((yield ReadTem("blanked")))
    except Exception as exc:  # a stop included: the frame is taken, so it is kept
        raise TemFailed(
            f"the blanker could not be read after the exposure ({type(exc).__name__}: {exc})",
            frame,
        ) from exc
    if was_blanked and not blanked:
        raise TemFailed("the beam did not blank again after the exposure: blank it now", frame)
    return frame


def _centre_on(p: CentreOnParams, env: CommandEnv) -> Plan[Outcome]:
    """Bring a pixel of a saved image to the centre of the view with one stage move.

    The pixel size is the frame's own (the vendor's metadata) and the handedness
    is ``tem.stage_to_image``. Refused when the stage has moved or tilted since
    the frame was taken: the pick would no longer point at what it marked. A
    component below ``tilt_comp.min_xy_step_um`` is lost in the stage, so it is reported
    as owed rather than moved.
    """
    ref = env.frame
    if ref is None:
        raise TemRefused("centre-on needs the frame the pixel was picked on (--frame)")
    if not ref.pixel_size_m > 0.0:
        raise TemRefused(
            f"{ref.path} has no real-space pixel size (a diffraction pattern?): pick on an image"
        )
    if not (0.0 <= p.u <= ref.width - 1 and 0.0 <= p.v <= ref.height - 1):
        raise TemRefused(f"({p.u:g}, {p.v:g}) is outside the {ref.width}x{ref.height} frame")
    here = yield ReadStage()
    _refuse_a_stale_frame(ref, here, env)
    if p.look_s and p.unblank:
        # The look's own refusal, before the move rather than after it.
        screen = yield ReadTem("screen")
        if screen != DETECTOR_INSERTED:
            raise TemRefused(
                f"the fluorescent screen reads {screen!r}, so --look --unblank would be "
                "refused after the move: insert it first (autoacem tem screen in). Nothing "
                "was moved"
            )
    cu, cv = (ref.width - 1) / 2.0, (ref.height - 1) / 2.0
    # The picture has to carry the picked point onto the centre; stage_to_image says
    # how far the picture moves per metre of each stage axis.
    need = ((cu - p.u) * ref.pixel_size_m, (cv - p.v) * ref.pixel_size_m)
    (ax, ay), (bx, by) = env.config.stage_to_image
    det = ax * by - bx * ay
    if not abs(det) > 1e-12:
        raise TemRefused("tem.stage_to_image is singular: no stage move gives that picture move")
    move_um = {
        "x": (by * need[0] - bx * need[1]) / det * 1e6,
        "y": (ax * need[1] - ay * need[0]) / det * 1e6,
    }
    min_step = env.config.tilt_comp.min_xy_step_um
    moved = {k: v for k, v in move_um.items() if abs(v) >= min_step}
    owed = {k: v for k, v in move_um.items() if abs(v) < min_step}
    if not moved:
        raise TemRefused(
            f"the pick is ({move_um['x']:+.2f}, {move_um['y']:+.2f}) um of stage from the "
            f"centre, below the {min_step:g} um the stage can step; nothing was moved. "
            "The image or beam shift moves less"
        )
    yield Move(
        position=StagePosition(**{k: v * 1e-6 for k, v in moved.items()}),
        relative=True,
        bound=_stage_bound(env),
    )
    now = yield ReadStage()
    text = (
        f"stage moved ({moved.get('x', 0.0):+.2f}, {moved.get('y', 0.0):+.2f}) um to bring "
        f"({p.u:.0f}, {p.v:.0f}) of {_name(ref.path)} ({ref.pixel_size_m * 1e9:.3g} nm/px) to "
        f"the centre"
        + (
            f"; owed ({owed.get('x', 0.0):+.2f}, {owed.get('y', 0.0):+.2f}) um, below the "
            f"{min_step:g} um step"
            if owed
            else ""
        )
        + f"; stage now x={(now.x or 0.0) * 1e6:.2f} y={(now.y or 0.0) * 1e6:.2f} um"
    )
    cards: list[Card] = [Card(ref.path, ((p.u, p.v, "pick"), (cu, cv, "centre")), "pick")]
    if not p.look_s:
        return Outcome(text, cards=tuple(cards))
    try:
        look = yield from _acquire(
            AcquireParams(
                camera="Flucam", exposure_s=p.look_s, binning=ref.binning, unblank=p.unblank
            ),
            env,
        )
    except Exception as exc:  # the stage has moved: say so, and keep what there is
        raise TemFailed(
            f"{text}; then the look failed ({type(exc).__name__}: {exc})",
            frames=tuple(getattr(exc, "frames", ())),
            cards=tuple(cards),
        ) from exc
    assert isinstance(look, Frame)
    height, width = look.data.shape[:2]
    cards.append(Card(0, (((width - 1) / 2.0, (height - 1) / 2.0, "centre"),), "centre"))
    return Outcome(text, (look,), tuple(cards))


def _refuse_a_stale_frame(ref: SavedFrame, here: StagePosition, env: CommandEnv) -> None:
    tol_um = env.config.tilt_comp.min_xy_step_um
    for axis in ("x", "y", "z"):
        then, now = getattr(ref.stage, axis), getattr(here, axis)
        if then is not None and now is not None and abs(now - then) * 1e6 > tol_um:
            raise TemRefused(
                f"the stage {axis} moved from {then * 1e6:.2f} to {now * 1e6:.2f} um since "
                f"{_name(ref.path)} was taken, so the pick no longer points at what it marked: "
                "take a new frame and pick on it. Nothing was moved"
            )
    for axis in ("alpha", "beta"):
        then, now = getattr(ref.stage, axis), getattr(here, axis)
        if then is not None and now is not None and abs(math.degrees(now - then)) > 0.05:
            raise TemRefused(
                f"{axis} moved from {math.degrees(then):.2f} to {math.degrees(now):.2f} deg since "
                f"{_name(ref.path)} was taken: take a new frame and pick on it. Nothing was moved"
            )


def _name(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _blank_again(what: str) -> Plan[None]:
    """Blank the beam and read it back; fail loudly if it stays open."""
    yield Blank(blanked=True)
    if not bool((yield ReadBlanker())):
        raise TemFailed(f"{what}, and the beam did not blank: blank it now")


def _optical_mode(p: OpticalModeParams, env: CommandEnv) -> Plan[str]:
    """Switch TEM <-> STEM with the valves closed, and blank again if the switch unblanked.

    A mode switch can unblank the beam, so the closed valves are a precondition
    and the blank a step, read back. The FEG register and the HAADF are separate
    steps (the GUI's register load; ``detector``).
    """
    before = yield ReadTem("optical_mode")
    if before == p.mode:
        return f"optical_mode = {before} (already)"
    valves = yield ReadTem("column_valves")
    if valves != VALVES_CLOSED:
        raise TemRefused(
            f"the column valves read {valves!r}: the mode switch unblanks the beam on this "
            "column, so the valves close first (autoacem tem valves close)"
        )
    was_blanked = bool((yield ReadBlanker()))
    yield SetTem("optical_mode", p.mode)
    now = yield ReadTem("optical_mode")
    note = ""
    if was_blanked and not bool((yield ReadBlanker())):
        yield from _blank_again(f"optical_mode = {now}; the switch unblanked the beam")
        note = "; the switch unblanked the beam, blanked again"
    if now != p.mode:
        raise TemFailed(f"asked for {p.mode}; optical_mode reads {now}{note}")
    return f"optical_mode {before} -> {now}{note}"


def _detector(p: DetectorParams, env: CommandEnv) -> Plan[str]:
    want, name = p.state == "in", p.detector
    before = yield ReadDetector(name)
    yield InsertDetector(name, inserted=want)
    now = yield ReadDetector(name)
    if now != (DETECTOR_INSERTED if want else DETECTOR_RETRACTED):
        raise TemFailed(f"asked to {'insert' if want else 'retract'} {name}; it reads {now!r}")
    return f"{name} {before} -> {now}"


#: The detector ``haadf-gain`` writes, as the column names it.
_HAADF = "HAADF"


def _haadf_gain(p: HaadfGainParams, env: CommandEnv) -> Plan[str]:
    """The HAADF gain, read back; the offset is never touched.

    A gain that suits a thin crystal can saturate on a heavy layer such as a Pt cap.
    """
    before = float((yield ReadTem("detector_gain", _HAADF)))
    yield SetTem("detector_gain", p.gain, target=_HAADF)
    now = float((yield ReadTem("detector_gain", _HAADF)))
    return f"HAADF gain {before:g} -> {now:g}"


def _park(p: ParkParams, env: CommandEnv) -> Plan[str]:
    """Rest the paused STEM probe at a place in the field, blanked.

    Blank first if the beam is open (a parked open beam drills a hole), move it,
    read it back. ``(x, y)`` are a saved frame's (column / width, row / height); the
    adapter turns them into the vendor's ``paused_scan_beam_position``.
    """
    note = ""
    if not bool((yield ReadBlanker())):
        yield from _blank_again("the beam was open before the park; nothing was parked")
        note = "; the beam was open, blanked first"
    yield SetTem("paused_probe", (p.x, p.y))
    x, y = (yield ReadTem("paused_probe"))
    fov = float((yield ReadTem("field_of_view")))
    return f"parked at ({x:.3f}, {y:.3f}) of a {fov * 1e9:.0f} nm field, blanked{note}"


def _stem_fov(p: StemFovParams, env: CommandEnv) -> Plan[str]:
    before = float((yield ReadTem("field_of_view")))
    yield SetTem("field_of_view", p.nm * 1e-9)
    now = float((yield ReadTem("field_of_view")))
    took = math.isclose(now, p.nm * 1e-9, rel_tol=1e-3)
    note = "" if took else "; the column did not take it as asked"
    return f"field of view {before * 1e9:.4g} -> {now * 1e9:.4g} nm (asked {p.nm:g} nm){note}"


def _what(name: str) -> Callable[[Any], str]:
    def describe(p: Any) -> str:
        values = " ".join(str(v) for v in p.model_dump().values() if v is not None)
        return f"{name} {values}".strip()

    return describe


def _what_xy(name: str, unit: str = "") -> Callable[[Any], str]:
    def describe(p: Any) -> str:
        fields = p.model_dump()
        parts = [f"{k.split('_')[0]}={v}" for k, v in fields.items() if k != "mechanism"]
        head = f"{name} {fields['mechanism']}" if "mechanism" in fields else name
        return f"{head} {' '.join(parts)}{unit}"

    return describe


def _what_tilt(name: str) -> Callable[[Any], str]:
    return lambda p: f"{name} alpha={p.alpha_deg} beta={p.beta_deg} deg"


_COMMAND_LIST = (
    TemCommand("valves", "open or close the column valves", ValvesParams, _valves, _what("valves")),
    TemCommand("blank", "blank or unblank the beam", BlankParams, _blank, _what("blank")),
    TemCommand(
        "screen", "insert or retract the viewing screen", ScreenParams, _screen, _what("screen")
    ),
    TemCommand(
        "beam-diameter",
        "set the intensity (beam diameter, metres)",
        BeamDiameterParams,
        _beam_diameter,
        _what("beam-diameter"),
        optics=True,
    ),
    TemCommand(
        "focus",
        "step the TEM focus (optics.focusing.tem.defocus), micrometres, or take it --to a "
        "target in steps; in diffraction mode, check its effect on the spots before relying on it",
        FocusParams,
        _focus,
        lambda p: f"focus {p.dz_um:+g} um" if p.to_um is None else f"focus to {p.to_um:+g} um",
        optics=True,
    ),
    TemCommand(
        "spot",
        "set the spot number (beam current)",
        SpotParams,
        _spot,
        _what("spot"),
        optics=True,
    ),
    TemCommand(
        "mag",
        "set the magnification: an exact label, or a number within the current sub-mode",
        MagParams,
        _mag,
        _what("mag"),
        optics=True,
    ),
    TemCommand(
        "lens-mode",
        "leave (HM) or enter (LM) Low Mag",
        LensModeParams,
        _lens_mode,
        _what("lens-mode"),
        optics=True,
    ),
    TemCommand(
        "stage-rel",
        "move the stage relative, micrometres",
        StageRelParams,
        _stage_rel,
        _what_xy("stage-rel", " um"),
    ),
    TemCommand(
        "tilt", "tilt to absolute alpha/beta, degrees", TiltParams, _tilt, _what_tilt("tilt")
    ),
    TemCommand(
        "tilt-comp",
        "tilt, then move the stage by the calibrated walk so the region stays in view",
        TiltParams,
        _tilt_comp,
        _what_tilt("tilt-comp"),
    ),
    TemCommand(
        "beam-shift",
        "step the TEM beam shift (the trackball), micrometres",
        ShiftParams,
        _deflector("beam_shift", "max_beam_shift_step_um", metres=True, digits=2),
        _what_xy("beam-shift", " um"),
        optics=True,
    ),
    TemCommand(
        "image-shift",
        "step the image shift, micrometres: a measurement control, undo it afterwards",
        ShiftParams,
        _deflector("image_shift", "max_image_shift_step_um", metres=True, digits=3),
        _what_xy("image-shift", " um"),
        optics=True,
    ),
    TemCommand(
        "stig-cond",
        "step the condenser stigmator, vendor units",
        VendorStepParams,
        _deflector("condenser_stigmator", "max_stigmator_step", metres=False, digits=4),
        _what_xy("stig-cond"),
        optics=True,
    ),
    TemCommand(
        "stem-focus",
        "STEM only: step the objective defocus (the operator's focus knob), nanometres, or "
        "take it --to a target in steps",
        StemFocusParams,
        _stem_focus,
        lambda p: (
            f"stem-focus {p.dz_nm:+g} nm" if p.to_nm is None else f"stem-focus to {p.to_nm:+g} nm"
        ),
        stem=True,
    ),
    TemCommand(
        "stem-stig",
        "STEM only: step the condenser stigmator (the probe's stigmator), vendor units",
        VendorStepParams,
        _deflector("condenser_stigmator", "max_stem_stigmator_step", metres=False, digits=5),
        _what_xy("stem-stig"),
        stem=True,
    ),
    TemCommand(
        "diff-shift",
        "step the diffraction shift (image tilt), radians, or take it --to a target in steps: "
        "move the pattern, e.g. the 000 under the beam stop",
        DiffShiftParams,
        _diff_shift,
        lambda p: f"diff-shift dx={p.dx} dy={p.dy} rad"
        if p.to is None
        else f"diff-shift to ({p.to[0]:g}, {p.to[1]:g}) rad",
        optics=True,
    ),
    TemCommand(
        "beam-tilt",
        "step the beam tilt, vendor units: restore the saved value after tests",
        VendorStepParams,
        _deflector("beam_tilt", "max_beam_tilt_step", metres=False, digits=5),
        _what_xy("beam-tilt"),
        optics=True,
    ),
    TemCommand(
        "aperture",
        "select an aperture by name and insert it, or 'out' to retract",
        ApertureParams,
        _aperture,
        _what("aperture"),
    ),
    TemCommand(
        "aperture-pos",
        "step the inserted aperture's position (the 'Adjust'), micrometres",
        AperturePosParams,
        _aperture_pos,
        _what_xy("aperture-pos", " um"),
    ),
    TemCommand(
        "projector",
        "switch the projector to diffraction or imaging",
        ProjectorParams,
        _projector,
        _what("projector"),
        optics=True,
    ),
    TemCommand(
        "beamstop",
        "move the beam stop in, half or out",
        BeamStopParams,
        _beamstop,
        _what("beamstop"),
    ),
    TemCommand(
        "camera-length",
        "set the camera length, mm: the nearest preset, diffraction only",
        CameraLengthParams,
        _camera_length,
        _what("camera-length"),
        optics=True,
    ),
    TemCommand(
        "acquire",
        "camera exposures: the image, or the pattern in diffraction (never the Ceta there); "
        "--frames N in one call, after an optional --throwaway S",
        AcquireParams,
        _acquire,
        lambda p: f"acquire {p.camera} {p.exposure_s:g} s"
        + (f" x{p.frames}" if p.frames > 1 else "")
        + (f" bin {p.binning}" if p.binning > 1 else "")
        + (f" after a {p.throwaway_s:g} s throwaway" if p.throwaway_s else "")
        + (" unblanked" if p.unblank else ""),
        optics=True,
        budget=lambda p: (
            p.frames + (1 if p.throwaway_s else 0),
            p.frames * p.exposure_s + p.throwaway_s,
        ),
    ),
    TemCommand(
        "centre-on",
        "move the stage so a pixel picked on a saved image comes to the centre; --look S "
        "takes a frame afterwards",
        CentreOnParams,
        _centre_on,
        lambda p: f"centre-on ({p.u:g}, {p.v:g}) of {_name(p.frame)}"
        + (f", look {p.look_s:g} s" if p.look_s else "")
        + (" unblanked" if p.unblank and p.look_s else ""),
        optics=True,
        budget=lambda p: (1 if p.look_s else 0, p.look_s),
        needs_frame=True,
    ),
    TemCommand(
        "optical-mode",
        "switch the column to TEM or STEM, valves closed; blanks again if the switch unblanked",
        OpticalModeParams,
        _optical_mode,
        _what("optical-mode"),
    ),
    TemCommand(
        "detector",
        "insert or retract one whole STEM detector, e.g. HAADF",
        DetectorParams,
        _detector,
        _what("detector"),
    ),
    TemCommand(
        "haadf-gain",
        "set the HAADF detector's gain (the offset is left alone)",
        HaadfGainParams,
        _haadf_gain,
        lambda p: f"haadf-gain {p.gain:g}",
    ),
    TemCommand(
        "park",
        "STEM only: rest the blanked probe at (x, y) of the field, a saved frame's column/width "
        "and row/height; blanks first if the beam is open",
        ParkParams,
        _park,
        lambda p: f"park ({p.x:g}, {p.y:g})",
        stem=True,
    ),
    TemCommand(
        "stem-fov",
        "STEM only: set the scan's field of view, nanometres",
        StemFovParams,
        _stem_fov,
        lambda p: f"stem-fov {p.nm:g} nm",
        stem=True,
    ),
)

#: The relative diff-shift step, which ``--to`` replaces when a target is given.
_DIFF_SHIFT_STEP = _deflector("image_tilt", "max_image_tilt_step", metres=False, digits=5)

#: Every command, by its CLI name.
COMMANDS: dict[str, TemCommand] = {c.name: c for c in _COMMAND_LIST}


def action_plan(command: TemCommand, params: Any, env: CommandEnv, intent: Intent) -> Plan[Any]:
    """The whole of one action: its intent, the TEM-mode check, the command."""
    yield intent
    if command.optics:
        mode = yield ReadTem("optical_mode")
        if mode != "tem":
            raise TemRefused(
                f"{command.name} is a TEM-mode optics control and the column is in "
                f"{str(mode).upper()}: switch to TEM at the console first"
            )
    if command.stem:
        mode = yield ReadTem("optical_mode")
        if mode != "stem":
            raise TemRefused(
                f"{command.name} is a STEM-mode control and the column is in "
                f"{str(mode).upper()}: switch to STEM at the console first"
            )
    return (yield from command.plan(params, env))


def command_schemas() -> dict[str, dict[str, Any]]:
    """Every command's name, summary and JSON schema — what an MCP layer would reflect."""
    return {
        name: {
            "summary": c.summary,
            "optics": c.optics,
            "stem": c.stem,
            "params": c.params.model_json_schema(),
        }
        for name, c in COMMANDS.items()
    }


__all__ = [
    "COMMANDS",
    "Card",
    "CommandEnv",
    "Outcome",
    "SavedFrame",
    "TemCommand",
    "TemFailed",
    "TemRefused",
    "action_plan",
    "choose_camera_length",
    "choose_magnification",
    "command_schemas",
]
