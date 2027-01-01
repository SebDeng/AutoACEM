"""Each step's result as data.

A step prints its human lines, and then its result as one JSON line, last. A caller reads
fields (``status``, ``look.png``), not strings.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "stop", "refused", "failed"]


class StepResult(BaseModel):
    """What every step returns: its name, how it ended, why, and the lines it printed."""

    model_config = ConfigDict(extra="forbid")

    step: str
    status: Status = "ok"
    reason: str = ""
    lines: list[str] = Field(default_factory=list)
    #: For a failure: ``"no"`` when nothing reached the column, ``"maybe"`` when a write may
    #: have run before it failed, as ``autoacem tem`` reports it.
    column_changed: str | None = None


class NewResult(StepResult):
    number: int
    record: str
    phase: str


class PhaseResult(StepResult):
    phase: str
    previous: str | None = None


class LookResult(StepResult):
    """One FluCam look: the PNG to read, the counts, and the scale for Centre-LM."""

    png: str = ""
    npy: str = ""
    size_px: tuple[int, int] | None = None
    nm_per_px: float | None = None


class ResetResult(StepResult):
    gun: str = ""
    advised: Any = None
    stage_um: tuple[float, float, float] | None = None
    moves: int = 0


class FlashResult(StepResult):
    ran: bool = False
    gun: str = ""
    advised: Any = None


class StartResult(StepResult):
    t0: str = ""
    t0_at: str = ""
    valves_open: str = ""
    dialogs: str = ""
    look: LookResult | None = None


class CentreResult(StepResult):
    u: float
    v: float
    moves: int = 0
    moved_um: tuple[float, float] = (0.0, 0.0)


class MagResult(StepResult):
    mag: str
    beam_m: float | None = None
    look: LookResult | None = None


class LamellaResult(StepResult):
    x_um: float | None = None
    y_um: float | None = None
    note: str = ""


class StemResult(StepResult):
    dialogs: str = ""
    gain: float | None = None


class ParkResult(StepResult):
    x: float
    y: float


class CloseResult(StepResult):
    valves: str | None = None
    vacuum: str | None = None
    blanked: bool | None = None


# -- the steps that call a standalone tool ------------------------------------------------------


class ToolStepResult(StepResult):
    """A step that called a standalone tool: the tool's own status and its run record."""

    tool_status: str | None = None
    record: str | None = None


class FrameResult(ToolStepResult):
    """A STEM reference: the PNG to read and the .npy to pass to ``goto``."""

    reference: str | None = None
    png: str | None = None
    px: tuple[int, int] | None = None
    nm_per_px: float | None = None
    field_nm: float | None = None
    structure: float | None = None
    scan_rotation_deg: float | None = None


class GotoResult(ToolStepResult):
    reference: str
    px: tuple[float, float] | None = None
    nm: tuple[float, float] | None = None
    arrived: bool | None = None


class FocusResult(ToolStepResult):
    """Near focus on the Pt, and the probe current read before it."""

    start: str
    probe_pa: float | None = None
    near: bool | None = None
    objective_nm: float | None = None
    z_um: float | None = None
    rulers_nm: float | None = None
    frames: int | None = None


class TuneResult(ToolStepResult):
    """The C1A1 gate, then the full tune with its check, or the gate's refusal."""

    gate_fwhm_px: float | None = None
    #: The gate refused: the probe was outside its window, and no tune ran.
    gated: bool = False
    #: The tune ended on "goal reached".
    goal: bool = False
    #: It stopped because the terms it never writes (S3, B4) alone miss the goal.
    never_writes: bool = False
    standards: int | None = None
    writes: int | None = None
    minutes: float | None = None
    check_pm: float | None = None
    run: str | None = None
    rounds: list[dict[str, Any]] = Field(default_factory=list)
    exposure_restored: bool = True


class ReloadResult(StepResult):
    alignment: str
    focus: FocusResult | None = None


class LadderResult(StepResult):
    tries: list[str] = Field(default_factory=list)
    #: Two tunes and two reloads missed: a person is needed.
    person: bool = False


class TiltResult(ToolStepResult):
    """zonewalk's tilt: where it left the stage, and where the look spot is."""

    zone_at_deg: Any = None
    remaining_deg: float | None = None
    alpha_deg: float | None = None
    beta_deg: float | None = None
    z_um: float | None = None
    #: The look spot, nm from the field's centre: what ``place-field`` takes.
    look_spot_nm: tuple[float, float] | None = None
    last_look: str | None = None


class LookHereResult(ToolStepResult):
    x: float
    y: float
    look: dict[str, Any] = Field(default_factory=dict)


class PlaceResult(ToolStepResult):
    look_spot_nm: tuple[float, float]
    target_nm: tuple[float, float]
    reference: str | None = None
    arrived: bool | None = None


# -- the image chain and the height -------------------------------------------------------------


class ImageResult(StepResult):
    """The stack and the judge's verdict on it; ``png`` is the aligned mean to look at."""

    out: str | None = None
    png: str | None = None
    found: bool = False
    believed: bool | None = None
    defocus_nm: float | None = None
    passed: bool | None = None
    judge: dict[str, Any] | None = None
    seconds: float | None = None
    stack_done: str | None = None


class PairResult(BaseModel):
    """One alpha +-A pair: the patch's shift between the two frames, and what it gives."""

    model_config = ConfigDict(extra="forbid")

    label: str
    alpha_deg: float
    z_um: float
    shift_px: tuple[float, float]
    shift_um: tuple[float, float]
    score: float
    um_per_px: float
    abs_dz_um: float
    frames: tuple[str, str]
    blanked: bool | None = None
    um_of_shift_per_um_z: float | None = None
    expected_per_um_z: float | None = None
    eucentric_z_um: float | None = None
    move_z_um: float | None = None


class HeightResult(StepResult):
    pairs: list[PairResult] = Field(default_factory=list)
    z_um: float | None = None
    abs_dz_um: float | None = None
    slope: float | None = None


__all__ = [
    "CentreResult",
    "CloseResult",
    "FlashResult",
    "FocusResult",
    "FrameResult",
    "GotoResult",
    "HeightResult",
    "ImageResult",
    "LadderResult",
    "LamellaResult",
    "LookHereResult",
    "LookResult",
    "MagResult",
    "NewResult",
    "PairResult",
    "ParkResult",
    "PhaseResult",
    "PlaceResult",
    "ReloadResult",
    "ResetResult",
    "StartResult",
    "StemResult",
    "StepResult",
    "TiltResult",
    "ToolStepResult",
    "TuneResult",
]
