"""A column's numbers, in one TOML file: everything a run needs to know that is not the method.

The policy in a shipped profile is off, and it leaves out what nobody has confirmed. A site turns it on
and fills it in with a second, local file (``load(..., policy="local.toml")``), so a profile in a
repository cannot drive a column by itself. Unknown keys are refused: a misspelt limit must not pass as
no limit. A limit that is absent stays absent: a column run is refused until someone has stated it.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from importlib import resources
from pathlib import Path
from typing import Any

from .errors import StemfocusError
from .rulers import RingCalibration


class ProfileError(StemfocusError):
    """A profile that cannot be used as written."""


@dataclass(frozen=True)
class Frame:
    """How every frame is taken."""

    size_px: int
    dwell_s: float
    detector: str
    saturated_counts: float
    #: Above this share of saturated pixels the rings cannot be read, so the run ends.
    max_saturated: float
    #: Keep each frame beside the record, as .npy.
    keep: bool = True


@dataclass(frozen=True)
class PairStage:
    """One ring stage: a field, a step along the axis, and the calibration of that axis."""

    field_m: float
    step_m: float
    slope: float
    intercept_m: float
    core_m: float
    span_m: float
    resolution_m: float
    band_m: tuple[float, float]
    texture_band_m: tuple[float, float]
    texture_threshold: float
    texture_radius_m: float

    def __post_init__(self) -> None:
        if not self.step_m > 0.0:
            raise ProfileError("a stage's step goes upward: it is positive")
        if self.texture_radius_m <= self.step_m / 2.0:
            raise ProfileError(
                f"texture_radius_m {self.texture_radius_m:g} must exceed half the step "
                f"{self.step_m:g}, or the far tie survives the prior"
            )

    @property
    def calibration(self) -> RingCalibration:
        return RingCalibration(self.slope, self.intercept_m, self.core_m)


@dataclass(frozen=True)
class ZMoves:
    """How the stage Z moves. Its read-back is the drive's: the same height reads apart up and down."""

    approach_m: float
    settle_s: float
    landing_tolerance_m: float


@dataclass(frozen=True)
class Sweep:
    """The objective sweep that ends a run: the second opinion, which uses no calibration."""

    field_m: float
    step_m: float
    half_steps: int
    extra_frames: int
    min_contrast: float
    min_texture: float
    texture_band_m: tuple[float, float]
    #: Pairs before the height is called lost: each is judged by the frame it lands on.
    max_pairs: int = 2

    def __post_init__(self) -> None:
        if self.max_pairs < 1:
            raise ProfileError(f"sweep.max_pairs is at least 1, not {self.max_pairs}")
        if self.half_steps < 1:
            raise ProfileError(f"sweep.half_steps is at least 1, not {self.half_steps}")


@dataclass(frozen=True)
class Walk:
    """The Z walk: what a run falls back on when the rings could not place the height."""

    field_m: float
    step_m: float
    min_contrast: float


@dataclass(frozen=True)
class Dose:
    """Enough to book a frame's dose on its field."""

    current_pa: float | None = None


@dataclass(frozen=True)
class Policy:
    """What the tool may do to the column. Off until a site turns it on."""

    drive: str = "off"
    host: str | None = None
    port: int = 7521
    #: The displayed objective never leaves +- this.
    objective_limit_m: float | None = None
    #: Z never leaves +- this around where the run started. Unknown until stated.
    z_window_m: float | None = None
    #: A run's whole dose, on the smallest field it uses. Unknown until stated.
    max_run_dose_e_per_a2: float | None = None
    max_frames: int = 60
    #: A site's E-stop flag: while this file exists, nothing runs.
    stop_file: str | None = None
    call_timeout_s: float = 20.0

    def __post_init__(self) -> None:
        if self.drive not in ("off", "on"):
            raise ProfileError(f"policy.drive is off or on, not {self.drive!r}")
        for name in ("objective_limit_m", "z_window_m", "max_run_dose_e_per_a2", "call_timeout_s"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ProfileError(f"policy.{name} is positive, not {value!r}")
        if self.max_frames < 1:
            raise ProfileError(f"policy.max_frames is at least 1, not {self.max_frames}")


@dataclass(frozen=True)
class Profile:
    """One column's numbers."""

    name: str
    source: str
    frame: Frame
    coarse: PairStage
    medium: PairStage
    fine: PairStage
    z: ZMoves
    sweep: Sweep
    walk: Walk
    #: The field left set at the end: where the next tool works.
    end_field_m: float
    #: How close a written objective or field must read back, as a fraction for the field.
    objective_tolerance_m: float
    field_tolerance: float
    dose: Dose = Dose()
    policy: Policy = Policy()

    def to_dict(self) -> dict[str, Any]:
        """The whole profile, for a run's record: what rules this run was made under."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, name: str = "") -> Profile:
        known = {
            "profile", "frame", "coarse", "medium", "fine", "z", "sweep", "walk", "end", "dose",
            "tolerance", "policy",
        }
        unknown = set(data) - known
        if unknown:
            raise ProfileError(f"unknown profile section: {', '.join(sorted(unknown))}")
        head = dict(data.get("profile", {}))
        title = str(head.pop("name", name))
        source = str(head.pop("source", ""))
        if head:
            raise ProfileError(f"unknown [profile] key: {', '.join(sorted(head))}")
        end = _section(data, "end")
        tolerance = _section(data, "tolerance")
        if set(end) != {"field_m"}:
            raise ProfileError("[end] holds field_m, and only that")
        if set(tolerance) != {"objective_m", "field"}:
            raise ProfileError("[tolerance] holds objective_m and field, and only those")
        pair = ("band_m", "texture_band_m")
        return cls(
            name=title,
            source=source,
            frame=_build(Frame, data, "frame"),
            coarse=_build(PairStage, data, "coarse", tuples=pair),
            medium=_build(PairStage, data, "medium", tuples=pair),
            fine=_build(PairStage, data, "fine", tuples=pair),
            z=_build(ZMoves, data, "z"),
            sweep=_build(Sweep, data, "sweep", tuples=("texture_band_m",)),
            walk=_build(Walk, data, "walk"),
            end_field_m=float(end["field_m"]),
            objective_tolerance_m=float(tolerance["objective_m"]),
            field_tolerance=float(tolerance["field"]),
            dose=_build(Dose, data, "dose"),
            policy=_build(Policy, data, "policy"),
        )

    @classmethod
    def load(cls, source: str | Path, *, policy: str | Path | None = None) -> Profile:
        """A profile by path or by the name of a shipped one, with a local policy over it."""
        path = _resolve(source)
        data = _read_toml(path)
        if policy is not None:
            local = _read_toml(Path(policy))
            unknown = set(local) - {"policy", "dose"}
            if unknown:
                raise ProfileError(f"a policy file holds [policy] and [dose], not {sorted(unknown)}")
            data = {
                **data,
                "policy": {**data.get("policy", {}), **local.get("policy", {})},
                "dose": {**data.get("dose", {}), **local.get("dose", {})},
            }
        return cls.from_dict(data, name=path.stem)


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ProfileError(f"cannot read {path}: {exc}") from exc


def _resolve(source: str | Path) -> Path:
    path = Path(source)
    if path.exists():
        return path
    shipped = resources.files("stemfocus") / "profiles" / f"{source}.toml"
    if shipped.is_file():
        return Path(str(shipped))
    raise ProfileError(f"no profile at {source} and none shipped by that name")


def _section(data: Mapping[str, Any], label: str) -> dict[str, Any]:
    table = data.get(label, {})
    if not isinstance(table, Mapping):
        raise ProfileError(f"[{label}] is a table")
    return dict(table)


def _build(kind: Any, data: Mapping[str, Any], label: str, tuples: tuple[str, ...] = ()) -> Any:
    table = _section(data, label)
    allowed = {f.name for f in fields(kind)}
    unknown = set(table) - allowed
    if unknown:
        raise ProfileError(f"unknown [{label}] key: {', '.join(sorted(unknown))}")
    values = {k: tuple(v) if k in tuples else v for k, v in table.items()}
    try:
        return kind(**values)
    except TypeError as exc:
        raise ProfileError(f"[{label}]: {exc}") from exc


__all__ = [
    "Dose",
    "Frame",
    "PairStage",
    "Policy",
    "Profile",
    "ProfileError",
    "Sweep",
    "Walk",
    "ZMoves",
]
