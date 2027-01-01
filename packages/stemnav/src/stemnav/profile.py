"""A column's numbers, in one TOML file: everything a run needs that is not the method.

Each number carries its source in the file. No number has a default here: a key that is missing is refused, as
is one this code does not know, so a misspelt cap cannot pass as no cap. The policy of a shipped profile is
off; a site turns it on with a second, local file (``load(..., policy=...)``), so that a profile in a repository
cannot drive a column by itself. ``[open]`` lists what nobody has said; a column run that would depend on one is
refused until the local file names it in ``policy.confirmed``.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import Any

from .errors import StemnavError
from .geometry import CONVENTION
from .stagemap import MapRules, StageMap


class ProfileError(StemnavError):
    """A profile that cannot be used as written."""


@dataclass(frozen=True)
class FrameSettings:
    px: int
    dwell_s: float
    detector: str
    #: ``geometry.structure`` below this: no beam on the specimen, or vacuum.
    min_structure: float
    saturated_counts: float
    #: Above this share of saturated pixels a frame is not registered.
    max_saturated: float
    #: Keep each frame of a column run beside its record, as .npy.
    keep: bool


@dataclass(frozen=True)
class RegisterSettings:
    #: The edge map's scale on the specimen, nm; never under 2 px.
    lowpass_nm: float
    min_quality: float
    max_ambiguity: float
    #: Shifts are read up to this share of the field each way.
    reach: float


@dataclass(frozen=True)
class FieldSettings:
    min_nm: float
    max_nm: float
    #: How close a written field must read back, as a fraction.
    tolerance: float


@dataclass(frozen=True)
class StaleSettings:
    """When a reference no longer points at what it marked."""

    tilt_deg: float
    rotation_deg: float
    field: float
    #: The stage this far from the reference's place, as a share of its field: it is out of view.
    max_away: float


@dataclass(frozen=True)
class GotoSettings:
    tol_nm: float
    rounds: int
    settle_s: float
    max_move_um: float
    worse_factor: float
    worse_margin_nm: float
    #: The cosine between the move the map predicted and the one the frames saw: below it, the map is wrong.
    min_agreement: float
    #: A prediction smaller than this is not judged by its direction.
    check_above_nm: float
    #: A target this close to the reference's edge, as a share of its field, is refused.
    edge_margin: float


@dataclass(frozen=True)
class MoveSettings:
    #: Every axis that moves ends with a +approach leg, so the backlash is taken up the same way each time.
    approach_um: float
    #: No leg shorter than this: the stage loses shorter steps.
    min_leg_um: float
    #: The stage's read-back must show the move sent, to within this.
    landing_tolerance_um: float
    #: Before its first frame, a run moves x and y by -approach and back, so the play is taken up upward before
    #: anything is measured. Without it the first move carries the unknown history: up to one backlash.
    preload: bool


@dataclass(frozen=True)
class CalibrateSettings:
    step_fraction: float
    min_step_um: float
    max_step_fraction: float
    min_shift_px: float
    #: How far the out and back estimates of a column may differ, as a share of the shift.
    max_disagreement: float
    #: How far a frame after the move back may sit from the one before the move out.
    max_return_nm: float


@dataclass(frozen=True)
class MapSettings:
    matrix: tuple[tuple[float, float], tuple[float, float]]
    scan_rotation_deg: float
    field_nm: float
    convention: str
    tilt_deg: tuple[float, float]
    measured: str
    source: str
    rotate: bool
    rotation_sense: int
    handedness: int
    max_field_ratio: float
    tilt_note_deg: float
    scale_range: tuple[float, float]
    max_skew_deg: float

    def rules(self) -> MapRules:
        return MapRules(
            rotate=self.rotate,
            rotation_sense=self.rotation_sense,
            handedness=self.handedness,
            max_field_ratio=self.max_field_ratio,
            tilt_note_deg=self.tilt_note_deg,
            scale_range=self.scale_range,
            max_skew_deg=self.max_skew_deg,
        )

    def stage_map(self) -> StageMap:
        return StageMap(
            matrix=self.matrix,
            scan_rotation_rad=math.radians(self.scan_rotation_deg),
            field_nm=self.field_nm,
            convention=self.convention,
            measured_at=self.measured,
            source=f"profile: {self.source}",
            tilt_deg=self.tilt_deg,
        )


@dataclass(frozen=True)
class Dose:
    """Enough to book a frame's dose on its field. Unknown until a site states the day's current."""

    current_pa: float | None = None


@dataclass(frozen=True)
class Limits:
    #: Alpha's bound, deg: the holder's rating, enforced whatever the column reads.
    alpha_deg: float


@dataclass(frozen=True)
class Policy:
    """What the tool may do to a column. Off until a local file turns it on."""

    frames: str = "off"
    moves: str = "off"
    #: The ``[open]`` items a person has answered.
    confirmed: tuple[str, ...] = ()
    host: str = ""
    port: int = 7521
    #: A site's E-stop flag: while this file exists, nothing is sent.
    stop_file: str = ""
    call_timeout_s: float = 20.0
    #: A ceiling on one run's frames.
    max_frames: int = 20

    def __post_init__(self) -> None:
        for name in ("frames", "moves"):
            if getattr(self, name) not in ("off", "on"):
                raise ProfileError(f"policy.{name} is on or off, not {getattr(self, name)!r}")
        if not (math.isfinite(self.call_timeout_s) and self.call_timeout_s > 0.0):
            raise ProfileError("policy.call_timeout_s is positive")
        if self.max_frames < 1:
            raise ProfileError("policy.max_frames is at least 1")


@dataclass(frozen=True)
class Profile:
    """One column's numbers."""

    name: str
    source: str
    frame: FrameSettings
    register: RegisterSettings
    fov: FieldSettings
    stale: StaleSettings
    goto: GotoSettings
    moves: MoveSettings
    calibrate: CalibrateSettings
    map: MapSettings
    limits: Limits
    dose: Dose = Dose()
    policy: Policy = Policy()
    open: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.policy.confirmed) - set(self.open)
        if unknown:
            raise ProfileError(f"policy.confirmed names what is not open: {', '.join(sorted(unknown))}")
        for section in (self.frame, self.register, self.fov, self.stale, self.goto,
                        self.calibrate, self.limits):
            for f in fields(section):
                value = getattr(section, f.name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if not (math.isfinite(value) and value > 0):
                    raise ProfileError(f"{f.name} is a positive number, not {value!r}")
        if self.moves.approach_um < 0.0 or self.moves.min_leg_um < 0.0:
            raise ProfileError("moves.approach_um and moves.min_leg_um are not negative")
        if not self.moves.landing_tolerance_um > 0.0:
            raise ProfileError("moves.landing_tolerance_um is positive")
        if self.moves.approach_um and self.moves.approach_um < self.moves.min_leg_um:
            raise ProfileError("moves.approach_um is at least moves.min_leg_um, or 0 for no approach")
        if self.map.rotation_sense not in (1, -1) or self.map.handedness not in (1, -1):
            raise ProfileError("map.rotation_sense and map.handedness are 1 or -1")
        if self.map.convention != CONVENTION:
            raise ProfileError(f"map.convention is {CONVENTION!r}: the only one this package reads")
        if not 0.0 < self.goto.edge_margin < 0.5 or not 0.0 < self.register.reach < 1.0:
            raise ProfileError("goto.edge_margin is under 0.5 and register.reach under 1")
        if self.fov.min_nm >= self.fov.max_nm:
            raise ProfileError("fov.min_nm is under fov.max_nm")

    def unconfirmed(self, *, moves: bool) -> list[str]:
        """What is open and not answered. ``stage_`` items matter only to a command that moves the stage."""
        items = set(self.open) - set(self.policy.confirmed)
        return sorted(k for k in items if moves or not k.startswith("stage_"))

    def to_dict(self) -> dict[str, Any]:
        """The whole profile, for a run's record. The host stays out of it."""
        out = asdict(self)
        out["open"] = dict(self.open)
        out["policy"].pop("host", None)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, name: str = "") -> Profile:
        sections = {
            "frame": FrameSettings,
            "register": RegisterSettings,
            "fov": FieldSettings,
            "stale": StaleSettings,
            "goto": GotoSettings,
            "moves": MoveSettings,
            "calibrate": CalibrateSettings,
            "map": MapSettings,
            "limits": Limits,
        }
        unknown = set(data) - set(sections) - {"profile", "policy", "open", "dose"}
        if unknown:
            raise ProfileError(f"unknown profile section: {', '.join(sorted(unknown))}")
        head = dict(data.get("profile", {}))
        title, source = str(head.pop("name", name)), str(head.pop("source", ""))
        if head:
            raise ProfileError(f"unknown [profile] key: {', '.join(sorted(head))}")
        built = {key: _build(kind, data.get(key, {}), key) for key, kind in sections.items()}
        return cls(
            name=title,
            source=source,
            dose=_build(Dose, data.get("dose", {}), "dose"),
            policy=_build(Policy, data.get("policy", {}), "policy"),
            open={str(k): str(v) for k, v in data.get("open", {}).items()},
            **built,
        )

    @classmethod
    def load(cls, source: str | Path, *, policy: str | Path | None = None) -> Profile:
        """A profile by path or by the name of a shipped one, with a local policy over it."""
        path = _resolve(source)
        data = _read(path)
        if policy is not None:
            local = _read(Path(policy))
            unknown = set(local) - {"policy", "dose"}
            if unknown:
                raise ProfileError(f"a policy file holds [policy] and [dose], not {sorted(unknown)}")
            data = {
                **data,
                "policy": {**data.get("policy", {}), **local.get("policy", {})},
                "dose": {**data.get("dose", {}), **local.get("dose", {})},
            }
        return cls.from_dict(data, name=path.stem)


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProfileError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"{path} is not TOML: {exc}") from exc


def _resolve(source: str | Path) -> Path:
    path = Path(source)
    if path.exists():
        return path
    shipped = resources.files("stemnav") / "profiles" / f"{source}.toml"
    if shipped.is_file():
        return Path(str(shipped))
    raise ProfileError(f"no profile at {source} and none shipped by that name")


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def _build(kind: Any, table: Mapping[str, Any], label: str) -> Any:
    if not isinstance(table, Mapping):
        raise ProfileError(f"[{label}] is a table")
    allowed = {f.name: f for f in fields(kind)}
    unknown = set(table) - set(allowed)
    if unknown:
        raise ProfileError(f"unknown [{label}] key: {', '.join(sorted(unknown))}")
    needed = [n for n, f in allowed.items() if f.default is f.default_factory and n not in table]
    if needed:
        raise ProfileError(f"[{label}] needs {', '.join(needed)}")
    try:
        return kind(**{k: _tuples(v) for k, v in table.items()})
    except TypeError as exc:
        raise ProfileError(f"[{label}]: {exc}") from exc


__all__ = [
    "CalibrateSettings",
    "Dose",
    "FieldSettings",
    "FrameSettings",
    "GotoSettings",
    "Limits",
    "MapSettings",
    "MoveSettings",
    "Policy",
    "Profile",
    "ProfileError",
    "RegisterSettings",
    "StaleSettings",
]
