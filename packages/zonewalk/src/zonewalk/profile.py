"""A column's numbers, in one file: everything a walk needs to know that is not the method.

A profile is a TOML file, each number with its source beside it. Nothing about a particular column lives
in the code, and no number has a default here: a key that is missing is refused, as is one nobody knows.
A misspelt cap must not pass as no cap.

The policy in a shipped profile is off. A site turns it on with a second, local file, so that a profile
in a repository cannot drive a column by itself. The profile's ``[open]`` table lists what nobody has
said; the column refuses until the local file names each of those in ``confirmed``. An item whose name
begins ``stage_`` is asked only of a command that moves the stage, ``tilt_`` only of one that tilts, and
``flucam_`` only of one that looks through the FluCam.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import Any

from .errors import ZonewalkError


class ProfileError(ZonewalkError):
    """A profile that cannot be used as written."""


@dataclass(frozen=True)
class Camera:
    alpha_mrad: float
    alpha_tolerance: float
    fan_min: float
    on_zone_s90: float
    bands_min: float


@dataclass(frozen=True)
class LookSettings:
    settle_s: float
    open_s: float
    max_open_s: float
    footprint_nm: float


@dataclass(frozen=True)
class WalkSettings:
    field_nm: float
    field_tolerance: float
    test_step_nm: float
    fraction: float
    max_step_nm: float
    reach_nm: float
    tol_mrad: float
    near_mrad: float
    rounds: int
    park_margin: float


@dataclass(frozen=True)
class ScanSettings:
    step_nm: float
    passes: int


@dataclass(frozen=True)
class FrameSettings:
    px: int
    dwell_s: float
    min_quality: float
    min_structure: float


@dataclass(frozen=True)
class CentreSettings:
    tol_nm: float
    rounds: int
    settle_s: float
    max_move_um: float
    verify_offset_nm: float
    verify_s90: float
    stage_map: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class Limits:
    #: Alpha's bound, deg: the holder's rating, enforced whatever the column reads.
    alpha_deg: float


@dataclass(frozen=True)
class FluCamSettings:
    """The raw FluCam look, read by ``pole.read_look``: HAADF out, the screen in, the probe parked."""

    exposure_s: float
    #: Pixels of the 1024 px preset the star moves per degree of stage tilt: a scale for reports, and for the
    #: first decision before a tilt map is measured.
    px_per_deg: float
    min_bands: int
    min_support: float
    #: Waited after the detector's read-back says it has moved.
    haadf_settle_s: float
    #: How long a retract or an insert may take to read back.
    haadf_wait_s: float


@dataclass(frozen=True)
class TiltSettings:
    """The tilt to the zone: a look, a step by the tilt map, Z and the field found again, a look."""

    tol_deg: float
    test_step_deg: float
    max_step_deg: float
    fraction: float
    rounds: int
    settle_s: float
    #: A tilt that reads back further than this from where it was sent is a failure.
    readback_deg: float
    #: The map a run starts from when none is stored for the place: the pole's motion, frame px, per degree
    #: of alpha and of beta. No test tilts, then: each step corrects it.
    map_alpha_px_per_deg: tuple[float, float]
    map_beta_px_per_deg: tuple[float, float]
    #: A first step whose pole lands further than this share of its predicted move from the prediction: the map
    #: is measured afresh, by a test tilt of each axis.
    map_misbehave: float
    #: A stored tilt map is used again if it is this fresh and this near.
    map_max_age_h: float
    map_reuse_um: float
    #: A measured column further than this factor from ``px_per_deg``, or columns nearer than this angle, is
    #: refused.
    map_ratio: float
    map_min_angle_deg: float
    #: Stage x of beta's axis, signed. A specimen x um from it rises by -x tan(beta): where the Z scan is centred
    #: after a beta step.
    beta_axis_x_um: float
    #: A Z scan runs once the height the beta steps since the last one predict reaches this: a height, not an
    #: angle, since 0.1 deg is 0.47 um at 272 um from the axis and 1.06 um at 606 um (AutoACEM DESIGN §3.35).
    z_min_height_um: float
    #: One scan of overview frames about the predicted height, each Z approached from below; extended past an
    #: end at most ``z_scan_extend`` times when the sharpest frame is there.
    z_scan_half_um: float
    z_scan_step_um: float
    z_scan_extend: int
    z_backlash_um: float
    #: The sharpest frame of a Z scan must beat the scan's least sharp by this factor.
    z_peak_min: float
    z_settle_s: float
    #: The stage brings the field back within this; the park makes up the rest.
    register_tol_nm: float
    register_rounds: int
    #: Each look lands this far from the last, about where the probe was parked: no spot is looked at twice.
    look_spacing_nm: float


@dataclass(frozen=True)
class Velox:
    window: str
    width_px: int
    panel: tuple[float, float, float, float]
    bar_inv_nm: float
    lambda_nm: float


@dataclass(frozen=True)
class DoseSettings:
    same_place_nm: float
    same_stage_um: float
    same_tilt_deg: float


@dataclass(frozen=True)
class Policy:
    """What the tool may do. Off until a local file turns it on."""

    looks: str = "off"
    parks: str = "off"
    stage_moves: str = "off"
    #: Stage tilt and Z, for the tilt to the zone: off unless a local file turns it on.
    tilts: str = "off"
    #: The camera ``look`` reads: ``smartcam`` (Velox's panel, by ``kikuchi``) or ``flucam`` (raw, by ``pole``).
    camera: str = "smartcam"
    #: The ``[open]`` items a person has answered.
    confirmed: tuple[str, ...] = ()
    #: The microscope's address: only ever in a local file.
    host: str = ""
    port: int = 7521
    #: The folder holding the site's own screenshot helper, a module named ``mcp_http``: see ``backends/column.py``.
    screenshot_helper: str = ""
    #: A site's E-stop flag: while this file exists, nothing is sent.
    stop_file: str = ""

    def __post_init__(self) -> None:
        for name in ("looks", "parks", "stage_moves", "tilts"):
            value = getattr(self, name)
            if value not in ("off", "on"):
                raise ProfileError(f"policy.{name} is on or off, not {value!r}")
        if self.camera not in ("smartcam", "flucam"):
            raise ProfileError(f"policy.camera is smartcam or flucam, not {self.camera!r}")


@dataclass(frozen=True)
class Profile:
    """One column's numbers."""

    name: str
    source: str
    camera: Camera
    look: LookSettings
    walk: WalkSettings
    scan: ScanSettings
    frame: FrameSettings
    centre: CentreSettings
    velox: Velox
    dose: DoseSettings
    flucam: FluCamSettings
    tilt: TiltSettings
    limits: Limits
    policy: Policy = Policy()
    open: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.policy.confirmed) - set(self.open)
        if unknown:
            raise ProfileError(f"policy.confirmed names what is not open: {', '.join(sorted(unknown))}")
        positive = (self.camera, self.look, self.walk, self.scan, self.frame, self.limits, self.flucam, self.tilt)
        for section in positive:
            for f in fields(section):
                value = getattr(section, f.name)
                if section is self.tilt and f.name.startswith("map_") and f.name.endswith("_px_per_deg"):
                    if not (len(value) == 2 and all(math.isfinite(v) for v in value) and math.hypot(*value) > 0):
                        raise ProfileError(f"tilt.{f.name} is two finite numbers, not {value!r}")
                    continue
                signed = section is self.tilt and f.name == "beta_axis_x_um"  # a stage position
                if not (isinstance(value, (int, float)) and math.isfinite(value) and (signed or value > 0)):
                    raise ProfileError(f"{f.name} is a positive number, not {value!r}")
        for name in ("tol_nm", "rounds", "settle_s", "max_move_um"):
            if not getattr(self.centre, name) > 0:
                raise ProfileError(f"centre.{name} is positive")
        t = self.tilt
        if t.fraction > 1.0:
            raise ProfileError("tilt.fraction is at most 1: a step past the solution overshoots")
        if not t.tol_deg < t.test_step_deg <= t.max_step_deg:
            raise ProfileError("tilt: tol_deg < test_step_deg <= max_step_deg")
        if not t.z_scan_step_um <= t.z_scan_half_um:
            raise ProfileError("tilt: z_scan_step_um <= z_scan_half_um")

    def unconfirmed(self, *, stage_moves: bool = True, tilts: bool = True, flucam: bool = True) -> list[str]:
        """What is open and not answered. ``stage_`` items matter only to a command that moves the stage,
        ``tilt_`` only to one that tilts, ``flucam_`` only to one that looks through the FluCam."""
        items = set(self.open) - set(self.policy.confirmed)
        needed = (("stage_", stage_moves), ("tilt_", tilts), ("flucam_", flucam))
        skip = tuple(prefix for prefix, wanted in needed if not wanted)
        return sorted(k for k in items if not (skip and k.startswith(skip)))

    def to_dict(self) -> dict[str, Any]:
        """The whole profile, for a run's record: what rules this run was made under."""
        out = asdict(self)
        out["open"] = dict(self.open)
        out["policy"].pop("host", None)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, name: str = "") -> Profile:
        sections = {
            "camera": Camera,
            "look": LookSettings,
            "walk": WalkSettings,
            "scan": ScanSettings,
            "frame": FrameSettings,
            "centre": CentreSettings,
            "limits": Limits,
            "velox": Velox,
            "dose": DoseSettings,
            "flucam": FluCamSettings,
            "tilt": TiltSettings,
        }
        unknown = set(data) - set(sections) - {"profile", "policy", "open"}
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
            policy=_build(Policy, data.get("policy", {}), "policy"),
            open={str(k): str(v) for k, v in data.get("open", {}).items()},
            **built,
        )

    @classmethod
    def load(cls, source: str | Path, *, policy: str | Path | None = None) -> Profile:
        """A profile by path or by the name of a shipped one, with a local policy over it."""
        path = _resolve(source)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if policy is not None:
            try:
                local = tomllib.loads(Path(policy).read_text(encoding="utf-8"))
            except OSError as exc:
                raise ProfileError(f"no policy file at {policy}") from exc
            unknown = set(local) - {"policy"}
            if unknown:
                raise ProfileError(f"a policy file holds [policy] only, not {sorted(unknown)}")
            data = {**data, "policy": {**data.get("policy", {}), **local.get("policy", {})}}
        return cls.from_dict(data, name=path.stem)


def _resolve(source: str | Path) -> Path:
    path = Path(source)
    if path.exists():
        return path
    shipped = resources.files("zonewalk") / "profiles" / f"{source}.toml"
    if shipped.is_file():
        return Path(str(shipped))
    raise ProfileError(f"no profile at {source} and none shipped by that name")


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def _build(kind: Any, table: Mapping[str, Any], label: str) -> Any:
    allowed = {f.name: f for f in fields(kind)}
    unknown = set(table) - set(allowed)
    if unknown:
        raise ProfileError(f"unknown [{label}] key: {', '.join(sorted(unknown))}")
    needed = [
        n
        for n, f in allowed.items()
        if f.default is f.default_factory and n not in table  # no default: the file must say
    ]
    if needed:
        raise ProfileError(f"[{label}] needs {', '.join(needed)}")
    return kind(**{k: _tuples(v) for k, v in table.items()})


__all__ = [
    "Camera",
    "CentreSettings",
    "DoseSettings",
    "FluCamSettings",
    "FrameSettings",
    "Limits",
    "LookSettings",
    "Policy",
    "Profile",
    "ProfileError",
    "ScanSettings",
    "TiltSettings",
    "Velox",
    "WalkSettings",
]
