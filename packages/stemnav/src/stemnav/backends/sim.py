"""A simulated column: a lamella under a scanned probe, a stage with backlash, so that the whole tool runs with no
hardware.

What it is built from: the measured stage map (``profiles/acem_spectra_ultra_300kv.toml``, turned to scan
rotation 0), the 0.39 um backlash fitted with it, the short moves that land at about 40 % (zonewalk),
a drift, a frame that opens the beam and leaves it open. The specimen is random texture, blobs, a bright band
and an edge with vacuum past it, all fixed to the specimen, so a stage move moves all of it.

The stage is a drive with play: the specimen follows the drive only once the play is taken up, so the first
``backlash_um`` of a reversal is lost, as on the column. The read-back is the commanded position, even for a short
move that landed short: the tool must believe its frames, not the read-back.

**What it cannot show**, and so what nothing here has tested:

* whether the registration holds on a real specimen: ``tests/test_stemnav_real.py`` holds it to one set of
  recorded frames, and that is the evidence there is;
* a real stage: its settling, a backlash that changes, a move that does something other than this model, the
  specimen height that changes with a lateral move at a tilt (it is booked, ``height_um``, and not rendered);
* a real scan: distortion, a field calibration that differs from nominal, the detector's gain;
* AutoScript's timing and failures, or a stage move that cannot be stopped.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..errors import RunFailed, StemnavError
from ..geometry import blur, rotation
from . import ColumnState

#: The specimen's grid: spacing, um, and half-width, um. Outside it the specimen is flat: no structure.
_GRID_UM = 0.025
_HALF_UM = 15.0


@dataclass(frozen=True)
class Scenario:
    """A specimen and a column. Stage addresses are um from where the stage starts."""

    name: str = "lamella"
    #: The truth: image nm per stage nm at scan rotation 0, in this package's frames (the shipped map, turned to 0).
    map_at_zero: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.8441, 0.2835),
        (-0.2818, -0.9129),
    )
    rotation_sense: int = 1
    scan_rotation_deg: float = 0.0
    field_nm: float = 5560.0
    stage_um: tuple[float, float, float] = (-257.7, 227.9, -7.5)
    tilt_deg: tuple[float, float] = (1.0, 0.0)
    backlash_um: float = 0.39
    #: Where the play stands at the start, um above the drive: 0 if an axis was last moved +, the backlash if -.
    start_play_um: tuple[float, float] = (0.0, 0.39)
    short_move_um: float = 0.3
    short_response: float = 0.4
    drift_nm_per_min: tuple[float, float] = (3.0, -2.0)
    noise: float = 0.03
    #: Past this distance along ``edge_deg`` (a direction in stage axes) from the start: vacuum.
    edge_um: float = 3.5
    edge_deg: float = 90.0
    #: A lattice of this period, nm, over everything; 0 for none.
    lattice_nm: float = 0.0
    featureless: bool = False
    # What can go wrong.
    mode: str = "Stem"
    vacuum: str = "Ready"
    valves: str = "Opened"
    blanker_stuck: bool = False
    #: The stage's travel, um either side of zero; ``0`` for a column that will not say.
    travel_um: float = 1000.0
    move_s: float = 1.5
    frame_overhead_s: float = 0.5
    seed: int = 1

    @classmethod
    def load(cls, source: str | Path) -> Scenario:
        """A scenario from a TOML file's ``[scenario]`` table."""
        path = Path(source)
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise StemnavError(f"cannot read the scenario {path}: {exc}") from exc
        unknown = set(data) - {"scenario"}
        if unknown:
            raise StemnavError(f"a scenario file holds [scenario] only, not {sorted(unknown)}")
        return scenario_with(cls(name=path.stem), data.get("scenario", {}))


def scenario_with(base: Scenario, changes: dict[str, Any]) -> Scenario:
    """A scenario with some values changed, refusing a key it does not have."""
    allowed = {f.name for f in fields(Scenario)}
    bad = set(changes) - allowed
    if bad:
        raise StemnavError(f"unknown scenario key: {', '.join(sorted(bad))}")

    def tuples(value: Any) -> Any:
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    values = {f.name: getattr(base, f.name) for f in fields(Scenario)}
    values.update({k: tuples(v) for k, v in changes.items()})
    return Scenario(**values)


@dataclass
class _Dynamic:
    """What persists from one process to the next: a reference, then a goto, as an agent runs them."""

    now_s: float = 0.0
    #: The read-back: what was commanded.
    read_um: list[float] = field(default_factory=lambda: [0.0, 0.0])
    #: Where the drive really is, and where the specimen is held by it (the play), um from the start.
    drive_um: list[float] = field(default_factory=lambda: [0.0, 0.0])
    held_um: list[float] = field(default_factory=lambda: [0.0, 0.0])
    z_um: float = 0.0
    tilt_deg: list[float] = field(default_factory=lambda: [0.0, 0.0])
    scan_rotation_rad: float = 0.0
    field_nm: float = 5560.0
    blanked: bool = True
    #: How far the specimen's height changed with lateral moves at a tilt, um: booked, never rendered.
    height_um: float = 0.0
    frames: int = 0
    legs: list[list[float]] = field(default_factory=list)
    frames_with_beam_left_open: int = 0
    drawn: int = 0


class SimColumn:
    """A column that exists only here. It moves nothing."""

    label = "simulator"
    _grids: ClassVar[dict[tuple[int, bool], np.ndarray]] = {}

    def __init__(self, scenario: Scenario | None = None, *, seed: int | None = None) -> None:
        self.s = scenario or Scenario()
        self.seed = self.s.seed if seed is None else int(seed)
        self.d = _Dynamic(
            tilt_deg=list(self.s.tilt_deg),
            scan_rotation_rad=math.radians(self.s.scan_rotation_deg),
            field_nm=self.s.field_nm,
            z_um=self.s.stage_um[2],
            held_um=[float(v) for v in self.s.start_play_um],
        )
        self.move_fails: Exception | None = None
        self.on_scan: Any = None
        self.on_move: Any = None

    # -- persistence ----------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seed": self.seed, "scenario": asdict(self.s), "dynamic": asdict(self.d)}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, scenario: Scenario | None = None, seed: int | None = None) -> SimColumn:
        """The simulator as a former process left it, or a new one."""
        if not path.exists():
            return cls(scenario, seed=seed)
        data = json.loads(path.read_text(encoding="utf-8"))
        saved = scenario_with(Scenario(), data["scenario"]) if scenario is None else scenario
        sim = cls(saved, seed=data["seed"] if seed is None else seed)
        sim.d = _Dynamic(**data["dynamic"])
        return sim

    # -- time and the beam ----------------------------------------------------------------------

    def clock(self) -> float:
        return self.d.now_s

    def sleep(self, seconds: float) -> None:
        self.d.now_s += seconds

    def blank(self) -> None:
        if not self.s.blanker_stuck:
            self.d.blanked = True

    def is_blanked(self) -> bool | None:
        return self.d.blanked

    # -- the truth, for the tests ---------------------------------------------------------------

    def matrix(self) -> np.ndarray:
        """Image nm per stage nm now."""
        turn = self.s.rotation_sense * self.d.scan_rotation_rad
        return rotation(turn) @ np.array(self.s.map_at_zero, dtype=float)

    def _centre_um(self) -> np.ndarray:
        """The stage address at the field's centre now: the held position, and the drift."""
        minutes = self.d.now_s / 60.0
        drift = np.array(self.s.drift_nm_per_min) * minutes / 1e3
        return np.array(self.d.held_um) + drift

    def address_of(self, offset_nm: np.ndarray) -> np.ndarray:
        """The stage address (um from the start) of what is now at ``offset_nm`` from the field's centre."""
        return self._centre_um() - np.linalg.solve(self.matrix(), np.asarray(offset_nm, float)) / 1e3

    def offset_of(self, address_um: np.ndarray) -> np.ndarray:
        """Where a stage address is now, nm from the field's centre, in this package's axes."""
        return self.matrix() @ (self._centre_um() - np.asarray(address_um, float)) * 1e3

    # -- reading --------------------------------------------------------------------------------

    def state(self) -> ColumnState:
        s = self.s
        x0, y0, _ = s.stage_um
        travel = s.travel_um
        return ColumnState(
            optical_mode=s.mode,
            vacuum=s.vacuum,
            valves=s.valves,
            scan_rotation_rad=self.d.scan_rotation_rad,
            field_nm=self.d.field_nm,
            stage_um={"x": x0 + self.d.read_um[0], "y": y0 + self.d.read_um[1], "z": self.d.z_um},
            tilt_deg={"alpha": self.d.tilt_deg[0], "beta": self.d.tilt_deg[1]},
            stage_limits_um={"x": (-travel, travel), "y": (-travel, travel)} if travel else {},
            tilt_limits_deg={"alpha": (-80.1, 80.1), "beta": (-29.7, 29.7)},
            blanked=self.d.blanked,
        )

    def set_field(self, field_nm: float) -> None:
        self.d.now_s += 0.05
        self.d.field_nm = float(field_nm)

    # -- the specimen ---------------------------------------------------------------------------

    def _grid(self) -> np.ndarray:
        key = (self.seed, self.s.featureless)
        if key not in self._grids:
            n = round(2 * _HALF_UM / _GRID_UM)
            rng = np.random.default_rng([self.seed, 77])
            fine = blur(rng.normal(0.0, 1.0, (n, n)), 2.0)
            coarse = blur(rng.normal(0.0, 1.0, (n, n)), 12.0)
            grid = fine / fine.std() + 0.8 * coarse / coarse.std()
            # Blobs: particles a few tens of nm to 200 nm across.
            for _ in range(600):
                cy, cx = rng.uniform(0, n, 2)
                r = rng.uniform(1.5, 8.0)
                y0, y1 = max(int(cy - 4 * r), 0), min(int(cy + 4 * r) + 1, n)
                x0, x1 = max(int(cx - 4 * r), 0), min(int(cx + 4 * r) + 1, n)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                grid[y0:y1, x0:x1] += 2.5 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
            self._grids[key] = grid.astype(np.float32)
        return self._grids[key]

    def _specimen(self, address_um: np.ndarray) -> np.ndarray:
        """Counts at stage addresses (..., 2), um from the start."""
        counts = np.full(address_um.shape[:-1], 20000.0)
        if not self.s.featureless:
            counts = self._lamella(address_um)
        if self.s.lattice_nm > 0.0:
            k = 2.0 * math.pi / (self.s.lattice_nm * 1e-3)
            counts = counts + 6000.0 * (np.cos(k * address_um[..., 0]) + np.cos(k * address_um[..., 1]))
        return counts

    def _lamella(self, address_um: np.ndarray) -> np.ndarray:
        grid = self._grid()
        n = grid.shape[0]
        gx = (address_um[..., 0] + _HALF_UM) / _GRID_UM
        gy = (address_um[..., 1] + _HALF_UM) / _GRID_UM
        inside = (gx >= 0) & (gx < n - 1) & (gy >= 0) & (gy < n - 1)
        ix = np.clip(np.floor(gx).astype(int), 0, n - 2)
        iy = np.clip(np.floor(gy).astype(int), 0, n - 2)
        fx, fy = np.clip(gx - ix, 0, 1), np.clip(gy - iy, 0, 1)
        tex = (
            grid[iy, ix] * (1 - fx) * (1 - fy)
            + grid[iy, ix + 1] * fx * (1 - fy)
            + grid[iy + 1, ix] * (1 - fx) * fy
            + grid[iy + 1, ix + 1] * fx * fy
        )
        tex = np.where(inside, tex, 0.0)
        a = math.radians(self.s.edge_deg)
        along = address_um[..., 0] * math.cos(a) + address_um[..., 1] * math.sin(a)
        material = 1.0 / (1.0 + np.exp((along - self.s.edge_um) / 0.01))
        band = np.exp(-(((along - (self.s.edge_um - 0.25)) / 0.12) ** 2))
        counts = 20000.0 * (1.0 + 0.15 * tex) + 25000.0 * band
        return 1500.0 + (counts - 1500.0) * material

    def _rng(self) -> np.random.Generator:
        self.d.drawn += 1
        return np.random.default_rng([self.seed, self.d.drawn])

    def render(self, px: int) -> np.ndarray:
        """The frame now, in this package's convention, with no noise."""
        nm = self.d.field_nm / px
        c = (px - 1) / 2.0
        u = (np.arange(px) - c) * nm
        offsets = np.stack(np.broadcast_arrays(u[None, :], u[:, None]), axis=-1)
        inverse = np.linalg.inv(self.matrix())
        address = self._centre_um() - (offsets @ inverse.T) / 1e3
        return self._specimen(address)

    def scan(self, px: int, dwell_s: float, detector: str) -> np.ndarray:
        """One frame. It opens the beam and leaves it open, as an AutoScript frame does."""
        if self.on_scan is not None:
            self.on_scan(self)
        if not self.d.blanked:
            self.d.frames_with_beam_left_open += 1
        self.d.blanked = False
        self.d.frames += 1
        self.d.now_s += px * px * dwell_s + self.s.frame_overhead_s
        rng = self._rng()
        if self.s.valves.lower() not in ("open", "opened"):
            return np.clip(rng.normal(1500.0, 40.0, (px, px)), 0, 65535).astype(np.uint16)
        image = self.render(px)
        image = image + rng.normal(0.0, self.s.noise * 20000.0, image.shape)
        return np.clip(image, 0.0, 65535.0).astype(np.uint16)

    def scan_raw(self, px: int, dwell_s: float, detector: str) -> np.ndarray:
        """The frame as AutoScript hands it over: rows the other way up."""
        return np.ascontiguousarray(self.scan(px, dwell_s, detector)[::-1])

    # -- the stage ------------------------------------------------------------------------------

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        if self.move_fails is not None:
            raise self.move_fails
        if not self.d.blanked:
            raise RunFailed("the simulator's stage moved with the beam open: the driver should not allow it")
        before = np.array(self.d.held_um)
        for axis, leg in enumerate((dx_um, dy_um)):
            if leg == 0.0:
                continue
            self.d.read_um[axis] += leg
            real = leg * (self.s.short_response if abs(leg) < self.s.short_move_um else 1.0)
            self.d.drive_um[axis] += real
            q, b = self.d.drive_um[axis], self.s.backlash_um
            # The play: the specimen stays put until the drive has taken it up, on either side.
            self.d.held_um[axis] = min(max(self.d.held_um[axis], q), q + b)
        moved = np.array(self.d.held_um) - before
        alpha, beta = (math.radians(t) for t in self.d.tilt_deg)
        self.d.height_um += float(moved[1] * math.tan(alpha) + moved[0] * math.tan(beta))
        self.d.legs.append([float(dx_um), float(dy_um)])
        self.d.now_s += self.s.move_s
        if self.on_move is not None:
            self.on_move(self)

    def close(self) -> None:
        pass


__all__ = ["Scenario", "SimColumn", "scenario_with"]
