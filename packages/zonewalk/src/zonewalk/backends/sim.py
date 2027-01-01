"""A simulated column: a bent crystal under a parked probe, so that the tool's whole logic runs with no hardware.

Its numbers are what one 300 kV probe-corrected column showed: the bend map's slopes and scatter, the stage's
rotation, backlash and the weak response of short moves, a frame that leaves the beam open. It renders bands
and edges the real reader and registration can work on.

For the tilt to the zone it draws a raw FluCam look as a column gives it: a saturated disc, a smooth halo below it,
and with the HAADF detector out an eight-band [001] star whose pole moves with the stage tilt through a known map
(41 px/deg), plus a little with the place. Beta has backlash on a reversal, so a test tilt after one
reads short, as a real one does. Beta is far from eucentric: the height moves 5 um per degree and the field moves
sideways, and a frame is blurred by how far Z is from that height. With the detector in, the star is gone.

**What it cannot show.** It knows nothing the column has not already shown, and it is not diffraction: its
bands are drawn lines. So it cannot show:

* whether the pole reader holds on another crystal, thickness or zone: ``tests/test_zw_real_kikuchi.py`` holds
  it to real frames of one STO lamella, and that is all the evidence there is;
* how wide a real patch is: this one reads on the zone over about 70 nm, where the real one read over 120 nm
  and more, so a walk here is if anything harder, but no number of looks from here carries over;
* how a real probe's dose burns, contaminates or bends a specimen, or moves the bend under the probe;
* Velox, its layout, its marker fighting the park, or a screenshot arriving stale;
* AutoScript's timing, its failures, or a stage move that cannot be stopped;
* a real Kikuchi pattern: its star is drawn lines, of one [001] zone, with no other zone in reach. Whether the pole
  reader holds on another crystal is for ``tests/test_zw_real_pole.py`` and the column;
* the holder's real tilt envelope, the pole piece, or a tilt that cannot be stopped.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import RunFailed
from ..geometry import frame_offset_nm
from ..kikuchi import blur
from . import ColumnState

#: The FluCam look, drawn at half size and doubled to the 1024 px preset: the disc, its centre, the halo.
_FLUCAM_PX = 1024
_FLUCAM_DISC = (518.0, 498.0)
_FLUCAM_DISC_R = 82.0
#: The [001] star's bands about the pole: normal angle from the pattern's own (deg), half-width (frame px),
#: brightness. {100}, {110} and {210}, as on real looks: about 12 and 17 px wide, strongest first.
_FLUCAM_STAR = (
    (0.0, 6.0, 0.35), (90.0, 6.0, 0.35), (45.0, 8.5, 0.3), (135.0, 8.5, 0.3),
    (26.6, 4.0, 0.12), (63.4, 4.0, 0.12), (116.6, 4.0, 0.12), (153.4, 4.0, 0.12),
)
_FLUCAM_TURN = 7.0
#: Bands of other zones, which miss the pole: normal angle (deg), offset from the frame centre (px), brightness.
_FLUCAM_CLUTTER = ((20.0, 300.0, 0.08), (112.0, -260.0, 0.06), (64.0, 420.0, 0.06))

#: The camera: a disc of 40 px at 0.75 mrad per pixel. Two thirds of the real one's size, which is enough
#: for the reader; the real frames are pinned apart from this.
_DISC_PX = 40
_MRAD_PER_PX = 0.75
_PANEL_PX = (190, 200)
#: Bands through the pole of a [001] pattern: angle, half-width (mrad), depth. About 5 mrad across, as on
#: the real frames (10 px of a 61 px disc), since 2 theta for STO (100) at 300 kV is 5 mrad.
_STAR = ((0.0, 4.0, 0.6), (90.0, 4.0, 0.6), (45.0, 3.0, 0.4), (135.0, 3.0, 0.4))
#: Finer bands that pass the pole by a little, in a web as four-fold as the pole itself: angle, distance
#: (mrad), half-width, depth. Far off they read as more rays; close in, the fan has no point to aim at.
_WEB = tuple(
    (angle + turn, away, 3.0, 0.05)
    for turn in (0.0, 90.0, 180.0, 270.0)
    for angle, away in ((0.0, 9.0), (45.0, 13.0), (22.5, 6.0), (67.5, 6.0), (0.0, 17.0), (22.5, 21.0))
)
#: Weak bands of other zones, which do not share the pole's symmetry. They hold the four-fold score under 1.
_CLUTTER = ((20.0, 24.0, 2.5, 0.10), (112.0, -31.0, 2.5, 0.08), (64.0, 40.0, 2.5, 0.07))
#: What a crystal shows far from any pole: bands, repeating, but no fan. Angle, period (mrad), half-width, depth.
_LATTICE = ((10.0, 66.0, 2.5), (70.0, 66.0, 2.5), (130.0, 66.0, 2.5))


@dataclass(frozen=True)
class Scenario:
    """A specimen and a column. Offsets are frame axes (x along columns, y along rows), nm."""

    #: The bend centre, from the field's centre when the run began, in these axes.
    zero_nm: tuple[float, float] = (-606.0, 673.0)
    #: Slopes of a fit to nine real readings (mrad per nm), with y turned from the park's axes to these.
    jacobian: tuple[tuple[float, float], tuple[float, float]] = ((-0.0534, -0.0217), (0.0461, -0.0314))
    #: What the fit left: 5.1 mrad rms over the walk, and steeper local slopes in the 278 nm park test.
    ripple_mrad: float = 3.0
    ripple_nm: float = 95.0
    #: Repeated parks read within about 1 mrad.
    noise_mrad: float = 0.5
    start_park: tuple[float, float] = (0.5037, 0.5032)
    field_nm: float = 5560.0
    #: Past this frame y on the specimen, vacuum. ``None``: none in reach.
    vacuum_past_y_nm: float | None = None
    #: The stage's true image motion per stage nm: a rotation, unit scale. The profile's map carries backlash.
    stage_angle_deg: float = -164.4
    backlash_nm: float = 300.0
    short_move_um: float = 0.3
    short_response: float = 0.4
    drift_nm_per_min: tuple[float, float] = (2.0, -0.5)
    seed: int = 1
    #: The stage tilt when a run begins.
    start_tilt_deg: tuple[float, float] = (-4.18, -1.91)
    #: The tilt at which the [001] pole sits on the disc centre, at the field's centre.
    zone_tilt_deg: tuple[float, float] = (6.9, -6.4)
    #: Where the pole moves on the FluCam (frame px) per degree of alpha (first column) and of beta (second).
    #: A column read about (16, 38) for alpha; beta's (14, -7) was short for backlash, about (40, -18) without.
    pole_px_per_deg: tuple[tuple[float, float], tuple[float, float]] = ((16.0, 40.0), (40.0, -18.0))
    #: The bend: pole px per nm of the place under the probe, about 1 deg/um as on a real lamella.
    pole_px_per_nm: tuple[tuple[float, float], tuple[float, float]] = ((0.03, 0.01), (-0.01, 0.03))
    pole_noise_px: float = 1.0
    #: Beta's lost motion on a reversal, and what a degree of true beta does to the height and the field.
    beta_backlash_deg: float = 0.3
    beta_axis_x_um: float = 21.0  # a specimen x um from it rises by -x tan(beta)
    beta_shift_nm_per_deg: tuple[float, float] = (120.0, 380.0)
    alpha_shift_nm_per_deg: tuple[float, float] = (25.0, 45.0)
    #: Z's lost motion on a reversal, and the field's shift in y per um of Z.
    z_backlash_um: float = 0.9
    z_shift_nm_per_um: float = 8.0


@dataclass
class _Dynamic:
    """What persists from one process to the next: a walk, then a centring, as an agent runs them."""

    now: float = 0.0
    park: tuple[float, float] = (0.5, 0.5)
    shift_nm: list[float] = field(default_factory=lambda: [0.0, 0.0])
    stage_um: dict[str, float] = field(
        default_factory=lambda: {"x": -265.5, "y": 338.25, "z": 0.84}  # about 5 um of height per degree of beta
    )
    tilt_deg: dict[str, float] = field(default_factory=lambda: {"alpha": -4.18, "beta": -1.91})
    last_direction: list[int] = field(default_factory=lambda: [0, 0])
    blanked: bool = True
    drawn: int = 0
    #: Truth, for a test to hold the books against: seconds of open beam at each specimen place.
    open_at: list[list[float]] = field(default_factory=list)
    scans: int = 0
    stage_moves: int = 0
    #: The true tilt of the crystal and height of the specimen, which backlash keeps from the read-back.
    true_tilt_deg: dict[str, float] = field(default_factory=dict)
    true_z_um: float | None = None
    focus_z_um: float | None = None
    beta_dir: int = 0
    z_dir: int = 0
    haadf_in: bool = True
    tilts: int = 0
    z_moves: int = 0
    flucam_looks: int = 0


class SimColumn:
    """A column that exists only here. It moves nothing."""

    label = "simulator"

    def __init__(self, scenario: Scenario | None = None, *, seed: int | None = None) -> None:
        self.scenario = scenario or Scenario()
        self.seed = self.scenario.seed if seed is None else seed
        alpha, beta = self.scenario.start_tilt_deg
        self.d = _Dynamic(park=self.scenario.start_park, tilt_deg={"alpha": alpha, "beta": beta})
        self._settle()
        # Faults, for the tests of what the driver does about them.
        self.blanker_stuck = False
        self.valves_closed = False
        self.camera_dark = False
        self.frozen_camera = False
        self.camera_fails: Exception | None = None
        self.camera_takes_s = 1.0
        self.overrides: dict[str, Any] = {}
        self.on_look: Any = None
        self.on_scan: Any = None
        self.on_tilt: Any = None
        self.haadf_stuck_out = False
        self.haadf_reads_none = False
        self.screen_out = False
        self._texture: np.ndarray | None = None
        self._last_panel: np.ndarray | None = None
        yy, xx = np.mgrid[0 : _PANEL_PX[0], 0 : _PANEL_PX[1]]
        self._yy, self._xx = yy - _PANEL_PX[0] // 2, xx - _PANEL_PX[1] // 2

    # -- persistence ----------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": self.seed, **asdict(self.d)}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, seed: int | None = None) -> SimColumn:
        """The simulator as a former process left it, or a new one."""
        if not path.exists():
            return cls(seed=seed)
        data = json.loads(path.read_text(encoding="utf-8"))
        saved = data.pop("seed")
        sim = cls(seed=saved if seed is None else seed)
        data["park"] = tuple(data["park"])
        sim.d = _Dynamic(**data)
        sim._settle()
        return sim

    def _settle(self) -> None:
        """The truth starts where the read-back is: in focus, at the tilt read."""
        if not self.d.true_tilt_deg:
            self.d.true_tilt_deg = dict(self.d.tilt_deg)
        if self.d.true_z_um is None:
            self.d.true_z_um = self.d.stage_um["z"]
        if self.d.focus_z_um is None:
            self.d.focus_z_um = self.d.true_z_um

    # -- time and the beam ----------------------------------------------------------------------

    def clock(self) -> float:
        return self.d.now

    def _advance(self, seconds: float) -> None:
        self.d.now += seconds
        rate = self.scenario.drift_nm_per_min
        self.d.shift_nm[0] += rate[0] * seconds / 60.0
        self.d.shift_nm[1] += rate[1] * seconds / 60.0
        if not self.d.blanked:
            x, y = self._under_probe()
            for entry in self.d.open_at:
                if abs(entry[0] - x) < 1.0 and abs(entry[1] - y) < 1.0:
                    entry[2] += seconds
                    return
            self.d.open_at.append([float(x), float(y), seconds])

    def sleep(self, seconds: float) -> None:
        self._advance(seconds)

    def blank(self) -> None:
        if not self.blanker_stuck:
            self.d.blanked = True

    def unblank(self) -> None:
        self.d.blanked = False

    def is_blanked(self) -> bool | None:
        return self.d.blanked

    def open_seconds(self) -> float:
        return sum(entry[2] for entry in self.d.open_at)

    # -- reading --------------------------------------------------------------------------------

    def state(self) -> ColumnState:
        s = self.scenario
        values: dict[str, Any] = {
            "optical_mode": "Stem",
            "vacuum": "Ready",
            "valves": "Closed" if self.valves_closed else "Opened",
            "scan_rotation_rad": 0.0,
            "field_nm": s.field_nm,
            "park": tuple(self.d.park),
            "stage_um": dict(self.d.stage_um),
            "tilt_deg": dict(self.d.tilt_deg),
            "stage_limits_um": {"x": (-1000.0, 1000.0), "y": (-1000.0, 1000.0), "z": (-375.0, 375.0)},
            "tilt_limits_deg": {"alpha": (-80.1, 80.1), "beta": (-29.7, 29.7)},
            "blanked": self.d.blanked,
            "haadf_inserted": self.haadf_inserted(),
            "screen_inserted": not self.screen_out,
        }
        values.update(self.overrides)
        return ColumnState(**values)

    # -- the specimen ---------------------------------------------------------------------------

    def _under_probe(self) -> np.ndarray:
        offset = frame_offset_nm(self.d.park, self.scenario.field_nm)
        return offset - np.array(self.d.shift_nm)

    def true_pole_mrad(self, place: np.ndarray) -> np.ndarray:
        """The pole's offset at a place on the specimen: the bend map."""
        s = self.scenario
        d = place - np.array(s.zero_nm)
        ripple = s.ripple_mrad * np.sin(d / s.ripple_nm)
        return np.array(s.jacobian) @ d + ripple

    def _rng(self) -> np.random.Generator:
        self.d.drawn += 1
        return np.random.default_rng([self.seed, self.d.drawn])

    def _plain_disc(self, place: np.ndarray) -> bool:
        limit = self.scenario.vacuum_past_y_nm
        return limit is not None and place[1] > limit

    def camera_frame(self) -> tuple[np.ndarray, float]:
        self._advance(self.camera_takes_s)
        if self.on_look is not None:
            self.on_look(self)
        if self.camera_fails is not None:
            raise self.camera_fails
        if self.frozen_camera and self._last_panel is not None:
            return self._last_panel, _MRAD_PER_PX
        rng = self._rng()
        if self.d.blanked or self.camera_dark:
            panel = np.clip(rng.normal(0.3, 0.3, _PANEL_PX), 0.0, 255.0).astype(np.uint8)
        else:
            panel = self._render(self._under_probe(), rng)
        self._last_panel = panel
        return panel, _MRAD_PER_PX

    def _render(self, place: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        xx, yy = self._xx * _MRAD_PER_PX, self._yy * _MRAD_PER_PX
        image = np.ones_like(xx)
        if not self._plain_disc(place):
            pole = self.true_pole_mrad(place) + rng.normal(0.0, self.scenario.noise_mrad, 2)
            for angle, half, depth in _STAR:
                a = math.radians(angle)
                d = (xx - pole[0]) * math.sin(a) - (yy - pole[1]) * math.cos(a)
                image -= depth * np.exp(-((d / half) ** 2))
            for angle, away, half, depth in (*_WEB, *_CLUTTER):
                a = math.radians(angle)
                d = (xx - pole[0]) * math.sin(a) - (yy - pole[1]) * math.cos(a) - away
                image -= depth * np.exp(-((d / half) ** 2))
            off = float(np.hypot(*pole))
            depth = 0.14 + 0.3 * min(max((off - 60.0) / 60.0, 0.0), 1.0)
            for angle, period, half in _LATTICE:
                a = math.radians(angle)
                d = (xx - pole[0]) * math.sin(a) - (yy - pole[1]) * math.cos(a)
                d = (d + period / 2.0) % period - period / 2.0
                image -= depth * np.exp(-((d / half) ** 2))
        rim = np.clip(_DISC_PX + 0.5 - np.hypot(self._xx, self._yy), 0.0, 1.0)
        grey = blur(image * rim, 0.8) * 150.0 + rng.normal(0.0, 1.5, xx.shape)
        return np.clip(grey, 0.0, 255.0).astype(np.uint8)

    # -- the FluCam look ------------------------------------------------------------------------

    def true_pole_px(self) -> np.ndarray:
        """Where the pole is from the disc centre, frame px: by the true tilt and the place under the probe."""
        s = self.scenario
        t = self.d.true_tilt_deg
        off = np.array([t["alpha"] - s.zone_tilt_deg[0], t["beta"] - s.zone_tilt_deg[1]])
        return np.array(s.pole_px_per_deg) @ off + np.array(s.pole_px_per_nm) @ self._under_probe()

    def flucam_frame(self, exposure_s: float) -> np.ndarray:
        self._advance(exposure_s + 0.2)
        if self.on_look is not None:
            self.on_look(self)
        if self.camera_fails is not None:
            raise self.camera_fails
        if self.frozen_camera and self._last_panel is not None:
            return self._last_panel
        rng = self._rng()
        self.d.flucam_looks += 1
        half = _FLUCAM_PX // 2
        if self.d.blanked or self.camera_dark:
            small = np.clip(rng.normal(100.0, 30.0, (half, half)), 0.0, None)
        else:
            small = self._flucam(rng, half)
        frame = np.repeat(np.repeat(np.round(small / 16.0) * 16.0, 2, axis=0), 2, axis=1)
        self._last_panel = frame
        return frame

    def _flucam(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """The look at half size, in counts: a halo, the bands if the detector is out, the saturated disc."""
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        cx, cy, r = _FLUCAM_DISC[0] / 2.0, _FLUCAM_DISC[1] / 2.0, _FLUCAM_DISC_R / 2.0
        halo = 300.0 + 6000.0 * np.exp(-((xx - cx) ** 2 + (yy - cy - 30.0) ** 2) / (2.0 * 110.0**2))
        bright = np.ones_like(xx, dtype=np.float32)
        if not self.d.haadf_in:
            pole = self.true_pole_px() + rng.normal(0.0, self.scenario.pole_noise_px, 2)
            px, py = cx + pole[0] / 2.0, cy + pole[1] / 2.0
            lines = [
                (angle + _FLUCAM_TURN, px, py, 0.0, half_width / 2.0, depth)
                for angle, half_width, depth in _FLUCAM_STAR
            ]
            lines += [(angle, n / 2.0, n / 2.0, offset / 2.0, 2.0, depth) for angle, offset, depth in _FLUCAM_CLUTTER]
            for angle, ox, oy, offset, width, depth in lines:
                a = math.radians(angle)
                d = (xx - np.float32(ox)) * np.float32(math.cos(a) / width)
                d += (yy - np.float32(oy)) * np.float32(math.sin(a) / width)
                d -= np.float32(offset / width)
                d *= d
                d *= d
                bright += np.float32(depth) * np.exp(-d)  # a flat-topped band
            bright += 0.6 * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * 4.0**2))
        else:
            # The detector's hole shadows the screen past it: only the disc and the halo show.
            edge = (np.hypot(xx - cx, yy - cy - 30.0) - 140.0) / 8.0
            halo = halo * (0.15 + 0.85 / (1.0 + np.exp(np.clip(edge, -50.0, 50.0))))
        disc = blur((np.hypot(xx - cx, yy - cy) < r).astype(float), 1.5) * 1.0e6
        counts = halo * bright + disc
        counts = counts + rng.normal(0.0, 1.0, counts.shape) * np.sqrt(16.0 * counts)
        counts = counts + rng.normal(0.0, 12.0, (1, n))  # the camera's column stripes
        return np.clip(counts, 0.0, 65520.0)

    def haadf_inserted(self) -> bool | None:
        return None if self.haadf_reads_none else self.d.haadf_in

    def retract_haadf(self) -> None:
        self.d.haadf_in = False
        self._advance(1.0)

    def insert_haadf(self) -> None:
        if not self.haadf_stuck_out:
            self.d.haadf_in = True
        self._advance(1.0)

    # -- tilt and height ------------------------------------------------------------------------

    def tilt(self, alpha_deg: float | None = None, beta_deg: float | None = None) -> None:
        s = self.scenario
        if (alpha_deg is None) == (beta_deg is None):
            raise RunFailed("the simulator tilts one axis at a time")
        if not self.d.blanked:
            raise RunFailed("the simulator's stage tilted with the beam open: the driver should not allow it")
        if self.on_tilt is not None:
            self.on_tilt(self)
        axis, target = ("alpha", alpha_deg) if alpha_deg is not None else ("beta", beta_deg)
        delta = float(target) - self.d.tilt_deg[axis]
        self.d.tilt_deg[axis] = float(target)
        true = delta
        if axis == "beta":
            direction = int(np.sign(delta))
            if direction and self.d.beta_dir and direction != self.d.beta_dir:
                true = direction * max(abs(delta) - s.beta_backlash_deg, 0.0)
            if direction:
                self.d.beta_dir = direction
            self.d.focus_z_um += -(self.d.stage_um["x"] - s.beta_axis_x_um) * float(np.tan(np.radians(true)))
        self.d.true_tilt_deg[axis] += true
        moved = s.beta_shift_nm_per_deg if axis == "beta" else s.alpha_shift_nm_per_deg
        self.d.shift_nm[0] += moved[0] * true
        self.d.shift_nm[1] += moved[1] * true
        self.d.tilts += 1
        self._advance(3.0)

    def move_z(self, dz_um: float) -> None:
        s = self.scenario
        if not self.d.blanked:
            raise RunFailed("the simulator's Z moved with the beam open: the driver should not allow it")
        true = dz_um
        direction = int(np.sign(dz_um))
        if direction and self.d.z_dir and direction != self.d.z_dir:
            true = direction * max(abs(dz_um) - s.z_backlash_um, 0.0)
        if direction:
            self.d.z_dir = direction
        self.d.stage_um["z"] += dz_um
        self.d.true_z_um += true
        self.d.shift_nm[1] += s.z_shift_nm_per_um * true
        self.d.z_moves += 1
        self._advance(1.0 + abs(dz_um) * 0.1)

    def defocus_um(self) -> float:
        return float(self.d.true_z_um - self.d.focus_z_um)

    # -- the frames -----------------------------------------------------------------------------

    def _haadf(self, px: int) -> np.ndarray:
        """The field as HAADF: edges of a window that stay put on the specimen, and a mottled film."""
        field_nm = self.scenario.field_nm
        step = field_nm / px
        centred = (np.arange(px) - px / 2.0) * step
        x, y = centred[None, :] - self.d.shift_nm[0], centred[:, None] - self.d.shift_nm[1]
        if self._texture is None:
            rng = np.random.default_rng(self.seed + 1000)
            self._texture = blur(rng.normal(0.0, 1.0, (512, 512)), 3.0)
            self._texture /= self._texture.std()
        spacing = 3.0 * field_nm / 512.0
        ix = np.round(x / spacing).astype(int) % 512
        iy = np.round(y / spacing).astype(int) % 512
        mottle = self._texture[iy, ix]
        cap = np.tanh((0.8 * x + 0.6 * y - 2300.0) / 18.0)
        hole = np.tanh((-0.5 * x + 0.86 * y + 2000.0) / 18.0)
        bar = np.exp(-(((0.3 * x - 0.95 * y - 900.0) / 60.0) ** 2))
        return 0.4 + 0.25 * cap + 0.15 * hole + 0.3 * bar + 0.03 * mottle

    def scan(self, px: int, dwell_s: float) -> np.ndarray:
        if self.on_scan is not None:
            self.on_scan(self)
        self.d.blanked = False  # a scan opens the beam, and on this column leaves it open
        self.d.scans += 1
        self._advance(px**2 * dwell_s + 0.5)
        rng = self._rng()
        if self.valves_closed or not self.d.haadf_in:
            return rng.normal(0.0, 0.01, (px, px))
        image = self._haadf(px)
        # Out of focus by the height: the probe spreads by twice the 30 mrad semi-angle times the defocus.
        sigma_px = abs(self.defocus_um()) * 1e3 * 0.03 / (self.scenario.field_nm / px)
        if sigma_px > 0.3:
            image = blur(image, sigma_px)
        return (image + rng.normal(0.0, 0.01, (px, px))).astype(np.float32)

    # -- the stage ------------------------------------------------------------------------------

    def move_stage(self, dx_um: float, dy_um: float) -> None:
        s = self.scenario
        if not self.d.blanked:
            raise RunFailed("the simulator's stage moved with the beam open: the driver should not allow it")
        effective = []
        for axis, move in enumerate((dx_um, dy_um)):
            nm = move * 1e3
            direction = int(np.sign(move))
            if direction and self.d.last_direction[axis] and direction != self.d.last_direction[axis]:
                nm = direction * max(abs(nm) - s.backlash_nm, 0.0)
            if abs(move) < s.short_move_um:
                nm *= s.short_response
            if direction:
                self.d.last_direction[axis] = direction
            effective.append(nm)
        a = math.radians(s.stage_angle_deg)
        rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        moved = rotation @ np.array(effective)
        self.d.shift_nm[0] += float(moved[0])
        self.d.shift_nm[1] += float(moved[1])
        self.d.stage_um["x"] += dx_um
        self.d.stage_um["y"] += dy_um
        self.d.stage_moves += 1
        self._advance(1.5)

    def set_park(self, x: float, y: float) -> None:
        self.d.park = (float(x), float(y))

    def close(self) -> None:
        pass


__all__ = ["Scenario", "SimColumn"]
