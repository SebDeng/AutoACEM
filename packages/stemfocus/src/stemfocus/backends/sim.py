"""A simulated column, built from what a real one was measured to do, for testing the tool's logic.

A frame is a random texture with the Pt cap's measured spectrum, convolved with a uniform disc of radius
``alpha * |df|``, plus the measured noise. Z has the measured scale and backlash, the objective the measured
c, and a frame opens the beam and leaves it open, as an AutoScript frame does.

What it cannot show, and so what nothing here has tested:

* **that the rings read a real specimen.** Its frames are the rings' own model, so a pair reads them
  almost perfectly. That is why the rulers are pinned to real frames elsewhere (``tests/data``).
* A1, C3 or a soft disc edge, which is what a real probe has after a reload. The real far tie comes from
  there and from a real floor; the simulator shows only what ``low_k_floor_snr`` puts in.
* A real stage: its lag, its drift, its Y shift with Z, or a backlash that changes between runs.
* A real blanker, a real scan, or how long a stop really takes on the one socket.
* Contamination or damage, and so whether a run's dose is harmless.
"""

from __future__ import annotations

import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import StemfocusError
from ..rulers import bessel_j1


@dataclass(frozen=True)
class Scenario:
    """Where the simulated column starts, and how it behaves. Every number is metres or seconds."""

    name: str = "unnamed"
    # Where it starts.
    objective_m: float = 0.0
    z_m: float = 0.0
    field_m: float = 2.470439e-7
    #: The read-back at which, arriving from below with the objective at zero, the Pt is in focus.
    z_focus_m: float = 0.0
    # What the column was measured to do.
    alpha_rad: float = 0.030
    c: float = 1.37
    z_scale: float = 0.79
    intercept_m: float = -0.75e-9
    core_m: float = 1.2e-9
    backlash_m: float = 0.9e-6
    # The detector and the specimen.
    mean_counts: float = 21000.0
    noise_per_pixel: float = 7.46e-4
    #: What far frames read in a texture band, on top of the noise: a real frame's low-frequency floor.
    low_k_floor_snr: float = 0.4
    #: The specimen's spectrum, contrast^2 nm^2 at these k, 1/nm.
    psd_k_inv_nm: tuple[float, ...] = (0.01, 0.1)
    psd_contrast2_nm2: tuple[float, ...] = (0.02, 0.1)
    # Timing, virtual unless ``real_frame_s`` is set.
    frame_overhead_s: float = 0.3
    move_s: float = 2.0
    write_s: float = 0.05
    #: Each frame also takes this much real time, so a stop can arrive during one.
    real_frame_s: float = 0.0
    # What can go wrong.
    mode: str = "Stem"
    valves: str = "Opened"
    vacuum: str = "Ready"
    detector_state: str = "Inserted"
    #: No texture at all: a featureless view.
    featureless: bool = False
    blanker_stuck: bool = False
    #: The objective ignores writes, or Z ignores moves.
    objective_stuck: bool = False
    z_stuck: bool = False
    #: Share of pixels forced to saturation.
    saturate: float = 0.0
    frame_fails: bool = False

    @classmethod
    def load(cls, source: str | Path) -> tuple[Scenario, dict[str, Any]]:
        """A scenario by path or shipped name, and the policy the simulator runs under."""
        path = Path(source)
        if not path.exists():
            shipped = resources.files("stemfocus") / "profiles" / f"{source}.toml"
            if not shipped.is_file():
                raise StemfocusError(f"no scenario at {source} and none shipped by that name")
            path = Path(str(shipped))
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {"scenario", "policy"}
        if unknown:
            raise StemfocusError(f"unknown scenario section: {', '.join(sorted(unknown))}")
        table = dict(data.get("scenario", {}))
        allowed = {f.name for f in fields(cls)}
        bad = set(table) - allowed
        if bad:
            raise StemfocusError(f"unknown [scenario] key: {', '.join(sorted(bad))}")
        table.setdefault("name", path.stem)
        for key in ("psd_k_inv_nm", "psd_contrast2_nm2"):
            if key in table:
                table[key] = tuple(table[key])
        return cls(**table), dict(data.get("policy", {}))


class SimColumn:
    """The simulated column. The beam starts blanked, and a frame opens it and leaves it open."""

    label = "simulator"

    def __init__(self, scenario: Scenario, *, seed: int | None = 0) -> None:
        self.s = scenario
        self.objective = scenario.objective_m
        self.z = scenario.z_m
        self.field = scenario.field_m
        self.blanked = True
        self.now_s = 0.0
        self.seed = 0 if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)
        # The height follows the top of the backlash band. A run's first move up takes it up.
        self._top = scenario.z_m
        # A test can make something happen during a frame.
        self.on_frame: Callable[[SimColumn], None] | None = None
        self._cache: dict[tuple[float, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.frames_taken = 0
        self.frames_while_blanked_state: list[bool] = []
        self.z_moves: list[float] = []
        self.objective_writes: list[float] = []
        self.open_after_frame = 0

    def clock(self) -> float:
        return self.now_s

    # -- the physics --------------------------------------------------------------------------------

    def _height_m(self) -> float:
        return self.s.z_scale * (self._top - self.s.z_focus_m)

    def defocus_m(self) -> float:
        """The physical defocus at the specimen."""
        return self.s.c * self.objective - self._height_m()

    def displayed_offset_m(self) -> float:
        """How far the objective now is from focus, in displayed units, the way a run's result is."""
        return self.defocus_m() / self.s.c

    def disc_radius_m(self) -> float:
        linear = max(self.s.alpha_rad * abs(self.defocus_m()) + self.s.intercept_m, 0.0)
        return float(np.hypot(linear, self.s.core_m))

    def _specimen(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The specimen at this field, in frequency space, and the frequencies. The same every frame."""
        key = (round(self.field * 1e12), n)
        if key not in self._cache:
            pixel = self.field / n
            f = np.fft.fftfreq(n) / pixel
            k = np.hypot(f[:, None], f[None, :])
            k_nm = np.maximum(k * 1e-9, 1e-6)
            log_psd = np.interp(
                np.log(k_nm), np.log(self.s.psd_k_inv_nm), np.log(self.s.psd_contrast2_nm2)
            )
            per_pixel = np.exp(log_psd) / (pixel * 1e9) ** 2
            rng = np.random.default_rng([self.seed, key[0], n])
            spectrum = np.fft.fft2(rng.standard_normal((n, n))) * np.sqrt(per_pixel)
            if self.s.featureless:
                spectrum = spectrum * 0.0
            floor = self.s.low_k_floor_snr * self.s.noise_per_pixel
            floor_amp = np.where(k_nm < 0.5, np.sqrt(floor), 0.0)
            self._cache[key] = (spectrum, k, floor_amp)
        return self._cache[key]

    def frame(self, size_px: int, dwell_s: float, detector: str) -> np.ndarray:
        if self.s.frame_fails:
            raise RuntimeError("the simulated frame failed")
        self.blanked = False
        self.frames_taken += 1
        self.now_s += size_px * size_px * dwell_s + self.s.frame_overhead_s
        if self.on_frame is not None:
            self.on_frame(self)
        if self.s.real_frame_s:
            time.sleep(self.s.real_frame_s)
        spectrum, k, floor_amp = self._specimen(size_px)
        x = 2.0 * np.pi * k * self.disc_radius_m()
        safe = np.where(x < 1e-9, 1e-9, x)
        blurred = np.fft.ifft2(spectrum * (2.0 * bessel_j1(safe) / safe)).real
        rng = self._rng
        # Independent in each frame: what a real frame's floor is, as far as anyone can tell.
        floor = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size_px, size_px))) * floor_amp).real
        noise = rng.normal(0.0, np.sqrt(self.s.noise_per_pixel), (size_px, size_px))
        counts = self.s.mean_counts * (1.0 + blurred + floor + noise)
        if self.s.saturate:
            counts = np.where(rng.random((size_px, size_px)) < self.s.saturate, 65535.0, counts)
        return np.clip(counts, 0.0, 65535.0).astype(np.uint16)

    # -- the beam -----------------------------------------------------------------------------------

    def blank(self) -> None:
        if not self.blanked:
            self.open_after_frame += 1
        if not self.s.blanker_stuck:
            self.blanked = True

    def is_blanked(self) -> bool | None:
        return self.blanked

    # -- the axes -----------------------------------------------------------------------------------

    def objective_m(self) -> float:
        return self.objective

    def set_objective(self, value_m: float) -> None:
        self.now_s += self.s.write_s
        self.objective_writes.append(value_m)
        if not self.s.objective_stuck:
            self.objective = value_m

    def z_m(self) -> float:
        return self.z

    def move_z_by(self, delta_m: float) -> None:
        self.now_s += self.s.move_s
        self.z_moves.append(self.z + delta_m)
        if self.s.z_stuck:
            return
        self.z += delta_m
        if self.z > self._top:
            self._top = self.z
        elif self.z < self._top - self.s.backlash_m:
            self._top = self.z + self.s.backlash_m

    def z_limits_m(self) -> tuple[float, float] | None:
        return (-375e-6, 375e-6)

    def xy_m(self) -> list[float]:
        return [0.0, 0.0]

    def field_m(self) -> float:
        return self.field

    def set_field(self, field_m: float) -> None:
        self.now_s += self.s.write_s
        self.field = field_m

    def readiness(self, detector: str) -> dict[str, tuple[bool, str]]:
        s = self.s
        return {
            "STEM mode": ("stem" in s.mode.casefold(), s.mode),
            "column valves open": (s.valves.casefold() == "opened", s.valves),
            "vacuum ready": (s.vacuum.casefold() == "ready", s.vacuum),
            f"{detector} inserted": (s.detector_state.casefold() == "inserted", s.detector_state),
        }

    def wait(self, seconds: float) -> None:
        self.now_s += seconds


def scenario_with(base: Scenario, changes: Mapping[str, Any]) -> Scenario:
    """A scenario with some values changed, refusing a key it does not have."""
    allowed = {f.name for f in fields(Scenario)}
    bad = set(changes) - allowed
    if bad:
        raise StemfocusError(f"unknown scenario key: {', '.join(sorted(bad))}")
    return Scenario(**{**{f.name: getattr(base, f.name) for f in fields(Scenario)}, **changes})


__all__ = ["Scenario", "SimColumn", "scenario_with"]
