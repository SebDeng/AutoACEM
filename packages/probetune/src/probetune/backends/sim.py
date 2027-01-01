"""A simulated corrector and column, built from what a real one was measured to do.

It speaks the gateway's methods in the gateway's shapes, so everything above the socket (the
policy, the ledger, the driver, the engine) runs as it does on a column. It is not optics: a
reading is the true state plus measured noise, a Fast reading adds the measured aliases, and the
first write after a reload lands with the measured kick. So it can rehearse a procedure and test
the tool's logic, and it can show what the tool would do under an assumption. It cannot tell you
what a column will do.

For a fine tune it also renders frames of a crystal: the probe its coefficients imply, on a lattice,
with shot noise. That is what the coefficients would do to round columns. It knows nothing of a
real crystal's thickness, channelling or damage.

The numbers live in a scenario file (``profiles/sim_*.toml``).
"""

from __future__ import annotations

import json
import math
import random
import time
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ProbetuneError, RunFailed
from ..offsets import OffsetBook
from ..profile import Profile
from ..terms import SCALAR
from .ceos_rpc import METHOD_NOT_FOUND, CeosRpcError


@dataclass(frozen=True)
class Alias:
    """How a high order aliases into a Fast reading of a low term."""

    source: str
    per_unit: complex
    conjugate: bool


@dataclass(frozen=True)
class Crystal:
    """What a frame of the crystal looks like, and how the two knobs reach the probe."""

    a_nm: float = 0.3905
    rotation_deg: float = 10.1
    #: Fractional position in the cell, and how much each column scatters.
    motif: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 1.0),)
    background: float = 0.35
    efficiency: float = 0.12
    #: How wide a column is under a perfect probe: what the specimen itself adds.
    column_sigma_pm: float = 0.0
    #: How the scan's calibration changes with the field, per unit of ln(field).
    stretch_per_ln_field: float = 0.0
    stig_m_per_unit: float = 0.8e-6
    focus_gain: float = 1.24
    drift_nm_per_frame: float = 0.01
    frame_overhead_s: float = 0.5
    a2_to_a1: tuple[float, float] = (0.0, 0.0)
    start: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, table: Mapping[str, Any]) -> Crystal:
        t = dict(table)
        start = _pairs(t.pop("start", {}))
        motif = tuple((float(a), float(b), float(c)) for a, b, c in t.pop("motif", ((0, 0, 1),)))
        pairs = {"a2_to_a1": (float(t["a2_to_a1"][0]), float(t["a2_to_a1"][1]))} if "a2_to_a1" in t else {}
        floats = {k: float(v) for k, v in t.items() if k not in pairs}
        return cls(motif=motif, start=start, **pairs, **floats)


@dataclass(frozen=True)
class Scenario:
    """Where the simulated column starts, and how it behaves."""

    name: str
    start: Mapping[str, tuple[float, float]]
    first_write_kick: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    aliases: Mapping[str, Alias] = field(default_factory=dict)
    fast_constant: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    fast_noise_ratio: float = 0.5
    standard_s: float = 102.0
    fast_s: float = 45.0
    c1a1_s: float = 19.0
    write_s: float = 3.0
    probe_px: float = 20.0
    focus_px_per_m: float = 0.0
    gain: Mapping[str, float] = field(default_factory=dict)
    #: The high orders where a tune leaves them: what a kept offset was measured on.
    tuned: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    crystal: Crystal | None = None

    @classmethod
    def load(cls, source: str | Path) -> Scenario:
        path = Path(source)
        if not path.exists():
            shipped = resources.files("probetune") / "profiles" / f"{source}.toml"
            if not shipped.is_file():
                raise ProbetuneError(f"no scenario at {source} and none shipped by that name")
            path = Path(str(shipped))
        d = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(d, name=path.stem)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, name: str = "") -> Scenario:
        known = {
            "scenario", "start", "first_write_kick", "aliases", "fast_constant", "timing",
            "gain", "tuned", "crystal",
        }
        unknown = set(d) - known
        if unknown:
            raise ProbetuneError(f"unknown scenario section: {', '.join(sorted(unknown))}")
        head, timing = dict(d.get("scenario", {})), dict(d.get("timing", {}))
        aliases = {
            term: Alias(
                source=str(a["source"]),
                per_unit=complex(*a["per_unit"]),
                conjugate=bool(a.get("conjugate", False)),
            )
            for term, a in d.get("aliases", {}).items()
        }
        return cls(
            name=str(head.pop("name", name)),
            start=_pairs(d.get("start", {})),
            first_write_kick=_pairs(d.get("first_write_kick", {})),
            aliases=aliases,
            fast_constant=_pairs(d.get("fast_constant", {})),
            gain={k: float(v) for k, v in d.get("gain", {}).items()},
            tuned=_pairs(d.get("tuned", {})),
            crystal=Crystal.from_dict(d["crystal"]) if "crystal" in d else None,
            **{k: float(v) for k, v in head.items()},
            **{k: float(v) for k, v in timing.items()},
        )


def _pairs(table: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    return {k: (float(v[0]), float(v[1])) for k, v in table.items()}


class SimColumn:
    """A blanker, a field, and for a fine tune the frames and the two knobs. Starts blanked.

    A frame opens the beam and leaves it open, so a driver that forgets to blank is caught.
    """

    label = "simulator"
    can_image = True

    def __init__(self, field_m: float | None, *, fail_to_blank: bool = False) -> None:
        self.field_m = field_m
        self.blanked = True
        self.fail_to_blank = fail_to_blank
        self.unblanks = 0
        self.frames = 0
        self.stig = [0.0, 0.0]
        self.defocus = 0.0
        #: ``(size_px, dwell_s, field_m) -> frame``, from the gateway that holds the probe's state.
        self.renderer: Any = None
        #: Called after the stigmator or the objective moves, to keep them across processes.
        self.moved: Any = None

    def blank(self) -> None:
        if not self.fail_to_blank:
            self.blanked = True

    def unblank(self) -> None:
        self.blanked = False
        self.unblanks += 1

    def is_blanked(self) -> bool | None:
        return self.blanked

    def field_of_view_m(self) -> float | None:
        return self.field_m

    def set_field_of_view_m(self, value: float) -> None:
        self.field_m = float(value)

    def acquire_frame(self, size_px: int, dwell_s: float) -> np.ndarray:
        if self.renderer is None or self.field_m is None:
            raise RunFailed("this simulated column has no crystal to scan")
        self.blanked = False
        self.frames += 1
        return self.renderer(size_px, dwell_s, self.field_m)

    def stigmator(self) -> tuple[float, float]:
        return self.stig[0], self.stig[1]

    def set_stigmator(self, x: float, y: float) -> None:
        self.stig = [float(x), float(y)]
        if self.moved is not None:
            self.moved()

    def defocus_m(self) -> float:
        return self.defocus

    def set_defocus_m(self, value: float) -> None:
        self.defocus = float(value)
        if self.moved is not None:
            self.moved()


#: The bins of the simulator's unit cell, and how many cells a probe is computed over.
_CELL_BINS = 128
_CELLS_ACROSS = 4
_PROBE_TERMS = ("C1", "A1", "B2", "A2", "C3", "S3", "A3", "B4", "D4", "A4")
_ELEMENTARY_CHARGE = 1.602176634e-19


class SimGateway:
    """``(method, params, timeout_s) -> result``, like ``ceos_rpc.call`` bound to a host.

    ``clock`` is virtual: each call adds its measured duration. With ``speed`` it also sleeps that
    duration divided by ``speed``, so a window can be watched. Pass ``path`` and the state persists
    as JSON, so one command-line call sees what the last one wrote.
    """

    def __init__(
        self,
        scenario: Scenario,
        profile: Profile,
        column: SimColumn,
        *,
        seed: int | None = 0,
        exposure_s: float | None = None,
        speed: float | None = None,
        mode: str = "STEM",
        path: Path | None = None,
    ) -> None:
        self.scenario = scenario
        self.profile = profile
        self.column = column
        self.exposure_s = exposure_s
        self.speed = speed
        self.mode = mode
        self.path = None if path is None else Path(path)
        self.now_s = 0.0
        self._rng = np.random.default_rng(seed)
        self.state = {k: complex(*v) for k, v in scenario.start.items()}
        self.kicked = False
        self.writes = 0
        self.on_crystal = False
        self._cell_cache: tuple[Any, np.ndarray] | None = None
        self._drift = np.zeros(2)
        column.renderer = self.frame
        column.moved = self._save
        if self.path is not None and self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.state = {k: complex(*v) for k, v in saved["state"].items()}
            self.kicked = bool(saved.get("kicked", False))
            self.on_crystal = bool(saved.get("on_crystal", False))
            column.stig = list(saved.get("stig", column.stig))
            column.defocus = float(saved.get("defocus", column.defocus))

    def clock(self) -> float:
        return self.now_s

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "kicked": self.kicked,
            "on_crystal": self.on_crystal,
            "stig": self.column.stig,
            "defocus": self.column.defocus,
            "state": {k: [v.real, v.imag] for k, v in self.state.items()},
        }
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def _spend(self, seconds: float) -> None:
        self.now_s += seconds
        if self.speed:
            time.sleep(seconds / self.speed)

    def reload(self) -> None:
        """What reloading the routine alignment does: back to the start, and a kick to come."""
        self.state = {k: complex(*v) for k, v in self.scenario.start.items()}
        self.kicked = False
        self.on_crystal = False
        self.column.stig, self.column.defocus = [0.0, 0.0], 0.0
        self._save()

    def start_crystal(self) -> None:
        """Stand on the crystal after a good tune, unless already there: a second fine tune on the
        simulator starts where the first one left it."""
        if self.on_crystal:
            return
        if self.scenario.crystal is None:
            raise ProbetuneError(f"the scenario {self.scenario.name!r} has no [crystal]")
        tuned = {k: complex(*v) for k, v in self.scenario.tuned.items()}
        self.state = {**tuned, **{k: complex(*v) for k, v in self.scenario.crystal.start.items()}}
        self.kicked = True
        self.on_crystal = True
        self.column.stig, self.column.defocus = [0.0, 0.0], 0.0
        self._save()

    def _probe_now(self) -> dict[str, list[float]]:
        """The coefficients the beam has, the two knobs included."""
        crystal = self.scenario.crystal
        assert crystal is not None
        stig = complex(*self.column.stig)
        state = {k: self.state.get(k, 0j) for k in _PROBE_TERMS}
        state["A1"] += crystal.stig_m_per_unit * stig
        state["C1"] += crystal.focus_gain * self.column.defocus
        return {k: [v.real, v.imag] for k, v in state.items()}

    def _cell(self, coef: Mapping[str, list[float]]) -> np.ndarray:
        """The lattice under this probe, one cell: mean 1, as a probe keeps its current."""
        key = tuple((k, tuple(v)) for k, v in sorted(coef.items()))
        if self._cell_cache is not None and self._cell_cache[0] == key:
            return self._cell_cache[1]
        crystal = self.scenario.crystal
        assert crystal is not None
        b, across = _CELL_BINS, _CELLS_ACROSS
        probe, px_m = self.profile.probe.image(
            coef, n=b * across, field_m=across * crystal.a_nm * 1e-9
        )
        folded = probe.reshape(across, b, across, b).sum(axis=(0, 2))
        folded = folded / folded.sum() * b**2
        # The source and the chromatic blur, as the D50 adds them: a D50 is 2.355 sigma.
        model = self.profile.probe
        source = math.hypot(model.source_pm, model.chromatic_pm) / 2.355
        sigma_m = math.hypot(source, crystal.column_sigma_pm) * 1e-12
        k = np.fft.fftfreq(b, d=px_m)
        kx, ky = np.meshgrid(k, k)
        blur = np.exp(-2 * (np.pi * sigma_m) ** 2 * (kx**2 + ky**2))
        folded = np.fft.ifft2(np.fft.fft2(folded) * blur).real
        total = sum(w for _, _, w in crystal.motif)
        cell = np.full((b, b), float(crystal.background))
        for u, v, weight in crystal.motif:
            cell += weight / total * np.roll(folded, (round(v * b), round(u * b)), axis=(0, 1))
        self._cell_cache = (key, cell)
        return cell

    def frame(self, size_px: int, dwell_s: float, field_m: float) -> np.ndarray:
        """One frame of the crystal under the probe the state implies, with shot noise."""
        crystal = self.scenario.crystal
        if crystal is None or not self.on_crystal:
            raise RunFailed("the simulator is not on a crystal: start_crystal first")
        self._spend(size_px**2 * dwell_s + crystal.frame_overhead_s)
        cell = self._cell(self._probe_now())
        self._drift += self._rng.normal(0.0, crystal.drift_nm_per_frame, 2)
        px_nm = field_m * 1e9 / size_px
        px_nm *= 1.0 + crystal.stretch_per_ln_field * math.log(field_m / 1e-8)
        turn = math.radians(crystal.rotation_deg)
        yy, xx = np.mgrid[:size_px, :size_px]
        x, y = xx * px_nm + self._drift[0], yy * px_nm + self._drift[1]
        u = (x * math.cos(turn) + y * math.sin(turn)) / crystal.a_nm
        v = (-x * math.sin(turn) + y * math.cos(turn)) / crystal.a_nm
        b = cell.shape[0]
        mean = cell[(v * b).astype(int) % b, (u * b).astype(int) % b]
        current_pa = self.profile.dose.current_pa or 50.0
        per_pixel = current_pa * 1e-12 * dwell_s / _ELEMENTARY_CHARGE * crystal.efficiency
        return self._rng.poisson(mean * per_pixel).astype(float)

    def inject(self, values: Mapping[str, complex]) -> None:
        """Add to the true state, as an unknown excursion would."""
        for k, v in values.items():
            self.state[k] = self.state.get(k, 0j) + complex(v)
        self._save()

    def _noise(self, term: str, sigma: Mapping[str, float], ratio: float = 1.0) -> complex:
        s = sigma.get(term, 0.0) * ratio
        if not s:
            return 0j
        dx, dy = self._rng.normal(0.0, s, 2)
        return 0j + dx if term in SCALAR else complex(dx, dy)

    def _probe_px(self) -> float:
        return self.scenario.probe_px + self.scenario.focus_px_per_m * abs(
            self.state.get("C1", 0j).real
        )

    def _tableau(self, kind: str) -> dict[str, Any]:
        sigma = self.profile.sigma(self.exposure_s)
        if kind == "Fast":
            ratio = self.scenario.fast_noise_ratio
            out: dict[str, Any] = {}
            for term in self.profile.planner.fast_terms:
                v = self.state.get(term, 0j) + self._noise(term, sigma, ratio)
                alias = self.scenario.aliases.get(term)
                if alias is not None:
                    high = self.state.get(alias.source, 0j)
                    v += alias.per_unit * (high.conjugate() if alias.conjugate else high)
                constant = self.scenario.fast_constant.get(term)
                if constant is not None:
                    v += complex(*constant)
                out[term] = v
        else:
            out = {term: v + self._noise(term, sigma) for term, v in self.state.items()}
        reply: dict[str, Any] = {
            term: [v.real, 0.0] if term in SCALAR else [v.real, v.imag] for term, v in out.items()
        }
        reply["FWHM"] = [self._probe_px(), 0.0]
        return {"aberrations": reply}

    def _measure(self, kind: str, seconds: float) -> dict[str, Any]:
        self._spend(seconds)
        if self.column.blanked:
            raise CeosRpcError(-32000, "Image contrast too low")
        return self._tableau(kind)

    def _write(self, name: str, value: list[float]) -> dict[str, Any]:
        self._spend(self.scenario.write_s)
        vx, vy = value[0], value[1] if len(value) > 1 else 0.0
        gain = self.scenario.gain.get(name, self.profile.gain.get(name, 1.0))
        self.state[name] = self.state.get(name, 0j) - gain * complex(vx, vy)
        self.writes += 1
        if name == "A2" and self.on_crystal and self.scenario.crystal is not None:
            coupling = complex(*self.scenario.crystal.a2_to_a1)
            self.state["A1"] = self.state.get("A1", 0j) + coupling * gain * complex(vx, vy)
        if not self.kicked:
            self.kicked = True
            self.inject({k: complex(*v) for k, v in self.scenario.first_write_kick.items()})
        self._save()
        return {"applied": name}

    def __call__(self, method: str, params: dict[str, Any] | None, timeout_s: float) -> Any:
        if method == "getInfo":
            return {
                "host": "simulator",
                "mode": self.mode,
                "version": "sim",
                "correctorType": "SIM",
                "kernelVersion": "0",
                "currentSetting": self.scenario.name,
            }
        if method == "measureC1A1":
            return self._measure("Standard", self.scenario.c1a1_s)
        if method == "acquireTableau":
            kind = str((params or {}).get("tabType", "Standard"))
            seconds = self.scenario.fast_s if kind == "Fast" else self.scenario.standard_s
            return self._measure(kind, seconds)
        if method == "correctAberration":
            p = params or {}
            return self._write(str(p["name"]), [float(v) for v in p["value"]])
        raise CeosRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def seed_offsets(self, book: OffsetBook, exposure_s: float | None) -> None:
        """Book the offset of the tuned state, if the book has none yet.

        A stored offset is measured where a tune ends up, which is why it can correct one that has
        not got there yet.
        """
        if book.stored(exposure_s) is not None:
            return
        tuned = self.scenario.tuned
        offset = {}
        for term in self.profile.planner.fast_terms:
            v = 0j
            alias = self.scenario.aliases.get(term)
            if alias is not None:
                high = complex(*tuned.get(alias.source, (0.0, 0.0)))
                v += alias.per_unit * (high.conjugate() if alias.conjugate else high)
            constant = self.scenario.fast_constant.get(term)
            if constant is not None:
                v += complex(*constant)
            offset[term] = [v.real, 0.0] if term in SCALAR else [v.real, v.imag]
        book.keep(offset, exposure_s, f"the simulator's tuned state ({self.scenario.name})")


def random_injection(
    sizes_m: Mapping[str, float], *, rng: random.Random | None = None
) -> dict[str, complex]:
    """Unknown terms of these sizes at random phases; a scalar takes a random sign.

    The caller keeps the result sealed: a blind test is judged before anyone reads it.
    """
    r = rng or random.SystemRandom()
    out: dict[str, complex] = {}
    for term, size in sizes_m.items():
        if term in SCALAR:
            out[term] = complex(size if r.random() < 0.5 else -size)
        else:
            phase = 2 * math.pi * r.random()
            out[term] = complex(size * math.cos(phase), size * math.sin(phase))
    return out


__all__ = ["Alias", "Crystal", "Scenario", "SimColumn", "SimGateway", "random_injection"]
