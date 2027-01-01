"""A column's numbers, in one file: everything a tune needs to know that is not the method.

A profile is a TOML file. It holds the probe-forming setup, the field and validity window of a
tableau, each term's noise and gain, the planner's rules and the policy (what the tool may do to
the corrector, and the caps on it). Nothing about a particular column lives in the code.

The policy in a shipped profile is off. A site turns it on with a second, local file
(``load(..., policy="local.toml")``), so that a profile in a repository cannot drive a column by
itself. Unknown keys are refused: a misspelt cap must not pass as no cap.

What a write does (each term's gain, the turn it lands with, what it moves in other terms) is
measured, and measured again: a profile may take it from a response file (``[response] file``),
which keeps one entry per study and names the one in use. ``load(..., response="2026-11-07")`` runs
on another entry without editing the file.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .errors import ProbetuneError
from .probe import ProbeModel
from .terms import SCALAR, WRITABLE

#: The tableaux a corrector takes.
TABLEAU_TYPES: tuple[str, ...] = ("Fast", "Standard", "Enhanced")


class ProfileError(ProbetuneError):
    """A profile that cannot be used as written."""


@dataclass(frozen=True)
class Tableau:
    """How a tableau is taken, and when its reading counts."""

    angle_mrad: float = 40.0
    #: The field the corrector reads the probe at. At another field its numbers are not the probe's.
    field_m: float | None = None
    field_tolerance: float = 0.05
    #: A fit is valid only when its probe width is inside this window, pixels.
    probe_px: tuple[float, float] = (15.0, 25.0)
    #: The exposure ``noise_m`` was measured at, seconds.
    reference_exposure_s: float = 0.7


@dataclass(frozen=True)
class Planner:
    """The rules that turn a measured state into writes."""

    candidates: tuple[str, ...] = ("A2", "B2", "A1", "C3", "S3", "A3", "D4", "B4", "A4")
    #: High orders go by this fraction, whatever the noise.
    half_step: tuple[str, ...] = ("C3", "S3", "A3", "D4", "B4", "A4")
    half_step_fraction: float = 0.5
    #: Considered by the model, never written.
    never_write: tuple[str, ...] = ("S3",)
    #: A high order is written only when worth this much of the D50.
    high_min_gain_pm: float = 5.0
    #: Planning ends when no term is worth this much of the D50.
    min_gain_pm: float = 1.5
    #: A term within this many sigma of zero has nothing to correct.
    noise_floor_sigmas: float = 2.0
    #: What a Fast tableau measures.
    fast_terms: tuple[str, ...] = ("C1", "A1", "A2", "B2", "WD")
    #: What a quick round may write, beside WD and C1.
    quick_allowed: tuple[str, ...] = ("A2", "B2", "A1")


@dataclass(frozen=True)
class Dose:
    """Enough to book a tableau's dose on its field. Leave ``current_pa`` out to book none."""

    current_pa: float | None = None
    standard_images: int = 37
    fast_images: int = 15
    c1a1_images: int = 3
    c1a1_exposure_s: float = 0.7


@dataclass(frozen=True)
class Fine:
    """How a fine tune looks at the crystal. The defaults were set on SrTiO3 [001]."""

    #: The stack the columns' shape is read on: 1024 px of 10 nm puts 40 px on an STO cell.
    shape_field_m: float = 1.0e-8
    shape_frames: int = 8
    shape_dwell_s: float = 1e-6
    #: The single frame a stigmator or objective scan scores: the wider field spreads its dose.
    score_field_m: float = 3.706e-8
    score_dwell_s: float = 4e-6
    size_px: int = 1024
    #: The nudge A2's response is read with.
    a2_kick_m: float = 40e-9
    #: Under this A2 is left alone: round columns read about this much.
    min_shape: float = 0.02
    #: How alike the patches must be for a shape to be the probe's and not the place's.
    min_coherence: float = 0.9
    min_effect_ratio: float = 2.0
    #: Under this high-order score there is too little lattice to judge by.
    min_score: float = 1.5
    #: A write may cost the score this much. Columns can go round by losing their sharpness.
    max_score_drop: float = 0.2
    #: Read a response at a focus this near the best score, if the shape shows at one.
    focus_score_span: float = 0.6
    stig_step: float = 0.001
    focus_step_m: float = 4e-9
    rounds: int = 2
    #: What a run may give the centre of the field, for SrTiO3; 3e6 at 11 Mx already marks it.
    dose_budget_e_per_a2: float = 5e6
    bins: int = 64


@dataclass(frozen=True)
class Policy:
    """What the tool may do to the corrector. Off until a site turns it on."""

    measure: str = "off"
    writes: str = "off"
    semantics: str = "unknown"
    max_step_m: Mapping[str, float] = field(default_factory=dict)
    max_total_m: Mapping[str, float] = field(default_factory=dict)
    c1_value: str = "pair"
    call_timeout_s: float = 5.0
    measure_timeout_s: float = 300.0
    #: A site's own ``acquireTableau`` parameters, by tableau type, sent as written beside the type
    #: and the angle, which they may not replace. For a gateway whose default fit leaves out a term
    #: the planner needs.
    tableau_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: A site's E-stop flag: while this file exists, nothing is sent.
    stop_file: str | None = None
    #: The condenser stigmator and the objective, which only a fine tune moves.
    knobs: str = "off"
    #: Vendor units: it reads (0, 0) after a reload. A chosen limit, not a measured margin.
    max_stig: float = 0.006
    #: Past this the height is wrong, and it is corrected by Z.
    max_focus_m: float = 500e-9

    def __post_init__(self) -> None:
        _choice("policy.knobs", self.knobs, ("off", "on"))
        for label, value in (
            ("max_stig", self.max_stig),
            ("max_focus_m", self.max_focus_m),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ProfileError(f"policy.{label}: a cap is positive, not {value!r}")
        _choice("policy.measure", self.measure, ("off", "on"))
        _choice("policy.writes", self.writes, ("off", "sign_test", "on"))
        _choice("policy.semantics", self.semantics, ("unknown", "offset", "compensate"))
        _choice("policy.c1_value", self.c1_value, ("pair", "single"))
        for label, table in (("max_step_m", self.max_step_m), ("max_total_m", self.max_total_m)):
            for name, value in table.items():
                if name not in WRITABLE:
                    raise ProfileError(f"policy.{label}: {name} is not a writable term")
                if not (math.isfinite(value) and value > 0.0):
                    raise ProfileError(f"policy.{label}.{name}: a cap is positive, not {value!r}")
        _check_tableau_params(self.tableau_params)


def _check_tableau_params(by_type: Any) -> None:
    label = "policy.tableau_params"
    if not isinstance(by_type, Mapping):
        raise ProfileError(f"{label} is a table, not {by_type!r}")
    for tab_type, params in by_type.items():
        if tab_type not in TABLEAU_TYPES:
            raise ProfileError(f"{label} is by {', '.join(TABLEAU_TYPES)}, not {tab_type!r}")
        if not isinstance(params, Mapping):
            raise ProfileError(f"{label}.{tab_type} is a table of parameters, not {params!r}")
        held = [k for k in params if str(k).casefold() in ("tabtype", "angle")]
        if held:
            raise ProfileError(
                f"{label}.{tab_type} may not set {', '.join(held)}: the tool sends the type and "
                "the profile's angle itself"
            )
        try:
            json.dumps(dict(params), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ProfileError(f"{label}.{tab_type} cannot be sent as JSON: {exc}") from exc


def _choice(label: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ProfileError(f"{label} is one of {', '.join(allowed)}, not {value!r}")


@dataclass(frozen=True)
class Profile:
    """One column's numbers."""

    name: str
    probe: ProbeModel
    noise_m: Mapping[str, float]
    gain: Mapping[str, float]
    tableau: Tableau = Tableau()
    planner: Planner = Planner()
    policy: Policy = Policy()
    dose: Dose = Dose()
    fine: Fine = Fine()
    #: The targets the tables show, metres.
    targets_m: Mapping[str, float] = field(default_factory=dict)
    source: str = ""
    #: A write of a two-component term lands turned by this much, degrees, counter-clockwise in the
    #: tableau's (x, y). Absent: no turn.
    turn_deg: Mapping[str, float] = field(default_factory=dict)
    #: What a write of one term does to another: ``(from, to)`` -> ``M``, so that ``to`` changes by
    #: ``-M @ sent`` (rows ``to``'s components, columns ``from``'s, SI per SI). The planner uses it
    #: only when a tune asks (``TuneConfig.couplings``).
    coupling: Mapping[tuple[str, str], tuple[tuple[float, ...], ...]] = field(default_factory=dict)
    #: Where the gains came from: ``file#entry``; empty when the profile's own [gain] holds them.
    response: str = ""

    def __post_init__(self) -> None:
        needed = (*self.planner.candidates, "WD", "C1")
        missing = [k for k in needed if k not in self.noise_m or k not in self.gain]
        if missing:
            raise ProfileError(f"no noise or gain for {', '.join(missing)}")
        for table, label in ((self.noise_m, "noise_m"), (self.gain, "gain")):
            for name, value in table.items():
                if not (math.isfinite(value) and value > 0.0):
                    raise ProfileError(f"{label}.{name} is positive, not {value!r}")
        for name, value in self.turn_deg.items():
            if name not in WRITABLE or name in SCALAR:
                raise ProfileError(f"turn_deg.{name}: a turn is for a two-component writable term")
            if not math.isfinite(value):
                raise ProfileError(f"turn_deg.{name} is a number of degrees, not {value!r}")
        for (src, dst), matrix in self.coupling.items():
            if src not in WRITABLE or dst not in WRITABLE or src == dst:
                raise ProfileError(f"coupling {src} -> {dst}: two different writable terms")
            rows, cols = (1 if dst in SCALAR else 2), (1 if src in SCALAR else 2)
            m = np.asarray(matrix, dtype=float)
            if m.shape != (rows, cols) or not np.isfinite(m).all():
                raise ProfileError(
                    f"coupling {src} -> {dst}: a finite {rows} x {cols} matrix, not {matrix!r}"
                )
        lo, hi = self.tableau.probe_px
        if not 0.0 < lo < hi:
            raise ProfileError(f"tableau.probe_px is a window, not {self.tableau.probe_px!r}")

    def sigma(self, exposure_s: float | None = None, scale: float | None = None) -> dict[str, float]:
        """Each term's noise per component at this exposure: photon noise unless ``scale`` says."""
        if scale is None:
            ref = self.tableau.reference_exposure_s
            scale = 1.0 if exposure_s is None else math.sqrt(ref / exposure_s)
        return {k: v * scale for k, v in self.noise_m.items()}

    def to_dict(self) -> dict[str, Any]:
        """The whole profile, for a run's record: what rules this run was made under."""
        out = asdict(self)
        out["noise_m"], out["gain"] = dict(self.noise_m), dict(self.gain)
        out["targets_m"], out["turn_deg"] = dict(self.targets_m), dict(self.turn_deg)
        out["coupling"] = {f"{a}->{b}": [list(r) for r in m] for (a, b), m in self.coupling.items()}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, name: str = "") -> Profile:
        known = {
            "profile", "probe", "tableau", "noise_m", "gain", "planner", "policy", "dose",
            "targets_m", "fine", "turn_deg", "coupling",
        }
        unknown = set(data) - known
        if unknown:
            raise ProfileError(f"unknown profile section: {', '.join(sorted(unknown))}")
        head = dict(data.get("profile", {}))
        title = str(head.pop("name", name))
        source = str(head.pop("source", ""))
        response = str(head.pop("response", ""))
        if head:
            raise ProfileError(f"unknown [profile] key: {', '.join(sorted(head))}")
        return cls(
            name=title,
            source=source,
            response=response,
            probe=_probe(data.get("probe", {})),
            noise_m=_floats(data.get("noise_m", {})),
            gain=_floats(data.get("gain", {})),
            turn_deg=_floats(data.get("turn_deg", {})),
            coupling=_couplings(data.get("coupling", [])),
            targets_m=_floats(data.get("targets_m", {})),
            tableau=_build(Tableau, data.get("tableau", {}), "tableau", tuples=("probe_px",)),
            planner=_build(
                Planner,
                data.get("planner", {}),
                "planner",
                tuples=("candidates", "half_step", "never_write", "fast_terms", "quick_allowed"),
            ),
            policy=_policy(data.get("policy", {})),
            dose=_build(Dose, data.get("dose", {}), "dose"),
            fine=_build(Fine, data.get("fine", {}), "fine"),
        )

    @classmethod
    def load(
        cls,
        source: str | Path,
        *,
        policy: str | Path | None = None,
        response: str | None = None,
    ) -> Profile:
        """A profile by path or by the name of a shipped one, with a local policy over it.

        ``response`` names an entry of the profile's response file to run on instead of the one the
        file says is in use.
        """
        path = _resolve(source)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if policy is not None:
            local = tomllib.loads(Path(policy).read_text(encoding="utf-8"))
            unknown = set(local) - {"policy"}
            if unknown:
                raise ProfileError(f"a policy file holds [policy] only, not {sorted(unknown)}")
            merged = {**data.get("policy", {}), **local.get("policy", {})}
            data = {**data, "policy": merged}
        if "response" in data:
            data = _with_response(data, path, response)
        elif response is not None:
            raise ProfileError(f"an entry {response!r} was asked for, but {path.name} has no "
                               "[response] file")
        return cls.from_dict(data, name=path.stem)


@dataclass(frozen=True)
class ResponseEntry:
    """One study's measurement of what a write does."""

    id: str
    source: str
    gain: Mapping[str, float]
    turn_deg: Mapping[str, float]
    coupling: list[Mapping[str, Any]]


def read_response(path: str | Path, entry: str | None = None) -> tuple[ResponseEntry, list[str]]:
    """The entry of a response file in use (or the one named), and every entry's id, oldest first."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(data) - {"use", "entry"}
    if unknown:
        raise ProfileError(f"{Path(path).name}: unknown key {', '.join(sorted(unknown))}")
    entries = data.get("entry", [])
    ids = [str(e.get("id", "")) for e in entries]
    if not entries or "" in ids or len(set(ids)) != len(ids):
        raise ProfileError(f"{Path(path).name}: entries need ids, each once")
    want = entry if entry is not None else data.get("use")
    if want not in ids:
        raise ProfileError(f"{Path(path).name}: no entry {want!r} (it has {', '.join(ids)})")
    e = dict(entries[ids.index(want)])
    # ``recorded`` keeps what a study measured and the tune does not use (an anisotropy, a
    # quadratic part): it is the record's, so it is not checked.
    allowed = {"id", "date", "source", "note", "gain", "turn_deg", "coupling", "recorded"}
    extra = set(e) - allowed
    if extra:
        raise ProfileError(f"{Path(path).name} entry {want}: unknown key {', '.join(sorted(extra))}")
    return (
        ResponseEntry(
            id=str(want),
            source=str(e.get("source", "")),
            gain=_floats(e.get("gain", {})),
            turn_deg=_floats(e.get("turn_deg", {})),
            coupling=list(e.get("coupling", [])),
        ),
        ids,
    )


def _with_response(data: Mapping[str, Any], path: Path, entry: str | None) -> dict[str, Any]:
    spec = dict(data["response"])
    file = spec.pop("file", None)
    if spec or not file:
        raise ProfileError("[response] holds file only")
    for section in ("gain", "turn_deg", "coupling"):
        if section in data:
            raise ProfileError(
                f"a profile takes [{section}] from its own table or from a [response] file, not both"
            )
    rpath = _resolve_response(str(file), path)
    e, _ = read_response(rpath, entry)
    out = {k: v for k, v in data.items() if k != "response"}
    out["gain"], out["turn_deg"], out["coupling"] = dict(e.gain), dict(e.turn_deg), e.coupling
    out["profile"] = {**data.get("profile", {}), "response": f"{rpath.name}#{e.id}"}
    return out


def _resolve_response(file: str, profile_path: Path) -> Path:
    name = file if file.endswith(".toml") else f"{file}.toml"
    for candidate in (profile_path.parent / name, Path(name)):
        if candidate.is_file():
            return candidate
    shipped = resources.files("probetune") / "profiles" / name
    if shipped.is_file():
        return Path(str(shipped))
    raise ProfileError(f"no response file {name} beside {profile_path.name} or shipped")


def _couplings(rows: Any) -> dict[tuple[str, str], tuple[tuple[float, ...], ...]]:
    out: dict[tuple[str, str], tuple[tuple[float, ...], ...]] = {}
    for row in rows:
        r = dict(row)
        try:
            key = (str(r.pop("from")), str(r.pop("to")))
            matrix = tuple(tuple(float(x) for x in line) for line in r.pop("matrix"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProfileError(f"a coupling has from, to and a matrix of numbers: {row!r}") from exc
        unknown = set(r) - {"z", "note"}
        if unknown:
            raise ProfileError(f"coupling {key[0]} -> {key[1]}: unknown key {sorted(unknown)}")
        if key in out:
            raise ProfileError(f"coupling {key[0]} -> {key[1]} is given twice")
        out[key] = matrix
    return out


def _resolve(source: str | Path) -> Path:
    path = Path(source)
    if path.exists():
        return path
    shipped = resources.files("probetune") / "profiles" / f"{source}.toml"
    if shipped.is_file():
        return Path(str(shipped))
    raise ProfileError(f"no profile at {source} and none shipped by that name")


def _floats(table: Mapping[str, Any]) -> dict[str, float]:
    return {str(k): float(v) for k, v in table.items()}


def _probe(table: Mapping[str, Any]) -> ProbeModel:
    t = dict(table)
    try:
        model = ProbeModel(
            alpha_rad=float(t.pop("alpha_mrad")) * 1e-3,
            kv=float(t.pop("kv")),
            source_pm=float(t.pop("source_pm", 0.0)),
            chromatic_pm=float(t.pop("chromatic_pm", 0.0)),
            grid=int(t.pop("grid", 512)),
            tmax_rad=float(t.pop("tmax_rad", 0.12)),
        )
    except KeyError as exc:
        raise ProfileError(f"[probe] needs {exc.args[0]}") from exc
    if t:
        raise ProfileError(f"unknown [probe] key: {', '.join(sorted(t))}")
    return model


def _policy(table: Mapping[str, Any]) -> Policy:
    t = dict(table)
    t["max_step_m"] = _floats(t.get("max_step_m", {}))
    t["max_total_m"] = _floats(t.get("max_total_m", {}))
    return _build(Policy, t, "policy")


def _build(kind: Any, table: Mapping[str, Any], label: str, tuples: tuple[str, ...] = ()) -> Any:
    allowed = kind.__dataclass_fields__
    unknown = set(table) - set(allowed)
    if unknown:
        raise ProfileError(f"unknown [{label}] key: {', '.join(sorted(unknown))}")
    values = {k: tuple(v) if k in tuples else v for k, v in table.items()}
    return kind(**values)


__all__ = [
    "TABLEAU_TYPES",
    "Dose",
    "Fine",
    "Planner",
    "Policy",
    "Profile",
    "ProfileError",
    "ResponseEntry",
    "Tableau",
    "read_response",
]
