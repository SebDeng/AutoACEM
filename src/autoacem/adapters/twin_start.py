"""Where a session begins: a column in some earlier state, drawn from a seed (DESIGN §3.39).

A session on a shared column begins from whatever state it was left in, not from one fixed
state. A start is drawn from a seed and laid down by ``TwinMicroscope.begin_from`` before anything
else happens, so a test can ask the same question from many beginnings, and a held-out seed
(``twin_release.held_out_seed``) gives a beginning no one has seen.

What is not drawn stays as the world's config has it; the list of those is at the end of this
docstring.

What is drawn:

- **The stage**: one of three kinds. At the origin (a reset), on the specimen and flat, or tilted
  onto a zone.
- **The optics**: TEM or STEM, about equally; a TEM magnification from the twin's table, which a
  column remembers in STEM too; a spot; the C2 aperture (C1 2000 and C3 1000 every time).
- **The STEM objective's focus**, up to +382 nm. A reload does not reset it.
- **The corrector's state after a reload**, which differs from day to day: the magnitudes of A1,
  B2, A2, C3 and WD over a span, each in the direction the world's measured case has; the other
  terms as measured. The corrector holds it at the start too.
- **The gun**: a flash advised or not, and the emission it shows; **the probe current** at the
  trial's STEM preset, 36 to 80 pA.
- **The HAADF**: in or out, its gain (19.6 to 33.0) and its offset (-1.752 to -1.32). Both act on
  the counts (DESIGN §3.14.1), so a start can leave the HAADF dark or its noise floor high.
- **The blanker**: blanked or not.

The same every time: valves closed, screen in, vacuum Ready, objective and SA apertures out,
TEM's projector imaging. On a column TEM keeps its own projector, apart from STEM's diffraction.
The twin keeps one projector for both modes, so a start leaves it imaging; drawing STEM's
diffraction into it would break the first TEM look.

Not drawn: the high tension (a different tension is a door, ``set_high_tension``), the holder
(``set_holder``), the scan rotation (the twin does not model it), the Panther's gains and
offsets, the beam and diffraction shifts, the TEM beam diameter and camera length, the time since
the last flash.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..instrument.types import OpticalMode, StagePosition

if TYPE_CHECKING:
    from .twin import TwinMicroscope

#: The three kinds of stage a session finds, and how often.
STAGE_KINDS = (("origin", 0.4), ("flat", 0.25), ("zone", 0.35))
#: At the origin: x, y within 3 um and z within 0.5 um of it, tilts within 0.02 deg.
ORIGIN_XY_UM, ORIGIN_Z_UM, ORIGIN_TILT_DEG = 3.0, 0.5, 0.02
#: On the specimen: within 400 um of the origin, Z from -45 to +5 um, flat within 0.1 deg.
LEFT_RADIUS_UM, LEFT_Z_UM, FLAT_TILT_DEG = 400.0, (-45.0, 5.0), 0.1
#: Tilted onto a zone: alpha and beta to 7 deg either way.
ZONE_TILT_DEG = 7.0
#: How often a start is in TEM; otherwise it is in STEM.
P_TEM = 4 / 7
#: The spots a start can have.
SPOTS = (1, 2, 4, 5, 6)
#: The C2 apertures a start can have, um.
C2_FOUND = ("150", "70", "50")
#: The STEM objective's focus at a start, nm.
STEM_FOCUS_NM = (0.0, 382.0)
#: The corrector's first reading after a reload, as magnitudes (m; WD in rad). C3's span reaches
#: the measured case's -3.74 um.
CORRECTOR_RELOAD = {
    "A1": (13.6e-9, 29.1e-9),
    "B2": (48.2e-9, 161.9e-9),
    "A2": (15.5e-9, 191.6e-9),
    "C3": (2.0e-6, 3.75e-6),
    "WD": (4.8e-3, 6.1e-3),
}
#: How often a flash is advised, and the emission the panel shows then and otherwise, uA.
P_FLASH_ADVISED = 3 / 8
EMISSION_ADVISED_UA, EMISSION_UA = (2.4, 3.3), (3.2, 4.3)
#: The probe current at the trial's STEM preset, A.
PROBE_CURRENT_A = (36e-12, 80e-12)
#: The HAADF's gain at a start.
HAADF_GAIN = (19.6, 33.0)
#: The HAADF's offset at a start, API units.
HAADF_OFFSET = (-1.752, -1.32)
#: How often a start is blanked.
P_BLANKED = 2 / 5
#: How often a start has the HAADF in.
P_HAADF_IN = 0.5
#: The detector a start puts in or out, and its gain.
HAADF = "HAADF"


@dataclass(frozen=True)
class Start:
    """A start: the state a session finds the column in. Plain values, so a truth can carry it."""

    seed: int
    stage_kind: str
    #: x, y, z in um; alpha, beta in deg.
    stage_um: tuple[float, float, float]
    tilt_deg: tuple[float, float]
    mode: str
    magnification: str
    spot: int
    c2: str
    stem_focus_nm: float
    #: Corrector terms the reload puts in (m; WD rad), as (x, y); empty for a twin without one.
    corrector_reload: dict[str, tuple[float, float]] = field(default_factory=dict)
    flash_advised: bool = False
    emission_ua: float = 0.0
    probe_current_pa: float = 0.0
    haadf_inserted: bool = False
    haadf_gain: float = 0.0
    blanked: bool = False
    #: ``None`` for a start drawn before the offset was (it is left as the world has it).
    haadf_offset: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["corrector_reload"] = {k: [v[0], v[1]] for k, v in self.corrector_reload.items()}
        return out

    def apply(self, twin: TwinMicroscope) -> None:
        """Lay this start down on ``twin`` through its own setters. ``begin_from`` calls it, with
        the writes kept out of the log and off the clock."""
        twin.set_column_valves(False)
        twin.set_screen_inserted(True)
        # The gun as the start has it (DESIGN §3.46), and the probe current drawn for the
        # trial's STEM preset, declared while the world is still at it (DESIGN §3.45): the spot
        # and C2 below then change it as the column's table does.
        if not twin._show_gun(
            emission_ua=self.emission_ua if self.emission_ua > 0.0 else None,
            advised=self.flash_advised,
        ):
            twin._states.emission_ua = self.emission_ua
            twin._states.flash_advised = self.flash_advised
        twin.set_probe_current(self.probe_current_pa * 1e-12)
        twin.set_optical_mode(OpticalMode.TEM)
        twin.set_magnification(self.magnification)
        twin.set_spot_size_index(self.spot)
        twin.set_aperture("C2", self.c2)
        for mechanism in ("objective", "SA"):
            twin.set_aperture(mechanism, None)
        twin.set_projector_mode("imaging")
        if self.mode == "stem":
            twin.set_optical_mode(OpticalMode.STEM)
        twin.set_defocus(self.stem_focus_nm * 1e-9)
        x, y, z = self.stage_um
        alpha, beta = self.tilt_deg
        # A single-tilt holder has no beta, so a start leaves it alone (DESIGN §3.37).
        tilt_b = None if twin._single_tilt() else math.radians(beta)
        twin.move_stage(
            StagePosition(x=x * 1e-6, y=y * 1e-6, z=z * 1e-6, alpha=math.radians(alpha), beta=tilt_b)
        )
        corrector = twin._config.corrector
        if corrector is not None and self.corrector_reload:
            reload = {**corrector.start, **self.corrector_reload}
            twin._config = twin._config.model_copy(
                update={"corrector": corrector.model_copy(update={"start": reload})}
            )
            twin.set_corrector_state(reload)
        twin.set_detector_inserted(HAADF, self.haadf_inserted)
        twin.set_detector_gain(HAADF, self.haadf_gain)
        if self.haadf_offset is not None:
            twin.set_control_value(f"detector_offset.{HAADF}", self.haadf_offset)
        if self.blanked:
            twin.blank_beam()
        else:
            twin.unblank_beam()


def _uniform(rng: np.random.Generator, span: tuple[float, float]) -> float:
    return float(rng.uniform(span[0], span[1]))


def _reload_state(rng: np.random.Generator, start: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """The corrector terms a reload puts in: each listed term's magnitude drawn over its
    span, in the direction the world's measured case has (C3, a real number, keeps its sign)."""
    out: dict[str, tuple[float, float]] = {}
    for term, span in CORRECTOR_RELOAD.items():
        if term not in start:
            continue
        x, y = (float(v) for v in start[term])
        size = _uniform(rng, span)
        norm = math.hypot(x, y)
        if norm == 0.0:
            out[term] = (size, 0.0)
        else:
            out[term] = (size * x / norm, size * y / norm)
    return out


def draw(seed: int, twin: TwinMicroscope) -> Start:
    """The start ``seed`` gives on ``twin`` (whose tables the draw reads: its magnifications,
    and the corrector's measured case). The same seed on the same world is the same start."""
    rng = np.random.default_rng([0x57A27, int(seed)])
    weights = np.array([w for _, w in STAGE_KINDS], dtype=np.float64)
    kind = str(rng.choice([k for k, _ in STAGE_KINDS], p=weights / weights.sum()))
    if kind == "origin":
        xy = rng.uniform(-ORIGIN_XY_UM, ORIGIN_XY_UM, size=2)
        z = rng.uniform(-ORIGIN_Z_UM, ORIGIN_Z_UM)
        tilt = rng.uniform(-ORIGIN_TILT_DEG, ORIGIN_TILT_DEG, size=2)
    else:
        r = LEFT_RADIUS_UM * math.sqrt(rng.uniform())
        phi = rng.uniform(0.0, 2.0 * math.pi)
        xy = np.array([r * math.cos(phi), r * math.sin(phi)])
        z = rng.uniform(*LEFT_Z_UM)
        bound = ZONE_TILT_DEG if kind == "zone" else FLAT_TILT_DEG
        tilt = rng.uniform(-bound, bound, size=2)
    mode = "tem" if rng.uniform() < P_TEM else "stem"
    labels = [m.label for m in twin.list_magnifications()]
    advised = bool(rng.uniform() < P_FLASH_ADVISED)
    corrector = twin._config.corrector
    return Start(
        seed=int(seed),
        stage_kind=kind,
        stage_um=(round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(z), 3)),
        tilt_deg=(round(float(tilt[0]), 4), round(float(tilt[1]), 4)),
        mode=mode,
        magnification=str(rng.choice(labels)),
        spot=int(rng.choice(SPOTS)),
        c2=str(rng.choice(C2_FOUND)),
        stem_focus_nm=round(_uniform(rng, STEM_FOCUS_NM), 2),
        corrector_reload={} if corrector is None else _reload_state(rng, corrector.start),
        flash_advised=advised,
        emission_ua=round(_uniform(rng, EMISSION_ADVISED_UA if advised else EMISSION_UA), 2),
        probe_current_pa=round(_uniform(rng, PROBE_CURRENT_A) * 1e12, 2),
        haadf_inserted=bool(rng.uniform() < P_HAADF_IN),
        haadf_gain=round(_uniform(rng, HAADF_GAIN), 2),
        blanked=bool(rng.uniform() < P_BLANKED),
        # Drawn last, so every draw before it is what it was before the offset was drawn.
        haadf_offset=round(_uniform(rng, HAADF_OFFSET), 3),
    )


def begin(twin: TwinMicroscope, seed: int) -> Start:
    """Draw the start ``seed`` gives and lay it down on ``twin`` (``begin_from``)."""
    start = draw(seed, twin)
    twin.begin_from(start)
    return start


__all__ = ["STAGE_KINDS", "Start", "begin", "draw"]
