"""The column's facts the twin is built from, in the twin's own module (DESIGN §3.41).

**Why here.** Nearly every model of the twin needs numbers measured on a column: the probe
currents by spot, gun lens and C2; the HAADF's counts per electron at a gain; how fast the
emission falls after a flash. `config.py` names a preset (`TwinBackendConfig.facts`), and the
facts themselves live here, where a new model adds its own without touching `config.py`.

**What a fact is.** A measured or adopted number (or table) the twin's physics reads, with its
unit and its source. A fact is not a switch: whether a model runs is the world's (its config),
what the column measured is the preset's. A world may set a fact otherwise
(`TwinBackendConfig.facts_overrides`), for a benchmark's column that differs from this one; an
override must name a fact the preset has and keep its kind (a number for a number, a table whose
rows are what the preset's rows are).

**Where it is checked.** `config.py` may not import the twin, so a preset's name and a world's
overrides are checked here, when the twin is built (`resolve`), as the illumination rules are
at the first exposure. A typo fails there, with the names it could have meant.

**Release.** This module is one of `adapters/twin*.py`, so its facts are in the twin's
fingerprint (`twin_release.twin_fingerprint`); a world's preset name and overrides are in the
world's (`world_fingerprint` dumps every backend field).

A piece reads a fact through the twin: ``twin.facts.value("detector.haadf.counts_per_electron")``.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Fact:
    """One fact: its value (a number, a string, or a table as nested lists or a mapping), its
    unit, and where it comes from (a measurement, an estimate, a derivation)."""

    value: Any
    unit: str
    source: str


#: The presets by name. Each maps a dotted key (``area.thing``) to its fact. A new model adds the
#: facts it reads here, each with its source.
PRESETS: dict[str, dict[str, Fact]] = {
    # A Spectra Ultra: a 300 kV probe-corrected column with a cold FEG.
    "acem-spectra-ultra": {
        # -- STEM detector levels (DESIGN §3.14.1, twin_levels) ---------------------------------
        "detector.gain_exponent": Fact(
            5.0,
            "",
            "an estimate from two gain settings, which bracket it at 4.3-5.5, not a measurement "
            "on one field: counts per electron go as gain ** n. The dark level is taken not to "
            "move with the gain. Applied to the Panther too, whose law is not recorded",
        ),
        "detector.haadf.offset": Fact(
            -1.752,
            "API units",
            "measured on a 300 kV probe-corrected column",
        ),
        "detector.haadf.dark_counts": Fact(
            1450.0,
            "counts",
            "the level of an empty field at the offset above, measured on a 300 kV "
            "probe-corrected column",
        ),
        "detector.haadf.counts_per_offset": Fact(
            15938.0,
            "counts per unit of offset",
            "an estimate: a straight line through the dark levels at two offsets, 1450 counts at "
            "-1.752 and about 8335 at -1.32: (8335 - 1450) / 0.432",
        ),
        "detector.haadf.counts_per_electron": Fact(
            73.2,
            "counts per detected electron at gain 33 and 2 us, before the fast-axis filter",
            "derived, the twin's own calibration, the one its declared world counts at: the trial "
            "world's full scale over its electrons, 80000 / (87.5 pA / e x 2 us) "
            "(configs/twin-trial.yaml haadf_full_scale_counts, probe_current_a; "
            "tests/test_twin_levels.py ties the two)",
        ),
        "detector.haadf.read_noise_counts_us": Fact(
            9.69,
            "counts rms x sqrt(us)",
            "measured on a 300 kV probe-corrected column at 2 us, 6.85 counts x sqrt(2); averaged "
            "by the dwell as BF-S's is",
        ),
        "detector.haadf.fast_axis_lag1": Fact(
            0.23, "",
            "the fast-axis filter's a, measured on a 300 kV probe-corrected column",
        ),
        # The frames the lamella's cap spectrum was measured on (LamellaSpec.cap_psd_*):
        # stemfocus normalises a frame by its raw mean (packages/stemfocus/src/stemfocus/
        # rulers.py), and those frames sat on a dark offset.
        "lamella.cap_psd_mean_counts": Fact(
            21000.0,
            "counts",
            "the mean of the frames the cap's spectrum was measured on, at gain 26, offset -1.32 "
            "(packages/stemfocus/src/stemfocus/profiles/sim_pt_cap.toml)",
        ),
        "lamella.cap_psd_dark_counts": Fact(
            8335.0,
            "counts",
            "the dark level of the same frames, at gain 26, offset -1.32",
        ),
        "detector.bf_s.offset": Fact(
            0.0,
            "API units",
            "what its segments read: the top of the API's range",
        ),
        "detector.bf_s.offset_range": Fact(
            [-7.5e-5, 0.0], "API units",
            "the range the AutoScript API reports",
        ),
        "detector.bf_s.dark_counts": Fact(
            5485.0,
            "counts",
            "measured on a 300 kV probe-corrected column, at gain 16.43",
        ),
        "detector.bf_s.read_noise_counts_us": Fact(
            27.6,
            "counts rms x sqrt(us)",
            "the whole detector, measured on a 300 kV probe-corrected column at 2 us, 19.5 counts "
            "x sqrt(2): the whole-detector image is the mean of its eight segments, so it has a "
            "segment's noise over sqrt(8)",
        ),
        "detector.bf_s.segment_read_noise_counts_us": Fact(
            79.0,
            "counts rms x sqrt(us)",
            "one segment, measured on a 300 kV probe-corrected column at 2, 5 and 10 us, where it "
            "falls as 1 / sqrt(dwell)",
        ),
        "detector.bf_s.fast_axis_lag1": Fact(
            0.05, "",
            "measured on a 300 kV probe-corrected column, in dark frames",
        ),
        "detector.df_s.offset": Fact(
            0.0,
            "API units",
            "what its segments read: the top of the API's range",
        ),
        "detector.df_s.offset_range": Fact(
            [-7.5e-5, 0.0], "API units",
            "the range the AutoScript API reports",
        ),
        "detector.df_s.dark_counts": Fact(
            768.0,
            "counts",
            "measured on a 300 kV probe-corrected column, at gain 37.83",
        ),
        "detector.df_s.read_noise_counts_us": Fact(
            141.0,
            "counts rms x sqrt(us)",
            "the whole detector, derived: the segments' 400 / sqrt(8), as the whole-detector "
            "image is the mean of its eight segments",
        ),
        "detector.df_s.segment_read_noise_counts_us": Fact(
            400.0,
            "counts rms x sqrt(us)",
            "one segment, measured on a 300 kV probe-corrected column at 2 and 5 us",
        ),
        "detector.df_s.fast_axis_lag1": Fact(
            0.42,
            "",
            "measured on a 300 kV probe-corrected column, in dark frames",
        ),
        # -- The FluCam in TEM diffraction (DESIGN §3.29, model flucam_diffraction_scale) ---
        # Its raw 1024 px frame.
        "camera.flucam.diffraction_px_per_mrad": Fact(
            6.55,
            "raw px per nominal mrad",
            "measured on a 300 kV probe-corrected column at D 340 mm, against the viewer's own "
            "scale bar, so these are nominal mrad; it scales with the camera length",
        ),
        "camera.flucam.diffraction_reference_m": Fact(
            0.340,
            "m",
            "the camera length the scale above was read at: the preset D 340 mm",
        ),
        # -- The beam's current by spot, gun lens and C2 (DESIGN §3.45, illumination_current) --
        "beam.current_pa": Fact(
            {
                "4": [583.0, 288.0, 144.0, 72.1, 36.1, 18.2, 9.25, 4.78, 2.54, 1.49, 1.08],
                "6": [234.0, 117.0, 58.8, 29.6, 14.9, 7.49, 3.81, 1.96, 1.07, 0.630, 0.450],
                "8": [95.7, 48.0, 24.1, 12.2, 6.14, 3.10, 1.59, 0.840, 0.449, 0.260, 0.187],
            },
            "pA by spot 1-11, per gun lens",
            "measured on a 300 kV probe-corrected column: a 30 mrad probe (C2 70) in vacuum. "
            "Spots 1-6 halve the current a step; a gun-lens step is about -37 %",
        ),
        "beam.current_c2_um": Fact(
            70.0,
            "um",
            "the C2 aperture the current table was taken with. Another C2 scales the current by "
            "its area",
        ),
        "beam.start_gun_lens": Fact(
            2.0,
            "",
            "the gun lens a session starts at: the 300kV-STEM register's",
        ),
        "register.settings": Fact(
            {
                "300kV-STEM": {"spot": 5, "gun_lens": 2.0, "C2": "70"},
                "80kV-STEM": {"spot": 5, "C2": "50"},
                "60kV-STEM": {"spot": 8, "C2": "70"},
            },
            "spot, gun lens, C2 aperture",
            "what a FEG register's Set puts on the twin. The TEM registers are left out",
        ),
        "tableau.noise_current_pa": Fact(
            87.5,
            "pA",
            "the probe current probetune's tableau noise stands for (profile noise_m), on the "
            "twin's scale: the trial's preset, spot 5, gun lens 2, C2 70. A tableau at another "
            "current is noisier or cleaner by the square root: photon noise, as the profile's "
            "exposure law already is (DESIGN §3.47)",
        ),
        # -- A spot change moves the probe (DESIGN §3.48, model spot_aberrations) ------------
        "spot.c1_shift_nm_per_step": Fact(
            [1.7, 3.9],
            "nm per spot step, a span",
            "how far the probe's C1 moves per spot step, against the spot the world declares; "
            "drawn per world. Measured on a 300 kV probe-corrected column from spot 5 up; below "
            "it, a line's extrapolation",
        ),
        "spot.a1_scatter_nm": Fact(
            2.0,
            "nm",
            "each spot's own A1 is drawn in a disc of this radius, so a spot change moves A1 by "
            "up to twice it. A stand-in, of the right size only: the direction was not measured",
        ),
        # -- The cold FEG: what a flash gives, how it falls, when it advises (DESIGN §3.46) --
        "gun.flash_beam_current_na": Fact(
            [14.1, 14.9],
            "nA, a span",
            "the gun panel's beam current just after a Low T flash, measured on one cold FEG. "
            "Each flash draws its own over the span",
        ),
        "gun.flash_emission_ua": Fact(
            [6.2, 7.4],
            "uA, a span",
            "the emission just after a Low T flash, measured on one cold FEG",
        ),
        "gun.emission_decay_h": Fact(
            [8.0, 10.5],
            "h, a span",
            "the emission falls exponentially after a flash, by this time constant, drawn per "
            "world; measured on one cold FEG",
        ),
        "gun.beam_current_decay_h": Fact(
            [19.0, 25.0],
            "h, a span",
            "the beam current falls as exp(-(t/T)^2) after a flash, T drawn per world: slowly at "
            "first, then faster; measured on one cold FEG. At 5 h it falls about 2 %/h",
        ),
        "gun.beam_current_decay_power": Fact(
            2.0,
            "",
            "the exponent of t/T in the beam current's fall, an estimate",
        ),
        "gun.advise_below_ua": Fact(
            3.0,
            "uA",
            "an estimate: the panel advises a Low T flash below this emission",
        ),
        "gun.start_since_flash_h": Fact(
            4.5,
            "h",
            "how long before a world starts the gun was last flashed, where nothing says "
            "otherwise: 4.5 h puts the emission at about 4.2 uA, inside what an unadvised start "
            "shows (twin_start)",
        ),
        "gun.extractor_v": Fact(
            3954.0,
            "V",
            "the extractor the panel shows, read on one cold FEG. Not modelled: the extractor's "
            "own changes",
        ),
        # -- What an action costs on the column's clock (DESIGN §3.43, model action_time) ------
        "time.stage.noop_s": Fact(
            0.83,
            "s",
            "an absolute_move to where the stage already is, measured on a 300 kV probe-corrected "
            "column: the per-command transaction every move pays",
        ),
        "time.stage.lateral_s": Fact(
            [
                [0.5, 1.75],
                [5.0, 2.371],
                [10.0, 2.802],
                [20.0, 3.336],
                [50.0, 4.269],
                [100.0, 5.26],
                [300.0, 7.16],
                [650.0, 10.48],
            ],
            "[um of the longest axis, s]",
            "a move's time by the distance its longest axis travels (the axes move together and a "
            "diagonal costs its longer axis), measured on a 300 kV probe-corrected column; the "
            "call blocks until settled. No move shorter than 0.3 um was timed: any real move pays "
            "at least the 0.5 um rung. Beyond 650 um the last two rungs extend at their speed",
        ),
        "time.stage.z_s": Fact(
            0.7,
            "s",
            "a Z write, measured on a 300 kV probe-corrected column; how it grows with the step "
            "is not modelled",
        ),
        "time.stage.alpha_s": Fact(
            4.4,
            "s",
            "a tilt of alpha 2.7 deg, measured on a 300 kV probe-corrected column; charged for "
            "any alpha move: how it grows with the angle is not modelled",
        ),
        "time.stage.beta_s": Fact(
            6.9,
            "s",
            "a tilt of beta 1.7 deg, measured on a 300 kV probe-corrected column; charged for any "
            "beta move: how it grows with the angle is not modelled",
        ),
        "time.detector.insert_s": Fact(
            {"HAADF": 5.10, "BF-S": 3.61, "DF-S": 3.73},
            "s",
            "measured on a 300 kV probe-corrected column. A detector not named here (the FluCam's "
            "screen, the Ceta, the EMPAD) was not timed and costs nothing",
        ),
        "time.detector.retract_s": Fact(
            {"HAADF": 8.81, "BF-S": 5.40, "DF-S": 3.84},
            "s",
            "measured on a 300 kV probe-corrected column, as the insertions were",
        ),
        "time.gui.register_s": Fact(
            {"TEM": 95.0, "STEM": 47.5},
            "s",
            "loading and Setting a FEG register, by whether its name ends in STEM or TEM; medians "
            "measured on a 300 kV probe-corrected column",
        ),
        "time.gui.alignment_s": Fact(
            66.0,
            "s",
            "loading the alignment file; the median measured on a 300 kV probe-corrected column",
        ),
        "time.gui.flash_s": Fact(
            84.5,
            "s",
            "a cold-FEG flash from the press to the GUI's SUCCESS, measured on a 300 kV "
            "probe-corrected column",
        ),
    },
}
DEFAULT_PRESET = "acem-spectra-ultra"


def _kind(value: Any) -> tuple:
    """What an override must keep: a number, a string, a bool, or a table's shape."""
    if isinstance(value, bool):
        return ("bool",)
    if isinstance(value, (int, float)):
        return ("number",)
    if isinstance(value, str):
        return ("str",)
    if isinstance(value, Mapping):
        return ("map", tuple(sorted(value)))
    if isinstance(value, (list, tuple)):
        # A table keeps what its rows are, not how many: a world may bring a longer one.
        return ("list", _kind(value[0]) if value else ())
    return (type(value).__name__,)


class Facts:
    """A preset's facts with a world's overrides on top. Read-only."""

    def __init__(self, preset: str, facts: Mapping[str, Fact], overrides: Mapping[str, Any]) -> None:
        self.preset = preset
        self._facts = dict(facts)
        self._overrides = dict(overrides)

    def __contains__(self, key: str) -> bool:
        return key in self._facts

    def keys(self) -> list[str]:
        return sorted(self._facts)

    def value(self, key: str) -> Any:
        """The fact's value, the world's override if it set one."""
        if key not in self._facts:
            raise KeyError(_unknown(key, self._facts, f"preset {self.preset!r}"))
        return self._overrides.get(key, self._facts[key].value)

    def fact(self, key: str) -> Fact:
        """The fact as the preset has it, with its unit and source (an override has no source
        of its own: its source says so)."""
        if key not in self._facts:
            raise KeyError(_unknown(key, self._facts, f"preset {self.preset!r}"))
        base = self._facts[key]
        if key in self._overrides:
            return Fact(self._overrides[key], base.unit, f"the world's override (the preset's: {base.source})")
        return base

    def truth(self) -> dict[str, Any]:
        """What the truth reports: the preset and what the world changed."""
        return {"preset": self.preset, "overrides": dict(self._overrides)}


def _unknown(key: str, known: Mapping[str, Any], where: str) -> str:
    near = difflib.get_close_matches(key, list(known), n=3)
    hint = f"; did you mean {', '.join(near)}?" if near else ""
    return f"{key!r} is not a fact of {where}{hint}"


def resolve(preset: str, overrides: Mapping[str, Any] | None = None) -> Facts:
    """The facts a world is built with. Refuses a preset that does not exist, an override of a
    fact the preset does not have, and an override that changes a fact's kind."""
    if preset not in PRESETS:
        near = difflib.get_close_matches(preset, list(PRESETS), n=3)
        hint = f"; did you mean {', '.join(near)}?" if near else ""
        raise ValueError(f"no facts preset {preset!r} (there are {sorted(PRESETS)}){hint}")
    facts = PRESETS[preset]
    overrides = dict(overrides or {})
    for key, value in overrides.items():
        if key not in facts:
            raise ValueError(f"facts_overrides: {_unknown(key, facts, f'preset {preset!r}')}")
        want, got = _kind(facts[key].value), _kind(value)
        if want != got:
            raise ValueError(
                f"facts_overrides: {key!r} is a {want[0]} in preset {preset!r} "
                f"({facts[key].unit}); the override is a {got[0]}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"facts_overrides: {key!r} must be finite")
    return Facts(preset, facts, overrides)


__all__ = ["DEFAULT_PRESET", "PRESETS", "Fact", "Facts", "resolve"]
