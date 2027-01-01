"""Which of the twin's newer models a world runs, by name (DESIGN §3.41).

**Why.** A new piece of physics changes what an existing world renders: the HAADF's gain acting
on the counts, noise that follows the probe current, the emission falling after a flash. The
facts module (`twin_facts`) holds what the column measured; whether a model runs is the world's
choice: one `config.py` field, `TwinBackendConfig.models`, a map of name to on or off, with the
defaults here, so a new model adds its switch without touching `config.py`. New physics is on by
default; a golden-hash or precision test that needs the world as it was pins the model off.

**A model** has a name, its default, and a line saying what it does and which DESIGN section
describes it.

**Checks.** `config.py` may not import the twin, so `resolve` checks when the twin is built: a
name the twin does not know is refused, with the names it could have meant.

**Release.** This module is one of `adapters/twin*.py`, so the defaults are in the twin's
fingerprint; a world's `models` map is in the world's.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    """One of the twin's newer models: on unless a world says otherwise, by default."""

    default: bool
    what: str


#: The models by name, each with the DESIGN section that describes it.
MODELS: dict[str, Model] = {
    "detector_levels": Model(
        default=True,
        what=(
            "STEM detector levels: each detector's gain and offset act on its counts; a world "
            "that declares its level (haadf_full_scale_counts) counts through the analogue chain "
            "(dark level, read noise averaged by the dwell, fast-axis lag, the 16-bit well); "
            "electrons follow the probe current (DESIGN §3.14.1)"
        ),
    ),
    "saed_crystals": Model(
        default=True,
        what=(
            "a 3D crystal under the SA aperture diffracts by Bloch waves at each place's turn "
            "and thickness, with its thermal diffuse scattering and Kikuchi lines; off, the "
            "trial lamella's crystal is amorphous in TEM diffraction (DESIGN §3.29)"
        ),
    ),
    "crystal_from_seed": Model(
        # Off by default, unlike new physics: it is not physics but which world this is. The
        # trial's judge passes only a square lattice (DESIGN §3.40), so the trial's world keeps
        # its measured SrTiO3 lamella; a world whose judge takes any lattice turns it on.
        default=False,
        what=(
            "the lamella's crystal, zone, turn and cut drawn from the world's seed "
            "(twin_crystals.draw); the measured case, SrTiO3 [001], keeps the shipped tables "
            "(DESIGN §3.40)"
        ),
    ),
    "action_time": Model(
        default=True,
        what=(
            "every action costs the column's time: a stage move by how far its longest axis "
            "goes, a Z write, a tilt, a detector's insertion, a FEG register, an alignment load "
            "and a flash take their measured times (twin_facts time.*); a restore "
            "moves the stage as a move does; a frame is stamped on the twin's clock, the "
            "session's start plus twin_time_s; off, a move costs the clock block's settles and "
            "frames carry the wall clock (DESIGN §3.43)"
        ),
    ),
    "keyed_noise": Model(
        default=True,
        what=(
            "each kind of draw has its own random stream, keyed by the world's seed (a loaded "
            "sample's after load_sample), its kind and how many times it was drawn: a STEM "
            "detector's counts, the scan noise of a frame or of a 4D scan, an exposure's or a 4D "
            "scan's camera counts, a TEM camera's, the FluCam's panel and look. One more action "
            "of another kind, or one more detector, no longer changes a frame's noise; off, one "
            "shared stream for the STEM side and one for the TEM side, as before (DESIGN §3.44)"
        ),
    ),
    "illumination_current": Model(
        default=True,
        what=(
            "the probe current and the TEM beam current follow the spot, the gun lens and the "
            "C2 aperture, by the column's table (twin_facts beam.current_pa) and the aperture's "
            "area, relative to the state the world starts in, where its declared currents hold; "
            "a FEG register's Set puts its recorded spot, gun lens and C2 on; off, the declared "
            "currents whatever the condenser does (DESIGN §3.45)"
        ),
    ),
    "illumination_alpha": Model(
        default=True,
        what=(
            "the probe's convergence semi-angle follows the C2 aperture's diameter, from the C2 "
            "the world starts with, where its declared aperture_rad holds: the analytic and "
            "physical probes, the wave path's S-matrix (diffraction and 4D), a scene's detector "
            "shares, the FluCam look's disc and every record of the angle; a lamella's atomic "
            "columns keep their table's channelling; off, aperture_rad whatever C2 is in "
            "(DESIGN §3.45)"
        ),
    ),
    "cold_feg": Model(
        default=True,
        what=(
            "the cold FEG's beam current and emission fall after a flash on the twin's clock "
            "(twin_facts gun.*), the probe and TEM currents with the beam current; the gun "
            "panel shows them, advises a Low T flash below its emission threshold, and a flash "
            "restores them, each flash drawn from the world's seed; off, the panel's fixed "
            "words and a current that does not fall (DESIGN §3.46)"
        ),
    ),
    "spot_aberrations": Model(
        default=True,
        what=(
            "a spot change moves the probe's C1 (a slope per spot step drawn per world, "
            "twin_facts spot.c1_shift_nm_per_step) and its A1 (each spot's own, drawn), against "
            "the spot the world declares; going back restores them, and the gun lens moves "
            "neither; off, the probe whatever the spot (DESIGN §3.48)"
        ),
    ),
    "flucam_diffraction_scale": Model(
        default=True,
        what=(
            "the FluCam's TEM diffraction pixels take the column's measured scale, the fact "
            "camera.flucam.diffraction_px_per_mrad; off, config.py's stand-in geometry "
            "(DESIGN §3.29)"
        ),
    ),
}


class Models:
    """What a world runs: the defaults with the world's choices on top. Read-only."""

    def __init__(self, models: Mapping[str, Model], chosen: Mapping[str, bool]) -> None:
        self._models = dict(models)
        self._chosen = dict(chosen)

    def on(self, name: str) -> bool:
        """Whether the world runs model ``name``."""
        if name not in self._models:
            raise KeyError(_unknown(name, self._models))
        return bool(self._chosen.get(name, self._models[name].default))

    def truth(self) -> dict[str, bool]:
        """Every model and whether this world runs it."""
        return {name: self.on(name) for name in sorted(self._models)}


def _unknown(name: str, known: Mapping[str, Model]) -> str:
    near = difflib.get_close_matches(name, list(known), n=3)
    hint = f"; did you mean {', '.join(near)}?" if near else ""
    return f"{name!r} is not one of the twin's models (there are {sorted(known)}){hint}"


def resolve(chosen: Mapping[str, bool] | None = None) -> Models:
    """What a world runs. Refuses a name the twin does not know (that a choice is a bool,
    true or false and nothing else, the config's ``StrictBool`` holds)."""
    chosen = dict(chosen or {})
    for name in chosen:
        if name not in MODELS:
            raise ValueError(f"models: {_unknown(name, MODELS)}")
    return Models(MODELS, chosen)


__all__ = ["MODELS", "Model", "Models", "resolve"]
