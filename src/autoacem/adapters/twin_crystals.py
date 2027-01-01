"""Which crystal a lamella is of, down which zone, and how it was cut: drawn from a seed
(DESIGN §3.40).

The default world is one measured lamella: SrTiO3 cut for [001], about 9 degrees off
it (zonewalk's scenario), the lattice turned 10.1 degrees in the frame and the star
52 degrees on the camera. Testing a recipe needs more crystals than that one,
so :func:`draw` picks, from a seed:

- **the crystal** among those the twin ships (``autoacem_optics.wave.cif.names``) or a list the
  caller gives, and **the zone** it was cut for, among the zones a lamella of it is usually cut
  for (:data:`ZONES`);
- **the turn about the beam**: the crystal's first axis anywhere in the plane. The lattice in
  the frame and the star on the camera turn together, by the same angle and the same way
  (the sign that relates the scan's frame to the camera's is not measured; the trial's
  measured case is the turn of zero);
- **the cut**: how far the zone is off the beam at zero tilt, 0.5 to 10 degrees in any
  direction. One measured lamella was 9.4 degrees off; the range
  is the model's own.

Every table is then named as the crystal down its zone (``Si [110]``,
``autoacem_optics.wave.tables``), computed on first use and kept.

**What follows the crystal, and what does not.** The HAADF's level on the window follows how
strongly the crystal scatters to high angle, ``sum occ Z^1.7`` per volume (the usual
Rutherford-screened rule; Pennycook's 1.7 to 2), relative to SrTiO3's, and the thick rims with
it (capped at full scale). The Kikuchi pattern, the CBED discs, the diffuse halo, the bend
contours and the atomic columns come from the crystal's own Bloch waves. The window's
thickness and texture, the cap, the bend and the probe's mean free path stay the measured
SrTiO3 lamella's: nothing here has been held to a lamella of another crystal. The lamella's
mass-thickness in TEM follows the crystal's own composition (:func:`composition`).

**In a world.** A world turns the model ``crystal_from_seed`` on (``twin_models``, off by
default) and the twin draws from its seed when it is built (``TwinMicroscope.crystal_truth``
says what it drew). The trial's world keeps its measured lamella: the trial's judge passes only
a square lattice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from autoacem_optics.wave import bloch, cif

from ..config import LamellaSpec, TwinBackendConfig

#: The zones a lamella of each shipped crystal is cut for, and how often: silicon is imaged
#: down <110> in nearly every device cross-section; wurtzite down [11-20] or [1-100] (written
#: on the hexagonal cell's three axes, [110] and [210]), with c in the plane. Every crystal the
#: twin ships has an entry (a test holds it).
ZONES: dict[str, tuple[tuple[tuple[int, int, int], float], ...]] = {
    "SrTiO3": (((0, 0, 1), 0.6), ((1, 1, 0), 0.4)),
    "Si": (((1, 1, 0), 0.7), ((0, 0, 1), 0.3)),
    "GaN": (((1, 1, 0), 0.5), ((2, 1, 0), 0.5)),
    # The same two for the other hexagonal cells: AlN and 4H-SiC as GaN; sapphire
    # (corundum on hexagonal axes) is cut with c in the plane and seen down [11-20] or [1-100]
    # as a substrate under a film. Rock-salt MgO as a cubic substrate, down <001> or <110>.
    "AlN": (((1, 1, 0), 0.5), ((2, 1, 0), 0.5)),
    "SiC": (((1, 1, 0), 0.5), ((2, 1, 0), 0.5)),
    "Al2O3": (((1, 1, 0), 0.5), ((2, 1, 0), 0.5)),
    "MgO": (((0, 0, 1), 0.6), ((1, 1, 0), 0.4)),
}
#: A crystal from a CIF the twin does not ship is cut for its [001] unless told otherwise.
_DEFAULT_ZONES = (((0, 0, 1), 1.0),)
#: The measured case: SrTiO3 [001], the lattice and the star as the trial's config has them.
MEASURED_TURN_DEG = 0.0
#: How far the zone may be off the beam at zero tilt, degrees.
CUT_DEG = (0.5, 10.0)
#: The exponent of Z in what a column scatters to the HAADF.
HAADF_Z_POWER = 1.7
#: The model (``twin_models``) by which a world draws its lamella's crystal from its seed.
MODEL = "crystal_from_seed"
#: The measured case: the crystal and zone of the lamella the column has seen, whose tables the
#: package ships. A draw of it keeps the world's shipped tables rather than naming new ones.
MEASURED = ("SrTiO3", (0, 0, 1))
#: The tables a lamella names by default (``LamellaSpec``): the shipped SrTiO3 [001] ones.
_SHIPPED_TABLES = {
    name: LamellaSpec.model_fields[name].default
    for name in ("kikuchi_table", "rocking_table", "columns_table")
}
_STREAM = 0x63727973  # "crys": this draw's own stream, apart from the start's and the noise's


def haadf_power(cell: bloch.Cell) -> float:
    """How strongly a crystal scatters to high angle, per Å^3: ``sum occ Z^1.7 / V``."""
    return sum(s.occ * s.z**HAADF_Z_POWER for s in cell.sites) / cell.volume_a3


def composition(cell: bloch.Cell) -> tuple[tuple[int, float], ...]:
    """The crystal's atoms per Å² in one nanometre of it, by element: what its mass-thickness
    is in a TEM image (``tem_optics.Composition``), from the cell itself."""
    per_a3: dict[int, float] = {}
    for site in cell.sites:
        per_a3[int(site.z)] = per_a3.get(int(site.z), 0.0) + float(site.occ) / cell.volume_a3
    return tuple((z, n * 10.0) for z, n in sorted(per_a3.items()))


@dataclass(frozen=True)
class CrystalDraw:
    """One draw: the crystal, its zone, the turn about the beam and the cut."""

    seed: int
    crystal: str
    zone: tuple[int, int, int]
    turn_deg: float
    zone_tilt_deg: tuple[float, float]
    haadf_scale: float

    @property
    def spec(self) -> str:
        """The tables' name for it, as ``autoacem_optics.wave.tables.parse_spec`` reads it."""
        return f"{self.crystal} [{' '.join(str(v) for v in self.zone)}]"

    def lamella(self, lamella: LamellaSpec) -> LamellaSpec:
        """``lamella`` cut from this crystal: its tables, its turn, its cut, its HAADF level.

        A draw of the measured case (SrTiO3 [001]) on a lamella that names the shipped tables
        keeps them: they are that crystal down that zone, and a name by crystal and zone would
        compute the same tables again on every machine (DESIGN §3.40)."""
        k = self.haadf_scale
        shipped = (self.crystal, self.zone) == MEASURED and all(
            getattr(lamella, name) == default for name, default in _SHIPPED_TABLES.items()
        )
        tables = {} if shipped else dict.fromkeys(_SHIPPED_TABLES, self.spec)
        update: dict[str, Any] = {
            **tables,
            "lattice_rotation_deg": lamella.lattice_rotation_deg + self.turn_deg,
            "zone_tilt_deg": self.zone_tilt_deg,
            "haadf_per_nm": lamella.haadf_per_nm * k,
            "rim_haadf": tuple(min(level * k, 1.0) for level in lamella.rim_haadf),
        }
        return lamella.model_copy(update=update)

    def truth(self) -> dict[str, Any]:
        """The draw as plain values, for a scorer (``TwinMicroscope.crystal_truth``)."""
        return {
            "seed": self.seed,
            "crystal": self.crystal,
            "zone": list(self.zone),
            "turn_deg": self.turn_deg,
            "zone_tilt_deg": list(self.zone_tilt_deg),
            "haadf_scale": self.haadf_scale,
        }


def draw(seed: int, crystals: tuple[str, ...] | None = None) -> CrystalDraw:
    """A lamella's crystal, zone, turn and cut from ``seed``. ``crystals`` are names the twin
    ships or CIF paths; by default every shipped one, equally often."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), _STREAM]))
    names = tuple(crystals) if crystals else tuple(cif.names())
    crystal = names[int(rng.integers(len(names)))]
    zones = ZONES.get(crystal, _DEFAULT_ZONES)
    weights = np.array([w for _, w in zones], dtype=float)
    zone = zones[int(rng.choice(len(zones), p=weights / weights.sum()))][0]
    turn = float(rng.uniform(0.0, 360.0))
    off = float(rng.uniform(*CUT_DEG))
    way = float(rng.uniform(0.0, 2.0 * math.pi))
    cell, _ = cif.crystal(crystal)
    reference, _ = cif.shipped("SrTiO3")
    return CrystalDraw(
        seed=int(seed),
        crystal=crystal,
        zone=zone,
        turn_deg=round(turn, 3),
        zone_tilt_deg=(round(off * math.cos(way), 3), round(off * math.sin(way), 3)),
        haadf_scale=haadf_power(cell) / haadf_power(reference),
    )


def apply(config: TwinBackendConfig, crystal: CrystalDraw) -> TwinBackendConfig:
    """The twin's configuration with its lamella cut from ``crystal``, the star on the camera
    turned with the lattice."""
    if config.lamella is None:
        raise ValueError("the twin has no lamella to cut from a crystal")
    update: dict[str, Any] = {"lamella": crystal.lamella(config.lamella)}
    if config.zone_look is not None:
        look = config.zone_look
        update["zone_look"] = look.model_copy(update={"star_turn_deg": look.star_turn_deg + crystal.turn_deg})
    return config.model_copy(update=update)


__all__ = [
    "CUT_DEG",
    "HAADF_Z_POWER",
    "MEASURED",
    "MODEL",
    "ZONES",
    "CrystalDraw",
    "apply",
    "composition",
    "draw",
    "haadf_power",
]
