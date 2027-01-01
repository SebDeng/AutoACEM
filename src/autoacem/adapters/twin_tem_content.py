"""What each twin world is made of, for the TEM physics (DESIGN §3.29).

``adapters.tem_optics`` computes what a TEM exposure records from phases and
their amounts. This module says, for each sample world, which phases a window
of the stage holds.

A world that knows its own materials (``TransferGridSample``) answers for
itself. The older worlds were written for STEM brightness, so this module
states their material and the assumption each one makes:
- ``nanoparticles``: gold particles 2r thick on a 10 nm a-C film;
- ``au_holey``: gold spheres on a 15 nm holey a-C film;
- ``au_film``: a gold film of its nominal thickness on 10 nm a-C;
- ``mos2``: one monolayer grain under 1 nm of a-C;
- an atomic world: its own crystal, as one layer;
- ``half_grid``: Cu that stops the beam, and lamella windows of silicon
  ~150 nm thick, amorphous. The lamella's crystal is not modelled, and every
  frame that sees one says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import NotSupportedError
from ..physics.gold_film import GoldFilm
from ..physics.wave.structure import tmd_monolayer
from .tem_optics import AMORPHOUS_CARBON, GOLD, SILICON, Layer, Phase
from .twin_samples import (
    AtomicSample,
    AuHoleySample,
    HalfGridSample,
    MoS2Sample,
    NanoparticleSample,
)

#: Support films the older worlds sit on, nanometres of a-C.
_NANOPARTICLE_SUPPORT_NM = 10.0
_AU_HOLEY_SUPPORT_NM = 15.0
_AU_FILM_SUPPORT_NM = 10.0
_MOS2_SUPPORT_NM = 1.0
#: The half grid's rendered field: 0 vacuum, ~0.35 an electron-transparent
#: window, 1 bulk Cu (twin.py, carrier_detector_signal). Past 0.6 the beam
#: stops; the window level stands for this many nanometres of silicon.
_HALF_GRID_OPAQUE_FROM = 0.6
_HALF_GRID_OPAQUE_SPAN = 0.25
_HALF_GRID_WINDOW_LEVEL = 0.35
_HALF_GRID_WINDOW_NM = 150.0
_LAMELLA_NOTE = "a FIB lamella: silicon by mass-thickness, its crystal not modelled"

_SUPPORT = Phase.amorphous("support a-C", AMORPHOUS_CARBON)
_GOLD = Phase.polycrystal("Au polycrystal", GOLD)
_LAMELLA = Phase.amorphous("lamella", SILICON, note=_LAMELLA_NOTE)


@dataclass(frozen=True)
class TemMaps:
    """A window of the stage as phases and amounts, plus what stops the beam outright."""

    phases: list[tuple[Phase, np.ndarray]]
    opaque: np.ndarray

    @property
    def notes(self) -> tuple[str, ...]:
        return tuple(sorted({p.note for p, _ in self.phases if p.note}))


def tem_maps(
    sample: object, xs: np.ndarray, ys: np.ndarray, *, resolve_gradient: bool = False
) -> TemMaps:
    """The phases over the separable grid ``xs`` x ``ys`` (sample coordinates, metres).

    Both axes must ascend. ``resolve_gradient`` asks a world whose twist
    varies to bin it, which a selected area needs and an image does not.
    """
    shape = (ys.size, xs.size)
    zeros = np.zeros(shape)
    own = getattr(sample, "tem_maps", None)
    if callable(own):
        phases, opaque = own(xs, ys, resolve_gradient=resolve_gradient)
        return TemMaps(list(phases), opaque)
    if isinstance(sample, AtomicSample):
        phase = Phase.stack(
            "atomic sample", [Layer(sample.crystal, rotation_rad=sample.rotation_rad)]
        )
        return TemMaps([(phase, np.ones(shape))], zeros)
    if isinstance(sample, MoS2Sample):
        phase = Phase.stack(
            "MoS2 monolayer", [Layer(tmd_monolayer("mos2"), rotation_rad=sample.rotation_rad)]
        )
        return TemMaps(
            [(phase, np.ones(shape)), (_SUPPORT, np.full(shape, _MOS2_SUPPORT_NM))], zeros
        )
    if isinstance(sample, AuHoleySample):
        film = sample.carbon_coverage(xs, ys) * _AU_HOLEY_SUPPORT_NM
        gold = sample.au_thickness_m(xs, ys) * 1e9
        return TemMaps([(_SUPPORT, film), (_GOLD, gold)], zeros)
    if isinstance(sample, GoldFilm):
        gold = sample.coverage(xs, ys) * sample.nominal_thickness_m * 1e9
        return TemMaps(
            [(_SUPPORT, np.full(shape, _AU_FILM_SUPPORT_NM)), (_GOLD, gold)], zeros
        )
    if isinstance(sample, NanoparticleSample):
        gold = sample.projected_thickness_m(xs, ys) * 1e9
        return TemMaps(
            [(_SUPPORT, np.full(shape, _NANOPARTICLE_SUPPORT_NM)), (_GOLD, gold)], zeros
        )
    if isinstance(sample, HalfGridSample):
        ideal = sample.render(xs, ys)
        opaque = np.clip((ideal - _HALF_GRID_OPAQUE_FROM) / _HALF_GRID_OPAQUE_SPAN, 0.0, 1.0)
        thin = np.clip(ideal, 0.0, _HALF_GRID_OPAQUE_FROM) / _HALF_GRID_WINDOW_LEVEL
        lamella = thin * _HALF_GRID_WINDOW_NM * (1.0 - opaque)
        return TemMaps([(_LAMELLA, lamella)], opaque)
    raise NotSupportedError(
        f"the twin has no TEM description of a {type(sample).__name__}; "
        "it cannot form a TEM image of it"
    )


__all__ = ["TemMaps", "tem_maps"]
