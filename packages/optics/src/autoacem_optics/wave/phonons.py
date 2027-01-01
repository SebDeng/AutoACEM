"""Frozen phonons: thermal diffuse scattering as an incoherent average over displaced atoms.

The Einstein model, as every multislice code does it (Loane, Xu & Silcox,
Acta Cryst. A47, 267 (1991)): each configuration displaces every atom
independently by a Gaussian of the element's own root-mean-square amplitude
per axis, the wave goes through each configuration coherently, and the
intensities are averaged. What it produces is the thermal diffuse background
between and beyond the Bragg discs and the Debye–Waller damping of the sharp
reflections; what it does not produce is correlated (phonon-dispersion)
scattering, which is the difference between an Einstein solid and a real one.

Amplitudes are ARGUMENTS: nothing here carries a table of element values,
because the ones that matter for this twin's samples are measured numbers
with sources (Zhang et al., Science 389 (2025) give 5.5 pm for W and 6.32 pm
for Se in-plane at room temperature, their ref. 57), and a value nobody
sourced would be a stand-in dressed as a fact. In-plane displacements only:
the potential is projected slice by slice and an out-of-plane displacement
smaller than a slice changes nothing the projection sees.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from .structure import Crystal


@dataclass(frozen=True)
class Phonons:
    """The frozen-phonon average: per-element RMS displacement and how many configurations."""

    #: Root-mean-square displacement PER AXIS, ångström, by atomic number.
    rms_a: Mapping[int, float]
    configurations: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if int(self.configurations) < 1:
            raise ValueError(
                f"frozen phonons need at least one configuration, got {self.configurations}"
            )
        for z, value in self.rms_a.items():
            if not (0.0 <= float(value) < 1.0):
                raise ValueError(f"an RMS displacement is 0 <= u < 1 Å; element {z} has {value}")
        object.__setattr__(self, "rms_a", {int(z): float(v) for z, v in self.rms_a.items()})

    @property
    def is_still(self) -> bool:
        """Zero everywhere, or no configurations to speak of: the coherent, unmoved lattice."""
        return all(v == 0.0 for v in self.rms_a.values())


STILL = Phonons(rms_a={}, configurations=1)


def displaced(crystal: Crystal, rms_a: Mapping[int, float], rng: np.random.Generator) -> Crystal:
    """One frozen configuration: every atom moved in-plane by its element's Gaussian.

    Refuses an element without an amplitude by name rather than leaving it
    still: a lattice half of whose atoms vibrate is a modelling choice, not a
    default.
    """
    numbers = crystal.numbers
    missing = sorted({int(z) for z in numbers} - {int(z) for z in rms_a})
    if missing:
        raise ValueError(
            f"frozen phonons need an RMS displacement for every element present; "
            f"none given for atomic numbers {missing}"
        )
    sigma = np.array([float(rms_a[int(z)]) for z in numbers], dtype=np.float64)
    positions = crystal.positions_a.copy()
    positions[:, :2] += rng.normal(0.0, 1.0, size=(len(numbers), 2)) * sigma[:, None]
    return Crystal(numbers, positions, crystal.cell_a, metadata=dict(crystal.metadata))


def configurations(crystal: Crystal, phonons: Phonons) -> Iterator[Crystal]:
    """The ``phonons.configurations`` displaced crystals, seeded; the still crystal if still."""
    if phonons.is_still:
        yield crystal
        return
    streams = np.random.SeedSequence(int(phonons.seed)).spawn(int(phonons.configurations))
    for stream in streams:
        yield displaced(crystal, phonons.rms_a, np.random.default_rng(stream))


__all__ = ["STILL", "Phonons", "configurations", "displaced"]
