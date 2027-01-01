"""What the dose a place has had does to it: knock-on and the loss of a crystal (DESIGN §3.38).

Damage is taken by its result, not its process: for a MoS2-like monolayer, knock-on from
physics; for open materials, a map from dose to state. The twin's dose
account (``twin_dose``) says how many electrons each place has had; this says what that did.

* **Knock-on, from physics.** An electron of kinetic energy ``T`` can give a nucleus of mass
  ``M`` at most ``E_max = 2 T (T + 2 m c^2) / (M c^2)``, more if the nucleus is moving toward it
  (``+ 2 (v / c) sqrt(T (T + 2 m c^2))``). An atom whose displacement threshold ``E_d`` is
  passed leaves. The cross-section is McKinley and Feshbach's (Phys. Rev. 74, 1759 (1948)),
  averaged over the out-of-plane velocity of the vibrating lattice, as Meyer et al. showed
  graphene needs (Phys. Rev. Lett. 108, 196102 (2012)) and Speckmann et al. use for MoS2
  (arXiv:2302.10529, their eq. 1). The velocity's spread is the classical one at room
  temperature, ``sqrt(k T / M)``, where those papers took it from the phonon density of states.
* **Graphene**: carbon, ``E_d`` 21.14 eV (Meyer et al.'s fit); pure elastic knock-on. Static,
  the formula's onset is near 110 keV; vibrating, damage begins a few keV above 80 keV, as
  measured.
* **MoS2**: the bottom sulfur of each site (the exit surface), from the ground state
  (``E_d`` 6.8 eV) or after the same electron ionized it (1.4 eV, lifetime 5 ps): Speckmann et
  al.'s ionization model (their eqs. 2-5 and Table 1), the ionization from Bethe's
  cross-section with their fitted constants for sulfur's first two ionizations. It gives about
  7 barn at 80 kV, flat from 55 to 80 kV, and about 150 barn at 200 kV, where the literature
  reads 5-12 barn at 20-80 kV and about 10^2 barn at 200 kV.
* **Open materials**: the scene's beam-sensitive phases (``materials.CRITICAL_DOSE_E_A2``, each
  sourced) keep ``exp(-D / D_c)`` of their crystal. The twin draws them by mass-thickness, so
  the loss shows in their state (the truth), not yet in an image.

What it is not: it holds no holes growing from vacancy clusters, no etching, no healing, no
heating, and a vacancy is the atom's mass gone from the place, spread over it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The electron's rest energy, eV; the classical electron radius, m; the fine-structure constant.
M0C2_EV = 510_998.95
R_E_M = 2.8179403262e-15
ALPHA = 1.0 / 137.035999084
#: The atomic mass unit's rest energy, eV, and mass, kg; Boltzmann's constant, eV/K and J/K.
AMU_C2_EV = 931.49410242e6
AMU_KG = 1.66053906660e-27
K_B_EV = 8.617333262e-5
K_B_J = 1.380649e-23
C_M_S = 299_792_458.0
#: e^4 / (4 pi eps0)^2, eV^2 m^2.
E4_EV2_M2 = (1.43996448e-9) ** 2
#: Room temperature, K: the lattice's vibration.
ROOM_K = 300.0
#: Gauss-Hermite nodes for the average over the out-of-plane velocity.
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(64)


def beta2(ht_v: float) -> float:
    """The electron's speed over c, squared."""
    gamma = 1.0 + float(ht_v) / M0C2_EV
    return 1.0 - 1.0 / (gamma * gamma)


def max_transfer_ev(ht_v: float, mass_amu: float, velocity_m_s: float | np.ndarray = 0.0):
    """The most an electron can give a nucleus head-on, eV; a nucleus moving toward the beam's
    exit at ``velocity_m_s`` takes more (a Doppler term)."""
    t = float(ht_v)
    return 2.0 * t * (t + 2.0 * M0C2_EV) / (mass_amu * AMU_C2_EV) + 2.0 * (
        np.asarray(velocity_m_s) / C_M_S
    ) * math.sqrt(t * (t + 2.0 * M0C2_EV))


def mckinley_feshbach_m2(ht_v: float, z: int, emax_ev, threshold_ev: float):
    """McKinley and Feshbach's displacement cross-section, m^2, for a nucleus of charge ``z``
    that can be given ``emax_ev`` and leaves past ``threshold_ev``."""
    x = np.asarray(emax_ev, dtype=np.float64) / float(threshold_ev)
    b2 = beta2(ht_v)
    b = math.sqrt(b2)
    safe = np.maximum(x, 1.0)
    lx = np.log(safe)
    value = (
        math.pi * (z * R_E_M) ** 2 * (1.0 - b2) / (b2 * b2)
        * (safe - 1.0 - b2 * lx + math.pi * ALPHA * z * b * (2.0 * np.sqrt(safe) - lx - 2.0))
    )  # fmt: skip
    return np.where(x > 1.0, value, 0.0)


def knock_on_m2(
    ht_v: float, z: int, mass_amu: float, threshold_ev: float, temperature_k: float = ROOM_K
) -> float:
    """The displacement cross-section of an atom vibrating out of plane, m^2: McKinley and
    Feshbach's over a Gaussian velocity of spread ``sqrt(k T / M)``."""
    spread = math.sqrt(K_B_J * temperature_k / (mass_amu * AMU_KG))
    emax = max_transfer_ev(ht_v, mass_amu, spread * _NODES)
    sigma = mckinley_feshbach_m2(ht_v, z, emax, threshold_ev)
    return float(np.sum(_WEIGHTS * sigma) / np.sum(_WEIGHTS))


def bethe_ionization_m2(ht_v: float, n_ve: int, b: float, c: float, edges_ev: Iterable[float]):
    """The relativistic Bethe cross-section for ionizing a valence shell of ``n_ve`` electrons,
    summed over ``edges_ev``, m^2 (Speckmann et al.'s eq. 4, with ``T = m v^2 / 2``)."""
    b2 = beta2(ht_v)
    t = 0.5 * M0C2_EV * b2
    total = 0.0
    for edge in edges_ev:
        total += (
            math.pi * E4_EV2_M2 * b * n_ve / (t * edge)
            * (math.log(c * t / edge) - math.log(1.0 - b2) - b2)
        )  # fmt: skip
    return total


@dataclass(frozen=True)
class KnockOn:
    """One phase's knock-on: which element leaves, at most what share of it, and how."""

    #: The element that leaves (its Z and mass, amu) and the most of it that can (the bottom
    #: sulfur of MoS2's two: one half).
    z: int
    mass_amu: float
    most: float
    #: Ground-state displacement threshold, eV.
    threshold_ev: float
    #: An excited channel: its threshold (eV), lifetime (s), the ionization it rides (valence
    #: electrons, Bethe's b and c, the edges, eV) and the sites it is counted over (per m^2).
    excited_ev: float | None = None
    lifetime_s: float = 0.0
    n_ve: int = 0
    bethe_b: float = 0.0
    bethe_c: float = 0.0
    edges_ev: tuple[float, ...] = ()
    sites_per_m2: float = 0.0
    #: Where the numbers come from.
    source: str = ""

    def cross_section_m2(self, ht_v: float) -> float:
        """Atoms of the element knocked out per electron per unit areal density, m^2."""
        ground = knock_on_m2(ht_v, self.z, self.mass_amu, self.threshold_ev)
        if self.excited_ev is None:
            return ground
        # the atom must cover 4.5 A while still excited (Speckmann et al., after Kretschmer et al.)
        speed = math.sqrt(2.0 * self.excited_ev * 1.602176634e-19 / (self.mass_amu * AMU_KG))
        lives = math.exp(-(4.5e-10 / speed) / self.lifetime_s)
        p1 = bethe_ionization_m2(ht_v, self.n_ve, self.bethe_b, self.bethe_c, self.edges_ev)
        p1 = min(p1 * self.sites_per_m2 * lives, 1.0)
        excited = knock_on_m2(ht_v, self.z, self.mass_amu, self.excited_ev)
        return (1.0 - p1) * ground + p1 * excited


#: The phases with a knock-on model, by the scene's phase key.
KNOCK_ON: dict[str, KnockOn] = {
    "graphene": KnockOn(
        z=6, mass_amu=12.011, most=1.0, threshold_ev=21.14,
        source="Meyer et al., Phys. Rev. Lett. 108, 196102 (2012): E_d 21.14 eV, elastic only",
    ),
    "MoS2": KnockOn(
        z=16, mass_amu=32.06, most=0.5, threshold_ev=6.8, excited_ev=1.4, lifetime_s=5e-12,
        n_ve=6, bethe_b=0.381, bethe_c=0.938, edges_ev=(10.36, 23.33),
        sites_per_m2=1.0 / (math.sqrt(3.0) / 2.0 * (3.19e-10) ** 2),
        source="Speckmann et al., arXiv:2302.10529, Table 1 (ionization model, n_max 1)",
    ),
}  # fmt: skip


def lost_share(phase: str, dose_e_a2: np.ndarray, ht_v: float) -> np.ndarray:
    """The share of a knock-on phase's leaving element gone at each dose (e/A^2): ``most`` of
    it at most, ``1 - exp(-sigma D)`` of that."""
    model = KNOCK_ON[phase]
    sigma_a2 = model.cross_section_m2(ht_v) * 1e20
    return model.most * (1.0 - np.exp(-sigma_a2 * np.asarray(dose_e_a2, dtype=np.float64)))


def crystalline_share(critical_e_a2: float, dose_e_a2: np.ndarray) -> np.ndarray:
    """The share of a beam-sensitive crystal still crystalline at each dose (e/A^2)."""
    return np.exp(-np.asarray(dose_e_a2, dtype=np.float64) / float(critical_e_a2))


def signal_kept(
    phase: str, composition: Iterable[tuple[int, float]], lost: np.ndarray, power: float
) -> np.ndarray:
    """The share of a damaged phase's signal left, when each atom of Z gives ``Z ** power``
    (about 1.64 on HAADF; its mass for mass-thickness): the leaving element's part of it times
    the share gone."""
    model = KNOCK_ON[phase]
    weights = {int(z): float(n) * (int(z) ** power) for z, n in composition}
    part = weights.get(model.z, 0.0) / max(sum(weights.values()), 1e-300)
    return 1.0 - part * np.asarray(lost, dtype=np.float64)


def dose_map_e_a2(events: Iterable[Any], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The dose each place on the separable grid ``xs`` x ``ys`` has had, e/A^2: every event
    of the twin's account (``twin_dose.DoseEvent``) over the places it covered."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    out = np.zeros((ys.size, xs.size))
    for e in events:
        hx, hy = e.width_m / 2.0, e.height_m / 2.0
        cols = np.flatnonzero(np.abs(xs - e.x_m) <= hx)
        rows = np.flatnonzero(np.abs(ys - e.y_m) <= hy)
        if not cols.size or not rows.size:
            continue
        block = np.ones((rows.size, cols.size))
        if e.round:
            dx = (xs[cols][None, :] - e.x_m) / hx
            dy = (ys[rows][:, None] - e.y_m) / hy
            block = (dx * dx + dy * dy <= 1.0).astype(np.float64)
        out[np.ix_(rows, cols)] += block * e.e_per_a2
    return out


def dose_at_points_e_a2(events: Iterable[Any], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The dose each point ``(xs[k], ys[k])`` has had, e/A^2: ``dose_map_e_a2`` point by point,
    for places that lie on no grid (the atoms of a crystal)."""
    xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    out = np.zeros(xs.shape)
    for e in events:
        hx, hy = e.width_m / 2.0, e.height_m / 2.0
        dx, dy = (xs - e.x_m) / hx, (ys - e.y_m) / hy
        inside = dx * dx + dy * dy <= 1.0 if e.round else (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
        out[inside] += e.e_per_a2
    return out


def phase_state(
    phase: str, dose_e_a2: float, ht_v: float, critical: Mapping[str, float]
) -> dict[str, float]:
    """What a place of a phase is after its dose: the share of its leaving element gone (a
    knock-on phase) or of its crystal left (a beam-sensitive one); empty for any other."""
    if phase in KNOCK_ON:
        return {"knocked_out_share": float(lost_share(phase, np.array(dose_e_a2), ht_v))}
    if phase in critical:
        return {"crystalline_share": float(crystalline_share(critical[phase], np.array(dose_e_a2)))}
    return {}


__all__ = [
    "KNOCK_ON",
    "KnockOn",
    "beta2",
    "bethe_ionization_m2",
    "crystalline_share",
    "dose_at_points_e_a2",
    "dose_map_e_a2",
    "knock_on_m2",
    "lost_share",
    "max_transfer_ev",
    "mckinley_feshbach_m2",
    "phase_state",
    "signal_kept",
]
