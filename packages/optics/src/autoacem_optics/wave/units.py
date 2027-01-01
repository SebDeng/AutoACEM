"""Physical constants of the kernel, in the Å world."""

from __future__ import annotations

import math

from ..aberrations import wavelength_m

# CODATA 2018.
_PLANCK_J_S = 6.62607015e-34
_ELECTRON_MASS_KG = 9.1093837015e-31
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_LIGHT_SPEED_M_S = 299792458.0

#: h^2 / (2 pi m0 e): the Mott-Bethe constant relating the projected
#: potential (V·Å) to the electron scattering factor (Å): V(g) = C f_e(g).
MOTT_BETHE_V_A2: float = (
    _PLANCK_J_S**2 / (2.0 * math.pi * _ELECTRON_MASS_KG * _ELEMENTARY_CHARGE_C) * 1e20
)


def wavelength_a(ht_v: float) -> float:
    """Relativistic electron wavelength in ångström."""
    return wavelength_m(ht_v) * 1e10


def interaction_parameter(ht_v: float) -> float:
    """sigma = 2 pi gamma m0 e lambda / h^2, in rad per (V·Å).

    The phase a slice of projected potential V (V·Å) imprints is sigma * V.
    """
    ht_v = float(ht_v)
    if ht_v <= 0.0:
        raise ValueError(f"accelerating voltage must be positive, got {ht_v} V")
    gamma = 1.0 + _ELEMENTARY_CHARGE_C * ht_v / (_ELECTRON_MASS_KG * _LIGHT_SPEED_M_S**2)
    lam_m = wavelength_m(ht_v)
    sigma_per_v_m = 2.0 * math.pi * gamma * _ELECTRON_MASS_KG * _ELEMENTARY_CHARGE_C * lam_m
    sigma_per_v_m /= _PLANCK_J_S**2
    return sigma_per_v_m * 1e-10


__all__ = ["MOTT_BETHE_V_A2", "interaction_parameter", "wavelength_a"]
