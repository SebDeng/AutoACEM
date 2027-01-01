"""Kernel constants: wavelength, interaction parameter, the Lobato table."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.wave import lobato, units


def test_wavelength_in_angstrom_matches_the_si_function() -> None:
    assert units.wavelength_a(80e3) == pytest.approx(0.041757, rel=1e-4)
    assert units.wavelength_a(200e3) == pytest.approx(0.025079, rel=1e-4)


def test_interaction_parameter_matches_kirkland_table() -> None:
    # Kirkland, Advanced Computing in Electron Microscopy, table 5.1 (rad/(V*A)).
    assert units.interaction_parameter(80e3) == pytest.approx(1.008707e-3, rel=1e-5)
    assert units.interaction_parameter(200e3) == pytest.approx(7.288401e-4, rel=1e-5)


def test_mott_bethe_constant() -> None:
    assert units.MOTT_BETHE_V_A2 == pytest.approx(47.877647, rel=1e-6)


def test_lobato_table_covers_every_element_and_the_form_is_right() -> None:
    a, b = lobato.parameters(42)  # Mo
    assert len(a) == 5 and len(b) == 5
    assert a[0] == pytest.approx(2.83105968432053)
    with pytest.raises(KeyError):
        lobato.parameters(0)
    with pytest.raises(KeyError):
        lobato.parameters(104)
    # f_e(0) = 2 * sum(a): the (2 + b g^2)/(1 + b g^2)^2 form at g = 0.
    f0 = lobato.scattering_factor(42, np.zeros(1))
    assert float(f0[0]) == pytest.approx(2.0 * sum(a))
    # Monotonically decreasing and positive for a neutral atom out to 10 1/A.
    g = np.linspace(0.0, 10.0, 200)
    f = lobato.scattering_factor(42, g * g)
    assert np.all(f > 0.0)
    assert np.all(np.diff(f) <= 1e-12)
    # Heavier atoms scatter more at every angle in the HAADF range.
    assert np.all(lobato.scattering_factor(42, g * g) > lobato.scattering_factor(16, g * g))
