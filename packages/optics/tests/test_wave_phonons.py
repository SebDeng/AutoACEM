"""Frozen phonons: displaced configurations, and the incoherent average they make."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics.aberrations import Aberrations
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.phonons import STILL, Phonons, configurations, displaced
from autoacem_optics.wave.scan import diffraction_series
from autoacem_optics.wave.structure import mos2_monolayer


def test_a_displaced_configuration_moves_every_atom_by_its_elements_amplitude() -> None:
    crystal = mos2_monolayer((8, 5))
    rng = np.random.default_rng(0)
    moved = displaced(crystal, {42: 0.06, 16: 0.08}, rng)
    assert moved.cell_a == crystal.cell_a and np.array_equal(moved.numbers, crystal.numbers)
    # In-plane only: z is untouched.
    assert np.array_equal(moved.positions_a[:, 2], crystal.positions_a[:, 2])
    # The RMS per axis over many configurations is the amplitude asked for.
    draws = np.stack(
        [
            displaced(crystal, {42: 0.06, 16: 0.08}, np.random.default_rng(s)).positions_a
            for s in range(200)
        ]
    )
    delta = draws[:, :, :2] - crystal.positions_a[None, :, :2]
    delta -= np.round(delta / np.array(crystal.cell_a)) * np.array(crystal.cell_a)  # unwrap
    mo = crystal.numbers == 42
    assert np.sqrt((delta[:, mo, :] ** 2).mean()) == pytest.approx(0.06, rel=0.05)
    assert np.sqrt((delta[:, ~mo, :] ** 2).mean()) == pytest.approx(0.08, rel=0.05)
    # Zero amplitude is the still crystal, bit for bit.
    assert displaced(crystal, {42: 0.0, 16: 0.0}, rng) == crystal
    with pytest.raises(ValueError, match="none given for atomic numbers \\[16\\]"):
        displaced(crystal, {42: 0.06}, rng)


def test_configurations_are_seeded_and_still_is_the_crystal_itself() -> None:
    crystal = mos2_monolayer((3, 2))
    assert list(configurations(crystal, STILL)) == [crystal]
    phonons = Phonons(rms_a={42: 0.05, 16: 0.07}, configurations=4, seed=11)
    first = [c.positions_a for c in configurations(crystal, phonons)]
    again = [c.positions_a for c in configurations(crystal, phonons)]
    assert len(first) == 4 and all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first[0], first[1])
    with pytest.raises(ValueError, match="at least one configuration"):
        Phonons(rms_a={42: 0.05}, configurations=0)
    with pytest.raises(ValueError, match="0 <= u < 1"):
        Phonons(rms_a={42: 1.5})


def test_the_average_keeps_the_intensity_and_lifts_the_diffuse_background() -> None:
    crystal = mos2_monolayer((3, 2))
    grid = Grid.for_structure(crystal, 80e3, 0.13)
    positions = np.array([[1.0, 2.0], [4.3, 3.1], [2.2, 4.4]])
    args = (crystal, grid, 80e3, 21.3e-3, Aberrations(), positions, 0.108)
    still = np.concatenate(list(diffraction_series(*args)))
    zero = np.concatenate(
        list(diffraction_series(*args, phonons=Phonons(rms_a={42: 0.0, 16: 0.0}, configurations=3)))
    )
    assert np.array_equal(still, zero)  # zero amplitude is the still path, byte for byte
    warm = np.concatenate(
        list(
            diffraction_series(
                *args, phonons=Phonons(rms_a={42: 0.06, 16: 0.08}, configurations=12, seed=1)
            )
        )
    )
    assert warm.shape == still.shape and warm.dtype == np.float32
    # Elastic scattering is conserved to what leaves the crop (a fraction of a percent).
    assert np.allclose(warm.sum(axis=(1, 2)), still.sum(axis=(1, 2)), rtol=5e-3)
    # The thermal diffuse background BEYOND the last Bragg disc is what the still
    # lattice lacks: at 80 kV the (300) and (220) discs of MoS2 reach 67 and
    # 74 mrad with a 21.3 mrad probe, so past 80 mrad there is only what
    # vibration scatters there. Inside the disc field the Debye-Waller damping
    # of the sharp reflections can outweigh the diffuse gain, so no claim is
    # made about the 35-80 mrad band position by position.
    h = still.shape[-1]
    yy, xx = np.indices(still.shape[-2:])
    radius = np.hypot(yy - h // 2, xx - h // 2) * (0.108 / (h // 2))
    beyond = (radius > 0.080) & (radius < 0.105)
    assert (warm[:, beyond].sum(axis=1) > still[:, beyond].sum(axis=1)).all()
    # ... and it is an average: not any single configuration's pattern.
    one = np.concatenate(
        list(
            diffraction_series(
                *args, phonons=Phonons(rms_a={42: 0.06, 16: 0.08}, configurations=1, seed=1)
            )
        )
    )
    assert not np.array_equal(one, warm)
    with pytest.raises(TypeError, match="Phonons"):
        list(diffraction_series(*args, phonons=None))  # type: ignore[arg-type]
