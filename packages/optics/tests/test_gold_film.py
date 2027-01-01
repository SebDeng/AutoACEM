"""World continuity, morphological controls and resolvable crystalline texture."""

from dataclasses import replace

import numpy as np

from autoacem_optics.gold_film import GoldFilm


def axis(fov: float, size: int) -> np.ndarray:
    return (np.arange(size) + 0.5 - size / 2) * fov / size


def test_film_is_seeded_and_cropping_does_not_redraw_the_world() -> None:
    sample = GoldFilm(seed=42)
    x = axis(600e-9, 128)
    full = sample.render(x, x)
    assert np.array_equal(full, GoldFilm(seed=42).render(x, x))
    np.testing.assert_allclose(full[30:70, 20:60], sample.render(x[20:60], x[30:70]))
    assert not np.allclose(full, GoldFilm(seed=43).render(x, x))
    assert full.min() >= sample.carbon_signal


def test_wider_or_more_continuous_channels_reduce_gold_coverage() -> None:
    sample = GoldFilm(seed=4)
    x = axis(900e-9, 160)
    coverage = sample.coverage(x, x).mean()
    assert 0.65 < coverage < 0.95
    assert replace(sample, gap_width_m=12e-9).coverage(x, x).mean() < coverage - 0.05
    assert replace(sample, channel_fraction=0.4).coverage(x, x).mean() > coverage


def test_fringe_field_appears_only_when_resolved_and_survives_zoom() -> None:
    sample = GoldFilm(seed=42, fringed_fraction=1)
    plain = replace(sample, fringe_contrast=0)
    wide = axis(314e-9, 128)
    assert np.array_equal(sample.render(wide, wide), plain.render(wide, wide))
    fine = axis(10e-9, 256)
    fringes = sample.render(fine, fine) - plain.render(fine, fine)
    assert fringes.std() > 0.03
    spectrum = abs(np.fft.fftshift(np.fft.fft2(fringes))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(len(fine), fine[1] - fine[0]))
    radial = np.hypot(f[:, None], f[None, :])
    # A large fraction of the added texture lies around the two declared
    # Au spacings, not in a new arbitrary low-frequency background.
    ring = (radial > 1 / 0.26e-9) & (radial < 1 / 0.18e-9)
    assert spectrum[ring].sum() / spectrum.sum() > 0.8
    np.testing.assert_allclose(
        sample.render(fine, fine)[80:160, 60:180], sample.render(fine[60:180], fine[80:160])
    )


def test_morphology_is_continuous_at_world_cell_boundaries() -> None:
    sample = GoldFilm()
    # Includes many runner-up-site transitions: the bisector distance must
    # not jump when a different neighbour becomes the second nearest site.
    x = axis(300e-9, 1000)
    a = sample.coverage(x, np.array([3.17e-9]))
    b = sample.coverage(x + 1e-14, np.array([3.17e-9]))
    assert np.max(abs(a - b)) < 1e-3
