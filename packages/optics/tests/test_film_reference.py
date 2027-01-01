"""Finite empirical morphology, spatial registration, and honest provenance."""

import hashlib
from importlib.resources import files

import numpy as np
import pytest

from autoacem_optics.film_reference import reference_distance, reference_provenance
from autoacem_optics.gold_film import GoldFilm


@pytest.mark.parametrize(
    "name,extent", [("reference_a", 600), ("reference_b", 444.1), ("reference_c", 314)]
)
def test_packaged_reference_is_finite_and_identified_by_its_digest(name, extent):
    record = reference_provenance(name)
    data = files("autoacem_optics").joinpath("data", f"gold_film_{name}.npz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == record["fixture_sha256"]
    x = (np.arange(256) + 0.5 - 128) * extent * 1e-9 / 256
    sample = GoldFilm(morphology=name)
    gold = sample.coverage(x, x)
    assert np.isfinite(gold).all()
    assert 0.10 < (gold < 0.5).mean() < 0.21
    assert "not recovered" in record["grain_texture"]
    assert record["unobserved_fraction"] > 0


def test_empirical_geometry_keeps_registration_and_does_not_change_with_grain_seed():
    x = (np.arange(512) + 0.5 - 256) * 600e-9 / 512
    sample = GoldFilm(morphology="reference_a")
    whole = sample.coverage(x, x)
    np.testing.assert_allclose(whole[100:190, 270:320], sample.coverage(x[270:320], x[100:190]))
    np.testing.assert_array_equal(whole, GoldFilm(morphology="reference_a", seed=81).coverage(x, x))


def test_reference_halo_is_finite_instead_of_silently_tiling_the_specimen():
    x = np.array([-300e-9, 0, 300e-9])
    assert np.isfinite(reference_distance(x, x, "reference_a", 50e-9)).all()
    with pytest.raises(ValueError, match="finite 600"):
        reference_distance(x + 60e-9, x, "reference_a", 50e-9)
