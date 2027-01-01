"""Seeded new geometry, source-family identity, and world-coordinate continuity."""

from dataclasses import replace

import numpy as np
import pytest

from autoacem_optics.film_synthesis import _cut, synthesized_field
from autoacem_optics.gold_film import GoldFilm


def axis(size=384):
    return (np.arange(size) + 0.5 - size / 2) * 600e-9 / size


def test_seed_rebuild_is_exact_and_other_seeds_change_geometry_without_texture():
    sample = GoldFilm(seed=41, morphology="synthesized", fringe_contrast=0, thickness_variation=0)
    x = axis()
    first = sample.coverage(x, x)
    identity = sample.morphology_provenance()["field_sha256"]
    synthesized_field.cache_clear()
    np.testing.assert_array_equal(first, sample.coverage(x, x))
    assert identity == sample.morphology_provenance()["field_sha256"]
    other = replace(sample, seed=42).coverage(x, x)
    assert ((first < 0.5) != (other < 0.5)).mean() > 0.15
    assert identity != replace(sample, seed=42).morphology_provenance()["field_sha256"]


def test_new_layout_is_not_just_a_rotation_or_translation():
    x = axis(256)
    masks = [GoldFilm(seed=s, morphology="synthesized").coverage(x, x) < 0.5 for s in (41, 42)]
    a, b = [m.astype(float) - m.mean() for m in masks]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    for flip in (False, True):
        for turn in range(4):
            candidate = np.rot90(b[:, ::-1] if flip else b, turn)
            correlation = np.fft.ifft2(np.fft.fft2(a) * np.fft.fft2(candidate).conj()).real
            assert correlation.max() / norm < 0.3


def test_crop_and_zoom_keep_the_same_synthesized_world():
    sample = GoldFilm(seed=43, morphology="synthesized")
    x = axis()
    whole = sample.coverage(x, x)
    np.testing.assert_array_equal(whole[50:150, 160:220], sample.coverage(x[160:220], x[50:150]))
    fine = (np.arange(512) + 0.5 - 256) * 20e-9 / 512
    # Zoom does not regenerate a field or change its identity.
    before = sample.morphology_provenance()["field_sha256"]
    assert np.isfinite(sample.coverage(fine, fine)).all()
    assert sample.morphology_provenance()["field_sha256"] == before
    assert 0.10 < (whole < 0.5).mean() < 0.23


def test_seam_follows_the_low_cost_connected_path():
    path = np.array([1, 2, 2, 1, 0])
    error = np.full((5, 3), 100.0)
    error[np.arange(5), path] = 0
    np.testing.assert_array_equal(_cut(error).sum(axis=1), path)


def test_impossible_sampling_and_off_field_requests_refuse():
    with pytest.raises(ValueError, match="0.5--2 nm"):
        GoldFilm(morphology="synthesized", synthesis_pixel_m=1e-12)
    with pytest.raises(ValueError, match="64--2048"):
        GoldFilm(morphology="synthesized", synthesis_extent_m=10e-6)
    with pytest.raises(ValueError, match="finite"):
        GoldFilm(morphology="synthesized").coverage(np.array([1e-6]), np.array([0.0]))
