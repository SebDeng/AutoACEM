import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from autoacem.analysis import CarrierLevels
from autoacem.analysis.spatial_flood import (
    SpatialFloodConfig,
    SpatialInferenceDomain,
    SpatialMetalPosterior,
    _fft_convolve_pair,
    _fft_convolve_same,
    build_spatial_metal_posterior,
)
from autoacem.analysis.spatial_survey import SpatialSurveyFrame
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition


def _frame(
    image: np.ndarray,
    *,
    x_m: float = 0.0,
    y_m: float = 0.0,
    pixel_m: float = 2e-6,
    scan_rotation_rad: float | None = 0.0,
) -> Frame:
    return Frame(
        data=image,
        metadata=FrameMetadata(
            acquired_at=datetime(2026, 8, 23, tzinfo=UTC),
            detector="HAADF",
            optical_mode=OpticalMode.STEM,
            field_of_view_m=image.shape[1] * pixel_m,
            pixel_size_m=pixel_m,
            defocus_m=0.0,
            dwell_time_s=1e-6,
            stage=StagePosition(x=x_m, y=y_m, alpha=0.0, beta=0.0),
            is_beam_blanked=False,
            scan_rotation_rad=scan_rotation_rad,
        ),
    )


def _bright_frame(
    image: np.ndarray,
    *,
    x_m: float = 0.0,
    y_m: float = 0.0,
    pixel_m: float = 2e-6,
    scan_rotation_rad: float | None = 0.0,
) -> Frame:
    return _frame(
        image,
        x_m=x_m,
        y_m=y_m,
        pixel_m=pixel_m,
        scan_rotation_rad=scan_rotation_rad,
    )


def _small_domain() -> SpatialInferenceDomain:
    return SpatialInferenceDomain(0.0, 0.0, 40e-6, 4e-6)


def test_empty_flood_has_the_full_circle_but_no_invented_probability() -> None:
    domain = SpatialInferenceDomain(0.0, 0.0, 990e-6, 990e-6 / 256)
    field = build_spatial_metal_posterior((), None, domain)
    assert field.domain_mask.shape == (512, 512)
    assert field.domain_mask.sum() > 200_000
    assert field.posterior_mean is None
    assert not np.any(field.flood_support)
    assert not np.any(field.classification_confidence)


@pytest.mark.parametrize(
    "domain",
    [
        SpatialInferenceDomain(0.0, 0.0, 0.0, 1e-6),
        SpatialInferenceDomain(0.0, 0.0, 1e-3, -1e-6),
    ],
)
def test_invalid_flood_domain_is_rejected(domain: SpatialInferenceDomain) -> None:
    with pytest.raises(ValueError):
        build_spatial_metal_posterior((), None, domain)


@pytest.mark.parametrize(
    "config",
    [
        SpatialFloodConfig(length_scale_m=0.0),
        SpatialFloodConfig(prior_precision=float("inf")),
        SpatialFloodConfig(support_scale=-1.0),
    ],
)
def test_invalid_flood_config_is_rejected(config: SpatialFloodConfig) -> None:
    with pytest.raises(ValueError):
        build_spatial_metal_posterior((), None, _small_domain(), config)


def test_unresolved_levels_keep_direct_coverage_without_a_probability_field() -> None:
    frame = SpatialSurveyFrame(_bright_frame(np.ones((4, 4))), "bright")
    field = build_spatial_metal_posterior((frame,), None, _small_domain())
    assert field.posterior_mean is None
    assert np.any(field.direct_coverage)
    assert field.direct_metal_probability is None
    assert field.direct_boundary_strength is None
    assert field.direct_orientation_tensor is None
    assert not np.any(field.flood_support)
    assert len(field.input_digest) == 64
    assert all(character in "0123456789abcdef" for character in field.input_digest)


def test_fixed_grid_retains_direct_metal_sides_and_nan_convention() -> None:
    image = np.zeros((16, 16), dtype=np.float64)
    image[:, 8:] = 1.0
    field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(_bright_frame(image), "bright"),),
        CarrierLevels(vacuum=0.0, bulk=1.0),
        _small_domain(),
    )

    observed = field.direct_coverage > 0.0
    unobserved = field.domain_mask & ~observed
    outside = ~field.domain_mask
    assert field.direct_metal_probability is not None
    assert field.direct_boundary_strength is not None
    assert field.direct_orientation_tensor is not None
    assert field.direct_metal_probability.shape == field.domain_mask.shape
    assert field.direct_boundary_strength.shape == field.domain_mask.shape
    assert field.direct_orientation_tensor.shape == (*field.domain_mask.shape, 2, 2)
    assert np.nanmin(field.direct_metal_probability[observed]) < 0.1
    assert np.nanmax(field.direct_metal_probability[observed]) > 0.9
    assert np.nanmax(field.direct_boundary_strength) > 0.0
    for values in (field.direct_metal_probability, field.direct_boundary_strength):
        assert np.isfinite(values[observed]).all()
        assert np.isnan(values[unobserved]).all()
        assert np.isnan(values[outside]).all()
    assert np.isfinite(field.direct_orientation_tensor[observed]).all()
    assert np.isnan(field.direct_orientation_tensor[unobserved]).all()
    assert np.isnan(field.direct_orientation_tensor[outside]).all()


def test_corner_gradient_tensor_has_stage_xy_energy_and_is_symmetric() -> None:
    image = np.zeros((16, 16), dtype=np.float64)
    image[8:, 8:] = 1.0
    field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(_bright_frame(image), "bright"),),
        CarrierLevels(vacuum=0.0, bulk=1.0),
        _small_domain(),
    )

    tensor = field.direct_orientation_tensor
    assert tensor is not None
    assert np.nansum(tensor[..., 0, 0]) > 0.0, "column gradients carry stage-x energy"
    assert np.nansum(tensor[..., 1, 1]) > 0.0, "row gradients carry stage-y energy"
    np.testing.assert_allclose(tensor[..., 0, 1], tensor[..., 1, 0], equal_nan=True)


def test_one_edge_frame_supplies_metal_and_vacuum_sources_across_its_pixels() -> None:
    image = np.zeros((16, 16), dtype=np.float64)
    image[:, 8:] = 1.0
    frame = _bright_frame(image, x_m=0.0, y_m=0.0, pixel_m=2e-6)
    field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(frame, "bright"),),
        CarrierLevels(vacuum=0.0, bulk=1.0),
        _small_domain(),
        SpatialFloodConfig(length_scale_m=20e-6),
    )
    assert field.posterior_mean is not None
    y = field.posterior_mean.shape[0] // 2
    x = field.posterior_mean.shape[1] // 2
    assert field.posterior_mean[y, x - 2] < 0.5
    assert field.posterior_mean[y, x + 2] > 0.5
    assert np.count_nonzero(field.direct_coverage) > 2


def test_frame_order_does_not_change_per_cell_flood_sources() -> None:
    first = SpatialSurveyFrame(_bright_frame(np.zeros((8, 8)), x_m=-12e-6), "bright")
    second = SpatialSurveyFrame(_bright_frame(np.ones((8, 8)), x_m=12e-6), "bright")
    levels = CarrierLevels(vacuum=0.0, bulk=1.0)
    forward = build_spatial_metal_posterior((first, second), levels, _small_domain())
    reverse = build_spatial_metal_posterior((second, first), levels, _small_domain())
    assert forward.posterior_mean is not None
    assert reverse.posterior_mean is not None
    np.testing.assert_allclose(forward.posterior_mean, reverse.posterior_mean, equal_nan=True)
    np.testing.assert_allclose(forward.direct_coverage, reverse.direct_coverage)


def test_unverified_basis_is_excluded_from_the_flood() -> None:
    frame = _bright_frame(np.ones((8, 8)), scan_rotation_rad=0.1)
    field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(frame, "bright"),), CarrierLevels(0.0, 1.0), _small_domain()
    )
    assert field.resolved
    assert field.exclusions[0].reason == "unverified image-to-stage basis"
    assert not np.any(field.direct_coverage)
    assert field.direct_metal_probability is not None
    assert field.direct_boundary_strength is not None
    assert field.direct_orientation_tensor is not None
    assert np.isnan(field.direct_metal_probability).all()
    assert np.isnan(field.direct_boundary_strength).all()
    assert np.isnan(field.direct_orientation_tensor).all()


def test_dark_and_bright_physical_equivalents_have_the_same_posterior() -> None:
    bright = SpatialSurveyFrame(_bright_frame(np.array([[0.0, 1.0], [0.0, 1.0]])), "bright")
    dark = SpatialSurveyFrame(_bright_frame(np.array([[0.0, -1.0], [0.0, -1.0]])), "dark")
    bright_field = build_spatial_metal_posterior((bright,), CarrierLevels(0.0, 1.0), _small_domain())
    dark_field = build_spatial_metal_posterior((dark,), CarrierLevels(0.0, 1.0), _small_domain())
    assert bright_field.posterior_mean is not None
    assert dark_field.posterior_mean is not None
    np.testing.assert_allclose(bright_field.posterior_mean, dark_field.posterior_mean)
    assert bright_field.direct_metal_probability is not None
    assert dark_field.direct_metal_probability is not None
    assert bright_field.direct_boundary_strength is not None
    assert dark_field.direct_boundary_strength is not None
    assert bright_field.direct_orientation_tensor is not None
    assert dark_field.direct_orientation_tensor is not None
    np.testing.assert_allclose(
        bright_field.direct_metal_probability,
        dark_field.direct_metal_probability,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        bright_field.direct_boundary_strength,
        dark_field.direct_boundary_strength,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        bright_field.direct_orientation_tensor,
        dark_field.direct_orientation_tensor,
        equal_nan=True,
    )


def test_one_frame_direct_precision_is_capped_across_detector_resolutions() -> None:
    low_resolution = SpatialSurveyFrame(
        _bright_frame(np.ones((4, 4)), pixel_m=2e-6),
        "bright",
    )
    high_resolution = SpatialSurveyFrame(
        _bright_frame(np.ones((8, 8)), pixel_m=1e-6),
        "bright",
    )
    levels = CarrierLevels(0.0, 1.0)

    low = build_spatial_metal_posterior((low_resolution,), levels, _small_domain())
    high = build_spatial_metal_posterior((high_resolution,), levels, _small_domain())
    repeated = build_spatial_metal_posterior(
        (high_resolution, high_resolution), levels, _small_domain()
    )

    assert low.direct_metal_probability is not None
    assert high.direct_metal_probability is not None
    np.testing.assert_array_equal(low.direct_coverage, high.direct_coverage)
    assert np.max(low.direct_coverage) == pytest.approx(1.0)
    assert np.max(high.direct_coverage) == pytest.approx(1.0)
    np.testing.assert_allclose(repeated.direct_coverage, 2.0 * high.direct_coverage)
    np.testing.assert_allclose(
        low.direct_metal_probability,
        high.direct_metal_probability,
        equal_nan=True,
    )


def test_input_digest_is_deterministic_ordered_and_sensitive() -> None:
    image = np.arange(64, dtype=np.uint16).reshape(8, 8)
    base = SpatialSurveyFrame(_bright_frame(image), "bright")
    copied = SpatialSurveyFrame(
        Frame(base.frame.data.copy(), base.frame.metadata.model_copy(deep=True)),
        "bright",
    )
    levels = CarrierLevels(0.0, 63.0)
    domain = _small_domain()
    config = SpatialFloodConfig(length_scale_m=12e-6)

    base_field = build_spatial_metal_posterior((base,), levels, domain, config)
    copied_field = build_spatial_metal_posterior((copied,), levels, domain, config)
    assert base_field.input_digest == copied_field.input_digest

    changed_pixels = image.copy()
    changed_pixels[0, 0] += 1
    pixel_field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(Frame(changed_pixels, base.frame.metadata), "bright"),),
        levels,
        domain,
        config,
    )
    polarity_field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(base.frame, "dark"),), levels, domain, config
    )
    metadata_field = build_spatial_metal_posterior(
        (
            SpatialSurveyFrame(
                Frame(
                    image,
                    base.frame.metadata.model_copy(update={"detector": "BF-S"}),
                ),
                "bright",
            ),
        ),
        levels,
        domain,
        config,
    )
    levels_field = build_spatial_metal_posterior(
        (base,), CarrierLevels(0.0, 64.0), domain, config
    )
    domain_field = build_spatial_metal_posterior(
        (base,), levels, replace(domain, center_x_m=1e-6), config
    )
    config_field = build_spatial_metal_posterior(
        (base,), levels, domain, replace(config, support_scale=4.0)
    )
    excluded_field = build_spatial_metal_posterior(
        (
            SpatialSurveyFrame(
                Frame(
                    image,
                    base.frame.metadata.model_copy(update={"scan_rotation_rad": 0.1}),
                ),
                "bright",
            ),
        ),
        levels,
        domain,
        config,
    )
    second = SpatialSurveyFrame(_bright_frame(image, x_m=8e-6), "bright")
    ordered = build_spatial_metal_posterior((base, second), levels, domain, config)
    reversed_order = build_spatial_metal_posterior((second, base), levels, domain, config)

    for changed in (
        pixel_field,
        polarity_field,
        metadata_field,
        levels_field,
        domain_field,
        config_field,
        excluded_field,
    ):
        assert changed.input_digest != base_field.input_digest
    assert ordered.input_digest != reversed_order.input_digest
    assert excluded_field.exclusions


def test_input_digest_accepts_numpy_scalars_and_numpy_metadata_extra() -> None:
    image = np.arange(64, dtype=np.uint16).reshape(8, 8)
    base = _bright_frame(image)
    metadata = base.metadata.model_copy(
        update={
            "extra": {
                "gain": np.float32(1.25),
                "binning": np.int64(2),
                "calibration": np.array([1.0, 2.0], dtype=np.float32),
            }
        }
    )
    frame = SpatialSurveyFrame(Frame(image, metadata), "bright")
    levels = CarrierLevels(np.float32(0.0), np.float64(63.0))
    domain = SpatialInferenceDomain(
        np.float64(0.0),
        np.float32(0.0),
        np.float64(40e-6),
        np.float32(4e-6),
    )
    config = SpatialFloodConfig(
        length_scale_m=np.float64(12e-6),
        prior_precision=np.float32(0.1),
        support_scale=np.int64(3),
    )

    first = build_spatial_metal_posterior((frame,), levels, domain, config)
    copied = build_spatial_metal_posterior((frame,), levels, domain, config)
    changed_metadata = metadata.model_copy(
        update={
            "extra": {
                **metadata.extra,
                "calibration": np.array([1.0, 3.0], dtype=np.float32),
            }
        }
    )
    changed = build_spatial_metal_posterior(
        (SpatialSurveyFrame(Frame(image, changed_metadata), "bright"),),
        levels,
        domain,
        config,
    )

    assert first.input_digest == copied.input_digest
    assert changed.input_digest != first.input_digest


def _input_digest_with_extra(extra: object) -> str:
    image = np.arange(64, dtype=np.uint16).reshape(8, 8)
    base = _bright_frame(image)
    metadata = base.metadata.model_copy(update={"extra": {"value": extra}})
    return build_spatial_metal_posterior(
        (SpatialSurveyFrame(Frame(image, metadata), "bright"),),
        CarrierLevels(0.0, 63.0),
        _small_domain(),
    ).input_digest


def test_input_digest_type_tags_prevent_metadata_representation_collisions() -> None:
    array = np.array([1.0, 2.0], dtype=np.float32)
    marker_dictionary = {
        "__numpy_array__": {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
        }
    }
    moment = datetime(2026, 8, 24, 1, 2, 3, tzinfo=UTC)

    assert _input_digest_with_extra(array) != _input_digest_with_extra(marker_dictionary)
    assert _input_digest_with_extra(moment) != _input_digest_with_extra(moment.isoformat())
    assert _input_digest_with_extra(OpticalMode.STEM) != _input_digest_with_extra("stem")
    assert _input_digest_with_extra(b"stem") != _input_digest_with_extra("stem")
    assert _input_digest_with_extra({"a": 1, "b": 2}) == _input_digest_with_extra(
        {"b": 2, "a": 1}
    )


def test_input_digest_rejects_metadata_without_a_stable_encoding() -> None:
    with pytest.raises(TypeError, match="unsupported digest metadata type"):
        _input_digest_with_extra(object())


def test_input_digest_preserves_array_shape_dtype_metadata_and_buffer_semantics() -> None:
    scalar = np.array(1.0, dtype=np.float32)
    vector = np.array([1.0], dtype=np.float32)
    metres = np.dtype(np.float32, metadata={"unit": "m"})
    micrometres = np.dtype(np.float32, metadata={"unit": "um"})
    metres_array = np.array([1.0, 2.0], dtype=metres)
    micrometres_array = np.array([1.0, 2.0], dtype=micrometres)
    raw = bytearray(b"\x01\x02\x03\x04")
    bytes_view = memoryview(raw).cast("B")
    integer_view = memoryview(raw).cast("I")
    object_array = np.array([datetime(2026, 8, 24, tzinfo=UTC), {"x", "y"}], dtype=object)

    assert _input_digest_with_extra(scalar) != _input_digest_with_extra(vector)
    assert _input_digest_with_extra(metres_array) != _input_digest_with_extra(
        micrometres_array
    )
    assert _input_digest_with_extra(bytes_view) != _input_digest_with_extra(integer_view)
    assert _input_digest_with_extra(object_array) != _input_digest_with_extra(
        tuple(object_array)
    )

    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    metres_frame = SpatialSurveyFrame(_bright_frame(image.astype(metres)), "bright")
    micrometres_frame = SpatialSurveyFrame(_bright_frame(image.astype(micrometres)), "bright")
    levels = CarrierLevels(0.0, 63.0)
    assert build_spatial_metal_posterior(
        (metres_frame,), levels, _small_domain()
    ).input_digest != build_spatial_metal_posterior(
        (micrometres_frame,), levels, _small_domain()
    ).input_digest


def test_input_digest_rejects_stateful_ndarray_subclasses_in_metadata() -> None:
    first = np.ma.array([1.0, 2.0], mask=[False, True])
    second = np.ma.array([1.0, 2.0], mask=[True, False])

    with pytest.raises(TypeError, match="ndarray subclass"):
        _input_digest_with_extra(first)
    with pytest.raises(TypeError, match="ndarray subclass"):
        _input_digest_with_extra(second)


def test_input_digest_is_stable_across_hash_seeds_for_unordered_metadata() -> None:
    script = """
from datetime import UTC, datetime
import numpy as np
from autoacem.analysis import CarrierLevels
from autoacem.analysis.spatial_flood import SpatialInferenceDomain, build_spatial_metal_posterior
from autoacem.analysis.spatial_survey import SpatialSurveyFrame
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition

image = np.arange(64, dtype=np.uint16).reshape(8, 8)
metadata = FrameMetadata(
    acquired_at=datetime(2026, 8, 24, tzinfo=UTC),
    detector="HAADF",
    optical_mode=OpticalMode.STEM,
    field_of_view_m=16e-6,
    pixel_size_m=2e-6,
    defocus_m=0.0,
    dwell_time_s=1e-6,
    stage=StagePosition(x=0.0, y=0.0, alpha=0.0, beta=0.0),
    is_beam_blanked=False,
    scan_rotation_rad=0.0,
    extra={"labels": {"alpha", "bravo", "charlie", "delta", "echo"}},
)
field = build_spatial_metal_posterior(
    (SpatialSurveyFrame(Frame(image, metadata), "bright"),),
    CarrierLevels(0.0, 63.0),
    SpatialInferenceDomain(0.0, 0.0, 40e-6, 4e-6),
)
print(field.input_digest)
"""
    digests = {
        subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            text=True,
        ).strip()
        for seed in range(1, 5)
    }

    assert len(digests) == 1


def test_input_digest_rejects_non_sha256_text() -> None:
    field = _single_metal_sample_posterior()

    with pytest.raises(ValueError, match="input_digest"):
        replace(field, input_digest="f" * 63)
    with pytest.raises(ValueError, match="input_digest"):
        replace(field, input_digest="F" * 64)


def test_gradient_tensor_shape_is_validated() -> None:
    field = _single_metal_sample_posterior()
    wrong_shape = np.zeros((*field.domain_mask.shape, 2, 1))

    with pytest.raises(ValueError, match="direct_orientation_tensor"):
        replace(field, direct_orientation_tensor=wrong_shape)


def _single_metal_sample_posterior() -> SpatialMetalPosterior:
    return build_spatial_metal_posterior(
        (SpatialSurveyFrame(_bright_frame(np.ones((2, 2))), "bright"),),
        CarrierLevels(0.0, 1.0),
        _small_domain(),
        SpatialFloodConfig(length_scale_m=10e-6),
    )


def _centre_and_far_in_domain_indices(
    field: SpatialMetalPosterior,
) -> tuple[tuple[int, int], tuple[int, int]]:
    mask = field.domain_mask
    rows, columns = mask.shape
    y, x = np.indices(mask.shape)
    radius_squared = (y - (rows - 1) / 2) ** 2 + (x - (columns - 1) / 2) ** 2
    in_domain = np.flatnonzero(mask)
    centre = np.unravel_index(in_domain[np.argmin(radius_squared.ravel()[in_domain])], mask.shape)
    far = np.unravel_index(in_domain[np.argmax(radius_squared.ravel()[in_domain])], mask.shape)
    return centre, far


def test_one_sample_updates_every_in_domain_cell_with_decaying_support() -> None:
    field = _single_metal_sample_posterior()
    assert np.all(field.flood_support[field.domain_mask] > 0.0)
    centre, far = _centre_and_far_in_domain_indices(field)
    assert field.flood_support[centre] > field.flood_support[far] > 0.0
    assert field.sampling_confidence[centre] > field.sampling_confidence[far] > 0.0


def _overlapping_conflicting_posterior() -> SpatialMetalPosterior:
    vacuum = SpatialSurveyFrame(_bright_frame(np.zeros((4, 4))), "bright")
    metal = SpatialSurveyFrame(_bright_frame(np.ones((4, 4))), "bright")
    return build_spatial_metal_posterior(
        (vacuum, metal),
        CarrierLevels(0.0, 1.0),
        _small_domain(),
        SpatialFloodConfig(length_scale_m=10e-6),
    )


def _centre_index(field: SpatialMetalPosterior) -> tuple[int, int]:
    centre, _ = _centre_and_far_in_domain_indices(field)
    return centre


def test_conflicting_evidence_has_support_without_classification_confidence() -> None:
    field = _overlapping_conflicting_posterior()
    centre = _centre_index(field)
    assert field.flood_support[centre] > 0.0
    assert field.posterior_mean is not None
    assert field.posterior_mean[centre] == pytest.approx(0.5, abs=0.03)
    assert field.classification_confidence[centre] < 0.05


def test_repeated_frame_increases_support_and_moves_toward_its_likelihood() -> None:
    frame = SpatialSurveyFrame(_bright_frame(np.full((4, 4), 0.8)), "bright")
    config = SpatialFloodConfig(length_scale_m=10e-6)
    one = build_spatial_metal_posterior((frame,), CarrierLevels(0.0, 1.0), _small_domain(), config)
    repeated = build_spatial_metal_posterior(
        (frame, frame), CarrierLevels(0.0, 1.0), _small_domain(), config
    )
    centre = _centre_index(one)
    assert one.posterior_mean is not None
    assert repeated.posterior_mean is not None
    assert repeated.flood_support[centre] > one.flood_support[centre]
    assert repeated.classification_confidence[centre] > one.classification_confidence[centre]
    assert 0.5 < one.posterior_mean[centre] < repeated.posterior_mean[centre] < 0.8


def test_direct_products_leave_legacy_posterior_numerics_unchanged() -> None:
    image = np.zeros((4, 4), dtype=np.float64)
    image[:, 2:] = 1.0
    field = build_spatial_metal_posterior(
        (SpatialSurveyFrame(_bright_frame(image), "bright"),),
        CarrierLevels(0.0, 1.0),
        SpatialInferenceDomain(0.0, 0.0, 4e-6, 2e-6),
        SpatialFloodConfig(length_scale_m=2e-6),
    )

    expected_support = np.array(
        [
            [0.0, 3.668686868686868, 3.668686868686868, 0.0],
            [3.668686868686868, 4.733333333333333, 4.733333333333333, 3.668686868686869],
            [3.668686868686868, 4.733333333333333, 4.733333333333333, 3.668686868686869],
            [0.0, 3.668686868686869, 3.668686868686869, 0.0],
        ]
    )
    expected_posterior = np.array(
        [
            [np.nan, 0.376440632538193, 0.623559367461807, np.nan],
            [0.234923612972393, 0.362068965517241, 0.637931034482759, 0.765076387027607],
            [0.234923612972393, 0.362068965517241, 0.637931034482759, 0.765076387027606],
            [np.nan, 0.376440632538193, 0.623559367461807, np.nan],
        ]
    )
    np.testing.assert_allclose(field.flood_support, expected_support, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        field.posterior_mean,
        expected_posterior,
        rtol=0.0,
        atol=1e-14,
        equal_nan=True,
    )


def _representative_performance_inputs() -> tuple[SpatialSurveyFrame, ...]:
    image = np.full((64, 64), 1000, dtype=np.uint16)
    image[:, -12:] = 100
    inputs = []
    for index in range(68):
        angle = 2.0 * np.pi * index / 68
        inputs.append(
            SpatialSurveyFrame(
                _bright_frame(
                    image,
                    x_m=500e-6 * np.cos(angle),
                    y_m=500e-6 * np.sin(angle),
                    pixel_m=0.35e-6,
                ),
                "dark",
            )
        )
    return tuple(inputs)


@pytest.mark.parametrize("frame_count", (21, 68))
def test_direct_products_keep_representative_warm_build_below_150_ms(
    frame_count: int,
) -> None:
    inputs = _representative_performance_inputs()[:frame_count]
    levels = CarrierLevels(-1000.0, -100.0)
    domain = SpatialInferenceDomain(0.0, 0.0, 990e-6, 990e-6 / 256.0)
    build_spatial_metal_posterior(inputs, levels, domain)
    elapsed = []
    for _ in range(3):
        started = perf_counter()
        build_spatial_metal_posterior(inputs, levels, domain)
        elapsed.append(perf_counter() - started)

    assert median(elapsed) < 0.150


def test_fft_convolution_uses_a_centre_aligned_linear_crop() -> None:
    values = np.array([[0.0, 1.0], [2.0, 3.0]])
    kernel = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    actual = _fft_convolve_same(values, kernel)
    np.testing.assert_allclose(actual, np.array([[11.0, 17.0], [29.0, 35.0]]))


def _naive_same_convolution(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Small literal linear convolution oracle independent of the FFT path."""
    full = np.zeros(
        tuple(a + b - 1 for a, b in zip(values.shape, kernel.shape, strict=True))
    )
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            full[y : y + kernel.shape[0], x : x + kernel.shape[1]] += (
                values[y, x] * kernel
            )
    y_start = (kernel.shape[0] - 1) // 2
    x_start = (kernel.shape[1] - 1) // 2
    return full[
        y_start : y_start + values.shape[0],
        x_start : x_start + values.shape[1],
    ]


def test_fft_pair_matches_linear_convolution_without_corner_wrap() -> None:
    first = np.zeros((4, 5))
    first[0, 0] = 2.0
    first[-1, -1] = -0.5
    second = np.arange(20, dtype=np.float64).reshape(4, 5) / 7.0
    kernel = np.arange(35, dtype=np.float64).reshape(5, 7) / 11.0

    actual_first, actual_second = _fft_convolve_pair(first, second, kernel)

    np.testing.assert_allclose(actual_first, _naive_same_convolution(first, kernel), atol=1e-12)
    np.testing.assert_allclose(
        actual_second,
        _naive_same_convolution(second, kernel),
        atol=1e-12,
    )


def _assert_in_place_mutation_is_rejected(values: np.ndarray) -> None:
    with pytest.raises(ValueError):
        values[0, 0] = 0
    with pytest.raises(ValueError):
        values.setflags(write=True)


def test_resolved_posterior_arrays_are_immutably_published() -> None:
    field = _single_metal_sample_posterior()
    assert field.posterior_mean is not None
    assert field.direct_metal_probability is not None
    assert field.direct_boundary_strength is not None
    assert field.direct_orientation_tensor is not None
    for values in (
        field.domain_mask,
        field.posterior_mean,
        field.flood_support,
        field.sampling_confidence,
        field.classification_confidence,
        field.direct_coverage,
        field.direct_metal_probability,
        field.direct_boundary_strength,
        field.direct_orientation_tensor,
    ):
        _assert_in_place_mutation_is_rejected(values)


def test_unresolved_posterior_keeps_none_mean_and_immutable_arrays() -> None:
    field = build_spatial_metal_posterior((), None, _small_domain())
    assert field.posterior_mean is None
    assert field.direct_metal_probability is None
    assert field.direct_boundary_strength is None
    assert field.direct_orientation_tensor is None
    for values in (
        field.domain_mask,
        field.flood_support,
        field.sampling_confidence,
        field.classification_confidence,
        field.direct_coverage,
    ):
        _assert_in_place_mutation_is_rejected(values)
