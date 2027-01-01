from datetime import UTC, datetime

import numpy as np
import pytest

from autoacem.analysis import CarrierLevels
from autoacem.analysis.spatial_survey import (
    SpatialEvidenceExclusion,
    SpatialEvidenceField,
    SpatialSurveyFrame,
    build_spatial_evidence_field,
    eligible_spatial_frames,
)
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition


def _frame_at(
    data: np.ndarray,
    *,
    x_m: float = 0.0,
    y_m: float = 0.0,
    scan_rotation_rad: float | None = 0.0,
    alpha: float | None = 0.0,
    beta: float | None = 0.0,
    pixel_size_m: float = 1e-6,
    field_of_view_m: float | None = None,
) -> Frame:
    return Frame(
        data=data,
        metadata=FrameMetadata(
            acquired_at=datetime(2026, 8, 23, tzinfo=UTC),
            detector="HAADF",
            optical_mode=OpticalMode.STEM,
            field_of_view_m=(
                pixel_size_m * data.shape[-1] if field_of_view_m is None else field_of_view_m
            ),
            pixel_size_m=pixel_size_m,
            defocus_m=0.0,
            dwell_time_s=1e-6,
            stage=StagePosition(x=x_m, y=y_m, alpha=alpha, beta=beta),
            is_beam_blanked=False,
            scan_rotation_rad=scan_rotation_rad,
        ),
    )


def test_eligible_spatial_frames_accepts_a_zero_basis_frame() -> None:
    frame = _frame_at(np.zeros((4, 4)), x_m=12e-6, y_m=-7e-6)
    accepted, excluded = eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))
    assert accepted == (SpatialSurveyFrame(frame, "dark"),)
    assert excluded == ()


@pytest.mark.parametrize(
    ("rotation", "alpha", "beta"),
    [(None, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)],
)
def test_eligible_spatial_frames_excludes_an_unregistered_stage_basis(
    rotation: float | None, alpha: float, beta: float
) -> None:
    frame = _frame_at(
        np.zeros((4, 4)), scan_rotation_rad=rotation, alpha=alpha, beta=beta
    )
    accepted, excluded = eligible_spatial_frames((SpatialSurveyFrame(frame, "bright"),))
    assert accepted == ()
    assert excluded[0].reason == "unverified image-to-stage basis"


@pytest.mark.parametrize(
    "frame",
    [
        _frame_at(np.zeros(4)),
        _frame_at(np.zeros((2, 2, 1))),
        _frame_at(np.array([[0.0, np.nan], [0.0, 0.0]])),
        _frame_at(np.zeros((2, 2)), x_m=np.nan),
        _frame_at(np.zeros((2, 2)), y_m=np.inf),
        _frame_at(np.zeros((2, 2)), pixel_size_m=0.0),
        _frame_at(np.zeros((2, 2)), field_of_view_m=-1.0),
    ],
)
def test_eligible_spatial_frames_rejects_invalid_geometry(frame: Frame) -> None:
    with pytest.raises(ValueError):
        eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))


@pytest.mark.parametrize("field_of_view_m", [3e-6, 5e-6])
def test_eligible_spatial_frames_rejects_pixel_scale_field_of_view_mismatch(
    field_of_view_m: float,
) -> None:
    frame = _frame_at(
        np.zeros((4, 4)),
        pixel_size_m=1e-6,
        field_of_view_m=field_of_view_m,
    )
    with pytest.raises(ValueError, match="pixel_size_m and field_of_view_m are incompatible"):
        eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))


def test_eligible_spatial_frames_accepts_rectangular_data_with_column_fov() -> None:
    frame = _frame_at(np.zeros((2, 4)), pixel_size_m=1e-6, field_of_view_m=4e-6)
    accepted, exclusions = eligible_spatial_frames((SpatialSurveyFrame(frame, "bright"),))
    assert accepted == (SpatialSurveyFrame(frame, "bright"),)
    assert exclusions == ()


@pytest.mark.parametrize("appearance", ["gray", 1, None])
def test_spatial_survey_frame_rejects_invalid_metal_appearance(appearance: object) -> None:
    with pytest.raises(TypeError):
        eligible_spatial_frames(
            (SpatialSurveyFrame(_frame_at(np.zeros((2, 2))), appearance),)  # type: ignore[arg-type]
        )


def test_eligible_spatial_frames_rejects_invalid_input_item() -> None:
    with pytest.raises(TypeError):
        eligible_spatial_frames((object(),))  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_eligible_spatial_frames_rejects_nonfinite_basis_values(value: float) -> None:
    frame = _frame_at(np.zeros((2, 2)), scan_rotation_rad=value)
    with pytest.raises(ValueError):
        eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))


def test_eligible_spatial_frames_rejects_malformed_metadata() -> None:
    frame = Frame(data=np.zeros((2, 2)), metadata=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))


def test_eligible_spatial_frames_rejects_malformed_stage() -> None:
    metadata = _frame_at(np.zeros((2, 2))).metadata.model_copy(update={"stage": object()})
    frame = Frame(data=np.zeros((2, 2)), metadata=metadata)
    with pytest.raises(TypeError):
        eligible_spatial_frames((SpatialSurveyFrame(frame, "dark"),))


def test_exclusion_type_is_public_and_structural() -> None:
    exclusion = SpatialEvidenceExclusion(index=3, reason="unverified image-to-stage basis")
    assert exclusion.index == 3


_LEVELS = CarrierLevels(0.0, 1.0)


def _bright_frame(data: np.ndarray | None = None) -> SpatialSurveyFrame:
    return SpatialSurveyFrame(
        _frame_at(
            np.array([[0.0, 1.0], [0.0, 1.0]]) if data is None else data,
            field_of_view_m=(2 if data is None else data.shape[1]) * 1e-6,
        ),
        "bright",
    )


def _overlapping_bright_frames(
    first_value: float, second_value: float
) -> tuple[SpatialSurveyFrame, SpatialSurveyFrame]:
    return (
        SpatialSurveyFrame(
            _frame_at(np.full((2, 2), first_value), field_of_view_m=2e-6), "bright"
        ),
        SpatialSurveyFrame(
            _frame_at(np.full((2, 2), second_value), field_of_view_m=2e-6), "bright"
        ),
    )


def assert_field_arrays_equal(first: SpatialEvidenceField, second: SpatialEvidenceField) -> None:
    assert first.metal_probability is not None
    assert second.metal_probability is not None
    np.testing.assert_allclose(
        first.metal_probability,
        second.metal_probability,
        equal_nan=True,
    )
    np.testing.assert_array_equal(first.coverage, second.coverage)


def test_build_field_projects_pixel_centres_from_actual_metadata() -> None:
    frame = _frame_at(
        np.array([[0.0, 1.0], [0.0, 1.0]]), x_m=10e-6, y_m=20e-6, pixel_size_m=2e-6
    )
    field = build_spatial_evidence_field((SpatialSurveyFrame(frame, "bright"),), _LEVELS)
    assert field.resolved
    assert field.coverage.sum() == 4
    assert np.nanmax(field.metal_probability) == pytest.approx(1.0)


def test_build_field_has_equal_metal_proxy_for_bright_and_dark_polarity() -> None:
    bright = SpatialSurveyFrame(
        _frame_at(np.array([[0.0, 100.0], [0.0, 100.0]]), field_of_view_m=2e-6), "bright"
    )
    dark = SpatialSurveyFrame(
        _frame_at(np.array([[0.0, -100.0], [0.0, -100.0]]), field_of_view_m=2e-6),
        "dark",
    )
    assert_field_arrays_equal(
        build_spatial_evidence_field((bright,), CarrierLevels(0.0, 100.0)),
        build_spatial_evidence_field((dark,), CarrierLevels(0.0, 100.0)),
    )


def test_dark_polarity_converts_uint16_counts_before_inversion() -> None:
    frame = _frame_at(np.array([[100, 0]], dtype=np.uint16), field_of_view_m=2e-6)

    field = build_spatial_evidence_field(
        (SpatialSurveyFrame(frame, "dark"),),
        CarrierLevels(vacuum=-100.0, bulk=0.0),
    )

    assert field.metal_probability is not None
    observed = field.metal_probability[field.coverage > 0]
    assert observed == pytest.approx([0.0, 1.0])


def test_overlapping_inputs_are_a_coverage_weighted_order_independent_mean() -> None:
    first, second = _overlapping_bright_frames(0.2, 0.8)
    forward = build_spatial_evidence_field((first, second), _LEVELS)
    reverse = build_spatial_evidence_field((second, first), _LEVELS)
    np.testing.assert_allclose(forward.metal_probability, reverse.metal_probability, equal_nan=True)
    assert np.nanmean(forward.metal_probability) == pytest.approx(0.5)


def test_field_without_locked_levels_keeps_coverage_but_no_probability() -> None:
    field = build_spatial_evidence_field((_bright_frame(),), None)
    assert not field.resolved
    assert field.coverage.sum() > 0
    assert field.metal_probability is None
    assert field.boundary_strength is None
    assert field.orientation_coherence is None


@pytest.mark.parametrize(
    "inputs",
    [
        (),
        (SpatialSurveyFrame(_frame_at(np.zeros((2, 2)), scan_rotation_rad=0.1), "bright"),),
    ],
)
def test_resolved_empty_or_excluded_input_has_empty_boundary_diagnostics(
    inputs: tuple[SpatialSurveyFrame, ...],
) -> None:
    field = build_spatial_evidence_field(inputs, _LEVELS)
    assert field.resolved
    assert field.boundary_strength is not None
    assert field.orientation_coherence is not None
    assert field.boundary_strength.shape == (0, 0)
    assert field.orientation_coherence.shape == (0, 0)


def _vertical_transition() -> np.ndarray:
    data = np.zeros((32, 32), dtype=np.float64)
    data[:, 16:] = 1.0
    return data


def _finite_rectangle() -> np.ndarray:
    data = np.zeros((32, 32), dtype=np.float64)
    data[8:24, 10:22] = 1.0
    return data


def test_straight_transition_has_a_long_high_coherence_ribbon() -> None:
    field = build_spatial_evidence_field((_bright_frame(_vertical_transition()),), _LEVELS)
    assert field.boundary_strength is not None
    assert field.orientation_coherence is not None
    supported = field.boundary_strength > 0
    assert supported.sum() > 10
    assert np.nanmedian(field.orientation_coherence[supported]) > 0.95


def test_finite_tooth_has_bounded_boundary_support_without_a_class_label() -> None:
    field = build_spatial_evidence_field((_bright_frame(_finite_rectangle()),), _LEVELS)
    assert field.boundary_strength is not None
    assert field.orientation_coherence is not None
    supported = field.boundary_strength > 0
    assert np.count_nonzero(supported) < field.coverage.size
    assert np.all(np.isnan(field.orientation_coherence[~supported]))
    assert np.nanmin(field.orientation_coherence[supported]) >= 0.0
    assert np.nanmax(field.orientation_coherence) <= 1.0
