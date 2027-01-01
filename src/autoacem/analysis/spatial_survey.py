"""Validation of raw frame inputs for the spatial survey evidence field."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..instrument.types import Frame, FrameMetadata, StagePosition
from .carrier import CarrierLevels


@dataclass(frozen=True)
class SpatialSurveyFrame:
    """A raw acquired frame and its observed metal polarity."""

    frame: Frame
    metal_appearance: Literal["bright", "dark"]


@dataclass(frozen=True)
class SpatialEvidenceExclusion:
    """A well-formed input excluded from spatial evidence, with its reason."""

    index: int
    reason: str


@dataclass(frozen=True)
class SpatialEvidenceField:
    """A bounded stage-space raster of observed spatial evidence."""

    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    coverage: np.ndarray
    metal_probability: np.ndarray | None
    boundary_strength: np.ndarray | None
    orientation_coherence: np.ndarray | None
    levels: CarrierLevels | None
    input_count: int
    exclusions: tuple[SpatialEvidenceExclusion, ...]

    @property
    def resolved(self) -> bool:
        """Whether the field has a calibrated metal occupancy proxy."""
        return self.metal_probability is not None


_UNVERIFIED_BASIS = "unverified image-to-stage basis"
_MAX_RASTER_CELLS = 1_048_576
# Permits binary-float serialization/rounding while rejecting meaningful scan-scale drift.
_PIXEL_FOV_REL_TOL = 1e-9
_PIXEL_FOV_ABS_TOL_M = 1e-15


def eligible_spatial_frames(
    inputs: Sequence[SpatialSurveyFrame],
) -> tuple[tuple[SpatialSurveyFrame, ...], tuple[SpatialEvidenceExclusion, ...]]:
    """Separate valid zero-basis frame inputs from visibly excluded inputs.

    Malformed values and invalid image geometry are errors.  A frame whose
    image-to-stage basis cannot be established (including unknown or nonzero
    scan rotation and tilt) is instead excluded so callers can report it.
    """
    if isinstance(inputs, str | bytes) or not isinstance(inputs, Sequence):
        raise TypeError("spatial survey inputs must be a sequence")

    accepted: list[SpatialSurveyFrame] = []
    exclusions: list[SpatialEvidenceExclusion] = []
    for index, item in enumerate(inputs):
        _validate_item(item)
        frame = item.frame
        _validate_frame_geometry(frame)
        if not _has_verified_zero_basis(frame):
            exclusions.append(SpatialEvidenceExclusion(index, _UNVERIFIED_BASIS))
        else:
            accepted.append(item)
    return tuple(accepted), tuple(exclusions)


def build_spatial_evidence_field(
    inputs: Sequence[SpatialSurveyFrame], levels: CarrierLevels | None
) -> SpatialEvidenceField:
    """Rasterize only observed pixels in actual stage coordinates.

    Pixel centres use the recorded acquisition stage position and pixel scale.
    Each observed pixel contributes once to its bounded raster cell; overlapping
    contributions are accumulated before forming their coverage-weighted mean.
    """
    accepted, exclusions = eligible_spatial_frames(inputs)
    if not accepted:
        return SpatialEvidenceField(
            origin_x_m=0.0,
            origin_y_m=0.0,
            cell_size_m=0.0,
            coverage=np.zeros((0, 0), dtype=np.int64),
            metal_probability=(
                np.zeros((0, 0), dtype=np.float64) if levels is not None else None
            ),
            boundary_strength=(
                np.zeros((0, 0), dtype=np.float64) if levels is not None else None
            ),
            orientation_coherence=(
                np.full((0, 0), np.nan, dtype=np.float64) if levels is not None else None
            ),
            levels=levels,
            input_count=len(inputs),
            exclusions=exclusions,
        )

    pixel_coordinates = tuple(_pixel_coordinates(item.frame) for item in accepted)
    cell_size_m = _cell_size(pixel_coordinates, accepted)
    origin_x_m, origin_y_m, shape = _raster_geometry(pixel_coordinates, accepted, cell_size_m)
    coverage = np.zeros(shape, dtype=np.int64)
    metal_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    boundary_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    normal_xx_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    normal_xy_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    normal_yy_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None

    for item, (x_m, y_m) in zip(accepted, pixel_coordinates, strict=True):
        x_index = np.floor((x_m - origin_x_m) / cell_size_m).astype(np.intp)
        y_index = np.floor((y_m - origin_y_m) / cell_size_m).astype(np.intp)
        np.clip(x_index, 0, shape[1] - 1, out=x_index)
        np.clip(y_index, 0, shape[0] - 1, out=y_index)
        np.add.at(coverage, (y_index.ravel(), x_index.ravel()), 1)
        if metal_sum is not None:
            data = np.asarray(item.frame.data, dtype=np.float64)
            signal = -data if item.metal_appearance == "dark" else data
            probability = np.clip(levels.normalize(signal), 0.0, 1.0)
            np.add.at(metal_sum, (y_index.ravel(), x_index.ravel()), probability.ravel())
            gradient_y, gradient_x = _probability_gradient(probability)
            strength = np.hypot(gradient_x, gradient_y)
            normal_x = np.divide(
                gradient_x, strength, out=np.zeros_like(strength), where=strength > 0
            )
            normal_y = np.divide(
                gradient_y, strength, out=np.zeros_like(strength), where=strength > 0
            )
            indices = (y_index.ravel(), x_index.ravel())
            np.add.at(boundary_sum, indices, strength.ravel())
            np.add.at(normal_xx_sum, indices, (strength * normal_x * normal_x).ravel())
            np.add.at(normal_xy_sum, indices, (strength * normal_x * normal_y).ravel())
            np.add.at(normal_yy_sum, indices, (strength * normal_y * normal_y).ravel())

    metal_probability = None
    if metal_sum is not None:
        metal_probability = np.full(shape, np.nan, dtype=np.float64)
        observed = coverage > 0
        metal_probability[observed] = metal_sum[observed] / coverage[observed]

    orientation_coherence = None
    if boundary_sum is not None:
        orientation_coherence = np.full(shape, np.nan, dtype=np.float64)
        supported = boundary_sum > 0
        eigenvalue_difference = np.hypot(
            normal_xx_sum - normal_yy_sum,
            2 * normal_xy_sum,
        )
        orientation_coherence[supported] = np.clip(
            eigenvalue_difference[supported] / boundary_sum[supported], 0.0, 1.0
        )

    return SpatialEvidenceField(
        origin_x_m=origin_x_m,
        origin_y_m=origin_y_m,
        cell_size_m=cell_size_m,
        coverage=coverage,
        metal_probability=metal_probability,
        boundary_strength=boundary_sum,
        orientation_coherence=orientation_coherence,
        levels=levels,
        input_count=len(inputs),
        exclusions=exclusions,
    )


def _probability_gradient(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return raw-image probability gradients, including single-pixel axes."""
    gradient_y = (
        np.gradient(probability, axis=0) if probability.shape[0] > 1 else np.zeros_like(probability)
    )
    gradient_x = (
        np.gradient(probability, axis=1) if probability.shape[1] > 1 else np.zeros_like(probability)
    )
    return gradient_y, gradient_x


def _pixel_coordinates(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-basis pixel-centre coordinates in stage metres."""
    rows, columns = frame.data.shape
    pixel_size_m = float(frame.metadata.pixel_size_m)
    x_m = frame.metadata.stage.x + pixel_size_m * (np.arange(columns) + 0.5 - columns / 2)
    y_m = frame.metadata.stage.y + pixel_size_m * (np.arange(rows) + 0.5 - rows / 2)
    return np.broadcast_to(x_m, (rows, columns)), np.broadcast_to(y_m[:, None], (rows, columns))


def _cell_size(
    pixel_coordinates: Sequence[tuple[np.ndarray, np.ndarray]],
    inputs: Sequence[SpatialSurveyFrame],
) -> float:
    """Choose the coarsest required pixel scale, increasing for the grid bound."""
    base_cell_size_m = max(float(item.frame.metadata.pixel_size_m) for item in inputs)
    min_x, min_y, max_x, max_y = _footprint_bounds(pixel_coordinates, inputs)
    base_width = max(1, math.ceil((max_x - min_x) / base_cell_size_m))
    base_height = max(1, math.ceil((max_y - min_y) / base_cell_size_m))
    factor = max(1, math.ceil(math.sqrt(base_width * base_height / _MAX_RASTER_CELLS)))
    while True:
        cell_size_m = base_cell_size_m * factor
        width = max(1, math.ceil((max_x - min_x) / cell_size_m))
        height = max(1, math.ceil((max_y - min_y) / cell_size_m))
        if width * height <= _MAX_RASTER_CELLS:
            return cell_size_m
        factor += 1


def _raster_geometry(
    pixel_coordinates: Sequence[tuple[np.ndarray, np.ndarray]],
    inputs: Sequence[SpatialSurveyFrame],
    cell_size_m: float,
) -> tuple[float, float, tuple[int, int]]:
    min_x, min_y, max_x, max_y = _footprint_bounds(pixel_coordinates, inputs)
    width = max(1, math.ceil((max_x - min_x) / cell_size_m))
    height = max(1, math.ceil((max_y - min_y) / cell_size_m))
    return min_x, min_y, (height, width)


def _footprint_bounds(
    pixel_coordinates: Sequence[tuple[np.ndarray, np.ndarray]],
    inputs: Sequence[SpatialSurveyFrame],
) -> tuple[float, float, float, float]:
    """Return observed pixel-footprint bounds plus one displayed-FOV margin."""
    margin_m = max(float(item.frame.metadata.field_of_view_m) for item in inputs)
    bounds = []
    for item, (x_m, y_m) in zip(inputs, pixel_coordinates, strict=True):
        half_pixel_m = float(item.frame.metadata.pixel_size_m) / 2
        bounds.append(
            (
                float(x_m.min()) - half_pixel_m,
                float(y_m.min()) - half_pixel_m,
                float(x_m.max()) + half_pixel_m,
                float(y_m.max()) + half_pixel_m,
            )
        )
    min_x = min(bound[0] for bound in bounds)
    min_y = min(bound[1] for bound in bounds)
    max_x = max(bound[2] for bound in bounds)
    max_y = max(bound[3] for bound in bounds)
    return min_x - margin_m, min_y - margin_m, max_x + margin_m, max_y + margin_m


def _validate_item(item: object) -> None:
    if not isinstance(item, SpatialSurveyFrame):
        raise TypeError("spatial survey inputs require SpatialSurveyFrame values")
    if item.metal_appearance not in ("bright", "dark"):
        raise TypeError("metal_appearance must be 'bright' or 'dark'")
    if not isinstance(item.frame, Frame):
        raise TypeError("spatial survey frame must contain a Frame")


def _validate_frame_geometry(frame: Frame) -> None:
    data = frame.data
    if not isinstance(data, np.ndarray):
        raise TypeError("spatial survey frame data must be a numpy array")
    if data.ndim != 2:
        raise ValueError("spatial survey frame data must be two-dimensional")
    if data.size == 0 or not np.issubdtype(data.dtype, np.number):
        raise ValueError("spatial survey frame data must be non-empty and numeric")
    if not bool(np.all(np.isfinite(data))):
        raise ValueError("spatial survey frame data must be finite")

    metadata = frame.metadata
    if not isinstance(metadata, FrameMetadata):
        raise TypeError("spatial survey frame metadata must be FrameMetadata")
    _finite_positive(metadata.pixel_size_m, "pixel_size_m")
    _finite_positive(metadata.field_of_view_m, "field_of_view_m")
    _validate_pixel_scale_matches_field_of_view(data.shape, metadata)
    stage = metadata.stage
    if not isinstance(stage, StagePosition):
        raise TypeError("spatial survey frame stage must be StagePosition")
    if not _finite(stage.x) or not _finite(stage.y):
        raise ValueError("spatial survey frame stage XY must be complete and finite")
    _validate_basis_value(metadata.scan_rotation_rad, "scan_rotation_rad")
    _validate_basis_value(stage.alpha, "alpha")
    _validate_basis_value(stage.beta, "beta")


def _has_verified_zero_basis(frame: Frame) -> bool:
    metadata = frame.metadata
    stage = metadata.stage
    return (
        _is_zero(metadata.scan_rotation_rad)
        and _is_zero(stage.alpha)
        and _is_zero(stage.beta)
    )


def _finite(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def _is_zero(value: object) -> bool:
    return _finite(value) and float(value) == 0.0


def _finite_positive(value: object, name: str) -> None:
    if not _finite(value) or float(value) <= 0.0:
        raise ValueError(f"spatial survey frame {name} must be finite and positive")


def _validate_pixel_scale_matches_field_of_view(
    shape: tuple[int, int], metadata: FrameMetadata
) -> None:
    """Validate the scalar x/column field of view against the pixel scale."""
    pixel_size_m = float(metadata.pixel_size_m)
    field_of_view_m = float(metadata.field_of_view_m)
    column_extent_m = pixel_size_m * shape[1]
    if not math.isclose(
        column_extent_m,
        field_of_view_m,
        rel_tol=_PIXEL_FOV_REL_TOL,
        abs_tol=_PIXEL_FOV_ABS_TOL_M,
    ):
        raise ValueError("spatial survey frame pixel_size_m and field_of_view_m are incompatible")


def _validate_basis_value(value: object, name: str) -> None:
    if value is None:
        return
    if not _is_numeric(value):
        raise TypeError(f"spatial survey frame {name} must be numeric or None")
    if not math.isfinite(float(value)):
        raise ValueError(f"spatial survey frame {name} must be finite")


def _is_numeric(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating))


__all__ = [
    "SpatialEvidenceExclusion",
    "SpatialEvidenceField",
    "SpatialSurveyFrame",
    "build_spatial_evidence_field",
    "eligible_spatial_frames",
]
