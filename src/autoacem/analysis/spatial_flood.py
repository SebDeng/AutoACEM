"""Sample-conditioned, isotropic metal posterior over a circular stage domain."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from functools import lru_cache
from pathlib import PurePath
from uuid import UUID

import numpy as np
from pydantic import BaseModel

from .carrier import CarrierLevels
from .spatial_survey import (
    SpatialEvidenceExclusion,
    SpatialSurveyFrame,
    eligible_spatial_frames,
)


@dataclass(frozen=True)
class SpatialInferenceDomain:
    """A fixed circular stage-space domain discretized into square cells."""

    center_x_m: float
    center_y_m: float
    radius_m: float
    cell_size_m: float


@dataclass(frozen=True)
class SpatialFloodConfig:
    """Numerical parameters for the isotropic sampled flood."""

    length_scale_m: float | None = None
    prior_precision: float = 0.1
    support_scale: float = 3.0


@dataclass(frozen=True)
class SpatialMetalPosterior:
    """A fixed-grid circular posterior and its evidence provenance products."""

    origin_x_m: float
    origin_y_m: float
    cell_size_m: float
    domain_mask: np.ndarray
    posterior_mean: np.ndarray | None
    flood_support: np.ndarray
    sampling_confidence: np.ndarray
    classification_confidence: np.ndarray
    direct_coverage: np.ndarray
    direct_metal_probability: np.ndarray | None
    direct_boundary_strength: np.ndarray | None
    direct_orientation_tensor: np.ndarray | None
    levels: CarrierLevels | None
    length_scale_m: float
    prior_precision: float
    input_count: int
    exclusions: tuple[SpatialEvidenceExclusion, ...]
    input_digest: str

    def __post_init__(self) -> None:
        """Copy public arrays onto immutable backing storage."""
        grid_shape = np.shape(self.domain_mask)
        for name in ("direct_metal_probability", "direct_boundary_strength"):
            values = getattr(self, name)
            if values is not None and np.shape(values) != grid_shape:
                raise ValueError(f"{name} must match the fixed inference grid")
        if self.direct_orientation_tensor is not None and np.shape(
            self.direct_orientation_tensor
        ) != (*grid_shape, 2, 2):
            raise ValueError(
                "direct_orientation_tensor must have shape (rows, columns, 2, 2)"
            )
        if (
            not isinstance(self.input_digest, str)
            or len(self.input_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.input_digest)
        ):
            raise ValueError("input_digest must be lowercase SHA-256 hex")
        for name in (
            "domain_mask",
            "posterior_mean",
            "flood_support",
            "sampling_confidence",
            "classification_confidence",
            "direct_coverage",
            "direct_metal_probability",
            "direct_boundary_strength",
            "direct_orientation_tensor",
        ):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, _immutable_array(values))

    @property
    def resolved(self) -> bool:
        """Whether empirical levels resolved the occupancy posterior."""
        return self.posterior_mean is not None


def _immutable_array(values: np.ndarray) -> np.ndarray:
    """Return an independent array whose immutable backing cannot be unlocked."""
    array = np.ascontiguousarray(values)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def build_spatial_metal_posterior(
    inputs: Sequence[SpatialSurveyFrame],
    levels: CarrierLevels | None,
    domain: SpatialInferenceDomain,
    config: SpatialFloodConfig = SpatialFloodConfig(),  # noqa: B008
) -> SpatialMetalPosterior:
    """Build an unresolved fixed circular domain until calibrated levels exist."""
    _validate_domain(domain)
    _validate_config(config)
    accepted, exclusions = eligible_spatial_frames(inputs)
    origin_x_m = domain.center_x_m - domain.radius_m
    origin_y_m = domain.center_y_m - domain.radius_m
    rows = math.ceil(2.0 * domain.radius_m / domain.cell_size_m)
    columns = rows
    domain_mask = _circular_mask(domain, origin_x_m, origin_y_m, rows, columns)
    shape = domain_mask.shape
    direct_signed_sum = np.zeros(shape, dtype=np.float64)
    direct_coverage = np.zeros(shape, dtype=np.float64)
    direct_probability_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    direct_boundary_sum = np.zeros(shape, dtype=np.float64) if levels is not None else None
    direct_tensor_sum = (
        np.zeros((*shape, 2, 2), dtype=np.float64) if levels is not None else None
    )
    _accumulate_direct_sources(
        accepted,
        levels,
        domain_mask,
        origin_x_m,
        origin_y_m,
        domain.cell_size_m,
        direct_signed_sum,
        direct_coverage,
        direct_probability_sum,
        direct_boundary_sum,
        direct_tensor_sum,
    )
    (
        direct_metal_probability,
        direct_boundary_strength,
        direct_orientation_tensor,
    ) = _direct_classification_products(
        direct_probability_sum,
        direct_boundary_sum,
        direct_tensor_sum,
        direct_coverage,
        domain_mask,
    )
    length_scale_m = _resolved_length_scale(accepted, domain, config)
    if levels is None:
        posterior_mean = None
        flood_support = np.zeros(shape)
        sampling_confidence = np.zeros(shape)
        classification_confidence = np.zeros(shape)
    else:
        fft_shape, transformed_kernel = _cached_flood_kernel_transform(
            shape,
            domain.cell_size_m,
            length_scale_m,
        )
        flood_mass, flood_support = _fft_convolve_transformed_pair(
            direct_signed_sum,
            direct_coverage,
            transformed_kernel,
            fft_shape,
        )
        (
            posterior_mean,
            flood_support,
            sampling_confidence,
            classification_confidence,
        ) = _posterior_products(flood_mass, flood_support, domain_mask, config)

    return SpatialMetalPosterior(
        origin_x_m=origin_x_m,
        origin_y_m=origin_y_m,
        cell_size_m=domain.cell_size_m,
        domain_mask=domain_mask,
        posterior_mean=posterior_mean,
        flood_support=flood_support,
        sampling_confidence=sampling_confidence,
        classification_confidence=classification_confidence,
        direct_coverage=direct_coverage,
        direct_metal_probability=direct_metal_probability,
        direct_boundary_strength=direct_boundary_strength,
        direct_orientation_tensor=direct_orientation_tensor,
        levels=levels,
        length_scale_m=length_scale_m,
        prior_precision=config.prior_precision,
        input_count=len(inputs),
        exclusions=exclusions,
        input_digest=_spatial_input_digest(inputs, levels, domain, config, exclusions),
    )


def _flood_kernel(
    shape: tuple[int, int], cell_size_m: float, length_scale_m: float
) -> np.ndarray:
    rows, columns = shape
    y_offsets = np.arange(-(rows - 1), rows) * cell_size_m
    x_offsets = np.arange(-(columns - 1), columns) * cell_size_m
    distance = np.hypot(y_offsets[:, None], x_offsets[None, :])
    return 1.0 / (1.0 + (distance / length_scale_m) ** 2)


def _fft_convolve_same(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Return centre-aligned linear convolution without circular wrap-around."""
    return _fft_convolve_pair(values, np.zeros_like(values), kernel)[0]


def _fft_convolve_pair(
    first: np.ndarray, second: np.ndarray, kernel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly convolve two grids against one shared centre-aligned kernel."""
    if (
        first.ndim != 2
        or second.ndim != 2
        or kernel.ndim != 2
        or first.shape != second.shape
    ):
        raise ValueError("two-dimensional values with matching shapes are required")
    fft_shape = _same_output_fft_shape(first.shape, kernel.shape)
    transformed_kernel = _centered_kernel_transform(kernel, fft_shape)
    return _fft_convolve_transformed_pair(
        first,
        second,
        transformed_kernel,
        fft_shape,
    )


def _fft_convolve_transformed_pair(
    first: np.ndarray,
    second: np.ndarray,
    transformed_kernel: np.ndarray,
    fft_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve two grids with a compatible reusable kernel transform."""
    axes = (0, 1)
    first_full = np.fft.irfftn(
        np.fft.rfftn(first, s=fft_shape, axes=axes) * transformed_kernel,
        s=fft_shape,
        axes=axes,
    )
    second_full = np.fft.irfftn(
        np.fft.rfftn(second, s=fft_shape, axes=axes) * transformed_kernel,
        s=fft_shape,
        axes=axes,
    )
    crop = np.s_[: first.shape[0], : first.shape[1]]
    return first_full[crop], second_full[crop]


def _same_output_fft_shape(
    values_shape: tuple[int, int], kernel_shape: tuple[int, int]
) -> tuple[int, int]:
    """Return compact padding for an alias-free centre-aligned same convolution."""
    return tuple(
        _same_output_fft_length(value_size, kernel_size)
        for value_size, kernel_size in zip(values_shape, kernel_shape, strict=True)
    )


def _same_output_fft_length(value_size: int, kernel_size: int) -> int:
    """Return one axis length that keeps all same-output offsets distinct."""
    centre = (kernel_size - 1) // 2
    radius = max(centre, kernel_size - 1 - centre)
    return _next_fast_length(max(kernel_size, value_size + radius))


def _centered_kernel_transform(kernel: np.ndarray, fft_shape: tuple[int, int]) -> np.ndarray:
    """Embed a centre-aligned kernel as a circulant before transforming it."""
    embedded = np.zeros(fft_shape, dtype=kernel.dtype)
    embedded[: kernel.shape[0], : kernel.shape[1]] = kernel
    centres = tuple((size - 1) // 2 for size in kernel.shape)
    embedded = np.roll(embedded, tuple(-centre for centre in centres), axis=(0, 1))
    return np.fft.rfftn(embedded, axes=(0, 1))


def _next_fast_length(value: int) -> int:
    """Return the first length at least ``value`` composed only of 2, 3, and 5."""
    candidate = value
    while True:
        remainder = candidate
        for factor in (2, 3, 5):
            while remainder % factor == 0:
                remainder //= factor
        if remainder == 1:
            return candidate
        candidate += 1


@lru_cache(maxsize=2)
def _cached_flood_kernel_transform(
    shape: tuple[int, int], cell_size_m: float, length_scale_m: float
) -> tuple[tuple[int, int], np.ndarray]:
    """Cache the bounded domain kernel transform shared by acquisition replays."""
    kernel = _flood_kernel(shape, cell_size_m, length_scale_m)
    fft_shape = _same_output_fft_shape(shape, kernel.shape)
    transformed = _centered_kernel_transform(kernel, fft_shape)
    return fft_shape, transformed


def _accumulate_direct_sources(
    accepted: Sequence[SpatialSurveyFrame],
    levels: CarrierLevels | None,
    domain_mask: np.ndarray,
    origin_x_m: float,
    origin_y_m: float,
    cell_size_m: float,
    direct_signed_sum: np.ndarray,
    direct_coverage: np.ndarray,
    direct_probability_sum: np.ndarray | None,
    direct_boundary_sum: np.ndarray | None,
    direct_tensor_sum: np.ndarray | None,
) -> None:
    """Accumulate each frame's pixel likelihoods, capped to one precision per cell."""
    rows, columns = domain_mask.shape
    for item in accepted:
        frame = item.frame
        image_rows, image_columns = frame.data.shape
        pixel_size_m = float(frame.metadata.pixel_size_m)
        x_m = frame.metadata.stage.x + pixel_size_m * (
            np.arange(image_columns) + 0.5 - image_columns / 2
        )
        y_m = frame.metadata.stage.y + pixel_size_m * (
            np.arange(image_rows) + 0.5 - image_rows / 2
        )
        x_index = np.floor((x_m - origin_x_m) / cell_size_m).astype(np.intp)
        y_index = np.floor((y_m - origin_y_m) / cell_size_m).astype(np.intp)
        y_index, x_index = np.broadcast_arrays(y_index[:, None], x_index)
        in_raster = (
            (x_index >= 0)
            & (x_index < columns)
            & (y_index >= 0)
            & (y_index < rows)
        )
        in_domain = np.zeros_like(in_raster, dtype=bool)
        in_domain[in_raster] = domain_mask[y_index[in_raster], x_index[in_raster]]
        if not np.any(in_domain):
            continue

        cell_index = (y_index[in_domain] * columns + x_index[in_domain]).astype(np.intp)
        unique_cells, inverse, pixel_count = np.unique(
            cell_index,
            return_inverse=True,
            return_counts=True,
        )
        expected_pixels = max(1.0, (cell_size_m / pixel_size_m) ** 2)
        frame_weight = np.clip(pixel_count / expected_pixels, 0.0, 1.0)
        direct_coverage.ravel()[unique_cells] += frame_weight
        if levels is None:
            continue
        if (
            direct_probability_sum is None
            or direct_boundary_sum is None
            or direct_tensor_sum is None
        ):
            raise RuntimeError("resolved direct-product accumulators are required")

        signal = np.asarray(frame.data, dtype=np.float64)
        if item.metal_appearance == "dark":
            signal = -signal
        probability = np.clip(levels.normalize(signal), 0.0, 1.0)
        probability_sum = np.bincount(
            inverse,
            weights=probability[in_domain],
            minlength=len(unique_cells),
        )
        mean_probability = probability_sum / pixel_count
        direct_probability_sum.ravel()[unique_cells] += frame_weight * mean_probability
        direct_signed_sum.ravel()[unique_cells] += frame_weight * (
            2.0 * mean_probability - 1.0
        )

        gradient_y, gradient_x = _probability_gradient(probability)
        strength = np.hypot(gradient_x, gradient_y)
        tensor_xx = np.divide(
            gradient_x * gradient_x,
            strength,
            out=np.zeros_like(strength),
            where=strength > 0.0,
        )
        tensor_xy = np.divide(
            gradient_x * gradient_y,
            strength,
            out=np.zeros_like(strength),
            where=strength > 0.0,
        )
        tensor_yy = np.divide(
            gradient_y * gradient_y,
            strength,
            out=np.zeros_like(strength),
            where=strength > 0.0,
        )
        direct_boundary_sum.ravel()[unique_cells] += frame_weight * _cell_means(
            strength,
            in_domain,
            inverse,
            pixel_count,
            len(unique_cells),
        )
        tensor_flat = direct_tensor_sum.reshape(-1, 2, 2)
        tensor_flat[unique_cells, 0, 0] += frame_weight * _cell_means(
            tensor_xx,
            in_domain,
            inverse,
            pixel_count,
            len(unique_cells),
        )
        tensor_flat[unique_cells, 0, 1] += frame_weight * _cell_means(
            tensor_xy,
            in_domain,
            inverse,
            pixel_count,
            len(unique_cells),
        )
        tensor_flat[unique_cells, 1, 0] = tensor_flat[unique_cells, 0, 1]
        tensor_flat[unique_cells, 1, 1] += frame_weight * _cell_means(
            tensor_yy,
            in_domain,
            inverse,
            pixel_count,
            len(unique_cells),
        )


def _probability_gradient(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return raw-image probability gradients in stage y/x axes."""
    gradient_y = (
        np.gradient(probability, axis=0)
        if probability.shape[0] > 1
        else np.zeros_like(probability)
    )
    gradient_x = (
        np.gradient(probability, axis=1)
        if probability.shape[1] > 1
        else np.zeros_like(probability)
    )
    return gradient_y, gradient_x


def _cell_means(
    values: np.ndarray,
    in_domain: np.ndarray,
    inverse: np.ndarray,
    pixel_count: np.ndarray,
    cell_count: int,
) -> np.ndarray:
    """Return a frame's mean pixel product in each touched inference cell."""
    value_sum = np.bincount(
        inverse,
        weights=values[in_domain],
        minlength=cell_count,
    )
    return value_sum / pixel_count


def _direct_classification_products(
    probability_sum: np.ndarray | None,
    boundary_sum: np.ndarray | None,
    tensor_sum: np.ndarray | None,
    direct_coverage: np.ndarray,
    domain_mask: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Form fixed-grid direct means, leaving unsupported cells explicitly unknown."""
    if probability_sum is None or boundary_sum is None or tensor_sum is None:
        return None, None, None

    observed = domain_mask & (direct_coverage > 0.0)
    probability = np.full(domain_mask.shape, np.nan, dtype=np.float64)
    boundary = np.full(domain_mask.shape, np.nan, dtype=np.float64)
    tensor = np.full((*domain_mask.shape, 2, 2), np.nan, dtype=np.float64)
    probability[observed] = probability_sum[observed] / direct_coverage[observed]
    boundary[observed] = boundary_sum[observed] / direct_coverage[observed]
    tensor[observed] = tensor_sum[observed] / direct_coverage[observed, None, None]
    return probability, boundary, tensor


def _posterior_products(
    flood_mass: np.ndarray,
    flood_support: np.ndarray,
    domain_mask: np.ndarray,
    config: SpatialFloodConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    posterior_signed = flood_mass / (config.prior_precision + flood_support)
    posterior_signed = np.clip(posterior_signed, -1.0, 1.0)
    posterior_mean = 0.5 * (posterior_signed + 1.0)
    sampling_confidence = 1.0 - np.exp(-flood_support / config.support_scale)
    classification_confidence = sampling_confidence * np.abs(posterior_signed)
    posterior_mean = np.where(domain_mask, posterior_mean, np.nan)
    flood_support = np.where(domain_mask, flood_support, 0.0)
    sampling_confidence = np.where(domain_mask, sampling_confidence, 0.0)
    classification_confidence = np.where(domain_mask, classification_confidence, 0.0)
    return posterior_mean, flood_support, sampling_confidence, classification_confidence


def _spatial_input_digest(
    inputs: Sequence[SpatialSurveyFrame],
    levels: CarrierLevels | None,
    domain: SpatialInferenceDomain,
    config: SpatialFloodConfig,
    exclusions: tuple[SpatialEvidenceExclusion, ...],
) -> str:
    """Hash acquisition-ordered raw evidence and every inference-defining value."""
    exclusion_by_index = {item.index: item.reason for item in exclusions}
    input_provenance = []
    for index, item in enumerate(inputs):
        data = np.asarray(item.frame.data)
        input_provenance.append(
            {
                "dtype": data.dtype,
                "exclusion": exclusion_by_index.get(index),
                "metadata": item.frame.metadata.model_dump(mode="python"),
                "metal_appearance": item.metal_appearance,
                "shape": list(data.shape),
            }
        )

    provenance = {
        "config": {
            "length_scale_m": config.length_scale_m,
            "prior_precision": config.prior_precision,
            "support_scale": config.support_scale,
        },
        "domain": {
            "cell_size_m": domain.cell_size_m,
            "center_x_m": domain.center_x_m,
            "center_y_m": domain.center_y_m,
            "radius_m": domain.radius_m,
        },
        "exclusions": [
            {"index": item.index, "reason": item.reason} for item in exclusions
        ],
        "inputs": input_provenance,
        "levels": (
            None if levels is None else {"bulk": levels.bulk, "vacuum": levels.vacuum}
        ),
        "schema": "autoacem-spatial-metal-posterior-input-v1",
    }
    digest = hashlib.sha256()
    _update_digest_chunk(
        digest,
        b"provenance",
        _canonical_digest_bytes(provenance),
    )
    for index, item in enumerate(inputs):
        _update_digest_chunk(
            digest,
            f"raw-frame-{index}".encode(),
            np.ascontiguousarray(item.frame.data).tobytes(order="C"),
        )
    return digest.hexdigest()


def _canonical_digest_bytes(value: object) -> bytes:
    """Encode supported provenance values with injective, order-stable type tags."""
    type_id = f"{type(value).__module__}.{type(value).__qualname__}".encode()
    if value is None:
        return _digest_node(b"none")
    if isinstance(value, Enum):
        return _digest_node(
            b"enum",
            type_id,
            value.name.encode("utf-8"),
            _canonical_digest_bytes(value.value),
        )
    if isinstance(value, np.dtype):
        return _canonical_numpy_dtype_bytes(value)
    if isinstance(value, np.ndarray):
        if type(value) is not np.ndarray:
            raise TypeError(
                "unsupported digest metadata ndarray subclass: "
                f"{type(value).__module__}.{type(value).__qualname__}"
            )
        contiguous = value.copy(order="C")
        dtype = _canonical_digest_bytes(contiguous.dtype)
        shape = _canonical_digest_bytes(tuple(contiguous.shape))
        if contiguous.dtype.hasobject:
            payload = _canonical_digest_bytes(tuple(contiguous.ravel(order="C").tolist()))
        else:
            payload = contiguous.tobytes(order="C")
        return _digest_node(b"numpy-array", type_id, dtype, shape, payload)
    if isinstance(value, np.generic):
        scalar = np.asarray(value)
        dtype = _canonical_digest_bytes(scalar.dtype)
        payload = (
            _canonical_digest_bytes(value.item())
            if scalar.dtype.hasobject
            else scalar.tobytes(order="C")
        )
        return _digest_node(b"numpy-scalar", type_id, dtype, payload)
    if isinstance(value, bool):
        return _digest_node(b"bool", type_id, b"1" if value else b"0")
    if isinstance(value, int):
        return _digest_node(b"integer", type_id, str(value).encode("ascii"))
    if isinstance(value, float):
        return _digest_node(b"float", type_id, struct.pack(">d", value))
    if isinstance(value, complex):
        return _digest_node(
            b"complex",
            type_id,
            struct.pack(">d", value.real),
            struct.pack(">d", value.imag),
        )
    if isinstance(value, str):
        return _digest_node(b"string", type_id, value.encode("utf-8"))
    if isinstance(value, bytes):
        return _digest_node(b"bytes", type_id, value)
    if isinstance(value, bytearray):
        return _digest_node(b"bytearray", type_id, bytes(value))
    if isinstance(value, memoryview):
        descriptor = (
            value.format,
            value.itemsize,
            value.ndim,
            value.shape,
            value.strides,
            value.suboffsets,
            value.readonly,
            value.c_contiguous,
            value.f_contiguous,
            value.contiguous,
        )
        return _digest_node(
            b"memoryview",
            type_id,
            _canonical_digest_bytes(descriptor),
            value.tobytes(),
        )
    if isinstance(value, datetime):
        return _digest_node(
            b"datetime",
            type_id,
            value.isoformat(timespec="microseconds").encode("ascii"),
            str(value.fold).encode("ascii"),
        )
    if isinstance(value, date):
        return _digest_node(b"date", type_id, value.isoformat().encode("ascii"))
    if isinstance(value, time):
        return _digest_node(
            b"time",
            type_id,
            value.isoformat(timespec="microseconds").encode("ascii"),
            str(value.fold).encode("ascii"),
        )
    if isinstance(value, timedelta):
        return _digest_node(
            b"timedelta",
            type_id,
            str(value.days).encode("ascii"),
            str(value.seconds).encode("ascii"),
            str(value.microseconds).encode("ascii"),
        )
    if isinstance(value, Decimal):
        return _digest_node(b"decimal", type_id, str(value).encode("ascii"))
    if isinstance(value, UUID):
        return _digest_node(b"uuid", type_id, value.bytes)
    if isinstance(value, PurePath):
        return _digest_node(b"path", type_id, str(value).encode("utf-8"))
    if isinstance(value, BaseModel):
        return _digest_node(
            b"pydantic-model",
            type_id,
            _canonical_digest_bytes(value.model_dump(mode="python")),
        )
    if is_dataclass(value) and not isinstance(value, type):
        members = tuple(
            _digest_node(
                b"field",
                field.name.encode("utf-8"),
                _canonical_digest_bytes(getattr(value, field.name)),
            )
            for field in fields(value)
        )
        return _digest_node(b"dataclass", type_id, *members)
    if isinstance(value, Mapping):
        members = sorted(
            _digest_node(
                b"entry",
                _canonical_digest_bytes(key),
                _canonical_digest_bytes(item),
            )
            for key, item in value.items()
        )
        return _digest_node(b"mapping", type_id, *members)
    if isinstance(value, tuple):
        return _digest_node(
            b"tuple",
            type_id,
            *(_canonical_digest_bytes(item) for item in value),
        )
    if isinstance(value, list):
        return _digest_node(
            b"list",
            type_id,
            *(_canonical_digest_bytes(item) for item in value),
        )
    if isinstance(value, AbstractSet):
        members = sorted(_canonical_digest_bytes(item) for item in value)
        return _digest_node(b"set", type_id, *members)
    raise TypeError(
        "unsupported digest metadata type: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _canonical_numpy_dtype_bytes(dtype: np.dtype) -> bytes:
    """Encode every semantic dtype product, including user metadata."""
    metadata = None if dtype.metadata is None else dict(dtype.metadata)
    field_map = None if dtype.fields is None else dict(dtype.fields)
    descriptor = (
        dtype.str,
        dtype.descr,
        metadata,
        dtype.subdtype,
        dtype.names,
        dtype.shape,
        field_map,
        dtype.byteorder,
        dtype.itemsize,
        dtype.alignment,
        dtype.hasobject,
        dtype.isalignedstruct,
        dtype.isbuiltin,
    )
    return _digest_node(
        b"numpy-dtype",
        f"{type(dtype).__module__}.{type(dtype).__qualname__}".encode(),
        _canonical_digest_bytes(descriptor),
    )


def _digest_node(tag: bytes, *parts: bytes) -> bytes:
    """Return one length-delimited typed node for the canonical digest tree."""
    encoded = bytearray()
    encoded.extend(len(tag).to_bytes(4, "big"))
    encoded.extend(tag)
    encoded.extend(len(parts).to_bytes(4, "big"))
    for part in parts:
        encoded.extend(len(part).to_bytes(8, "big"))
        encoded.extend(part)
    return bytes(encoded)


def _update_digest_chunk(digest: object, label: bytes, payload: bytes) -> None:
    """Add an unambiguous labelled byte chunk to a hashlib digest."""
    digest.update(len(label).to_bytes(8, "big"))
    digest.update(label)
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def _circular_mask(
    domain: SpatialInferenceDomain,
    origin_x_m: float,
    origin_y_m: float,
    rows: int,
    columns: int,
) -> np.ndarray:
    y_m = origin_y_m + domain.cell_size_m * (np.arange(rows) + 0.5)
    x_m = origin_x_m + domain.cell_size_m * (np.arange(columns) + 0.5)
    return np.hypot(y_m[:, None] - domain.center_y_m, x_m - domain.center_x_m) <= domain.radius_m


def _resolved_length_scale(
    accepted: Sequence[SpatialSurveyFrame],
    domain: SpatialInferenceDomain,
    config: SpatialFloodConfig,
) -> float:
    if config.length_scale_m is not None:
        return config.length_scale_m
    if not accepted:
        return min(12.0 * domain.cell_size_m, 0.15 * domain.radius_m)
    median_fov_m = np.median(
        [float(item.frame.metadata.field_of_view_m) for item in accepted]
    )
    return float(
        np.clip(
            4.0 * median_fov_m,
            6.0 * domain.cell_size_m,
            0.15 * domain.radius_m,
        )
    )


def _validate_domain(domain: object) -> None:
    if not isinstance(domain, SpatialInferenceDomain):
        raise TypeError("domain must be SpatialInferenceDomain")
    _finite_scalar(domain.center_x_m, "center_x_m")
    _finite_scalar(domain.center_y_m, "center_y_m")
    _positive_scalar(domain.radius_m, "radius_m")
    _positive_scalar(domain.cell_size_m, "cell_size_m")


def _validate_config(config: object) -> None:
    if not isinstance(config, SpatialFloodConfig):
        raise TypeError("config must be SpatialFloodConfig")
    if config.length_scale_m is not None:
        _positive_scalar(config.length_scale_m, "length_scale_m")
    _positive_scalar(config.prior_precision, "prior_precision")
    _positive_scalar(config.support_scale, "support_scale")


def _finite_scalar(value: object, name: str) -> None:
    if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _positive_scalar(value: object, name: str) -> None:
    _finite_scalar(value, name)
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be positive")


__all__ = [
    "SpatialFloodConfig",
    "SpatialInferenceDomain",
    "SpatialMetalPosterior",
    "build_spatial_metal_posterior",
]
