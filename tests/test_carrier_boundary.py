"""Pure NumPy contract tests for direction-aware boundary localization."""

from __future__ import annotations

import math

import numpy as np
import pytest

import autoacem.analysis.carrier as carrier_module
from autoacem.analysis import (
    CarrierLevels,
    boundary_offset,
    oriented_boundary_offset,
)

_LEVELS = CarrierLevels(vacuum=0.0, bulk=100.0)


def _straight_boundary(
    shape: tuple[int, int],
    across: tuple[float, float],
    offset: float,
    *,
    transition_fraction: float = 0.02,
    noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """A hand-defined boundary at ``dot(position, across) == offset``.

    Coordinates are image/FOV fractions: x grows with columns and y grows
    with rows.  This fixture deliberately does not call the implementation
    under test to derive either the boundary or its expected location.
    """
    rows, cols = shape
    x = np.linspace(-0.5, 0.5, cols, dtype=np.float64)
    y = np.linspace(-0.5, 0.5, rows, dtype=np.float64)
    projection = x[None, :] * across[0] + y[:, None] * across[1]
    normalized = np.clip(0.5 + (projection - offset) / transition_fraction, 0.0, 1.0)
    data = normalized * (_LEVELS.bulk - _LEVELS.vacuum) + _LEVELS.vacuum
    if noise_std:
        data = data + np.random.default_rng(seed).normal(0.0, noise_std, data.shape)
    return data


def test_oriented_boundary_offset_recovers_a_positive_30_degree_crossing() -> None:
    """A 30-degree boundary must be measured in its carrier-frame direction."""
    across = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)))
    frame = _straight_boundary((192, 192), across, offset=0.17)

    offset = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert offset == pytest.approx(0.17, abs=0.015)


def test_oriented_boundary_offset_recovers_negative_45_degree_crossing_with_noise() -> None:
    """Projection across the boundary, not stage-x/y, preserves sign under noise."""
    across = (math.cos(math.radians(-45.0)), math.sin(math.radians(-45.0)))
    frame = _straight_boundary((192, 192), across, offset=-0.14, noise_std=8.0, seed=23)

    offset = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert offset == pytest.approx(-0.14, abs=0.02)


@pytest.mark.parametrize(
    ("shape", "across", "expected"),
    [
        ((64, 256), (0.0, -1.0), -0.14),
        ((256, 64), (-1.0, 0.0), 0.11),
    ],
)
def test_oriented_boundary_offset_recovers_negative_axes_on_rectangular_rasters(
    shape: tuple[int, int],
    across: tuple[float, float],
    expected: float,
) -> None:
    """Negative scan axes remain real directions, even when raster support is sparse."""
    frame = _straight_boundary(shape, across, offset=expected)

    offset = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert offset == pytest.approx(expected, abs=0.015)


def test_oriented_boundary_offset_resamples_a_near_axis_oblique_rectangular_raster() -> None:
    """An oblique line cannot lose its crossing merely because projected bins are sparse."""
    angle = math.radians(-89.5)
    across = (math.cos(angle), math.sin(angle))
    frame = _straight_boundary((64, 256), across, offset=-0.14)

    offset = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert offset == pytest.approx(-0.14, abs=0.02)


def test_oriented_boundary_offset_bounds_large_oblique_cross_section_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A high-resolution oblique frame must not materialize its full rotated grid."""
    across = (math.sqrt(0.5), math.sqrt(0.5))
    frame = _straight_boundary((1024, 1536), across, offset=0.13)
    sampler = carrier_module._sample_oriented_profile_chunk
    seen_chunk_cells: list[int] = []

    def sampled_chunk(
        image: np.ndarray,
        levels: CarrierLevels,
        positions_chunk: np.ndarray,
        transverse: np.ndarray,
        direction: np.ndarray,
        perpendicular: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        seen_chunk_cells.append(positions_chunk.size * transverse.size)
        return sampler(image, levels, positions_chunk, transverse, direction, perpendicular)

    monkeypatch.setattr(carrier_module, "_sample_oriented_profile_chunk", sampled_chunk)

    offset = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert offset == pytest.approx(0.13, abs=0.01)
    assert seen_chunk_cells, "oriented sampling must call the bounded chunk seam"
    assert len(seen_chunk_cells) > 1
    assert all(cells <= carrier_module._ORIENTED_PROFILE_MAX_CELLS for cells in seen_chunk_cells)


@pytest.mark.parametrize(
    ("across", "along", "frame"),
    [
        (
            (1.0, 0.0),
            "x",
            _straight_boundary((96, 96), (1.0, 0.0), offset=0.12),
        ),
        (
            (0.0, 1.0),
            "y",
            _straight_boundary((96, 96), (0.0, 1.0), offset=-0.19),
        ),
    ],
)
def test_oriented_boundary_offset_is_bit_exact_with_legacy_axis_branches(
    across: tuple[float, float],
    along: str,
    frame: np.ndarray,
) -> None:
    """Axis-aligned callers retain the legacy result exactly, not approximately."""
    legacy = boundary_offset(frame, _LEVELS, along=along)
    oriented = oriented_boundary_offset(frame, _LEVELS, across=across)

    assert oriented == legacy


@pytest.mark.parametrize("value", [0.0, 100.0])
@pytest.mark.parametrize(
    "across",
    [
        (math.cos(math.radians(30.0)), math.sin(math.radians(30.0))),
        (math.cos(math.radians(-45.0)), math.sin(math.radians(-45.0))),
    ],
)
def test_oriented_boundary_offset_refuses_frames_without_a_boundary(
    value: float,
    across: tuple[float, float],
) -> None:
    frame = np.full((96, 96), value)

    assert oriented_boundary_offset(frame, _LEVELS, across=across) is None


@pytest.mark.parametrize(
    "across",
    [
        (0.0, 0.0),
        (0.6, 0.6),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (1.0,),
    ],
)
def test_oriented_boundary_offset_rejects_invalid_directions(across: tuple[float, ...]) -> None:
    frame = _straight_boundary((64, 64), (1.0, 0.0), offset=0.0)

    with pytest.raises(ValueError, match="finite unit"):
        oriented_boundary_offset(frame, _LEVELS, across=across)  # type: ignore[arg-type]


def test_oriented_boundary_offset_requires_an_explicit_direction() -> None:
    frame = _straight_boundary((64, 64), (1.0, 0.0), offset=0.0)

    with pytest.raises(TypeError):
        oriented_boundary_offset(frame, _LEVELS)  # type: ignore[call-arg]
