"""Evidence-derived carrier morphology from supported stage-space contours.

This module deliberately knows only the fixed-grid evidence product and the public boundary
graph.  It does not register a known carrier or consult acquisition, UI, or motion state.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Literal

import numpy as np

from autoacem.instrument.types import StagePosition

from .spatial_boundary import BoundaryGraph
from .spatial_flood import SpatialMetalPosterior

_HEX_DIGITS = frozenset("0123456789abcdef")
_ORDINARY = "ordinary"
_CONFIRMED = "confirmed"


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _owned_immutable(values: object, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array") from error
    if array.ndim != 2 or array.shape[1:] != (2,) or len(array) < 2:
        raise ValueError(f"{name} must have shape (point_count, 2) with at least two points")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(contiguous.shape)


def _validate_digest(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HEX_DIGITS for character in value)
    ):
        raise ValueError(f"{name} must be lowercase SHA-256 hex")
    return value


def _index_tuple(values: object, name: str) -> tuple[int, ...]:
    if not isinstance(values, tuple) or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 0
        for value in values
    ):
        raise ValueError(f"{name} must be a tuple of non-negative integer indices")
    normalized = tuple(int(value) for value in values)
    if normalized != tuple(sorted(set(normalized))):
        raise ValueError(f"{name} must be sorted and deduplicated")
    return normalized


@dataclass(frozen=True)
class CarrierTopologyConfig:
    """Caller-resolved physical tolerances for carrier morphology."""

    corner_scales_m: tuple[float, ...]
    line_offset_tolerance_m: float
    minimum_corner_turn_rad: float = math.radians(35.0)
    line_angle_tolerance_rad: float = math.radians(12.0)
    minimum_confirmed_fraction: float = 0.60

    def __post_init__(self) -> None:
        if not isinstance(self.corner_scales_m, tuple):
            raise TypeError("corner_scales_m must be a tuple")
        scales = tuple(
            sorted({_finite_real(value, "corner_scales_m") for value in self.corner_scales_m})
        )
        if len(scales) < 2 or any(value <= 0.0 for value in scales):
            raise ValueError("corner_scales_m requires at least two distinct positive values")
        offset = _finite_real(self.line_offset_tolerance_m, "line_offset_tolerance_m")
        if offset <= 0.0:
            raise ValueError("line_offset_tolerance_m must be positive")
        corner_turn = _finite_real(self.minimum_corner_turn_rad, "minimum_corner_turn_rad")
        line_angle = _finite_real(self.line_angle_tolerance_rad, "line_angle_tolerance_rad")
        for name, angle in (
            ("minimum_corner_turn_rad", corner_turn),
            ("line_angle_tolerance_rad", line_angle),
        ):
            if not 0.0 < angle < math.pi / 2.0:
                raise ValueError(f"{name} must lie strictly between zero and pi/2")
        confirmed = _finite_real(
            self.minimum_confirmed_fraction,
            "minimum_confirmed_fraction",
        )
        if not 0.0 <= confirmed <= 1.0:
            raise ValueError("minimum_confirmed_fraction must lie in [0, 1]")
        object.__setattr__(self, "corner_scales_m", scales)
        object.__setattr__(self, "line_offset_tolerance_m", offset)
        object.__setattr__(self, "minimum_corner_turn_rad", corner_turn)
        object.__setattr__(self, "line_angle_tolerance_rad", line_angle)
        object.__setattr__(self, "minimum_confirmed_fraction", confirmed)


@dataclass(frozen=True)
class MainEdgeFamily:
    """One measured directed line family on the selected carrier body."""

    point_x_m: float
    point_y_m: float
    tangent_x: float
    tangent_y: float
    confirmed_length_m: float
    arc_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        point_x = _finite_real(self.point_x_m, "point_x_m")
        point_y = _finite_real(self.point_y_m, "point_y_m")
        tangent_x = _finite_real(self.tangent_x, "tangent_x")
        tangent_y = _finite_real(self.tangent_y, "tangent_y")
        tangent_length = math.hypot(tangent_x, tangent_y)
        if not math.isclose(tangent_length, 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("main-edge tangent must be a unit vector")
        length = _finite_real(self.confirmed_length_m, "confirmed_length_m")
        if length <= 0.0:
            raise ValueError("confirmed_length_m must be positive")
        indices = _index_tuple(self.arc_indices, "arc_indices")
        object.__setattr__(self, "point_x_m", point_x)
        object.__setattr__(self, "point_y_m", point_y)
        object.__setattr__(self, "tangent_x", tangent_x)
        object.__setattr__(self, "tangent_y", tangent_y)
        object.__setattr__(self, "confirmed_length_m", length)
        object.__setattr__(self, "arc_indices", indices)


@dataclass(frozen=True)
class BoundaryTooth:
    """One finite, directly supported outward excursion from the main edge."""

    departure_root: StagePosition
    return_root: StagePosition
    tip_points_m: np.ndarray
    departure_flank_points_m: np.ndarray
    return_flank_points_m: np.ndarray
    width_m: float
    height_m: float
    confidence: float

    def __post_init__(self) -> None:
        for name, position in (
            ("departure_root", self.departure_root),
            ("return_root", self.return_root),
        ):
            if (
                not isinstance(position, StagePosition)
                or position.x is None
                or position.y is None
                or not math.isfinite(position.x)
                or not math.isfinite(position.y)
            ):
                raise ValueError(f"{name} must contain finite stage x and y")
        tip = _owned_immutable(self.tip_points_m, "tip_points_m")
        departure = _owned_immutable(
            self.departure_flank_points_m,
            "departure_flank_points_m",
        )
        returned = _owned_immutable(
            self.return_flank_points_m,
            "return_flank_points_m",
        )
        width = _finite_real(self.width_m, "width_m")
        height = _finite_real(self.height_m, "height_m")
        confidence = _finite_real(self.confidence, "confidence")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("tooth width and height must be positive")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("tooth confidence must lie in [0, 1]")
        object.__setattr__(self, "tip_points_m", tip)
        object.__setattr__(self, "departure_flank_points_m", departure)
        object.__setattr__(self, "return_flank_points_m", returned)
        object.__setattr__(self, "width_m", width)
        object.__setattr__(self, "height_m", height)
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class BoundaryCorner:
    """A physical turn that persists at multiple configured scales."""

    position: StagePosition
    arc_index: int
    point_index: int
    signed_turn_rad: float
    persistent_scales_m: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.position, StagePosition)
            or self.position.x is None
            or self.position.y is None
            or not math.isfinite(self.position.x)
            or not math.isfinite(self.position.y)
        ):
            raise ValueError("corner position must contain finite stage x and y")
        for name, value in (("arc_index", self.arc_index), ("point_index", self.point_index)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be a non-negative integer")
            if int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))
        signed_turn = _finite_real(self.signed_turn_rad, "signed_turn_rad")
        scales = tuple(
            sorted(
                {_finite_real(value, "persistent_scales_m") for value in self.persistent_scales_m}
            )
        )
        if len(scales) < 2 or any(value <= 0.0 for value in scales):
            raise ValueError("a persistent corner requires at least two positive scales")
        object.__setattr__(self, "signed_turn_rad", signed_turn)
        object.__setattr__(self, "persistent_scales_m", scales)


@dataclass(frozen=True)
class BoundaryEvidenceGap:
    """One exact local observation needed to resolve a finite morphology candidate."""

    position: StagePosition
    arc_index: int
    point_index: int
    kind: Literal["direct_straddle", "open_excursion"]
    direct_fraction: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.position, StagePosition)
            or self.position.x is None
            or self.position.y is None
            or not math.isfinite(self.position.x)
            or not math.isfinite(self.position.y)
        ):
            raise ValueError("evidence-gap position must contain finite stage x and y")
        for name, value in (("arc_index", self.arc_index), ("point_index", self.point_index)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be a non-negative integer")
            if int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))
        if self.kind not in ("direct_straddle", "open_excursion"):
            raise ValueError("unsupported evidence-gap kind")
        direct_fraction = _finite_real(self.direct_fraction, "direct_fraction")
        if not 0.0 <= direct_fraction <= 1.0:
            raise ValueError("direct_fraction must lie in [0, 1]")
        object.__setattr__(self, "direct_fraction", direct_fraction)


@dataclass(frozen=True)
class CarrierBoundaryModel:
    """Supported carrier morphology and its exact analysis-input provenance."""

    main_edge: MainEdgeFamily | None
    corners: tuple[BoundaryCorner, ...]
    teeth: tuple[BoundaryTooth, ...]
    ambiguous_arc_indices: tuple[int, ...]
    analysis_digest: str
    complete: bool
    evidence_gaps: tuple[BoundaryEvidenceGap, ...] = ()

    def __post_init__(self) -> None:
        if self.main_edge is not None and not isinstance(self.main_edge, MainEdgeFamily):
            raise TypeError("main_edge must be MainEdgeFamily or None")
        if not isinstance(self.corners, tuple) or not all(
            isinstance(value, BoundaryCorner) for value in self.corners
        ):
            raise TypeError("corners must be a tuple of BoundaryCorner values")
        if not isinstance(self.teeth, tuple) or not all(
            isinstance(value, BoundaryTooth) for value in self.teeth
        ):
            raise TypeError("teeth must be a tuple of BoundaryTooth values")
        if not isinstance(self.evidence_gaps, tuple) or not all(
            isinstance(value, BoundaryEvidenceGap) for value in self.evidence_gaps
        ):
            raise TypeError("evidence_gaps must be a tuple of BoundaryEvidenceGap values")
        indices = _index_tuple(self.ambiguous_arc_indices, "ambiguous_arc_indices")
        digest = _validate_digest(self.analysis_digest, "analysis_digest")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be bool")
        object.__setattr__(self, "ambiguous_arc_indices", indices)
        object.__setattr__(self, "analysis_digest", digest)


class _DigestWriter:
    """Tagged, framed canonical bytes for analysis provenance."""

    def __init__(self) -> None:
        self._digest = hashlib.sha256()

    def _field(self, tag: bytes, payload: bytes) -> None:
        self._digest.update(struct.pack(">I", len(tag)))
        self._digest.update(tag)
        self._digest.update(struct.pack(">Q", len(payload)))
        self._digest.update(payload)

    def none(self, name: str) -> None:
        self._field(name.encode("utf-8") + b":none", b"")

    def boolean(self, name: str, value: bool) -> None:
        self._field(name.encode("utf-8") + b":bool", b"\x01" if value else b"\x00")

    def integer(self, name: str, value: int) -> None:
        self._field(name.encode("utf-8") + b":int", struct.pack(">q", int(value)))

    def floating(self, name: str, value: float | None) -> None:
        if value is None:
            self.none(name)
        else:
            self._field(name.encode("utf-8") + b":float64", struct.pack(">d", float(value)))

    def text(self, name: str, value: str | None) -> None:
        if value is None:
            self.none(name)
        else:
            self._field(name.encode("utf-8") + b":utf8", value.encode("utf-8"))

    def array(self, name: str, values: np.ndarray | None) -> None:
        if values is None:
            self.none(name)
            return
        array = np.asarray(values)
        dtype = array.dtype.str.encode("ascii")
        header = struct.pack(">I", len(dtype)) + dtype + struct.pack(">I", array.ndim)
        header += b"".join(struct.pack(">Q", int(size)) for size in array.shape)
        payload = header + np.ascontiguousarray(array).tobytes(order="C")
        self._field(name.encode("utf-8") + b":ndarray", payload)

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def _analysis_digest(
    graph: BoundaryGraph,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> str:
    writer = _DigestWriter()
    writer.integer("graph.vertex_count", len(graph.vertices))
    for index, vertex in enumerate(graph.vertices):
        prefix = f"graph.vertex.{index}"
        for field_name in ("x", "y", "z", "alpha", "beta"):
            writer.floating(f"{prefix}.position.{field_name}", getattr(vertex.position, field_name))
        writer.floating(f"{prefix}.position_sigma_m", vertex.position_sigma_m)
        writer.text(f"{prefix}.kind", vertex.kind)
        writer.integer(f"{prefix}.evidence_id_count", len(vertex.evidence_ids))
        for evidence_index, identifier in enumerate(vertex.evidence_ids):
            writer.text(f"{prefix}.evidence_id.{evidence_index}", identifier)
    writer.integer("graph.arc_count", len(graph.arcs))
    for index, arc in enumerate(graph.arcs):
        prefix = f"graph.arc.{index}"
        writer.integer(f"{prefix}.first_vertex", arc.vertex_ids[0])
        writer.integer(f"{prefix}.second_vertex", arc.vertex_ids[1])
        writer.array(f"{prefix}.points_m", arc.points_m)
        writer.array(f"{prefix}.tangents", arc.tangents)
        writer.array(f"{prefix}.vacuum_to_metal_normals", arc.vacuum_to_metal_normals)
        writer.array(f"{prefix}.support", arc.support)
        writer.array(f"{prefix}.direct_fraction", arc.direct_fraction)
        writer.text(f"{prefix}.status", arc.status)
    writer.text("graph.input_digest", graph.input_digest)
    writer.text("graph.config_digest", graph.config_digest)
    writer.floating("graph.threshold", graph.threshold)
    writer.boolean("graph.complete", graph.complete)
    writer.text("graph.incomplete_reason", graph.incomplete_reason)

    writer.text("evidence.input_digest", evidence.input_digest)
    writer.floating("evidence.origin_x_m", evidence.origin_x_m)
    writer.floating("evidence.origin_y_m", evidence.origin_y_m)
    writer.floating("evidence.cell_size_m", evidence.cell_size_m)
    writer.array("evidence.domain_mask", evidence.domain_mask)
    writer.array("evidence.posterior_mean", evidence.posterior_mean)
    writer.array("evidence.direct_coverage", evidence.direct_coverage)
    writer.array("evidence.direct_metal_probability", evidence.direct_metal_probability)

    writer.integer("config.corner_scale_count", len(config.corner_scales_m))
    for index, scale in enumerate(config.corner_scales_m):
        writer.floating(f"config.corner_scale.{index}", scale)
    writer.floating("config.line_offset_tolerance_m", config.line_offset_tolerance_m)
    writer.floating("config.minimum_corner_turn_rad", config.minimum_corner_turn_rad)
    writer.floating("config.line_angle_tolerance_rad", config.line_angle_tolerance_rad)
    writer.floating("config.minimum_confirmed_fraction", config.minimum_confirmed_fraction)
    return writer.hexdigest()


def _validate_scalar_grid(
    values: object,
    shape: tuple[int, int],
    name: str,
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} must match the fixed inference grid")
    if np.isinf(array).any() or (not allow_nan and np.isnan(array).any()):
        raise ValueError(f"{name} contains invalid values")
    return array


def _validate_probability_grid(
    values: object,
    shape: tuple[int, int],
    name: str,
) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} must match the fixed inference grid")
    finite = np.isfinite(array)
    if np.isinf(array).any() or np.any((array[finite] < 0.0) | (array[finite] > 1.0)):
        raise ValueError(f"{name} must contain probabilities or NaN")
    return array


def _validate_inputs(
    graph: object,
    evidence: object,
    config: object,
) -> tuple[BoundaryGraph, SpatialMetalPosterior, CarrierTopologyConfig, tuple[int, int]]:
    if not isinstance(config, CarrierTopologyConfig):
        raise TypeError("config must be CarrierTopologyConfig")
    if not isinstance(graph, BoundaryGraph):
        raise TypeError("graph must be BoundaryGraph")
    if not isinstance(evidence, SpatialMetalPosterior):
        raise TypeError("evidence must be SpatialMetalPosterior")
    _validate_digest(graph.input_digest, "graph.input_digest")
    _validate_digest(evidence.input_digest, "evidence.input_digest")
    if graph.input_digest != evidence.input_digest:
        raise ValueError("graph and evidence input digests do not match")
    origin_x = _finite_real(evidence.origin_x_m, "origin_x_m")
    origin_y = _finite_real(evidence.origin_y_m, "origin_y_m")
    cell_size = _finite_real(evidence.cell_size_m, "cell_size_m")
    if cell_size <= 0.0:
        raise ValueError("cell_size_m must be positive")
    mask = np.asarray(evidence.domain_mask)
    if mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("domain_mask must be a two-dimensional boolean array")
    shape = mask.shape
    for name in (
        "flood_support",
        "sampling_confidence",
        "classification_confidence",
        "direct_coverage",
    ):
        _validate_scalar_grid(getattr(evidence, name), shape, name)
    if evidence.posterior_mean is not None:
        _validate_probability_grid(evidence.posterior_mean, shape, "posterior_mean")
    if evidence.direct_metal_probability is not None:
        _validate_probability_grid(
            evidence.direct_metal_probability,
            shape,
            "direct_metal_probability",
        )
    if evidence.direct_boundary_strength is not None:
        _validate_scalar_grid(
            evidence.direct_boundary_strength,
            shape,
            "direct_boundary_strength",
            allow_nan=True,
        )
    if evidence.direct_orientation_tensor is not None:
        tensor = np.asarray(evidence.direct_orientation_tensor)
        if tensor.shape != (*shape, 2, 2) or np.isinf(tensor).any():
            raise ValueError("direct_orientation_tensor has an invalid fixed-grid shape")
    direct_coverage = np.asarray(evidence.direct_coverage)
    if np.any(direct_coverage < 0.0) or np.any(np.asarray(evidence.flood_support) < 0.0):
        raise ValueError("support and direct coverage must be non-negative")
    for name in ("sampling_confidence", "classification_confidence"):
        values = np.asarray(getattr(evidence, name))
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"{name} must lie in [0, 1]")
    if evidence.posterior_mean is None and (graph.vertices or graph.arcs):
        raise ValueError("unresolved evidence cannot support boundary geometry")

    rows, columns = shape
    minimum_x = origin_x
    maximum_x = origin_x + columns * cell_size
    minimum_y = origin_y
    maximum_y = origin_y + rows * cell_size
    tolerance = (
        64.0
        * np.finfo(np.float64).eps
        * max(
            1.0,
            abs(minimum_x),
            abs(maximum_x),
            abs(minimum_y),
            abs(maximum_y),
        )
    )
    for arc in graph.arcs:
        points = np.asarray(arc.points_m)
        if (
            np.any(points[:, 0] < minimum_x - tolerance)
            or np.any(points[:, 0] > maximum_x + tolerance)
            or np.any(points[:, 1] < minimum_y - tolerance)
            or np.any(points[:, 1] > maximum_y + tolerance)
        ):
            raise ValueError("boundary graph point lies outside the evidence grid")
    return graph, evidence, config, shape


# Semantic implementation follows the validation/provenance boundary below.


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.uint8)

    def find(self, value: int) -> int:
        parent = int(self.parent[value])
        while parent != int(self.parent[parent]):
            parent = int(self.parent[parent])
        while value != parent:
            following = int(self.parent[value])
            self.parent[value] = parent
            value = following
        return parent

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        first_rank = int(self.rank[first_root])
        second_rank = int(self.rank[second_root])
        if first_rank < second_rank:
            first_root, second_root = second_root, first_root
            first_rank, second_rank = second_rank, first_rank
        self.parent[second_root] = first_root
        if first_rank == second_rank:
            self.rank[first_root] += 1


@dataclass(frozen=True)
class _PhaseComponents:
    probability: np.ndarray
    metal: np.ndarray
    labels: np.ndarray
    body_label: int | None
    exterior_label: int | None
    tied_body_labels: tuple[int, ...]
    tied_exterior_labels: tuple[int, ...]


def _positive_bilinear_saddle(shifted: tuple[float, float, float, float]) -> bool:
    lower_left, lower_right, upper_right, upper_left = shifted
    denominator = lower_left - lower_right + upper_right - upper_left
    determinant = lower_left * upper_right - lower_right * upper_left
    if denominator == 0.0:
        return True
    return determinant / denominator >= 0.0


def _phase_probability(evidence: SpatialMetalPosterior) -> np.ndarray:
    if evidence.posterior_mean is None:
        return np.full(evidence.domain_mask.shape, np.nan, dtype=np.float64)
    probability = np.asarray(evidence.posterior_mean, dtype=np.float64).copy()
    direct = evidence.direct_metal_probability
    if direct is not None:
        direct_values = np.asarray(direct, dtype=np.float64)
        override = (
            np.asarray(evidence.domain_mask)
            & np.isfinite(direct_values)
            & (np.asarray(evidence.direct_coverage) > 0.0)
        )
        probability[override] = direct_values[override]
    probability[~np.asarray(evidence.domain_mask)] = np.nan
    return probability


def _component_labels(
    probability: np.ndarray,
    domain_mask: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(domain_mask) & np.isfinite(probability)
    metal = valid & (probability >= threshold)
    labels = np.full(valid.shape, -1, dtype=np.int64)

    # A row run is already one horizontally connected component.  Labelling
    # runs instead of individual nodes keeps the disjoint set proportional to
    # phase transitions rather than to every cell in the 512-square survey
    # grid.  The run ids are assigned in the same row-major order used by the
    # old node walk, so the final public component numbering is unchanged.
    run_starts = valid.copy()
    run_starts[:, 1:] &= ~(valid[:, :-1] & (metal[:, 1:] == metal[:, :-1]))
    run_count = int(np.count_nonzero(run_starts))
    if run_count == 0:
        return metal, labels
    run_ids = np.cumsum(run_starts.ravel(), dtype=np.int64).reshape(valid.shape) - 1
    run_ids[~valid] = -1
    dsu = _DisjointSet(run_count)

    # Adjacent row runs can overlap for many columns.  Union only the first
    # column of each distinct overlap instead of repeating the same operation
    # at every node along it.
    vertical = valid[:-1, :] & valid[1:, :] & (metal[:-1, :] == metal[1:, :])
    overlap_starts = vertical.copy()
    overlap_starts[:, 1:] &= ~(
        vertical[:, :-1]
        & (run_ids[:-1, 1:] == run_ids[:-1, :-1])
        & (run_ids[1:, 1:] == run_ids[1:, :-1])
    )
    overlap_rows, overlap_columns = np.nonzero(overlap_starts)
    upper_runs = run_ids[:-1, :][overlap_rows, overlap_columns]
    lower_runs = run_ids[1:, :][overlap_rows, overlap_columns]
    for upper_run, lower_run in zip(upper_runs, lower_runs, strict=True):
        dsu.union(int(upper_run), int(lower_run))

    valid_cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
    cases = (
        metal[:-1, :-1].astype(np.uint8)
        | (metal[:-1, 1:].astype(np.uint8) << 1)
        | (metal[1:, 1:].astype(np.uint8) << 2)
        | (metal[1:, :-1].astype(np.uint8) << 3)
    )
    saddle_rows, saddle_columns = np.nonzero(valid_cells & ((cases == 5) | (cases == 10)))
    if len(saddle_rows):
        lower_left = probability[saddle_rows, saddle_columns] - threshold
        lower_right = probability[saddle_rows, saddle_columns + 1] - threshold
        upper_right = probability[saddle_rows + 1, saddle_columns + 1] - threshold
        upper_left = probability[saddle_rows + 1, saddle_columns] - threshold
        denominator = lower_left - lower_right + upper_right - upper_left
        determinant = lower_left * upper_right - lower_right * upper_left
        positive_saddle = np.ones(len(saddle_rows), dtype=bool)
        nonzero_denominator = denominator != 0.0
        positive_saddle[nonzero_denominator] = (
            determinant[nonzero_denominator] / denominator[nonzero_denominator] >= 0.0
        )
        saddle_cases = cases[saddle_rows, saddle_columns]
        connect_lower_left = ((saddle_cases == 5) & positive_saddle) | (
            (saddle_cases == 10) & ~positive_saddle
        )
        first_runs = np.where(
            connect_lower_left,
            run_ids[saddle_rows, saddle_columns],
            run_ids[saddle_rows, saddle_columns + 1],
        )
        second_runs = np.where(
            connect_lower_left,
            run_ids[saddle_rows + 1, saddle_columns + 1],
            run_ids[saddle_rows + 1, saddle_columns],
        )
        for first_run, second_run in zip(first_runs, second_runs, strict=True):
            dsu.union(int(first_run), int(second_run))

    root_to_label: dict[int, int] = {}
    run_labels = np.empty(run_count, dtype=np.int64)
    for run in range(run_count):
        root = dsu.find(run)
        run_labels[run] = root_to_label.setdefault(root, len(root_to_label))
    labels[valid] = run_labels[run_ids[valid]]
    return metal, labels


def _domain_boundary_nodes(valid: np.ndarray) -> np.ndarray:
    padded = np.pad(valid, 1, mode="constant", constant_values=False)
    interior = valid.copy()
    for row_offset in (-1, 0, 1):
        for column_offset in (-1, 0, 1):
            if row_offset == 0 and column_offset == 0:
                continue
            interior &= padded[
                1 + row_offset : 1 + row_offset + valid.shape[0],
                1 + column_offset : 1 + column_offset + valid.shape[1],
            ]
    return valid & ~interior


def _unique_maximum(
    scores: dict[int, float],
) -> tuple[int | None, tuple[int, ...]]:
    if not scores:
        return None, ()
    maximum = max(scores.values())
    scale = max(abs(value) for value in scores.values())
    tolerance = (
        64.0
        * np.finfo(np.float64).eps
        * max(scale, np.finfo(np.float64).tiny)
        * max(
            1,
            len(scores),
        )
    )
    tied = tuple(sorted(label for label, value in scores.items() if maximum - value <= tolerance))
    if maximum <= tolerance or len(tied) != 1:
        return None, tied
    return tied[0], ()


def _phase_components(
    evidence: SpatialMetalPosterior,
    threshold: float,
) -> _PhaseComponents:
    probability = _phase_probability(evidence)
    valid = np.asarray(evidence.domain_mask) & np.isfinite(probability)
    metal, labels = _component_labels(probability, valid, threshold)
    coverage = np.clip(np.asarray(evidence.direct_coverage, dtype=np.float64), 0.0, 1.0)
    node_area = evidence.cell_size_m**2
    body_scores: dict[int, float] = {}
    exterior_scores: dict[int, float] = {}
    boundary = _domain_boundary_nodes(valid)
    for label_value in np.unique(labels[labels >= 0]):
        label = int(label_value)
        selected = labels == label
        score = float(math.fsum((coverage[selected] * node_area).tolist()))
        if np.any(metal[selected]):
            body_scores[label] = score
        elif np.any(boundary & selected):
            exterior_scores[label] = score
    body, tied_body = _unique_maximum(body_scores)
    exterior, tied_exterior = _unique_maximum(exterior_scores)
    return _PhaseComponents(
        probability=probability,
        metal=metal,
        labels=labels,
        body_label=body,
        exterior_label=exterior,
        tied_body_labels=tied_body,
        tied_exterior_labels=tied_exterior,
    )


def _grid_sample(
    values: np.ndarray,
    point_m: np.ndarray,
    evidence: SpatialMetalPosterior,
    *,
    default: float,
) -> float:
    column = (float(point_m[0]) - evidence.origin_x_m) / evidence.cell_size_m - 0.5
    row = (float(point_m[1]) - evidence.origin_y_m) / evidence.cell_size_m - 0.5
    return _grid_sample_coordinates(values, column, row, evidence, default=default)


def _grid_sample_coordinates(
    values: np.ndarray,
    column: float,
    row: float,
    evidence: SpatialMetalPosterior,
    *,
    default: float,
) -> float:
    lower_column = math.floor(column)
    lower_row = math.floor(row)
    column_fraction = column - lower_column
    row_fraction = row - lower_row
    weighted = 0.0
    total = 0.0
    for row_delta, row_weight in ((0, 1.0 - row_fraction), (1, row_fraction)):
        for column_delta, column_weight in (
            (0, 1.0 - column_fraction),
            (1, column_fraction),
        ):
            weight = row_weight * column_weight
            if weight <= 1e-15:
                continue
            row_index = lower_row + row_delta
            column_index = lower_column + column_delta
            if (
                row_index < 0
                or row_index >= values.shape[0]
                or column_index < 0
                or column_index >= values.shape[1]
                or not evidence.domain_mask[row_index, column_index]
            ):
                return default
            value = float(values[row_index, column_index])
            if not math.isfinite(value):
                return default
            weighted += weight * value
            total += weight
    return default if total <= 0.0 else weighted / total


def _nearest_label(
    point_m: np.ndarray,
    components: _PhaseComponents,
    evidence: SpatialMetalPosterior,
) -> int:
    column_value = (float(point_m[0]) - evidence.origin_x_m) / evidence.cell_size_m - 0.5
    row_value = (float(point_m[1]) - evidence.origin_y_m) / evidence.cell_size_m - 0.5
    column = math.floor(column_value + 0.5)
    row = math.floor(row_value + 0.5)
    if (
        row < 0
        or row >= components.labels.shape[0]
        or column < 0
        or column >= components.labels.shape[1]
    ):
        return -1
    return int(components.labels[row, column])


def _nearest_directly_resolved(
    point_m: np.ndarray,
    evidence: SpatialMetalPosterior,
) -> bool:
    direct = evidence.direct_metal_probability
    if direct is None:
        return False
    column_value = (float(point_m[0]) - evidence.origin_x_m) / evidence.cell_size_m - 0.5
    row_value = (float(point_m[1]) - evidence.origin_y_m) / evidence.cell_size_m - 0.5
    column = math.floor(column_value + 0.5)
    row = math.floor(row_value + 0.5)
    if (
        row < 0
        or row >= evidence.domain_mask.shape[0]
        or column < 0
        or column >= evidence.domain_mask.shape[1]
        or not evidence.domain_mask[row, column]
    ):
        return False
    coverage = float(evidence.direct_coverage[row, column])
    probability = float(direct[row, column])
    return math.isfinite(coverage) and coverage > 0.0 and math.isfinite(probability)


@dataclass(frozen=True)
class _SideEvidence:
    separates_body_exterior: bool
    direct_straddle: bool
    body_depth_support: float


@dataclass(frozen=True)
class _Interval:
    first_m: np.ndarray
    second_m: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    length_m: float
    support: tuple[float, float]
    direct_fraction: tuple[float, float]
    status: str
    arc_index: int
    point_index: int

    @property
    def key(self) -> tuple[int, int]:
        return self.arc_index, self.point_index


@dataclass(frozen=True)
class _DirectedRoute:
    intervals: tuple[_Interval, ...]
    arc_indices: tuple[int, ...]
    start_vertex: int
    end_vertex: int
    closed: bool

    @property
    def points_m(self) -> np.ndarray:
        if not self.intervals:
            return np.empty((0, 2), dtype=np.float64)
        return np.vstack((self.intervals[0].first_m, *(item.second_m for item in self.intervals)))


def _physical_sample_count(length_m: float, maximum_step_m: float) -> int:
    ratio = length_m / maximum_step_m
    tolerance = 256.0 * np.finfo(np.float64).eps * max(1.0, abs(ratio))
    return max(1, math.ceil(ratio - tolerance))


def _arc_intervals(graph: BoundaryGraph, arc_index: int) -> tuple[_Interval, ...]:
    arc = graph.arcs[arc_index]
    result: list[_Interval] = []
    for point_index, (first, second) in enumerate(zip(arc.points_m[:-1], arc.points_m[1:])):
        displacement = np.asarray(second - first, dtype=np.float64)
        length = float(np.linalg.norm(displacement))
        tangent = displacement / length
        normal = np.array((-tangent[1], tangent[0]), dtype=np.float64)
        result.append(
            _Interval(
                first_m=np.asarray(first, dtype=np.float64),
                second_m=np.asarray(second, dtype=np.float64),
                tangent=tangent,
                normal=normal,
                length_m=length,
                support=(float(arc.support[point_index]), float(arc.support[point_index + 1])),
                direct_fraction=(
                    float(arc.direct_fraction[point_index]),
                    float(arc.direct_fraction[point_index + 1]),
                ),
                status=arc.status,
                arc_index=arc_index,
                point_index=point_index,
            )
        )
    return tuple(result)


def _assemble_routes(
    graph: BoundaryGraph,
    *,
    confirmed_only: bool,
) -> tuple[_DirectedRoute, ...]:
    available = tuple(
        index
        for index, arc in enumerate(graph.arcs)
        if not confirmed_only or arc.status == _CONFIRMED
    )
    incoming: dict[int, list[int]] = {index: [] for index in range(len(graph.vertices))}
    outgoing: dict[int, list[int]] = {index: [] for index in range(len(graph.vertices))}
    for arc_index in available:
        first, second = graph.arcs[arc_index].vertex_ids
        outgoing[first].append(arc_index)
        incoming[second].append(arc_index)
    for values in (*incoming.values(), *outgoing.values()):
        values.sort()

    def joins(vertex: int) -> bool:
        return (
            graph.vertices[vertex].kind == _ORDINARY
            and len(incoming[vertex]) == 1
            and len(outgoing[vertex]) == 1
        )

    used: set[int] = set()
    sequences: list[tuple[int, ...]] = []
    starts = [
        arc_index for arc_index in available if not joins(graph.arcs[arc_index].vertex_ids[0])
    ]
    for first_arc in (*starts, *available):
        if first_arc in used:
            continue
        sequence: list[int] = []
        arc_index = first_arc
        while arc_index not in used:
            used.add(arc_index)
            sequence.append(arc_index)
            vertex = graph.arcs[arc_index].vertex_ids[1]
            if not joins(vertex):
                break
            following = outgoing[vertex][0]
            if following == first_arc:
                break
            if following in used:
                break
            arc_index = following
        sequences.append(tuple(sequence))

    routes: list[_DirectedRoute] = []
    for sequence in sequences:
        intervals = tuple(
            interval for arc_index in sequence for interval in _arc_intervals(graph, arc_index)
        )
        start = graph.arcs[sequence[0]].vertex_ids[0]
        end = graph.arcs[sequence[-1]].vertex_ids[1]
        endpoint_scale = max(
            float(np.max(np.abs(intervals[0].first_m))),
            float(np.max(np.abs(intervals[-1].second_m))),
            max(interval.length_m for interval in intervals),
            np.finfo(np.float64).tiny,
        )
        numerically_closed = bool(
            graph.vertices[start].kind == _ORDINARY
            and graph.vertices[end].kind == _ORDINARY
            and np.linalg.norm(intervals[-1].second_m - intervals[0].first_m)
            <= 512.0 * np.finfo(np.float64).eps * endpoint_scale
        )
        routes.append(
            _DirectedRoute(
                intervals=intervals,
                arc_indices=sequence,
                start_vertex=start,
                end_vertex=end,
                closed=(start == end and joins(start)) or numerically_closed,
            )
        )
    return tuple(routes)


def _interval_side_evidence(
    interval: _Interval,
    components: _PhaseComponents,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
    threshold: float,
) -> _SideEvidence:
    if components.body_label is None or components.exterior_label is None:
        return _SideEvidence(False, False, 0.0)
    # A public arc can be deliberately sparse.  Qualifying only its midpoint would let one long
    # chord jump across several real excursions and masquerade as a supported edge.  Bin
    # midpoints at evidence-cell spacing are point-density independent and avoid corner endpoint
    # mixtures.
    sample_count = _physical_sample_count(interval.length_m, evidence.cell_size_m)
    positioned = tuple(
        (
            (index + 0.5) * interval.length_m / sample_count,
            interval.first_m
            + ((index + 0.5) / sample_count) * (interval.second_m - interval.first_m),
        )
        for index in range(sample_count)
    )
    # The endpoint cell belongs to a physical corner and legitimately mixes the adjacent
    # interval.  Prefer the interval's interior core when it exists; a one-cell tip still uses
    # its sole midpoint.
    core = tuple(
        point
        for distance, point in positioned
        if distance >= evidence.cell_size_m and interval.length_m - distance >= evidence.cell_size_m
    )
    positions = core or tuple(point for _distance, point in positioned)
    agreeing_support: list[float] = []
    separates_at_every_position = True
    straddles_at_every_position = True
    direct = evidence.direct_metal_probability
    for midpoint in positions:
        local_depth = evidence.cell_size_m
        local_metal_point = midpoint + local_depth * interval.normal
        local_vacuum_point = midpoint - local_depth * interval.normal
        local_separates = bool(
            _nearest_label(local_metal_point, components, evidence) == components.body_label
            and _nearest_label(local_vacuum_point, components, evidence)
            == components.exterior_label
        )
        agreeing_depth_count = int(local_separates)
        for depth in config.corner_scales_m:
            metal_point = midpoint + depth * interval.normal
            vacuum_point = midpoint - depth * interval.normal
            if (
                _nearest_label(metal_point, components, evidence) == components.body_label
                and _nearest_label(vacuum_point, components, evidence) == components.exterior_label
            ):
                agreeing_depth_count += 1
        if not local_separates:
            separates_at_every_position = False
        agreeing_support.append(agreeing_depth_count / (1.0 + len(config.corner_scales_m)))

        local_straddle = False
        if direct is not None:
            # A direct frame contributes one likelihood on each side of its measured boundary.
            # Sampling at half a cell is the locked local ownership contract; using a full cell
            # can leave a deliberately same-class flank and accidentally qualify it.
            midpoint_column = (
                float(midpoint[0]) - evidence.origin_x_m
            ) / evidence.cell_size_m - 0.5
            midpoint_row = (float(midpoint[1]) - evidence.origin_y_m) / evidence.cell_size_m - 0.5
            # A marching-grid interval can be as short as one cell diagonal.  At that scale,
            # half-cell bilinear sampling is dominated by the corner interpolation that created
            # the interval and can remain on the wrong side after a rigid rotation.  Move one
            # cell along the measured normal for these raster-scale intervals.  Longer physical
            # intervals retain the half-cell ownership check, which is what rejects a sustained
            # same-class flank instead of stepping past it.
            length_tolerance = 512.0 * np.finfo(np.float64).eps
            raster_scale_limit = math.sqrt(2.0) * evidence.cell_size_m * (1.0 + length_tolerance)
            depth_cells = (
                1.0
                if interval.length_m <= raster_scale_limit
                else 0.5 + 1024.0 * np.finfo(np.float64).eps
            )
            metal_column = midpoint_column + depth_cells * float(interval.normal[0])
            metal_row = midpoint_row + depth_cells * float(interval.normal[1])
            vacuum_column = midpoint_column - depth_cells * float(interval.normal[0])
            vacuum_row = midpoint_row - depth_cells * float(interval.normal[1])
            metal_probability = _grid_sample_coordinates(
                np.asarray(direct),
                metal_column,
                metal_row,
                evidence,
                default=math.nan,
            )
            vacuum_probability = _grid_sample_coordinates(
                np.asarray(direct),
                vacuum_column,
                vacuum_row,
                evidence,
                default=math.nan,
            )
            metal_coverage = _grid_sample_coordinates(
                np.asarray(evidence.direct_coverage),
                metal_column,
                metal_row,
                evidence,
                default=0.0,
            )
            vacuum_coverage = _grid_sample_coordinates(
                np.asarray(evidence.direct_coverage),
                vacuum_column,
                vacuum_row,
                evidence,
                default=0.0,
            )
            local_straddle = bool(
                math.isfinite(metal_probability)
                and math.isfinite(vacuum_probability)
                and metal_coverage > 0.0
                and vacuum_coverage > 0.0
                and metal_probability >= threshold
                and vacuum_probability < threshold
            )
        if not local_straddle:
            straddles_at_every_position = False
    support = (
        float(math.fsum(agreeing_support) / len(agreeing_support)) if agreeing_support else 0.0
    )
    return _SideEvidence(
        separates_at_every_position,
        straddles_at_every_position,
        support,
    )


def _route_cumulative(route: _DirectedRoute) -> np.ndarray:
    return np.concatenate(
        (np.array((0.0,), dtype=np.float64), np.cumsum([item.length_m for item in route.intervals]))
    )


def _point_at_distance(
    route: _DirectedRoute,
    cumulative: np.ndarray,
    distance_m: float,
) -> np.ndarray:
    total = float(cumulative[-1])
    if route.closed:
        distance_m %= total
    else:
        distance_m = float(np.clip(distance_m, 0.0, total))
    interval_index = min(
        int(np.searchsorted(cumulative, distance_m, side="right") - 1), len(route.intervals) - 1
    )
    interval = route.intervals[interval_index]
    fraction = (distance_m - cumulative[interval_index]) / interval.length_m
    return interval.first_m + fraction * (interval.second_m - interval.first_m)


@dataclass(frozen=True)
class _CornerEvent:
    position_m: np.ndarray
    arc_index: int
    point_index: int
    route_distance_m: float
    signed_turn_rad: float
    scales_m: tuple[float, ...]


def _route_corner_events(
    route: _DirectedRoute,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> tuple[_CornerEvent, ...]:
    if len(route.intervals) < 2:
        return ()
    cumulative = _route_cumulative(route)
    total = float(cumulative[-1])
    distance_parts = [
        float(cumulative[index]) + subdivision * interval.length_m / sample_count
        for index, interval in enumerate(route.intervals)
        for sample_count in (_physical_sample_count(interval.length_m, evidence.cell_size_m),)
        for subdivision in range(sample_count)
    ]
    if not route.closed:
        distance_parts.append(total)
    distances = np.asarray(distance_parts, dtype=np.float64)
    tolerance = 128.0 * np.finfo(np.float64).eps
    angle_epsilon = (
        4096.0
        * np.finfo(np.float64).eps
        * max(1.0, max(config.corner_scales_m) / evidence.cell_size_m)
    )

    def magnitude_key(turn: float) -> int:
        return round(abs(turn) / angle_epsilon)

    raw: list[_CornerEvent] = []
    for scale in config.corner_scales_m:
        turns = np.full(len(distances), np.nan, dtype=np.float64)
        for index, distance_value in enumerate(distances):
            distance = float(distance_value)
            if not route.closed and (distance < scale or total - distance < scale):
                continue
            position = _point_at_distance(route, cumulative, distance)
            incoming = position - _point_at_distance(route, cumulative, distance - scale)
            outgoing = _point_at_distance(route, cumulative, distance + scale) - position
            incoming_length = float(np.linalg.norm(incoming))
            outgoing_length = float(np.linalg.norm(outgoing))
            if incoming_length <= 0.0 or outgoing_length <= 0.0:
                continue
            incoming /= incoming_length
            outgoing /= outgoing_length
            turn = math.atan2(
                float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0]),
                float(np.dot(incoming, outgoing)),
            )
            if abs(turn) + angle_epsilon >= config.minimum_corner_turn_rad:
                turns[index] = turn

        for index, turn in enumerate(turns):
            if not math.isfinite(float(turn)):
                continue
            distance = float(distances[index])
            quantized_magnitude = magnitude_key(float(turn))
            is_maximum = True
            for other_index, other_turn in enumerate(turns):
                if other_index == index or not math.isfinite(float(other_turn)):
                    continue
                separation = abs(float(distances[other_index]) - distance)
                if route.closed:
                    separation = min(separation, total - separation)
                if (
                    separation <= evidence.cell_size_m * (1.0 + tolerance)
                    and magnitude_key(float(other_turn)) > quantized_magnitude
                ):
                    is_maximum = False
                    break
            if is_maximum:
                raw.append(
                    _CornerEvent(
                        position_m=_point_at_distance(route, cumulative, distance),
                        arc_index=-1,
                        point_index=-1,
                        route_distance_m=distance,
                        signed_turn_rad=float(turn),
                        scales_m=(scale,),
                    )
                )
    if not raw:
        return ()

    def route_separation(first: _CornerEvent, second: _CornerEvent) -> float:
        separation = abs(first.route_distance_m - second.route_distance_m)
        return min(separation, total - separation) if route.closed else separation

    smallest_scale = min(config.corner_scales_m)
    seed_indices = tuple(
        index for index, event in enumerate(raw) if event.scales_m == (smallest_scale,)
    )
    tracks: dict[int, list[_CornerEvent]] = {
        seed_index: [raw[seed_index]] for seed_index in seed_indices
    }
    distance_epsilon = 4096.0 * np.finfo(np.float64).eps * max(total, evidence.cell_size_m)
    for scale in config.corner_scales_m[1:]:
        event_indices = tuple(
            index for index, event in enumerate(raw) if event.scales_m == (scale,)
        )
        pairs: list[tuple[int, float, int, int]] = []
        for seed_index in seed_indices:
            seed = raw[seed_index]
            for event_index in event_indices:
                event = raw[event_index]
                if math.copysign(1.0, seed.signed_turn_rad) != math.copysign(
                    1.0,
                    event.signed_turn_rad,
                ):
                    continue
                separation = route_separation(seed, event)
                if separation <= evidence.cell_size_m * (1.0 + tolerance):
                    pairs.append(
                        (
                            round(separation / distance_epsilon),
                            seed.route_distance_m,
                            seed_index,
                            event_index,
                        )
                    )
        used_seeds: set[int] = set()
        used_events: set[int] = set()
        for _distance_key, _seed_distance, seed_index, event_index in sorted(pairs):
            if seed_index in used_seeds or event_index in used_events:
                continue
            tracks[seed_index].append(raw[event_index])
            used_seeds.add(seed_index)
            used_events.add(event_index)

    localized_by_source: dict[tuple[int, int], tuple[tuple[int, int], _CornerEvent]] = {}
    for seed_index in seed_indices:
        group = tuple(tracks[seed_index])
        if len({event.scales_m[0] for event in group}) < 2:
            continue
        seed = raw[seed_index]
        vertex_count = len(route.intervals) if route.closed else len(route.intervals) + 1
        nearest_vertex = min(
            range(vertex_count),
            key=lambda index: (
                min(
                    abs(float(cumulative[index]) - seed.route_distance_m),
                    total - abs(float(cumulative[index]) - seed.route_distance_m),
                )
                if route.closed
                else abs(float(cumulative[index]) - seed.route_distance_m),
                index,
            ),
        )
        if nearest_vertex < len(route.intervals):
            source = route.intervals[nearest_vertex]
            source_point_index = source.point_index
            position = source.first_m
        else:
            source = route.intervals[-1]
            source_point_index = source.point_index + 1
            position = source.second_m
        localized = _CornerEvent(
            position_m=position,
            arc_index=source.arc_index,
            point_index=source_point_index,
            route_distance_m=seed.route_distance_m,
            signed_turn_rad=float(np.median([event.signed_turn_rad for event in group])),
            scales_m=tuple(sorted({scale for event in group for scale in event.scales_m})),
        )
        score = (
            len(localized.scales_m),
            sum(magnitude_key(event.signed_turn_rad) for event in group),
        )
        key = (localized.arc_index, localized.point_index)
        incumbent = localized_by_source.get(key)
        if incumbent is None or score > incumbent[0]:
            localized_by_source[key] = (score, localized)
    localized = [item[1] for item in localized_by_source.values()]
    localized.sort(key=lambda event: event.route_distance_m)
    return tuple(localized)


def _persistent_corners(
    routes: tuple[_DirectedRoute, ...],
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> tuple[BoundaryCorner, ...]:
    events = [event for route in routes for event in _route_corner_events(route, evidence, config)]
    events.sort(key=lambda event: (event.arc_index, event.point_index, event.route_distance_m))
    return tuple(
        BoundaryCorner(
            position=StagePosition(x=float(event.position_m[0]), y=float(event.position_m[1])),
            arc_index=event.arc_index,
            point_index=event.point_index,
            signed_turn_rad=event.signed_turn_rad,
            persistent_scales_m=event.scales_m,
        )
        for event in events
    )


@dataclass(frozen=True)
class _LineMember:
    interval: _Interval
    midpoint_m: np.ndarray
    tangent: np.ndarray
    side: _SideEvidence


@dataclass(frozen=True)
class _LineFit:
    members: tuple[_LineMember, ...]
    point_m: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    confirmed_length_m: float
    score: float


def _undirected_angle_error(first: np.ndarray, second: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(first, second)), 0.0, 1.0))
    return math.acos(dot)


def _fit_members(members: tuple[_LineMember, ...]) -> _LineFit | None:
    if not members:
        return None
    lengths = np.array([member.interval.length_m for member in members], dtype=np.float64)
    total = float(math.fsum(lengths.tolist()))
    point = (
        np.sum(
            np.vstack([member.midpoint_m for member in members]) * lengths[:, None],
            axis=0,
        )
        / total
    )
    dyad = np.zeros((2, 2), dtype=np.float64)
    scatter = np.zeros((2, 2), dtype=np.float64)
    directed = np.zeros(2, dtype=np.float64)
    for member, length in zip(members, lengths, strict=True):
        tangent = member.tangent
        dyad += length * np.outer(tangent, tangent)
        displacement = member.midpoint_m - point
        scatter += length * np.outer(displacement, displacement)
        directed += length * tangent
    scatter_values, scatter_vectors = np.linalg.eigh(scatter)
    if scatter_values[-1] > max(
        64.0 * np.finfo(np.float64).eps * total**3,
        np.finfo(np.float64).tiny,
    ):
        tangent = scatter_vectors[:, -1]
    else:
        _values, vectors = np.linalg.eigh(dyad)
        tangent = vectors[:, -1]
    if np.dot(tangent, directed) < 0.0:
        tangent *= -1.0
    if np.linalg.norm(directed) <= 64.0 * np.finfo(np.float64).eps * total:
        return None
    normal = np.array((-tangent[1], tangent[0]), dtype=np.float64)
    return _LineFit(
        members=members,
        point_m=point,
        tangent=tangent,
        normal=normal,
        confirmed_length_m=total,
        score=0.0,
    )


def _family_body_depth_score(
    fit: _LineFit,
    components: _PhaseComponents,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> float:
    if components.body_label is None or components.exterior_label is None:
        return 0.0
    score = 0.0
    depths = (evidence.cell_size_m, *config.corner_scales_m)
    for member in fit.members:
        interval = member.interval
        sample_count = _physical_sample_count(interval.length_m, evidence.cell_size_m)
        agreeing_depth_fraction = 0.0
        for index in range(sample_count):
            fraction = (index + 0.5) / sample_count
            midpoint = interval.first_m + fraction * (interval.second_m - interval.first_m)
            agreeing_depth_count = 0
            resolved_depth_count = 0
            for depth in depths:
                body_point = midpoint + depth * fit.normal
                exterior_point = midpoint - depth * fit.normal
                if not (
                    _nearest_directly_resolved(body_point, evidence)
                    and _nearest_directly_resolved(exterior_point, evidence)
                ):
                    continue
                resolved_depth_count += 1
                if (
                    _nearest_label(body_point, components, evidence) == components.body_label
                    and _nearest_label(exterior_point, components, evidence)
                    == components.exterior_label
                ):
                    agreeing_depth_count += 1
            if resolved_depth_count:
                agreeing_depth_fraction += agreeing_depth_count / resolved_depth_count
        score += interval.length_m * agreeing_depth_fraction / sample_count
    return float(score)


def _line_family_candidates(
    members: tuple[_LineMember, ...],
    config: CarrierTopologyConfig,
    components: _PhaseComponents,
    evidence: SpatialMetalPosterior,
) -> tuple[_LineFit, ...]:
    if not members:
        return ()
    candidates: dict[frozenset[tuple[int, int]], _LineFit] = {}
    attempted_selections: set[frozenset[tuple[int, int]]] = set()
    member_midpoints = np.vstack([member.midpoint_m for member in members])
    member_tangents = np.vstack([member.tangent for member in members])
    interval_tangents = np.vstack([member.interval.tangent for member in members])
    cosine_tolerance = math.cos(config.line_angle_tolerance_rad)
    comparison_epsilon = 128.0 * np.finfo(np.float64).eps

    def select_members(tangent: np.ndarray, point_m: np.ndarray) -> tuple[_LineMember, ...]:
        normal = np.array((-tangent[1], tangent[0]), dtype=np.float64)
        angle_matches = (
            np.maximum(
                np.abs(member_tangents @ tangent),
                np.abs(interval_tangents @ tangent),
            )
            >= cosine_tolerance - comparison_epsilon
        )
        offset_matches = np.abs((member_midpoints - point_m) @ normal) <= (
            config.line_offset_tolerance_m * (1.0 + comparison_epsilon)
        )
        return tuple(members[index] for index in np.flatnonzero(angle_matches & offset_matches))

    def add_seed(seed_tangent: np.ndarray, seed_point_m: np.ndarray) -> None:
        selected = select_members(seed_tangent, seed_point_m)
        seed_identity = frozenset(member.interval.key for member in selected)
        if not seed_identity or seed_identity in attempted_selections:
            return
        attempted_selections.add(seed_identity)
        previous: frozenset[tuple[int, int]] | None = None
        fit: _LineFit | None = None
        for _iteration in range(8):
            fit = _fit_members(selected)
            if fit is None:
                break
            identity = frozenset(member.interval.key for member in selected)
            if identity == previous:
                break
            previous = identity
            selected = select_members(fit.tangent, fit.point_m)
        fit = _fit_members(selected)
        if fit is not None:
            identity = frozenset(member.interval.key for member in fit.members)
            if identity in candidates:
                return
            fit = _LineFit(
                members=fit.members,
                point_m=fit.point_m,
                tangent=fit.tangent,
                normal=fit.normal,
                confirmed_length_m=fit.confirmed_length_m,
                score=_family_body_depth_score(
                    fit,
                    components,
                    evidence,
                    config,
                ),
            )
            candidates[identity] = fit

    for seed in members:
        add_seed(seed.tangent, seed.midpoint_m)

    by_arc: dict[int, list[_LineMember]] = {}
    for member in members:
        by_arc.setdefault(member.interval.arc_index, []).append(member)
    anchor_step = max(config.corner_scales_m)
    chord_scales = tuple(factor * anchor_step for factor in (2.0, 4.0, 8.0))
    for arc_members in by_arc.values():
        ordered = sorted(arc_members, key=lambda member: member.interval.point_index)
        if len(ordered) < 2:
            continue
        cumulative = np.concatenate(
            (
                np.array((0.0,), dtype=np.float64),
                np.cumsum(
                    [member.interval.length_m for member in ordered[:-1]],
                    dtype=np.float64,
                ),
            )
        )
        anchor_indices = [0]
        last_distance = 0.0
        for index, distance in enumerate(cumulative[1:], start=1):
            if distance - last_distance >= anchor_step:
                anchor_indices.append(index)
                last_distance = float(distance)
        if anchor_indices[-1] != len(ordered) - 1:
            anchor_indices.append(len(ordered) - 1)
        anchor_distances = cumulative[anchor_indices]
        for anchor_offset, first_index in enumerate(anchor_indices[:-1]):
            first = ordered[first_index]
            first_distance = float(anchor_distances[anchor_offset])
            for chord_scale in chord_scales:
                target = first_distance + chord_scale
                following_offset = int(np.searchsorted(anchor_distances, target, side="left"))
                if following_offset >= len(anchor_indices):
                    continue
                second = ordered[anchor_indices[following_offset]]
                chord = second.midpoint_m - first.midpoint_m
                chord_length = float(np.linalg.norm(chord))
                if chord_length <= anchor_step:
                    continue
                chord_tangent = chord / chord_length
                if np.dot(chord_tangent, first.tangent) < 0.0:
                    chord_tangent *= -1.0
                add_seed(
                    chord_tangent,
                    0.5 * (first.midpoint_m + second.midpoint_m),
                )
    return tuple(candidates.values())


def _select_line_family(candidates: tuple[_LineFit, ...]) -> tuple[_LineFit | None, bool]:
    if not candidates:
        return None, False
    scores = {index: candidate.score for index, candidate in enumerate(candidates)}
    winner, tied = _unique_maximum(scores)
    if winner is None:
        return None, bool(tied)
    return candidates[winner], False


def _route_secant_tangent(
    route: _DirectedRoute,
    cumulative: np.ndarray,
    total: float,
    midpoint_distance: float,
    window: float,
    fallback_tangent: np.ndarray,
) -> np.ndarray:
    if route.closed:
        before_distance = midpoint_distance - window
        after_distance = midpoint_distance + window
    else:
        before_distance = max(0.0, midpoint_distance - window)
        after_distance = min(total, midpoint_distance + window)
    displacement = _point_at_distance(
        route,
        cumulative,
        after_distance,
    ) - _point_at_distance(route, cumulative, before_distance)
    displacement_length = float(np.linalg.norm(displacement))
    if displacement_length <= 0.0:
        return fallback_tangent
    candidate = displacement / displacement_length
    if np.dot(candidate, fallback_tangent) < 0.0:
        candidate *= -1.0
    return candidate


def _route_line_tangents(
    route: _DirectedRoute,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> dict[tuple[int, int], np.ndarray]:
    result: dict[tuple[int, int], np.ndarray] = {}
    short_window = min(config.corner_scales_m)
    long_window = max(config.corner_scales_m)
    cumulative = _route_cumulative(route)
    total = float(cumulative[-1])
    rasterized = all(
        interval.length_m <= evidence.cell_size_m * (1.0 + 128.0 * np.finfo(np.float64).eps)
        for interval in route.intervals
    )
    for index, interval in enumerate(route.intervals):
        if not rasterized:
            result[interval.key] = interval.tangent
            continue
        midpoint_distance = 0.5 * float(cumulative[index] + cumulative[index + 1])
        tangent = _route_secant_tangent(
            route,
            cumulative,
            total,
            midpoint_distance,
            short_window,
            interval.tangent,
        )
        if _undirected_angle_error(tangent, interval.tangent) <= math.sqrt(
            np.finfo(np.float64).eps
        ):
            long_tangent = _route_secant_tangent(
                route,
                cumulative,
                total,
                midpoint_distance,
                long_window,
                interval.tangent,
            )
            if _undirected_angle_error(tangent, long_tangent) <= config.line_angle_tolerance_rad:
                tangent = long_tangent
        result[interval.key] = tangent
    return result


def _line_members(
    graph: BoundaryGraph,
    components: _PhaseComponents,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> tuple[_LineMember, ...]:
    smoothed_tangent_by_key: dict[tuple[int, int], np.ndarray] = {}
    for route in _assemble_routes(graph, confirmed_only=True):
        smoothed_tangent_by_key.update(_route_line_tangents(route, evidence, config))

    members: list[_LineMember] = []
    for arc_index, arc in enumerate(graph.arcs):
        if arc.status != _CONFIRMED:
            continue
        for interval in _arc_intervals(graph, arc_index):
            side = _interval_side_evidence(
                interval,
                components,
                evidence,
                config,
                graph.threshold,
            )
            if side.separates_body_exterior and side.direct_straddle:
                members.append(
                    _LineMember(
                        interval=interval,
                        midpoint_m=0.5 * (interval.first_m + interval.second_m),
                        tangent=smoothed_tangent_by_key.get(interval.key, interval.tangent),
                        side=side,
                    )
                )
    return tuple(members)


def _public_main_edge(fit: _LineFit) -> MainEdgeFamily:
    return MainEdgeFamily(
        point_x_m=float(fit.point_m[0]),
        point_y_m=float(fit.point_m[1]),
        tangent_x=float(fit.tangent[0]),
        tangent_y=float(fit.tangent[1]),
        confirmed_length_m=fit.confirmed_length_m,
        arc_indices=tuple(sorted({member.interval.arc_index for member in fit.members})),
    )


def _points_for_intervals(intervals: tuple[_Interval, ...]) -> np.ndarray:
    return np.vstack((intervals[0].first_m, *(interval.second_m for interval in intervals)))


def _corner_indices_on_points(
    points: np.ndarray,
    corners: tuple[BoundaryCorner, ...],
    cell_size_m: float,
    allowed_arc_indices: frozenset[int],
) -> tuple[int, ...]:
    indices: set[int] = set()
    for corner in corners:
        if corner.arc_index not in allowed_arc_indices:
            continue
        corner_point = np.array((corner.position.x, corner.position.y), dtype=np.float64)
        distances = np.linalg.norm(points - corner_point, axis=1)
        indices.update(int(index) for index in np.flatnonzero(distances <= cell_size_m))
    return tuple(sorted(indices))


def _section_fraction(intervals: tuple[_Interval, ...]) -> float:
    total = float(math.fsum(interval.length_m for interval in intervals))
    if total <= 0.0:
        return 0.0
    weighted = math.fsum(
        interval.length_m * 0.5 * (interval.direct_fraction[0] + interval.direct_fraction[1])
        for interval in intervals
    )
    return float(weighted / total)


def _geometric_turn_indices(
    intervals: tuple[_Interval, ...],
    minimum_turn_rad: float,
) -> tuple[int, ...]:
    indices: list[int] = []
    for index in range(1, len(intervals)):
        incoming = intervals[index - 1].tangent
        outgoing = intervals[index].tangent
        turn = math.atan2(
            float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0]),
            float(np.dot(incoming, outgoing)),
        )
        if abs(turn) >= minimum_turn_rad:
            indices.append(index)
    return tuple(indices)


def _tooth_from_run(
    intervals: tuple[_Interval, ...],
    fit: _LineFit,
    corners: tuple[BoundaryCorner, ...],
    side_by_key: dict[tuple[int, int], _SideEvidence],
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
    allowed_arc_indices: frozenset[int],
) -> tuple[
    BoundaryTooth | None,
    Literal["resolved_non_tooth", "ambiguous"],
    tuple[BoundaryEvidenceGap, ...],
]:
    points = _points_for_intervals(intervals)
    outward = -fit.normal
    outward_distance = (points - fit.point_m) @ outward
    maximum_height = float(np.max(outward_distance))
    if maximum_height <= evidence.cell_size_m:
        return None, "resolved_non_tooth", ()
    if np.min(outward_distance) < -config.line_offset_tolerance_m:
        return None, "resolved_non_tooth", ()
    corner_indices = _corner_indices_on_points(
        points,
        corners,
        evidence.cell_size_m + config.line_offset_tolerance_m,
        allowed_arc_indices,
    )
    if 0 not in corner_indices or len(points) - 1 not in corner_indices:
        return None, "ambiguous", ()
    # Published multi-scale corners collapse a rounded tip into one semantic corner.  Section
    # boundaries still use the first/last persistent local direction change of this already
    # finite, supported excursion so a curved tip retains two independently auditable flanks.
    internal = _geometric_turn_indices(intervals, config.minimum_corner_turn_rad)
    if len(internal) < 2:
        return None, "ambiguous", ()
    first_outer = internal[0]
    last_outer = internal[-1]
    if first_outer >= last_outer:
        return None, "ambiguous", ()
    sections = (
        intervals[:first_outer],
        intervals[first_outer:last_outer],
        intervals[last_outer:],
    )
    if any(not section for section in sections):
        return None, "ambiguous", ()
    if any(interval.status != _CONFIRMED for section in sections for interval in section):
        return None, "ambiguous", ()
    indexed_intervals = tuple(enumerate(intervals))
    if any(
        index not in (0, len(intervals) - 1)
        and not side_by_key.get(
            interval.key,
            _SideEvidence(False, False, 0.0),
        ).separates_body_exterior
        for index, interval in indexed_intervals
    ):
        return None, "ambiguous", ()
    fractions = tuple(_section_fraction(section) for section in sections)
    if any(value < config.minimum_confirmed_fraction for value in fractions):
        return None, "ambiguous", ()
    missing_straddles = tuple(
        interval
        for interval in intervals
        if not side_by_key.get(
            interval.key,
            _SideEvidence(False, False, 0.0),
        ).direct_straddle
    )
    if missing_straddles:
        return (
            None,
            "ambiguous",
            tuple(
                BoundaryEvidenceGap(
                    position=StagePosition(
                        x=float(0.5 * (interval.first_m[0] + interval.second_m[0])),
                        y=float(0.5 * (interval.first_m[1] + interval.second_m[1])),
                    ),
                    arc_index=interval.arc_index,
                    point_index=interval.point_index,
                    kind="direct_straddle",
                    direct_fraction=float(
                        0.5 * (interval.direct_fraction[0] + interval.direct_fraction[1])
                    ),
                )
                for interval in missing_straddles
            ),
        )
    departure = points[0]
    returned = points[-1]
    width = abs(float(np.dot(returned - departure, fit.tangent)))
    return (
        BoundaryTooth(
            departure_root=StagePosition(x=float(departure[0]), y=float(departure[1])),
            return_root=StagePosition(x=float(returned[0]), y=float(returned[1])),
            departure_flank_points_m=points[: first_outer + 1],
            tip_points_m=points[first_outer : last_outer + 1],
            return_flank_points_m=points[last_outer:],
            width_m=width,
            height_m=maximum_height,
            confidence=min(fractions),
        ),
        "resolved_non_tooth",
        (),
    )


def _morphology(
    graph: BoundaryGraph,
    routes: tuple[_DirectedRoute, ...],
    fit: _LineFit,
    corners: tuple[BoundaryCorner, ...],
    side_by_key: dict[tuple[int, int], _SideEvidence],
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> tuple[
    tuple[BoundaryTooth, ...],
    tuple[int, ...],
    tuple[BoundaryEvidenceGap, ...],
]:
    teeth: list[BoundaryTooth] = []
    ambiguous: set[int] = set()
    gaps: dict[tuple[str, int, int], BoundaryEvidenceGap] = {}
    for route in routes:
        marks: list[bool] = []
        for interval in route.intervals:
            side = side_by_key.get(interval.key, _SideEvidence(False, False, 0.0))
            endpoint_offsets = (
                abs(float(np.dot(interval.first_m - fit.point_m, fit.normal))),
                abs(float(np.dot(interval.second_m - fit.point_m, fit.normal))),
            )
            marks.append(
                interval.status == _CONFIRMED
                and side.separates_body_exterior
                and side.direct_straddle
                and max(endpoint_offsets) <= config.line_offset_tolerance_m
            )
        if not any(marks):
            continue
        count = len(marks)
        runs: list[tuple[int, ...]] = []
        if route.closed:
            for left in range(count):
                if not marks[left] or marks[(left + 1) % count]:
                    continue
                run: list[int] = []
                index = (left + 1) % count
                while not marks[index] and len(run) < count:
                    run.append(index)
                    index = (index + 1) % count
                if run and marks[index]:
                    runs.append(tuple(run))
        else:
            index = 0
            while index < count:
                if marks[index]:
                    index += 1
                    continue
                start = index
                while index < count and not marks[index]:
                    index += 1
                if start > 0 and index < count and marks[start - 1] and marks[index]:
                    runs.append(tuple(range(start, index)))
                elif (start > 0 and marks[start - 1]) or (index < count and marks[index]):
                    ambiguous.update(
                        route.intervals[item].arc_index for item in range(start, index)
                    )
                    run_intervals = tuple(route.intervals[item] for item in range(start, index))
                    run_points = _points_for_intervals(run_intervals)
                    outward_distance = (run_points - fit.point_m) @ -fit.normal
                    if (
                        float(np.max(outward_distance)) > evidence.cell_size_m
                        and float(np.min(outward_distance)) >= -config.line_offset_tolerance_m
                    ):
                        open_at_start = start == 0
                        endpoint_vertex = route.start_vertex if open_at_start else route.end_vertex
                        if graph.vertices[endpoint_vertex].kind == "frontier":
                            boundary = run_intervals[0] if open_at_start else run_intervals[-1]
                            position = boundary.first_m if open_at_start else boundary.second_m
                            endpoint_fraction = (
                                boundary.direct_fraction[0]
                                if open_at_start
                                else boundary.direct_fraction[1]
                            )
                            gap = BoundaryEvidenceGap(
                                position=StagePosition(
                                    x=float(position[0]),
                                    y=float(position[1]),
                                ),
                                arc_index=boundary.arc_index,
                                point_index=(
                                    boundary.point_index
                                    if open_at_start
                                    else boundary.point_index + 1
                                ),
                                kind="open_excursion",
                                direct_fraction=float(endpoint_fraction),
                            )
                            gaps[(gap.kind, gap.arc_index, gap.point_index)] = gap
        for indices in runs:
            run_intervals = tuple(route.intervals[index] for index in indices)
            tooth, disposition, run_gaps = _tooth_from_run(
                run_intervals,
                fit,
                corners,
                side_by_key,
                evidence,
                config,
                frozenset(route.arc_indices),
            )
            for gap in run_gaps:
                gaps[(gap.kind, gap.arc_index, gap.point_index)] = gap
            if tooth is not None:
                teeth.append(tooth)
            elif disposition == "ambiguous":
                ambiguous.update(interval.arc_index for interval in run_intervals)

        for interval, marked in zip(route.intervals, marks, strict=True):
            if marked and (
                graph.vertices[graph.arcs[interval.arc_index].vertex_ids[0]].kind != _ORDINARY
                or graph.vertices[graph.arcs[interval.arc_index].vertex_ids[1]].kind != _ORDINARY
            ):
                ambiguous.add(interval.arc_index)
    teeth.sort(
        key=lambda tooth: float(
            np.dot(
                np.array(
                    (
                        0.5 * (float(tooth.departure_root.x) + float(tooth.return_root.x)),
                        0.5 * (float(tooth.departure_root.y) + float(tooth.return_root.y)),
                    )
                ),
                fit.tangent,
            )
        )
    )
    return (
        tuple(teeth),
        tuple(sorted(ambiguous)),
        tuple(gaps[key] for key in sorted(gaps)),
    )


def interpret_carrier_topology(
    graph: BoundaryGraph,
    evidence: SpatialMetalPosterior,
    config: CarrierTopologyConfig,
) -> CarrierBoundaryModel:
    """Interpret supported carrier morphology without a known geometry or angle input."""
    graph, evidence, config, _shape = _validate_inputs(graph, evidence, config)
    digest = _analysis_digest(graph, evidence, config)
    if evidence.posterior_mean is None or not graph.arcs:
        return CarrierBoundaryModel(
            main_edge=None,
            corners=(),
            teeth=(),
            ambiguous_arc_indices=(),
            analysis_digest=digest,
            complete=False,
        )

    components = _phase_components(evidence, graph.threshold)
    confirmed_routes = _assemble_routes(graph, confirmed_only=True)
    corners = _persistent_corners(confirmed_routes, evidence, config)
    members = _line_members(graph, components, evidence, config)
    candidates = _line_family_candidates(
        members,
        config,
        components,
        evidence,
    )
    fit, family_tied = _select_line_family(candidates)
    component_tied = bool(components.tied_body_labels or components.tied_exterior_labels)
    if fit is None or component_tied:
        has_confirmed = any(arc.status == _CONFIRMED for arc in graph.arcs)
        has_unresolved_topology = (
            not graph.complete
            or any(arc.status != _CONFIRMED for arc in graph.arcs)
            or any(vertex.kind != _ORDINARY for vertex in graph.vertices)
        )
        ambiguous = (
            tuple(range(len(graph.arcs)))
            if (
                family_tied
                or component_tied
                or (fit is None and has_confirmed and has_unresolved_topology)
            )
            else ()
        )
        return CarrierBoundaryModel(
            main_edge=None,
            corners=corners,
            teeth=(),
            ambiguous_arc_indices=ambiguous,
            analysis_digest=digest,
            complete=False,
        )

    side_by_key: dict[tuple[int, int], _SideEvidence] = {}
    for arc_index in range(len(graph.arcs)):
        for interval in _arc_intervals(graph, arc_index):
            side_by_key[interval.key] = _interval_side_evidence(
                interval,
                components,
                evidence,
                config,
                graph.threshold,
            )
    morphology_routes = _assemble_routes(graph, confirmed_only=False)
    teeth, ambiguous, evidence_gaps = _morphology(
        graph,
        morphology_routes,
        fit,
        corners,
        side_by_key,
        evidence,
        config,
    )
    return CarrierBoundaryModel(
        main_edge=_public_main_edge(fit),
        corners=corners,
        teeth=teeth,
        ambiguous_arc_indices=ambiguous,
        analysis_digest=digest,
        complete=not ambiguous,
        evidence_gaps=evidence_gaps,
    )


__all__ = [
    "BoundaryCorner",
    "BoundaryEvidenceGap",
    "BoundaryTooth",
    "CarrierBoundaryModel",
    "CarrierTopologyConfig",
    "MainEdgeFamily",
    "interpret_carrier_topology",
]
