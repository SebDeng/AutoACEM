"""Supported stage-space contours from a fixed-grid metal posterior.

The extractor is deliberately geometry-agnostic.  It preserves marching-squares topology,
direct-evidence support, and legal-domain truncation without consulting a carrier profile,
seating angle, motion policy, or user-selected starting position.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from autoacem.instrument.types import StagePosition

from .spatial_flood import SpatialMetalPosterior

VertexKind = Literal["ordinary", "corner", "frontier", "domain_truncated", "ambiguous"]
ArcStatus = Literal["confirmed", "hypothesized", "frontier", "domain_truncated"]

_VERTEX_KINDS = frozenset(("ordinary", "corner", "frontier", "domain_truncated", "ambiguous"))
_ARC_STATUSES = frozenset(("confirmed", "hypothesized", "frontier", "domain_truncated"))
_HEX_DIGITS = frozenset("0123456789abcdef")


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


@dataclass(frozen=True)
class BoundaryGraphConfig:
    """Thresholds controlling support labels, never contour geometry."""

    threshold: float = 0.5
    minimum_sampling_confidence: float = 0.05
    minimum_direct_fraction: float = 0.25

    def __post_init__(self) -> None:
        threshold = _finite_float(self.threshold, "threshold")
        minimum_sampling = _finite_float(
            self.minimum_sampling_confidence,
            "minimum_sampling_confidence",
        )
        minimum_direct = _finite_float(
            self.minimum_direct_fraction,
            "minimum_direct_fraction",
        )
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie strictly between zero and one")
        if not 0.0 <= minimum_sampling <= 1.0:
            raise ValueError("minimum_sampling_confidence must lie in [0, 1]")
        if not 0.0 <= minimum_direct <= 1.0:
            raise ValueError("minimum_direct_fraction must lie in [0, 1]")
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "minimum_sampling_confidence", minimum_sampling)
        object.__setattr__(self, "minimum_direct_fraction", minimum_direct)


@dataclass(frozen=True)
class BoundaryVertex:
    """One public endpoint or junction in stage coordinates."""

    position: StagePosition
    position_sigma_m: float
    kind: VertexKind
    evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.position, StagePosition):
            raise TypeError("position must be StagePosition")
        if self.position.x is None or self.position.y is None:
            raise ValueError("boundary vertex position requires x and y")
        if not math.isfinite(self.position.x) or not math.isfinite(self.position.y):
            raise ValueError("boundary vertex x and y must be finite")
        if any(
            value is not None
            for value in (
                self.position.z,
                self.position.alpha,
                self.position.beta,
            )
        ):
            raise ValueError("boundary vertex positions may set only x and y")
        sigma = _finite_float(self.position_sigma_m, "position_sigma_m")
        if sigma < 0.0:
            raise ValueError("position_sigma_m must be non-negative")
        if self.kind not in _VERTEX_KINDS:
            raise ValueError(f"unsupported boundary vertex kind: {self.kind!r}")
        if not isinstance(self.evidence_ids, tuple) or not all(
            isinstance(identifier, str) and identifier for identifier in self.evidence_ids
        ):
            raise ValueError("evidence_ids must be a tuple of non-empty strings")
        object.__setattr__(self, "position_sigma_m", sigma)


@dataclass(frozen=True)
class BoundaryArc:
    """A directed contour chain whose metal side is locally on the left."""

    vertex_ids: tuple[int, ...]
    points_m: np.ndarray
    tangents: np.ndarray
    vacuum_to_metal_normals: np.ndarray
    support: np.ndarray
    direct_fraction: np.ndarray
    status: ArcStatus

    def __post_init__(self) -> None:
        if (
            not isinstance(self.vertex_ids, tuple)
            or len(self.vertex_ids) != 2
            or any(
                isinstance(identifier, bool)
                or not isinstance(identifier, (int, np.integer))
                or int(identifier) < 0
                for identifier in self.vertex_ids
            )
        ):
            raise ValueError("vertex_ids must contain two non-negative integer endpoints")
        vertex_ids = tuple(int(identifier) for identifier in self.vertex_ids)
        points = _float_array(self.points_m, "points_m")
        tangents = _float_array(self.tangents, "tangents")
        normals = _float_array(
            self.vacuum_to_metal_normals,
            "vacuum_to_metal_normals",
        )
        support = _float_array(self.support, "support")
        direct_fraction = _float_array(self.direct_fraction, "direct_fraction")
        if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 2:
            raise ValueError("points_m must have shape (point_count, 2) with at least two points")
        if tangents.shape != points.shape:
            raise ValueError("tangents must match points_m")
        if normals.shape != points.shape:
            raise ValueError("vacuum_to_metal_normals must match points_m")
        if support.shape != (len(points),):
            raise ValueError("support must contain one value per contour point")
        if direct_fraction.shape != (len(points),):
            raise ValueError("direct_fraction must contain one value per contour point")
        if not all(
            np.isfinite(values).all()
            for values in (points, tangents, normals, support, direct_fraction)
        ):
            raise ValueError("boundary arc arrays must be finite")
        displacements = np.diff(points, axis=0)
        displacement_lengths = np.linalg.norm(displacements, axis=1)
        if np.any(displacement_lengths <= 0.0):
            raise ValueError("consecutive boundary points must be distinct")
        if not np.allclose(np.linalg.norm(tangents, axis=1), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("boundary tangents must be unit vectors")
        if not np.allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("vacuum-to-metal normals must be unit vectors")
        left_normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        if np.any(np.sum(left_normals * normals, axis=1) <= 0.0):
            raise ValueError("arc direction must keep the published metal normal on the left")
        traversal_left = np.column_stack((-displacements[:, 1], displacements[:, 0]))
        if np.any(np.sum(displacements * tangents[:-1], axis=1) <= 0.0) or np.any(
            np.sum(traversal_left * normals[:-1], axis=1) <= 0.0
        ):
            raise ValueError("arc tangents and metal side must agree with traversal")
        closed = np.array_equal(points[0], points[-1])
        if closed:
            if not all(
                (
                    np.array_equal(tangents[0], tangents[-1]),
                    np.array_equal(normals[0], normals[-1]),
                    support[0] == support[-1],
                    direct_fraction[0] == direct_fraction[-1],
                )
            ):
                raise ValueError("closed arc repeated seam fields must equal their first values")
        elif (
            np.dot(displacements[-1], tangents[-1]) <= 0.0
            or np.dot(traversal_left[-1], normals[-1]) <= 0.0
        ):
            raise ValueError("arc terminal fields must agree with the last traversal interval")
        if np.any(support < 0.0):
            raise ValueError("support must be non-negative")
        if np.any((direct_fraction < 0.0) | (direct_fraction > 1.0)):
            raise ValueError("direct_fraction must lie in [0, 1]")
        if self.status not in _ARC_STATUSES:
            raise ValueError(f"unsupported boundary arc status: {self.status!r}")
        object.__setattr__(self, "vertex_ids", vertex_ids)
        object.__setattr__(self, "points_m", _immutable_array(points))
        object.__setattr__(self, "tangents", _immutable_array(tangents))
        object.__setattr__(self, "vacuum_to_metal_normals", _immutable_array(normals))
        object.__setattr__(self, "support", _immutable_array(support))
        object.__setattr__(self, "direct_fraction", _immutable_array(direct_fraction))


@dataclass(frozen=True)
class BoundaryGraph:
    """An immutable support-labelled contour graph and its exact provenance."""

    vertices: tuple[BoundaryVertex, ...]
    arcs: tuple[BoundaryArc, ...]
    input_digest: str
    config_digest: str
    threshold: float
    complete: bool
    incomplete_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.vertices, tuple) or not all(
            isinstance(vertex, BoundaryVertex) for vertex in self.vertices
        ):
            raise TypeError("vertices must be a tuple of BoundaryVertex values")
        if not isinstance(self.arcs, tuple) or not all(
            isinstance(arc, BoundaryArc) for arc in self.arcs
        ):
            raise TypeError("arcs must be a tuple of BoundaryArc values")
        _validate_digest(self.input_digest, "input_digest")
        _validate_digest(self.config_digest, "config_digest")
        threshold = _finite_float(self.threshold, "threshold")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie strictly between zero and one")
        object.__setattr__(self, "threshold", threshold)
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be bool")
        if self.complete:
            if self.incomplete_reason is not None:
                raise ValueError("a complete boundary graph cannot have an incomplete reason")
        elif not isinstance(self.incomplete_reason, str) or not self.incomplete_reason:
            raise ValueError("an incomplete boundary graph requires a non-empty reason")

        for arc in self.arcs:
            first_id, last_id = arc.vertex_ids
            if first_id >= len(self.vertices) or last_id >= len(self.vertices):
                raise ValueError("arc vertex index is outside the public vertex tuple")
            first_position = self.vertices[first_id].position
            last_position = self.vertices[last_id].position
            expected_first = np.array((first_position.x, first_position.y), dtype=np.float64)
            expected_last = np.array((last_position.x, last_position.y), dtype=np.float64)
            if not np.allclose(arc.points_m[0], expected_first, rtol=1e-12, atol=1e-15):
                raise ValueError("arc first endpoint does not match its public vertex")
            if not np.allclose(arc.points_m[-1], expected_last, rtol=1e-12, atol=1e-15):
                raise ValueError("arc last endpoint does not match its public vertex")
            closed = np.array_equal(arc.points_m[0], arc.points_m[-1])
            if closed != (first_id == last_id):
                raise ValueError("closed arcs must repeat one canonical endpoint vertex")
            if closed:
                canonical_index = min(
                    range(len(arc.points_m) - 1),
                    key=lambda index: tuple(arc.points_m[index]),
                )
                if canonical_index != 0:
                    raise ValueError("a closed arc must begin at its canonical contour vertex")


EdgeKey = tuple[str, int, int]
ContourSource = Literal["direct", "flood"]


@dataclass(frozen=True)
class _CrossingSeed:
    key: EdgeKey
    grid_edge: EdgeKey
    point_m: tuple[float, float]
    first_index: tuple[int, int]
    second_index: tuple[int, int]
    fraction: float
    source: ContourSource


@dataclass(frozen=True)
class _RawSegment:
    first_edge: EdgeKey
    second_edge: EdgeKey
    cell_row: int
    cell_column: int
    source: ContourSource


@dataclass(frozen=True)
class _DirectedSegment:
    first: EdgeKey
    second: EdgeKey
    first_seed: _CrossingSeed
    second_seed: _CrossingSeed
    tangent: tuple[float, float]
    normal: tuple[float, float]
    source: ContourSource
    owner_cell: tuple[int, int]


@dataclass(frozen=True)
class _CrossingData:
    point_m: tuple[float, float]
    normal: tuple[float, float]
    support: float
    sampling_confidence: float
    direct_fraction: float
    directly_confirmed: bool


@dataclass(frozen=True)
class _ArcDraft:
    keys: tuple[EdgeKey, ...]
    status: ArcStatus
    source: ContourSource


def trace_boundary_graph(
    evidence: SpatialMetalPosterior,
    config: BoundaryGraphConfig = BoundaryGraphConfig(),  # noqa: B008
) -> BoundaryGraph:
    """Trace the posterior threshold into support-labelled directed stage-space arcs."""
    _validate_config(config)
    shape = _validate_evidence(evidence)
    config_digest = _config_digest(config)
    if evidence.posterior_mean is None:
        return BoundaryGraph(
            vertices=(),
            arcs=(),
            input_digest=evidence.input_digest,
            config_digest=config_digest,
            threshold=config.threshold,
            complete=False,
            incomplete_reason="levels_unresolved",
        )
    if shape[0] < 2 or shape[1] < 2:
        return BoundaryGraph(
            vertices=(),
            arcs=(),
            input_digest=evidence.input_digest,
            config_digest=config_digest,
            threshold=config.threshold,
            complete=True,
            incomplete_reason=None,
        )

    seeds, segments, unconsumed_direct = _hybrid_marching_segments(
        evidence,
        config.threshold,
    )
    if not segments and not seeds:
        return BoundaryGraph(
            vertices=(),
            arcs=(),
            input_digest=evidence.input_digest,
            config_digest=config_digest,
            threshold=config.threshold,
            complete=True,
            incomplete_reason=None,
        )

    adjacency = _segment_adjacency(segments)
    for key in seeds:
        adjacency.setdefault(key, [])
    incoming, outgoing = _directed_adjacency(segments)
    for key in seeds:
        incoming.setdefault(key, [])
        outgoing.setdefault(key, [])
    chains = _join_directed_chains(segments, incoming, outgoing)
    flood_gradient_x, flood_gradient_y = _posterior_gradient(evidence)
    direct_gradient_x, direct_gradient_y = _direct_probability_gradient(evidence)
    crossing_data = {
        key: _crossing_data(
            seed,
            evidence,
            config,
            flood_gradient_x,
            flood_gradient_y,
            direct_gradient_x,
            direct_gradient_y,
        )
        for key, seed in seeds.items()
    }
    incidence_data: dict[
        tuple[EdgeKey, EdgeKey],
        tuple[_CrossingData, _CrossingData],
    ] = {}
    for segment in segments:
        incidence_data[(segment.first, segment.second)] = tuple(
            _crossing_data(
                seed,
                evidence,
                config,
                flood_gradient_x,
                flood_gradient_y,
                direct_gradient_x,
                direct_gradient_y,
                point_m=crossing_data[key].point_m,
            )
            for seed, key in (
                (segment.first_seed, segment.first),
                (segment.second_seed, segment.second),
            )
        )
    domain_truncated = {
        key
        for key, incident in adjacency.items()
        if len(incident) == 1 and _near_legal_domain_boundary(key, evidence.domain_mask)
    }
    source_frontiers = {
        key
        for key, incident in adjacency.items()
        if (
            len({segments[index].source for index in incident}) > 1
            or (
                seeds[key].source == "direct"
                and any(segments[index].source == "flood" for index in incident)
            )
        )
    }
    open_frontiers = {
        key for key, incident in adjacency.items() if len(incident) == 0
    } | (
        {key for key, incident in adjacency.items() if len(incident) == 1}
        - domain_truncated
    )
    open_frontiers.update(source_frontiers)
    open_frontiers.update(seed.key for seed in unconsumed_direct.values())

    directed_ambiguous = _directed_ambiguous_keys(adjacency, incoming, outgoing)
    directed_chains = [
        _canonicalize_closed_chain(chain, crossing_data) for chain in chains
    ]
    segment_lookup = {(segment.first, segment.second): segment for segment in segments}
    drafts: list[_ArcDraft] = []
    for chain in directed_chains:
        drafts.extend(
            _split_chain(
                chain,
                segment_lookup,
                incidence_data,
                domain_truncated,
                open_frontiers,
                config,
            )
        )
    drafts.sort(key=lambda draft: _draft_sort_key(draft, crossing_data))

    endpoint_keys = sorted(
        {
            *(key for draft in drafts for key in (draft.keys[0], draft.keys[-1])),
            *open_frontiers,
        },
        key=lambda key: (*crossing_data[key].point_m, key),
    )
    vertex_ids = {key: index for index, key in enumerate(endpoint_keys)}
    incident_statuses: dict[EdgeKey, set[ArcStatus]] = {key: set() for key in endpoint_keys}
    for draft in drafts:
        incident_statuses[draft.keys[0]].add(draft.status)
        incident_statuses[draft.keys[-1]].add(draft.status)

    vertices = tuple(
        _public_vertex(
            key,
            crossing_data[key],
            evidence.cell_size_m,
            adjacency,
            domain_truncated,
            open_frontiers,
            directed_ambiguous,
            incident_statuses[key],
        )
        for key in endpoint_keys
    )
    arcs = tuple(
        _public_arc(
            draft,
            crossing_data,
            vertex_ids,
            segment_lookup,
            incidence_data,
        )
        for draft in drafts
    )
    complete, incomplete_reason = _completion(vertices, arcs)
    return BoundaryGraph(
        vertices=vertices,
        arcs=arcs,
        input_digest=evidence.input_digest,
        config_digest=config_digest,
        threshold=config.threshold,
        complete=complete,
        incomplete_reason=incomplete_reason,
    )


def _hybrid_marching_segments(
    evidence: SpatialMetalPosterior,
    threshold: float,
) -> tuple[
    dict[EdgeKey, _CrossingSeed],
    list[_DirectedSegment],
    dict[EdgeKey, _CrossingSeed],
]:
    posterior = evidence.posterior_mean
    if posterior is None:
        return {}, [], {}
    direct_probability = evidence.direct_metal_probability
    direct_valid = np.zeros(evidence.domain_mask.shape, dtype=bool)
    if direct_probability is not None:
        direct_valid = (
            evidence.domain_mask
            & np.isfinite(direct_probability)
            & (evidence.direct_coverage > 0.0)
        )
    direct_owned_cells = _fully_valid_cells(direct_valid)

    flood_edges, flood_segments = _marching_segments_from_grid(
        posterior,
        np.isfinite(posterior) & evidence.domain_mask,
        evidence,
        threshold,
        "flood",
        allowed_cells=~direct_owned_cells,
    )
    direct_edges: dict[EdgeKey, _CrossingSeed] = {}
    direct_segments: list[_RawSegment] = []
    accounted_direct_edges: set[EdgeKey] = set()
    if direct_probability is not None:
        direct_edges = _edge_crossing_seeds(
            direct_probability,
            direct_valid,
            evidence,
            threshold,
            "direct",
        )
        _, direct_segments = _marching_segments_from_grid(
            direct_probability,
            direct_valid,
            evidence,
            threshold,
            "direct",
            allowed_cells=direct_owned_cells,
            accounted_edges=accounted_direct_edges,
        )

    # A direct bracket owns its exact grid edge.  A neighbouring flood segment may continue
    # from that edge, but it must use the observed sub-cell crossing rather than a displaced
    # flooded one.  Entire direct-owned cells have already suppressed their flood segments.
    edge_seeds = dict(flood_edges)
    edge_seeds.update(direct_edges)
    seeds: dict[EdgeKey, _CrossingSeed] = {}
    for grid_edge in sorted(edge_seeds):
        seed = edge_seeds[grid_edge]
        existing = seeds.get(seed.key)
        if existing is None or _seed_precedence(seed) < _seed_precedence(existing):
            seeds[seed.key] = seed

    values_by_source = {
        "direct": direct_probability,
        "flood": posterior,
    }
    segments: list[_DirectedSegment] = []
    seen_segments: set[frozenset[EdgeKey]] = set()
    for raw_segment in (*direct_segments, *flood_segments):
        first_geometry_seed = edge_seeds[raw_segment.first_edge]
        second_geometry_seed = edge_seeds[raw_segment.second_edge]
        if first_geometry_seed.key == second_geometry_seed.key:
            continue
        identity = frozenset((first_geometry_seed.key, second_geometry_seed.key))
        if identity in seen_segments:
            continue
        values = values_by_source[raw_segment.source]
        if values is None:
            continue
        source_edges = direct_edges if raw_segment.source == "direct" else flood_edges
        segment = _direct_cell_segment(
            raw_segment,
            first_geometry_seed,
            second_geometry_seed,
            source_edges[raw_segment.first_edge],
            source_edges[raw_segment.second_edge],
            values,
            evidence,
            threshold,
        )
        seen_segments.add(identity)
        segments.append(segment)
    segments.sort(
        key=lambda segment: (
            0 if segment.source == "direct" else 1,
            segment.owner_cell,
            segment.first,
            segment.second,
        )
    )
    unconsumed_direct = {
        grid_edge: seed
        for grid_edge, seed in direct_edges.items()
        if grid_edge not in accounted_direct_edges
    }
    return seeds, segments, unconsumed_direct


def _seed_precedence(seed: _CrossingSeed) -> tuple[object, ...]:
    return (
        0 if seed.source == "direct" else 1,
        seed.grid_edge,
        seed.first_index,
        seed.second_index,
    )


def _marching_segments_from_grid(
    values: np.ndarray,
    valid: np.ndarray,
    evidence: SpatialMetalPosterior,
    threshold: float,
    source: ContourSource,
    *,
    allowed_cells: np.ndarray,
    accounted_edges: set[EdgeKey] | None = None,
) -> tuple[dict[EdgeKey, _CrossingSeed], list[_RawSegment]]:
    valid_cells = _fully_valid_cells(valid) & allowed_cells
    high = values >= threshold
    cases = (
        high[:-1, :-1].astype(np.uint8)
        | (high[:-1, 1:].astype(np.uint8) << 1)
        | (high[1:, 1:].astype(np.uint8) << 2)
        | (high[1:, :-1].astype(np.uint8) << 3)
    )
    active = np.argwhere(valid_cells & (cases != 0) & (cases != 15))
    seeds: dict[EdgeKey, _CrossingSeed] = {}
    segments: list[_RawSegment] = []
    seen_segments: set[frozenset[EdgeKey]] = set()
    for row_value, column_value in active:
        row = int(row_value)
        column = int(column_value)
        case = int(cases[row, column])
        corner_indices = (
            (row, column),
            (row, column + 1),
            (row + 1, column + 1),
            (row + 1, column),
        )
        shifted = tuple(
            float(values[index] - threshold) for index in corner_indices
        )
        edge_indices = (
            (corner_indices[0], corner_indices[1], ("h", row, column)),
            (corner_indices[1], corner_indices[2], ("v", row, column + 1)),
            (corner_indices[2], corner_indices[3], ("h", row + 1, column)),
            (corner_indices[3], corner_indices[0], ("v", row, column)),
        )
        crossings: dict[int, EdgeKey] = {}
        for edge_index, (first, second, edge_key) in enumerate(edge_indices):
            first_high = bool(high[first])
            second_high = bool(high[second])
            if first_high == second_high:
                continue
            seed = _make_crossing_seed(
                edge_key,
                first,
                second,
                float(values[first]),
                float(values[second]),
                threshold,
                evidence,
                source,
            )
            crossings[edge_index] = edge_key
            existing = seeds.get(edge_key)
            if existing is None or (
                seed.first_index,
                seed.second_index,
            ) < (existing.first_index, existing.second_index):
                seeds[edge_key] = seed

        if case in (5, 10):
            if len(crossings) != 4:
                continue
            positive_saddle = _positive_bilinear_saddle(shifted)
            if case == 5:
                pairs = ((0, 1), (2, 3)) if positive_saddle else ((0, 3), (1, 2))
            else:
                pairs = ((0, 3), (1, 2)) if positive_saddle else ((0, 1), (2, 3))
        else:
            ordered_edges = tuple(sorted(crossings))
            if len(ordered_edges) != 2:
                continue
            pairs = ((ordered_edges[0], ordered_edges[1]),)

        for first_edge, second_edge in pairs:
            first_grid_edge = crossings[first_edge]
            second_grid_edge = crossings[second_edge]
            if accounted_edges is not None:
                accounted_edges.update((first_grid_edge, second_grid_edge))
            if seeds[first_grid_edge].key == seeds[second_grid_edge].key:
                continue
            identity = frozenset((first_grid_edge, second_grid_edge))
            if identity not in seen_segments:
                seen_segments.add(identity)
                segments.append(
                    _RawSegment(
                        first_edge=first_grid_edge,
                        second_edge=second_grid_edge,
                        cell_row=row,
                        cell_column=column,
                        source=source,
                    )
                )
    return seeds, segments


def _fully_valid_cells(valid: np.ndarray) -> np.ndarray:
    return (
        valid[:-1, :-1]
        & valid[:-1, 1:]
        & valid[1:, 1:]
        & valid[1:, :-1]
    )


def _edge_crossing_seeds(
    values: np.ndarray,
    valid: np.ndarray,
    evidence: SpatialMetalPosterior,
    threshold: float,
    source: ContourSource,
) -> dict[EdgeKey, _CrossingSeed]:
    high = values >= threshold
    seeds: dict[EdgeKey, _CrossingSeed] = {}
    horizontal = np.argwhere(
        valid[:, :-1] & valid[:, 1:] & (high[:, :-1] != high[:, 1:])
    )
    for row_value, column_value in horizontal:
        row = int(row_value)
        column = int(column_value)
        first = (row, column)
        second = (row, column + 1)
        edge_key = ("h", row, column)
        seeds[edge_key] = _make_crossing_seed(
            edge_key,
            first,
            second,
            float(values[first]),
            float(values[second]),
            threshold,
            evidence,
            source,
        )
    vertical = np.argwhere(
        valid[:-1, :] & valid[1:, :] & (high[:-1, :] != high[1:, :])
    )
    for row_value, column_value in vertical:
        row = int(row_value)
        column = int(column_value)
        first = (row, column)
        second = (row + 1, column)
        edge_key = ("v", row, column)
        seeds[edge_key] = _make_crossing_seed(
            edge_key,
            first,
            second,
            float(values[first]),
            float(values[second]),
            threshold,
            evidence,
            source,
        )
    return seeds


def _make_crossing_seed(
    edge_key: EdgeKey,
    first_index: tuple[int, int],
    second_index: tuple[int, int],
    first_value: float,
    second_value: float,
    threshold: float,
    evidence: SpatialMetalPosterior,
    source: ContourSource,
) -> _CrossingSeed:
    denominator = second_value - first_value
    if denominator == 0.0:
        fraction = 0.5
    else:
        fraction = float(np.clip((threshold - first_value) / denominator, 0.0, 1.0))
    endpoint_tolerance = 32.0 * np.finfo(np.float64).eps
    if fraction <= endpoint_tolerance:
        fraction = 0.0
    elif fraction >= 1.0 - endpoint_tolerance:
        fraction = 1.0
    if fraction == 0.0:
        key = ("p", first_index[0], first_index[1])
    elif fraction == 1.0:
        key = ("p", second_index[0], second_index[1])
    else:
        key = edge_key
    first_point = _grid_position(first_index, evidence)
    second_point = _grid_position(second_index, evidence)
    point = (
        (1.0 - fraction) * first_point[0] + fraction * second_point[0],
        (1.0 - fraction) * first_point[1] + fraction * second_point[1],
    )
    return _CrossingSeed(
        key=key,
        grid_edge=edge_key,
        point_m=(float(point[0]), float(point[1])),
        first_index=first_index,
        second_index=second_index,
        fraction=fraction,
        source=source,
    )


def _positive_bilinear_saddle(shifted: tuple[float, float, float, float]) -> bool:
    lower_left, lower_right, upper_right, upper_left = shifted
    denominator = lower_left - lower_right + upper_right - upper_left
    determinant = lower_left * upper_right - lower_right * upper_left
    if denominator == 0.0:
        return True
    saddle_value = determinant / denominator
    # At the exact saddle the contour is non-unique.  Connecting the positive phase is a
    # deterministic, polarity-explicit simulation-of-simplicity convention.
    return saddle_value >= 0.0


def _direct_cell_segment(
    raw: _RawSegment,
    first_geometry_seed: _CrossingSeed,
    second_geometry_seed: _CrossingSeed,
    first_incidence_seed: _CrossingSeed,
    second_incidence_seed: _CrossingSeed,
    values: np.ndarray,
    evidence: SpatialMetalPosterior,
    threshold: float,
) -> _DirectedSegment:
    first_point = np.asarray(first_geometry_seed.point_m, dtype=np.float64)
    second_point = np.asarray(second_geometry_seed.point_m, dtype=np.float64)
    midpoint = 0.5 * (first_point + second_point)
    lower_left = np.asarray(
        _grid_position((raw.cell_row, raw.cell_column), evidence),
        dtype=np.float64,
    )
    local_x, local_y = (midpoint - lower_left) / evidence.cell_size_m
    lower_left_value = float(values[raw.cell_row, raw.cell_column])
    lower_right_value = float(values[raw.cell_row, raw.cell_column + 1])
    upper_right_value = float(values[raw.cell_row + 1, raw.cell_column + 1])
    upper_left_value = float(values[raw.cell_row + 1, raw.cell_column])
    gradient = np.array(
        (
            (1.0 - local_y) * (lower_right_value - lower_left_value)
            + local_y * (upper_right_value - upper_left_value),
            (1.0 - local_x) * (upper_left_value - lower_left_value)
            + local_x * (upper_right_value - lower_right_value),
        ),
        dtype=np.float64,
    )
    if np.linalg.norm(gradient) <= 1e-15:
        corners = np.array(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
        corner_values = np.array(
            (
                lower_left_value,
                lower_right_value,
                upper_right_value,
                upper_left_value,
            )
        )
        high = corner_values >= threshold
        gradient = np.mean(corners[high], axis=0) - np.mean(corners[~high], axis=0)
    normal_length = float(np.linalg.norm(gradient))
    if normal_length <= 0.0 or not math.isfinite(normal_length):
        raise ValueError("marching segment has no finite metal-side direction")
    normal = gradient / normal_length
    displacement = second_point - first_point
    tangent_length = float(np.linalg.norm(displacement))
    if tangent_length <= 0.0 or not math.isfinite(tangent_length):
        raise ValueError("marching segment endpoints must be distinct")
    tangent = displacement / tangent_length
    left_normal = np.array((-tangent[1], tangent[0]))
    if np.dot(left_normal, normal) < 0.0:
        first_geometry_seed, second_geometry_seed = (
            second_geometry_seed,
            first_geometry_seed,
        )
        first_incidence_seed, second_incidence_seed = (
            second_incidence_seed,
            first_incidence_seed,
        )
        tangent *= -1.0
        left_normal *= -1.0
    if np.dot(left_normal, normal) <= 0.0:
        normal = left_normal
    return _DirectedSegment(
        first=first_geometry_seed.key,
        second=second_geometry_seed.key,
        first_seed=first_incidence_seed,
        second_seed=second_incidence_seed,
        tangent=(float(tangent[0]), float(tangent[1])),
        normal=(float(normal[0]), float(normal[1])),
        source=raw.source,
        owner_cell=(raw.cell_row, raw.cell_column),
    )


def _segment_adjacency(
    segments: list[_DirectedSegment],
) -> dict[EdgeKey, list[int]]:
    adjacency: dict[EdgeKey, list[int]] = {}
    for index, segment in enumerate(segments):
        adjacency.setdefault(segment.first, []).append(index)
        adjacency.setdefault(segment.second, []).append(index)
    for incident in adjacency.values():
        incident.sort()
    return adjacency


def _directed_adjacency(
    segments: list[_DirectedSegment],
) -> tuple[dict[EdgeKey, list[int]], dict[EdgeKey, list[int]]]:
    incoming: dict[EdgeKey, list[int]] = {}
    outgoing: dict[EdgeKey, list[int]] = {}
    for index, segment in enumerate(segments):
        incoming.setdefault(segment.second, []).append(index)
        incoming.setdefault(segment.first, [])
        outgoing.setdefault(segment.first, []).append(index)
        outgoing.setdefault(segment.second, [])
    for incident in (*incoming.values(), *outgoing.values()):
        incident.sort()
    return incoming, outgoing


def _directed_ambiguous_keys(
    adjacency: dict[EdgeKey, list[int]],
    incoming: dict[EdgeKey, list[int]],
    outgoing: dict[EdgeKey, list[int]],
) -> set[EdgeKey]:
    ambiguous: set[EdgeKey] = set()
    for key, incident in adjacency.items():
        degree = len(incident)
        directional_degree = (len(incoming[key]), len(outgoing[key]))
        if degree == 0:
            continue
        if degree == 1 and directional_degree in ((0, 1), (1, 0)):
            continue
        if degree == 2 and directional_degree == (1, 1):
            continue
        ambiguous.add(key)
    return ambiguous


def _join_directed_chains(
    segments: list[_DirectedSegment],
    incoming: dict[EdgeKey, list[int]],
    outgoing: dict[EdgeKey, list[int]],
) -> list[tuple[EdgeKey, ...]]:
    used: set[int] = set()
    chains: list[tuple[EdgeKey, ...]] = []
    starts = sorted(
        key
        for key in outgoing
        if len(incoming[key]) != 1 or len(outgoing[key]) != 1
    )
    for start in starts:
        for segment_index in outgoing[start]:
            if segment_index in used:
                continue
            chains.append(
                _walk_directed_chain(
                    start,
                    segment_index,
                    segments,
                    incoming,
                    outgoing,
                    used,
                )
            )
    while len(used) < len(segments):
        remaining = [index for index in range(len(segments)) if index not in used]
        segment_index = min(
            remaining,
            key=lambda index: (segments[index].first, segments[index].second),
        )
        start = segments[segment_index].first
        chains.append(
            _walk_directed_chain(
                start,
                segment_index,
                segments,
                incoming,
                outgoing,
                used,
            )
        )
    return chains


def _walk_directed_chain(
    start: EdgeKey,
    first_segment: int,
    segments: list[_DirectedSegment],
    incoming: dict[EdgeKey, list[int]],
    outgoing: dict[EdgeKey, list[int]],
    used: set[int],
) -> tuple[EdgeKey, ...]:
    chain = [start]
    segment_index = first_segment
    while segment_index not in used:
        used.add(segment_index)
        segment = segments[segment_index]
        next_key = segment.second
        chain.append(next_key)
        if next_key == start:
            break
        if len(incoming[next_key]) != 1 or len(outgoing[next_key]) != 1:
            break
        next_segment = outgoing[next_key][0]
        if next_segment in used:
            break
        segment_index = next_segment
    return tuple(chain)


def _posterior_gradient(evidence: SpatialMetalPosterior) -> tuple[np.ndarray, np.ndarray]:
    posterior = evidence.posterior_mean
    if posterior is None:
        shape = evidence.domain_mask.shape
        return np.zeros(shape), np.zeros(shape)
    valid = evidence.domain_mask & np.isfinite(posterior)
    gradient_x = _finite_axis_gradient(posterior, valid, axis=1, spacing=evidence.cell_size_m)
    gradient_y = _finite_axis_gradient(posterior, valid, axis=0, spacing=evidence.cell_size_m)
    return gradient_x, gradient_y


def _direct_probability_gradient(
    evidence: SpatialMetalPosterior,
) -> tuple[np.ndarray, np.ndarray]:
    direct_probability = evidence.direct_metal_probability
    if direct_probability is None:
        shape = evidence.domain_mask.shape
        return np.zeros(shape), np.zeros(shape)
    valid = (
        evidence.domain_mask
        & np.isfinite(direct_probability)
        & (evidence.direct_coverage > 0.0)
    )
    gradient_x = _finite_axis_gradient(
        direct_probability,
        valid,
        axis=1,
        spacing=evidence.cell_size_m,
    )
    gradient_y = _finite_axis_gradient(
        direct_probability,
        valid,
        axis=0,
        spacing=evidence.cell_size_m,
    )
    return gradient_x, gradient_y


def _finite_axis_gradient(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    axis: int,
    spacing: float,
) -> np.ndarray:
    previous = np.roll(values, 1, axis=axis)
    following = np.roll(values, -1, axis=axis)
    previous_valid = np.roll(valid, 1, axis=axis)
    following_valid = np.roll(valid, -1, axis=axis)
    if axis == 0:
        previous_valid[0, :] = False
        following_valid[-1, :] = False
    else:
        previous_valid[:, 0] = False
        following_valid[:, -1] = False
    result = np.zeros(values.shape, dtype=np.float64)
    both = valid & previous_valid & following_valid
    result[both] = (following[both] - previous[both]) / (2.0 * spacing)
    forward = valid & ~previous_valid & following_valid
    result[forward] = (following[forward] - values[forward]) / spacing
    backward = valid & previous_valid & ~following_valid
    result[backward] = (values[backward] - previous[backward]) / spacing
    return result


def _crossing_data(
    seed: _CrossingSeed,
    evidence: SpatialMetalPosterior,
    config: BoundaryGraphConfig,
    flood_gradient_x: np.ndarray,
    flood_gradient_y: np.ndarray,
    direct_gradient_x: np.ndarray,
    direct_gradient_y: np.ndarray,
    *,
    point_m: tuple[float, float] | None = None,
) -> _CrossingData:
    if point_m is None:
        point_m = seed.point_m
    if seed.source == "direct":
        gradient_x = direct_gradient_x
        gradient_y = direct_gradient_y
    else:
        gradient_x = flood_gradient_x
        gradient_y = flood_gradient_y
    normal = _crossing_normal(seed, evidence, gradient_x, gradient_y)
    support = _seed_interpolate_at_point(
        evidence.flood_support,
        seed,
        point_m,
        evidence,
    )
    sampling = _seed_interpolate_at_point(
        evidence.sampling_confidence,
        seed,
        point_m,
        evidence,
    )
    if seed.source == "direct":
        direct_probability = evidence.direct_metal_probability
        if direct_probability is None:
            raise RuntimeError("direct contour seed requires direct probability")
        first_coverage = float(evidence.direct_coverage[seed.first_index])
        second_coverage = float(evidence.direct_coverage[seed.second_index])
        direct_fraction = float(
            min(np.clip(first_coverage, 0.0, 1.0), np.clip(second_coverage, 0.0, 1.0))
        )
        first_probability = float(direct_probability[seed.first_index])
        second_probability = float(direct_probability[seed.second_index])
        directly_confirmed = bool(
            sampling >= config.minimum_sampling_confidence
            and direct_fraction >= config.minimum_direct_fraction
            and min(first_probability, second_probability) < config.threshold
            and max(first_probability, second_probability) >= config.threshold
        )
    else:
        half_cell = 0.5 * evidence.cell_size_m
        x_m, y_m = point_m
        normal_x, normal_y = normal
        vacuum_point = (x_m - half_cell * normal_x, y_m - half_cell * normal_y)
        metal_point = (x_m + half_cell * normal_x, y_m + half_cell * normal_y)
        vacuum_coverage = _sample_grid(
            evidence.direct_coverage,
            vacuum_point,
            evidence,
            default=0.0,
        )
        metal_coverage = _sample_grid(
            evidence.direct_coverage,
            metal_point,
            evidence,
            default=0.0,
        )
        direct_fraction = float(
            min(
                np.clip(vacuum_coverage, 0.0, 1.0),
                np.clip(metal_coverage, 0.0, 1.0),
            )
        )
        directly_confirmed = False
        if evidence.direct_metal_probability is not None:
            vacuum_probability = _sample_grid(
                evidence.direct_metal_probability,
                vacuum_point,
                evidence,
                default=math.nan,
            )
            metal_probability = _sample_grid(
                evidence.direct_metal_probability,
                metal_point,
                evidence,
                default=math.nan,
            )
            directly_confirmed = bool(
                sampling >= config.minimum_sampling_confidence
                and direct_fraction >= config.minimum_direct_fraction
                and math.isfinite(vacuum_probability)
                and math.isfinite(metal_probability)
                and vacuum_probability < config.threshold
                and metal_probability > config.threshold
            )
    return _CrossingData(
        point_m=point_m,
        normal=normal,
        support=max(0.0, float(support)),
        sampling_confidence=float(np.clip(sampling, 0.0, 1.0)),
        direct_fraction=direct_fraction,
        directly_confirmed=directly_confirmed,
    )


def _crossing_normal(
    seed: _CrossingSeed,
    evidence: SpatialMetalPosterior,
    gradient_x: np.ndarray,
    gradient_y: np.ndarray,
) -> tuple[float, float]:
    candidate = np.array(
        (
            _seed_interpolate(gradient_x, seed),
            _seed_interpolate(gradient_y, seed),
        ),
        dtype=np.float64,
    )
    if not np.isfinite(candidate).all() or np.linalg.norm(candidate) <= 1e-15:
        candidate = _tensor_normal(seed, evidence)
    first_point = np.asarray(_grid_position(seed.first_index, evidence))
    second_point = np.asarray(_grid_position(seed.second_index, evidence))
    values = (
        evidence.direct_metal_probability
        if seed.source == "direct"
        else evidence.posterior_mean
    )
    if values is None:
        raise RuntimeError("resolved contour source required while tracing a crossing")
    value_difference = float(values[seed.second_index] - values[seed.first_index])
    edge_normal = value_difference * (second_point - first_point)
    if not np.isfinite(candidate).all() or np.linalg.norm(candidate) <= 1e-15:
        candidate = edge_normal
    norm = float(np.linalg.norm(candidate))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("a threshold crossing has no finite occupancy-gradient direction")
    candidate /= norm
    if np.dot(candidate, edge_normal) < 0.0:
        candidate *= -1.0
    return float(candidate[0]), float(candidate[1])


def _tensor_normal(seed: _CrossingSeed, evidence: SpatialMetalPosterior) -> np.ndarray:
    tensor_field = evidence.direct_orientation_tensor
    if tensor_field is None:
        return np.zeros(2, dtype=np.float64)
    tensor = np.empty((2, 2), dtype=np.float64)
    for first_axis in range(2):
        for second_axis in range(2):
            tensor[first_axis, second_axis] = _seed_interpolate(
                tensor_field[..., first_axis, second_axis],
                seed,
            )
    if not np.isfinite(tensor).all() or np.linalg.norm(tensor) <= 1e-15:
        return np.zeros(2, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (tensor + tensor.T))
    if eigenvalues[-1] <= 0.0:
        return np.zeros(2, dtype=np.float64)
    return eigenvectors[:, -1]


def _seed_interpolate(values: np.ndarray, seed: _CrossingSeed) -> float:
    first = float(values[seed.first_index])
    second = float(values[seed.second_index])
    return (1.0 - seed.fraction) * first + seed.fraction * second


def _seed_interpolate_at_point(
    values: np.ndarray,
    seed: _CrossingSeed,
    point_m: tuple[float, float],
    evidence: SpatialMetalPosterior,
) -> float:
    if point_m == seed.point_m:
        return _seed_interpolate(values, seed)
    first_point = np.asarray(_grid_position(seed.first_index, evidence), dtype=np.float64)
    second_point = np.asarray(_grid_position(seed.second_index, evidence), dtype=np.float64)
    displacement = second_point - first_point
    denominator = float(np.dot(displacement, displacement))
    point = np.asarray(point_m, dtype=np.float64)
    fraction = float(np.clip(np.dot(point - first_point, displacement) / denominator, 0.0, 1.0))
    first = float(values[seed.first_index])
    second = float(values[seed.second_index])
    return (1.0 - fraction) * first + fraction * second


def _sample_grid(
    values: np.ndarray,
    point_m: tuple[float, float],
    evidence: SpatialMetalPosterior,
    *,
    default: float,
) -> float:
    x_m, y_m = point_m
    column = (x_m - evidence.origin_x_m) / evidence.cell_size_m - 0.5
    row = (y_m - evidence.origin_y_m) / evidence.cell_size_m - 0.5
    lower_column = math.floor(column)
    lower_row = math.floor(row)
    column_fraction = column - lower_column
    row_fraction = row - lower_row
    weighted = 0.0
    total_weight = 0.0
    for row_offset, row_weight in ((0, 1.0 - row_fraction), (1, row_fraction)):
        for column_offset, column_weight in (
            (0, 1.0 - column_fraction),
            (1, column_fraction),
        ):
            weight = row_weight * column_weight
            if weight <= 1e-15:
                continue
            row_index = lower_row + row_offset
            column_index = lower_column + column_offset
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
            total_weight += weight
    if total_weight <= 0.0:
        return default
    return weighted / total_weight


def _canonicalize_closed_chain(
    chain: tuple[EdgeKey, ...],
    data: dict[EdgeKey, _CrossingData],
) -> tuple[EdgeKey, ...]:
    if chain[0] == chain[-1]:
        unique = list(chain[:-1])
        canonical = min(
            range(len(unique)),
            key=lambda index: (*data[unique[index]].point_m, unique[index]),
        )
        unique = unique[canonical:] + unique[:canonical]
        chain = (*unique, unique[0])
    return chain


def _split_chain(
    chain: tuple[EdgeKey, ...],
    segments: dict[tuple[EdgeKey, EdgeKey], _DirectedSegment],
    incidence_data: dict[
        tuple[EdgeKey, EdgeKey],
        tuple[_CrossingData, _CrossingData],
    ],
    domain_truncated: set[EdgeKey],
    split_frontiers: set[EdgeKey],
    config: BoundaryGraphConfig,
) -> list[_ArcDraft]:
    closed = chain[0] == chain[-1]
    interval_segments = [
        segments[(chain[index], chain[index + 1])]
        for index in range(len(chain) - 1)
    ]
    labels = [
        (
            _interval_status(
                segment,
                incidence_data[(segment.first, segment.second)],
                config,
            ),
            segment.source,
        )
        for segment in interval_segments
    ]
    if not closed:
        if chain[0] in domain_truncated:
            labels[0] = ("domain_truncated", labels[0][1])
        if chain[-1] in domain_truncated:
            labels[-1] = ("domain_truncated", labels[-1][1])
    else:
        boundaries = [
            index
            for index, label in enumerate(labels)
            if label != labels[index - 1] or chain[index] in split_frontiers
        ]
        if len(boundaries) >= 2:
            start = boundaries[0]
        else:
            start = None
    if closed and start is not None:
        unique = list(chain[:-1])
        unique = unique[start:] + unique[:start]
        labels = labels[start:] + labels[:start]
        chain = (*unique, unique[0])

    if closed and len(set(labels)) == 1 and not any(
        chain[index] in split_frontiers for index in range(1, len(chain) - 1)
    ):
        status, source = labels[0]
        return [_ArcDraft(keys=chain, status=status, source=source)]
    drafts: list[_ArcDraft] = []
    start_index = 0
    for index in range(1, len(labels) + 1):
        if (
            index == len(labels)
            or labels[index] != labels[start_index]
            or chain[index] in split_frontiers
        ):
            status, source = labels[start_index]
            drafts.append(
                _ArcDraft(
                    keys=tuple(chain[start_index : index + 1]),
                    status=status,
                    source=source,
                )
            )
            start_index = index
    return drafts


def _interval_status(
    segment: _DirectedSegment,
    data: tuple[_CrossingData, _CrossingData],
    config: BoundaryGraphConfig,
) -> ArcStatus:
    first, second = data
    if segment.source == "direct":
        if first.directly_confirmed and second.directly_confirmed:
            return "confirmed"
        return "frontier"
    if (
        first.sampling_confidence >= config.minimum_sampling_confidence
        and second.sampling_confidence >= config.minimum_sampling_confidence
    ):
        return "hypothesized"
    return "frontier"


def _draft_sort_key(
    draft: _ArcDraft,
    data: dict[EdgeKey, _CrossingData],
) -> tuple[object, ...]:
    status_order = {
        "confirmed": 0,
        "frontier": 1,
        "hypothesized": 2,
        "domain_truncated": 3,
    }
    return (
        status_order[draft.status],
        0 if draft.source == "direct" else 1,
        *data[draft.keys[0]].point_m,
        *data[draft.keys[-1]].point_m,
        len(draft.keys),
        draft.keys,
    )


def _public_vertex(
    key: EdgeKey,
    data: _CrossingData,
    cell_size_m: float,
    adjacency: dict[EdgeKey, list[int]],
    domain_truncated: set[EdgeKey],
    open_frontiers: set[EdgeKey],
    orientation_ambiguous: set[EdgeKey],
    incident_statuses: set[ArcStatus],
) -> BoundaryVertex:
    if key in domain_truncated:
        kind: VertexKind = "domain_truncated"
    elif len(adjacency[key]) > 2 or key in orientation_ambiguous:
        kind = "ambiguous"
    elif key in open_frontiers or "frontier" in incident_statuses:
        kind = "frontier"
    else:
        kind = "ordinary"
    return BoundaryVertex(
        position=StagePosition(x=data.point_m[0], y=data.point_m[1]),
        position_sigma_m=0.5 * cell_size_m,
        kind=kind,
        evidence_ids=(),
    )


def _public_arc(
    draft: _ArcDraft,
    data: dict[EdgeKey, _CrossingData],
    vertex_ids: dict[EdgeKey, int],
    segments: dict[tuple[EdgeKey, EdgeKey], _DirectedSegment],
    incidence_data: dict[
        tuple[EdgeKey, EdgeKey],
        tuple[_CrossingData, _CrossingData],
    ],
) -> BoundaryArc:
    points = np.asarray([data[key].point_m for key in draft.keys], dtype=np.float64)
    intervals = [
        segments[(draft.keys[index], draft.keys[index + 1])]
        for index in range(len(draft.keys) - 1)
    ]
    if draft.keys[0] == draft.keys[-1]:
        point_segments = (*intervals, intervals[0])
        point_data = tuple(
            incidence_data[(segment.first, segment.second)][0] for segment in intervals
        ) + (incidence_data[(intervals[0].first, intervals[0].second)][0],)
    else:
        point_segments = (*intervals, intervals[-1])
        point_data = tuple(
            incidence_data[(segment.first, segment.second)][0] for segment in intervals
        ) + (incidence_data[(intervals[-1].first, intervals[-1].second)][1],)
    tangents = np.asarray([segment.tangent for segment in point_segments], dtype=np.float64)
    normals = np.asarray([segment.normal for segment in point_segments], dtype=np.float64)
    support = np.asarray([point.support for point in point_data], dtype=np.float64)
    direct_fraction = np.asarray(
        [point.direct_fraction for point in point_data],
        dtype=np.float64,
    )
    return BoundaryArc(
        vertex_ids=(vertex_ids[draft.keys[0]], vertex_ids[draft.keys[-1]]),
        points_m=points,
        tangents=tangents,
        vacuum_to_metal_normals=normals,
        support=support,
        direct_fraction=direct_fraction,
        status=draft.status,
    )


def _completion(
    vertices: tuple[BoundaryVertex, ...],
    arcs: tuple[BoundaryArc, ...],
) -> tuple[bool, str | None]:
    if any(vertex.kind == "ambiguous" for vertex in vertices):
        return False, "ambiguous_connectivity"
    if any(vertex.kind == "frontier" for vertex in vertices) or any(
        arc.status == "frontier" for arc in arcs
    ):
        return False, "frontiers_remaining"
    if any(arc.status == "hypothesized" for arc in arcs):
        return False, "hypothesized_arcs"
    return True, None


def _near_legal_domain_boundary(key: EdgeKey, mask: np.ndarray) -> bool:
    tag, row, column = key
    if tag == "h":
        nodes = ((row, column), (row, column + 1))
    elif tag == "v":
        nodes = ((row, column), (row + 1, column))
    else:
        nodes = ((row, column),)
    rows, columns = mask.shape
    for node_row, node_column in nodes:
        for row_offset in (-1, 0, 1):
            for column_offset in (-1, 0, 1):
                adjacent_row = node_row + row_offset
                adjacent_column = node_column + column_offset
                if (
                    adjacent_row < 0
                    or adjacent_row >= rows
                    or adjacent_column < 0
                    or adjacent_column >= columns
                    or not mask[adjacent_row, adjacent_column]
                ):
                    return True
    return False


def _grid_position(
    index: tuple[int, int],
    evidence: SpatialMetalPosterior,
) -> tuple[float, float]:
    row, column = index
    return (
        evidence.origin_x_m + evidence.cell_size_m * (column + 0.5),
        evidence.origin_y_m + evidence.cell_size_m * (row + 0.5),
    )


def _config_digest(config: BoundaryGraphConfig) -> str:
    payload = json.dumps(
        {
            "minimum_direct_fraction": config.minimum_direct_fraction,
            "minimum_sampling_confidence": config.minimum_sampling_confidence,
            "threshold": config.threshold,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_config(config: object) -> None:
    if not isinstance(config, BoundaryGraphConfig):
        raise TypeError("config must be BoundaryGraphConfig")


def _validate_evidence(evidence: object) -> tuple[int, int]:
    if not isinstance(evidence, SpatialMetalPosterior):
        raise TypeError("evidence must be SpatialMetalPosterior")
    _validate_digest(evidence.input_digest, "input_digest")
    _finite_float(evidence.origin_x_m, "origin_x_m")
    _finite_float(evidence.origin_y_m, "origin_y_m")
    cell_size = _finite_float(evidence.cell_size_m, "cell_size_m")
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
        if tensor.shape != (*shape, 2, 2):
            raise ValueError("direct_orientation_tensor has an invalid fixed-grid shape")
        if np.isinf(tensor).any():
            raise ValueError("direct_orientation_tensor cannot contain infinity")
    flood_support = np.asarray(evidence.flood_support)
    direct_coverage = np.asarray(evidence.direct_coverage)
    if np.any(flood_support < 0.0) or np.any(direct_coverage < 0.0):
        raise ValueError("support and direct coverage must be non-negative")
    for name in ("sampling_confidence", "classification_confidence"):
        values = np.asarray(getattr(evidence, name))
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"{name} must lie in [0, 1]")
    return shape


def _validate_scalar_grid(
    values: object,
    shape: tuple[int, int],
    name: str,
    *,
    allow_nan: bool = False,
) -> None:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} must match the fixed inference grid")
    if np.isinf(array).any() or (not allow_nan and np.isnan(array).any()):
        raise ValueError(f"{name} must contain finite values")


def _validate_probability_grid(values: object, shape: tuple[int, int], name: str) -> None:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} must match the fixed inference grid")
    finite = np.isfinite(array)
    if np.isinf(array).any() or np.any((array[finite] < 0.0) | (array[finite] > 1.0)):
        raise ValueError(f"{name} must contain probabilities or NaN")


def _validate_digest(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HEX_DIGITS for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _float_array(values: object, name: str) -> np.ndarray:
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array") from error


def _immutable_array(values: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(values)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)


__all__ = [
    "BoundaryArc",
    "BoundaryGraph",
    "BoundaryGraphConfig",
    "BoundaryVertex",
    "trace_boundary_graph",
]
