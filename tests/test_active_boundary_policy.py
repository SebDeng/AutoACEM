"""Digital-twin acceptance for active, evidence-derived carrier-boundary tracing."""

from __future__ import annotations

import math
from collections.abc import Generator

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample, OrientedBox, grid_profile
from autoacem.analysis import (
    BoundaryGraph,
    BoundaryGraphConfig,
    BoundaryProbeConfig,
    BoundaryProbeRanking,
    BoundaryTooth,
    CarrierBoundaryModel,
    CarrierTopologyConfig,
    SpatialFloodConfig,
    SpatialInferenceDomain,
    SpatialMetalPosterior,
    SpatialSurveyFrame,
    build_spatial_metal_posterior,
    estimate_levels,
    interpret_carrier_topology,
    rank_boundary_probes,
    trace_boundary_graph,
)
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import Frame, ScanSettings, StagePosition
from autoacem.plans import Acquire, Move
from autoacem.plans.messages import Msg
from autoacem.plans.testing import run_scripted
from autoacem.recipes.find_carrier_edge import FindCarrierEdge
from autoacem.recipes.find_carrier_frame import FindCarrierFrame
from autoacem.sim.edge_search import twin_responder
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FIELD_OF_VIEW_M = 22.4 * _UM
_MINIMUM_DIRECT_FRACTION = 0.60
_MAXIMUM_ACTIVE_FRAMES = 120
_PERSISTENCE_ACQUISITIONS = 3


def _strict_bootstrap_params() -> FindCarrierFrame.Params:
    edge = FindCarrierEdge.Params(
        detector="DF-S",
        metal_appearance="dark",
        size_px=64,
        dwell_time_s=1e-6,
        pattern="ray_geometric",
        rays=4,
        step_m=120.0 * _UM,
        max_frames=80,
        max_bisect=12,
    )
    return FindCarrierFrame.Params(
        first_edge=edge,
        second_edge=edge,
        total_frames=160,
    )


def _single_probe_plan(
    position: StagePosition,
    settings: ScanSettings,
) -> Generator[Msg, object, Frame]:
    yield Move(position=position)
    frames = yield Acquire(
        settings=settings,
        detectors=("DF-S",),
        purpose="survey",
    )
    assert isinstance(frames, list) and len(frames) == 1
    return frames[0]


def _recompute(
    frames: tuple[Frame, ...],
    domain: SpatialInferenceDomain,
    graph_config: BoundaryGraphConfig,
    topology_config: CarrierTopologyConfig,
    probe_config: BoundaryProbeConfig,
    current_stage: StagePosition,
) -> tuple[
    SpatialMetalPosterior,
    BoundaryGraph,
    CarrierBoundaryModel,
    BoundaryProbeRanking,
]:
    levels = estimate_levels([-np.asarray(frame.data, dtype=np.float64) for frame in frames])
    assert levels is not None
    evidence = build_spatial_metal_posterior(
        tuple(SpatialSurveyFrame(frame, "dark") for frame in frames),
        levels,
        domain,
        SpatialFloodConfig(),
    )
    graph = trace_boundary_graph(evidence, graph_config)
    model = interpret_carrier_topology(graph, evidence, topology_config)
    ranking = rank_boundary_probes(
        evidence,
        graph,
        model,
        domain,
        current_stage,
        probe_config,
    )
    return evidence, graph, model, ranking


def _same_tooth(
    reference: BoundaryTooth,
    candidate: BoundaryTooth,
    *,
    tolerance_m: float,
) -> bool:
    reference_roots = (
        np.array((reference.departure_root.x, reference.departure_root.y), dtype=np.float64),
        np.array((reference.return_root.x, reference.return_root.y), dtype=np.float64),
    )
    candidate_roots = (
        np.array((candidate.departure_root.x, candidate.departure_root.y), dtype=np.float64),
        np.array((candidate.return_root.x, candidate.return_root.y), dtype=np.float64),
    )
    direct_error = max(
        float(np.linalg.norm(reference_roots[0] - candidate_roots[0])),
        float(np.linalg.norm(reference_roots[1] - candidate_roots[1])),
    )
    reversed_error = max(
        float(np.linalg.norm(reference_roots[0] - candidate_roots[1])),
        float(np.linalg.norm(reference_roots[1] - candidate_roots[0])),
    )
    return (
        min(direct_error, reversed_error) <= tolerance_m
        and abs(reference.width_m - candidate.width_m) <= tolerance_m
        and abs(reference.height_m - candidate.height_m) <= tolerance_m
    )


def _supported_match(
    reference: BoundaryTooth,
    model: CarrierBoundaryModel,
    *,
    cell_size_m: float,
) -> BoundaryTooth | None:
    return next(
        (
            tooth
            for tooth in model.teeth
            if tooth.confidence >= _MINIMUM_DIRECT_FRACTION
            and _same_tooth(reference, tooth, tolerance_m=2.0 * cell_size_m)
        ),
        None,
    )


def _truth_match(
    tooth: BoundaryTooth,
    truth_posts: tuple[OrientedBox, ...],
    *,
    tolerance_m: float,
) -> OrientedBox | None:
    """Match an inferred tooth to rotated twin truth without exposing truth to production."""
    inferred_roots = (
        np.array((tooth.departure_root.x, tooth.departure_root.y), dtype=np.float64),
        np.array((tooth.return_root.x, tooth.return_root.y), dtype=np.float64),
    )
    for post in truth_posts:
        corners = post.corners()
        truth_roots = (
            np.asarray(corners[0], dtype=np.float64),
            np.asarray(corners[1], dtype=np.float64),
        )
        direct_error = max(
            float(np.linalg.norm(inferred_roots[0] - truth_roots[0])),
            float(np.linalg.norm(inferred_roots[1] - truth_roots[1])),
        )
        reversed_error = max(
            float(np.linalg.norm(inferred_roots[0] - truth_roots[1])),
            float(np.linalg.norm(inferred_roots[1] - truth_roots[0])),
        )
        if (
            min(direct_error, reversed_error) <= tolerance_m
            and abs(tooth.width_m - 2.0 * post.half_u) <= tolerance_m
            and abs(tooth.height_m - 2.0 * post.half_v) <= tolerance_m
        ):
            return post
    return None


def _visible_post_truth(sample: HalfGridSample) -> tuple[OrientedBox, ...]:
    """Outer metal/vacuum tooth rectangles, including the rendered support ridge."""
    return tuple(
        OrientedBox(
            cx=post.cx,
            cy=post.cy,
            half_u=flank_offset_m,
            half_v=post.half_v,
            ux=post.ux,
            uy=post.uy,
        )
        for post, flank_offset_m in zip(
            sample.post_shapes,
            sample.post_flank_offsets_m,
            strict=True,
        )
    )


def test_exact_13_degree_active_policy_finds_and_retains_a_supported_tooth() -> None:
    """Local boundary evidence recovers from the strict two-normal bootstrap failure."""
    contract = SurveyContract.for_testing()
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            seed=42,
            lamella_count=2,
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(13.0),
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    truth_sample = HalfGridSample(
        seed=42,
        lamella_count=2,
        rotation_rad=math.radians(13.0),
        profile=grid_profile("measured-10gm04"),
    )
    truth_posts = _visible_post_truth(truth_sample)
    retained: list[Frame] = []
    tally: dict[str, object] = {"frames": 0, "travel_m": 0.0}

    def retain_acquisition(event: dict[str, object]) -> None:
        if event["kind"] == "acquired":
            frame = event["frame"]
            assert isinstance(frame, Frame)
            retained.append(frame)

    try:
        twin.set_field_of_view(_FIELD_OF_VIEW_M)
        twin.move_stage(StagePosition(x=207.0 * _UM, y=66.0 * _UM))
        respond = twin_responder(
            twin,
            tally=tally,
            on_event=retain_acquisition,
            survey_contract=contract,
            acquisition_budget=400,
        )
        with pytest.raises(ValueError, match="carrier-frame normal disagreement"):
            run_scripted(
                FindCarrierFrame().plan(_strict_bootstrap_params()),
                respond,
            )

        assert tally["frames"] == 21
        assert len(retained) == 21

        radius_m = contract.stage_envelope.radius_m
        maximum_pixel_size_m = max(frame.metadata.pixel_size_m for frame in retained)
        cell_size_m = max(radius_m / 256.0, maximum_pixel_size_m)
        domain = SpatialInferenceDomain(
            center_x_m=contract.stage_envelope.center_x_m,
            center_y_m=contract.stage_envelope.center_y_m,
            radius_m=radius_m,
            cell_size_m=cell_size_m,
        )
        graph_config = BoundaryGraphConfig(
            threshold=0.5,
            minimum_sampling_confidence=0.05,
            minimum_direct_fraction=_MINIMUM_DIRECT_FRACTION,
        )
        topology_config = CarrierTopologyConfig(
            corner_scales_m=(2.0 * cell_size_m, 3.0 * cell_size_m, 4.0 * cell_size_m),
            line_offset_tolerance_m=1.5 * cell_size_m,
            minimum_confirmed_fraction=_MINIMUM_DIRECT_FRACTION,
        )
        probe_config = BoundaryProbeConfig(
            field_of_view_m=_FIELD_OF_VIEW_M,
            discovery_resolution_m=_FIELD_OF_VIEW_M,
        )
        scan_settings = ScanSettings(size_px=64, dwell_time_s=1e-6)

        reference_tooth: BoundaryTooth | None = None
        persistence_count = 0
        final_graph: BoundaryGraph | None = None
        final_model: CarrierBoundaryModel | None = None
        final_ranking: BoundaryProbeRanking | None = None
        active_frames = 0

        while active_frames <= _MAXIMUM_ACTIVE_FRAMES:
            _evidence, final_graph, final_model, final_ranking = _recompute(
                tuple(retained),
                domain,
                graph_config,
                topology_config,
                probe_config,
                twin.get_stage(),
            )
            supported_teeth = tuple(
                tooth for tooth in final_model.teeth if tooth.confidence >= _MINIMUM_DIRECT_FRACTION
            )
            if reference_tooth is None and supported_teeth:
                reference_tooth = supported_teeth[0]
            elif reference_tooth is not None:
                matched = _supported_match(
                    reference_tooth,
                    final_model,
                    cell_size_m=cell_size_m,
                )
                if matched is None:
                    break
                persistence_count += 1
                if persistence_count == _PERSISTENCE_ACQUISITIONS:
                    break

            if active_frames == _MAXIMUM_ACTIVE_FRAMES or not final_ranking.probes:
                break
            try:
                _messages, acquired = run_scripted(
                    _single_probe_plan(final_ranking.probes[0].position, scan_settings),
                    respond,
                )
            except Exception as error:
                assert "normal disagreement" not in str(error).lower()
                raise
            assert retained[-1] is acquired
            active_frames += 1

        assert final_graph is not None
        assert final_model is not None
        assert final_ranking is not None
        status_counts = {
            status: sum(arc.status == status for arc in final_graph.arcs)
            for status in ("confirmed", "hypothesized", "frontier", "domain_truncated")
        }
        assert reference_tooth is not None, (
            f"no directly supported tooth after {active_frames} active frames; "
            f"arc statuses={status_counts}, probes={len(final_ranking.probes)}, "
            f"ranking_complete={final_ranking.complete}"
        )
        assert (
            _truth_match(
                reference_tooth,
                truth_posts,
                tolerance_m=2.0 * cell_size_m,
            )
            is not None
        ), (
            "the stable inferred contour is not a real rotated twin tooth; "
            f"roots=({reference_tooth.departure_root}, {reference_tooth.return_root}), "
            f"width={reference_tooth.width_m / _UM:.1f} um, "
            f"height={reference_tooth.height_m / _UM:.1f} um"
        )
        unmatched_supported = tuple(
            tooth
            for tooth in final_model.teeth
            if tooth.confidence >= _MINIMUM_DIRECT_FRACTION
            and _truth_match(
                tooth,
                truth_posts,
                tolerance_m=2.0 * cell_size_m,
            )
            is None
        )
        assert not unmatched_supported, (
            "the active policy published directly supported non-tooth contours: "
            f"{unmatched_supported!r}"
        )
        assert persistence_count == _PERSISTENCE_ACQUISITIONS, (
            f"the measured tooth did not survive {_PERSISTENCE_ACQUISITIONS} subsequent "
            f"acquisitions; survived={persistence_count}, active_frames={active_frames}, "
            f"arc statuses={status_counts}"
        )
        if final_ranking.complete:
            assert final_model.complete
        else:
            assert final_ranking.probes
            assert final_ranking.incomplete_reason is not None
    finally:
        twin.close()
