"""Production-envelope acceptance for sparse measured-carrier tooth localization."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample, OrientedBox, grid_profile
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import StagePosition
from autoacem.plans import PlanDriver
from autoacem.recipes import FindCarrierEdge, FindCarrierTeeth
from autoacem.recipes.engine import RecipeContext
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FIELD_OF_VIEW_M = 22.4 * _UM
_PARK = StagePosition(x=207 * _UM, y=66 * _UM)
_RADIUS_M = 990 * _UM
_PRODUCTION_ROTATIONS_DEG = (
    pytest.param(0.0, id="0deg"),
    pytest.param(13.0, id="13deg"),
    pytest.param(30.0, id="30deg"),
    pytest.param(134.50268801, id="134.50268801deg"),
    pytest.param(-70.38007374, id="minus70.38007374deg"),
    pytest.param(22.25460947, id="22.25460947deg"),
    pytest.param(-92.41026360, id="minus92.41026360deg"),
    pytest.param(-174.91749768, id="minus174.91749768deg"),
)


def _support_truth(rotation_deg: float) -> tuple[OrientedBox, ...]:
    sample = HalfGridSample(
        seed=42,
        lamella_count=2,
        rotation_rad=math.radians(rotation_deg),
        profile=grid_profile("measured-10gm04"),
    )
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


def _root_pair(tooth: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    departure = tooth["departure_root"]
    returning = tooth["return_root"]
    assert isinstance(departure, dict) and isinstance(returning, dict)
    return (
        np.asarray((departure["x"], departure["y"]), dtype=np.float64),
        np.asarray((returning["x"], returning["y"]), dtype=np.float64),
    )


def _root_error_m(tooth: dict[str, object], truth: OrientedBox) -> float:
    inferred = _root_pair(tooth)
    corners = truth.corners()
    expected = (np.asarray(corners[0]), np.asarray(corners[1]))
    direct = max(
        float(np.linalg.norm(inferred[0] - expected[0])),
        float(np.linalg.norm(inferred[1] - expected[1])),
    )
    reversed_error = max(
        float(np.linalg.norm(inferred[0] - expected[1])),
        float(np.linalg.norm(inferred[1] - expected[0])),
    )
    return min(direct, reversed_error)


def _assert_measured_carrier_completes_all_teeth_inside_production_envelope(
    rotation_deg: float,
    park: StagePosition,
    tmp_path: Path,
) -> None:
    """Profile-blind acquisition must still measure every rendered support flank."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            seed=42,
            lamella_count=2,
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(rotation_deg),
            stage_travel_m=_RADIUS_M,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(_FIELD_OF_VIEW_M)
    twin.move_stage(park)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    edge = FindCarrierEdge.Params(
        detector="DF-S",
        metal_appearance="dark",
        pattern="ray_geometric",
        rays=4,
        step_m=120 * _UM,
        max_frames=24,
        max_bisect=8,
        size_px=64,
        dwell_time_s=1e-6,
    )
    params = FindCarrierTeeth.Params(edge=edge, posterior_cell_count=64)
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=_RADIUS_M),
        acquisition_budget=100,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert (result["termination"], result["fallback_reason"]) == (
        "sparse_window_complete",
        None,
    )
    assert result["fallback_frames"] == 0
    accepted_candidates = [
        candidate for candidate in result["main_edge_candidates"] if candidate["accepted"]
    ]
    assert len(accepted_candidates) >= 2
    assert result["main_edge_fit"] is not None
    assert result["main_edge_fit"]["hypothesis"] in {
        "edge_like",
        "flank_like",
        "confirmed_edge_like",
    }
    assert all(
        float(candidate["normal_alignment"]) >= math.cos(math.radians(35.0))
        for candidate in accepted_candidates
    )
    purpose_by_evidence_id = {item["evidence_id"]: item["purpose"] for item in result["evidence"]}
    assert all(
        sum(
            str(purpose_by_evidence_id[evidence_id]).startswith("main_edge_topology:")
            for evidence_id in candidate["evidence_ids"]
        )
        >= 2
        for candidate in accepted_candidates
    )
    # The depth-first band walk trades a few frames of first-tooth latency
    # (a tooth on the second-walked side waits for the turn) for stage
    # travel linear in the band span instead of quadratic; measured here at
    # 41-47 across the production rotations.
    assert result["first_tooth_frame"] <= 50
    assert result["frames_used"] <= 100
    assert final_stage.x == park.x
    assert final_stage.y == park.y
    identities = {(item["key"], item["index"]) for item in result["frame_refs"]}
    assert (
        result["frames_used"]
        == len(result["evidence"])
        == len(result["frame_refs"])
        == len(identities)
        == sum(store.describe_series(key).count for key in result["archive_series_keys"])
    )
    assert all(store.describe_series(key).complete for key in result["archive_series_keys"])

    truth = _support_truth(rotation_deg)
    assert len(result["teeth"]) == len(truth) == 4
    matches: list[tuple[int, int]] = []
    for inferred_index, tooth in enumerate(result["teeth"]):
        candidates = [
            (
                _root_error_m(tooth, expected),
                abs(float(tooth["width_m"]) - 2.0 * expected.half_u),
                truth_index,
            )
            for truth_index, expected in enumerate(truth)
        ]
        root_error_m, width_error_m, truth_index = min(
            candidates,
            key=lambda item: item[0],
        )
        assert root_error_m <= 12 * _UM
        assert width_error_m <= 8 * _UM
        matches.append((inferred_index, truth_index))

    assert len({inferred for inferred, _truth in matches}) == 4
    assert len({truth_index for _inferred, truth_index in matches}) == 4
    assert all(0.0 < float(tooth["confidence"]) < 1.0 for tooth in result["teeth"])


@pytest.mark.parametrize("rotation_deg", _PRODUCTION_ROTATIONS_DEG)
def test_fixed_park_measured_carrier_completes_all_teeth_inside_production_envelope(
    rotation_deg: float,
    tmp_path: Path,
) -> None:
    _assert_measured_carrier_completes_all_teeth_inside_production_envelope(
        rotation_deg,
        _PARK,
        tmp_path,
    )


def test_archived_13deg_random_park_completes_sparse_measured_carrier_contract(
    tmp_path: Path,
) -> None:
    """A tooth tip/corner bootstrap must not misframe the carrier main edge."""
    archived_park = StagePosition(
        x=-71.18333746587199 * _UM,
        y=90.68577774856525 * _UM,
    )
    _assert_measured_carrier_completes_all_teeth_inside_production_envelope(
        13.0,
        archived_park,
        tmp_path,
    )
