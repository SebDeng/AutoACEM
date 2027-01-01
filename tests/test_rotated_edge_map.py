"""R2 maps measured carrier teeth in the two-dimensional carrier frame."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample, grid_profile
from autoacem.analysis import CarrierFrame, ToothObservation
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import StagePosition
from autoacem.recipes import MapCarrierEdge
from autoacem.recipes.engine import Engine
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FOV_M = 22.4 * _UM
_BAND_M = 95 * _UM
_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _normal_frame_params() -> dict[str, object]:
    edge = {
        "pattern": "spiral",
        "step_m": 75 * _UM,
        "max_frames": 60,
        "max_bisect": 12,
        "size_px": 64,
    }
    return {
        "first_edge": edge,
        "second_edge": edge,
        "baseline_m": 400 * _UM,
        "minimum_baseline_m": 300 * _UM,
        "total_frames": 120,
    }


def _public_edge_basis(
    sample: HalfGridSample,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return the public flat-edge midpoint, tangent, and postward normal."""
    first, second = sample.flat_edge_segment_m()
    midpoint = ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)
    tangent_x = second[0] - first[0]
    tangent_y = second[1] - first[1]
    length = math.hypot(tangent_x, tangent_y)
    tangent_x /= length
    tangent_y /= length
    outward_x, outward_y = -tangent_y, tangent_x
    post = sample.post_shapes[0]
    if (post.cx - midpoint[0]) * outward_x + (post.cy - midpoint[1]) * outward_y < 0.0:
        outward_x, outward_y = -outward_x, -outward_y
    return midpoint, (tangent_x, tangent_y), (outward_x, outward_y)


def _park_on_measured_flat_edge(sample: HalfGridSample) -> StagePosition:
    """Choose a public-truth edge-straddling gap, never a stale stage-axis park."""
    midpoint, (tangent_x, tangent_y), _outward = _public_edge_basis(sample)
    return StagePosition(
        x=midpoint[0] - 200 * _UM * tangent_x,
        y=midpoint[1] - 200 * _UM * tangent_y,
    )


def _distance(left: StagePosition, right: StagePosition) -> float:
    return math.hypot(float(left.x) - float(right.x), float(left.y) - float(right.y))


@pytest.mark.parametrize("degrees", (30.0, 45.0))
def test_measured_rotated_map_returns_2d_teeth_without_projected_width_inflation(
    tmp_path: Path,
    degrees: float,
) -> None:
    """Changing a flank's stage-x projection must not change its physical width."""
    rotation = math.radians(degrees)
    config = TwinBackendConfig(
        seed=5,
        sample="half_grid",
        carrier="measured-10gm04",
        carrier_response="measured",
        lamella_count=0,
        carrier_rotation_rad=rotation,
        mount_offset_x_m=83 * _UM,
        mount_offset_y_m=-47 * _UM,
        stage_travel_m=2e-3,
    )
    twin = TwinMicroscope(config)
    sample = HalfGridSample(
        seed=5,
        lamella_count=0,
        rotation_rad=rotation,
        profile=grid_profile("measured-10gm04"),
        mount_offset_x_m=83 * _UM,
        mount_offset_y_m=-47 * _UM,
    )
    store = DataStore(tmp_path)
    engine = Engine(twin, store, EventBus(), survey_contract=_CONTRACT)
    twin.set_field_of_view(_FOV_M)
    park = _park_on_measured_flat_edge(sample)
    twin.move_stage(park)

    try:
        result = engine.run(
            MapCarrierEdge(),
            {
                "frame": _normal_frame_params(),
                "band_m": _BAND_M,
                "step_m": 50 * _UM,
                "span_m": 850 * _UM,
                "max_frames": 120,
                "max_flank_bisect": 4,
                "total_frames": 400,
            },
        )
    finally:
        restored = twin.get_stage()
        twin.close()

    assert result.succeeded
    frame = CarrierFrame.model_validate(result.summary["carrier_frame"])
    teeth = [ToothObservation.model_validate(item) for item in result.summary["tooth_observations"]]
    midpoint, tangent, outward = _public_edge_basis(sample)
    assert frame.tangent_x * tangent[0] + frame.tangent_y * tangent[1] > math.cos(math.radians(10))
    assert frame.outward_x * outward[0] + frame.outward_y * outward[1] > math.cos(math.radians(10))
    assert (
        abs(
            (float(frame.origin.x) - midpoint[0]) * outward[0]
            + (float(frame.origin.y) - midpoint[1]) * outward[1]
        )
        <= _FOV_M / 2.0
    )
    assert frame.provisional is True
    assert frame.first_anchor.evidence_id != frame.second_anchor.evidence_id
    assert len(teeth) == len(sample.post_shapes)
    assert len({round(2.0 * width / _UM, 1) for width in sample.post_flank_offsets_m}) > 1
    assert len({round(tooth.width_m / _UM, 1) for tooth in teeth}) > 1
    assert [item["width_m"] for item in result.summary["tooth_observations"]] == pytest.approx(
        [tooth.width_m for tooth in teeth]
    )
    assert "post_centers_m" not in result.summary
    assert "band_y_m" not in result.summary

    expected = []
    for shape, flank_half_width_m in zip(
        sample.post_shapes, sample.post_flank_offsets_m, strict=True
    ):
        along = (shape.cx - midpoint[0]) * tangent[0] + (shape.cy - midpoint[1]) * tangent[1]
        centre = StagePosition(
            x=midpoint[0] + along * tangent[0] + _BAND_M * outward[0],
            y=midpoint[1] + along * tangent[1] + _BAND_M * outward[1],
        )
        flanks = (
            StagePosition(
                x=centre.x - flank_half_width_m * tangent[0],
                y=centre.y - flank_half_width_m * tangent[1],
            ),
            StagePosition(
                x=centre.x + flank_half_width_m * tangent[0],
                y=centre.y + flank_half_width_m * tangent[1],
            ),
        )
        expected.append((along, centre, flanks, flank_half_width_m))
    expected.sort(key=lambda item: item[0])
    observed = sorted(
        teeth,
        key=lambda tooth: (
            (float(tooth.center.x) - midpoint[0]) * tangent[0]
            + (float(tooth.center.y) - midpoint[1]) * tangent[1]
        ),
    )
    for tooth, (_along, centre, flanks, flank_half_width_m) in zip(observed, expected, strict=True):
        # The provisional frame itself carries half-FOV anchor uncertainty, so
        # compare absolute stage geometry at that explicitly declared scale.
        assert _distance(tooth.center, centre) == pytest.approx(0.0, abs=12 * _UM)
        observed_flanks = sorted(
            (tooth.left_flank.point, tooth.right_flank.point),
            key=lambda point: (
                (float(point.x) - midpoint[0]) * tangent[0]
                + (float(point.y) - midpoint[1]) * tangent[1]
            ),
        )
        assert _distance(observed_flanks[0], flanks[0]) == pytest.approx(0.0, abs=12 * _UM)
        assert _distance(observed_flanks[1], flanks[1]) == pytest.approx(0.0, abs=12 * _UM)
        assert abs(
            tooth.left_flank.direction_x * frame.outward_x
            + tooth.left_flank.direction_y * frame.outward_y
        ) == pytest.approx(1.0, abs=1e-6)
        assert abs(
            tooth.right_flank.direction_x * frame.outward_x
            + tooth.right_flank.direction_y * frame.outward_y
        ) == pytest.approx(1.0, abs=1e-6)
        assert tooth.width_m == pytest.approx(2.0 * flank_half_width_m, abs=5 * _UM)
        assert _distance(tooth.left_flank.point, tooth.right_flank.point) == pytest.approx(
            2.0 * flank_half_width_m, abs=5 * _UM
        )
        # At either seating angle, a projected stage-x separation would be
        # smaller than the physical flank distance and fail this assertion.
        assert abs(float(tooth.right_flank.point.x) - float(tooth.left_flank.point.x)) < (
            tooth.width_m - 4 * _UM
        )

    frames = [frame for key in result.data_keys for frame in store.get_frames(key)]
    assert frames
    assert all(
        math.hypot(float(item.metadata.stage.x), float(item.metadata.stage.y))
        <= _CONTRACT.stage_envelope.radius_m + 1e-12
        for item in frames
    )
    assert restored.x == pytest.approx(park.x)
    assert restored.y == pytest.approx(park.y)
