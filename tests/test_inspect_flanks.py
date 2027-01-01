"""The survey's third rung: walk a tooth's side faces and find the lamella.

Deliberately a separate program from the two before it — it takes post
centres and a flank width as parameters rather than composing the map, so it
can be re-run against one post without paying for an edge search each time.
These tests drive it both ways: alone against known posts, and fed by a real
`map_carrier_edge` run.

Twin-only and offscreen, like the rest of the suite.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import StagePosition
from autoacem.plans.messages import Acquire, Mark
from autoacem.plans.testing import run_scripted
from autoacem.recipes import InspectFlanks, MapCarrierEdge
from autoacem.recipes.engine import Engine
from autoacem.sim.edge_search import twin_responder
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FLANK_HALF_M = 42 * _UM
_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _walk(tmp_path: Path, params: dict, lamella_count: int = 2):
    twin = TwinMicroscope(
        TwinBackendConfig(seed=5, sample="half_grid", lamella_count=lamella_count)
    )
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
    try:
        return engine.run(InspectFlanks(), params)
    finally:
        twin.close()


def _all_posts() -> dict:
    sample = HalfGridSample(seed=5, lamella_count=2)
    return {
        "post_centers_m": [x for x, _ in sample.post_sites],
        "flank_half_width_m": _FLANK_HALF_M,
        "edge_y_m": 0.0,
    }


def test_the_walk_finds_every_lamella_and_says_which_flank(tmp_path: Path) -> None:
    """The mission's own claim, checked against ground truth.

    Position, size and side all have to be right: a rung that reported "a
    lamella somewhere on this tooth" would leave the next one to search a
    60 x 190 um face again.
    """
    result = _walk(tmp_path, _all_posts())
    assert result.succeeded
    summary = result.summary
    sample = HalfGridSample(seed=5, lamella_count=2)

    assert summary["lamellae_found"] == 2
    found = {round(f["post_center_x_m"] / _UM): f for f in summary["lamellae"]}
    for index, box in enumerate(sample.lamella_boxes):
        post_x, _ = sample.post_sites[sample.lamella_posts[index]]
        reading = found[round(post_x / _UM)]
        # Which flank: the window's side of the post, not just "this post".
        expected_side = 1.0 if (box[0] + box[2]) / 2 > post_x else -1.0
        assert reading["outward"] == expected_side
        # Where along it, and how big.
        assert reading["center_y_m"] == pytest.approx((box[1] + box[3]) / 2, abs=2 * _UM)
        assert reading["along_m"] == pytest.approx(box[3] - box[1], abs=1 * _UM)
        assert reading["reach_m"] == pytest.approx(10 * _UM, abs=2 * _UM)
        assert reading["confirmed_thin"]


def test_a_grid_with_no_lamellae_yields_none(tmp_path: Path) -> None:
    """The false-positive test, over every flank of every tooth.

    Eight bare faces, ~90 frames: anything the rung reports here is something
    it invented.
    """
    result = _walk(tmp_path, _all_posts(), lamella_count=0)
    assert result.succeeded
    assert result.summary["candidates"] == 0
    assert result.summary["lamellae_found"] == 0


def test_both_detectors_ride_the_same_scan(tmp_path: Path) -> None:
    """The claim that multi-field costs nothing, made checkable.

    A column can read several STEM signals at once. If the
    rung ever acquired the confirming channel separately it would double the
    dose on every stop, and the only way to notice is to look at what it asks
    the column for.
    """
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
    try:
        recipe = InspectFlanks()
        params = recipe.Params(post_centers_m=[-225.0 * _UM], flank_half_width_m=_FLANK_HALF_M)
        tally = {"frames": 0, "travel_m": 0.0}
        messages, summary = run_scripted(
            recipe.plan(params),
            twin_responder(twin, tally=tally, survey_contract=_CONTRACT),
        )
    finally:
        twin.close()

    acquires = [m for m in messages if isinstance(m, Acquire)]
    assert acquires
    for message in acquires:
        assert tuple(message.detectors) == ("DF-S", "HAADF")
    # One acquisition per stop plus the two references — not two per stop.
    assert len(acquires) == summary["frames_used"]


def test_the_walk_measures_its_own_levels_and_refuses_when_it_cannot(
    tmp_path: Path,
) -> None:
    """A flank walk cannot bootstrap levels from its own frames.

    ``estimate_levels`` needs one uniform frame to witness the noise floor,
    and every frame on a flank straddles the boundary. So the rung takes two
    reference frames on purpose — and when those cannot see a boundary
    either, it says so instead of walking 90 stops and reporting nothing.
    """
    good = _walk(tmp_path, _all_posts())
    assert good.summary["bulk_level"] > good.summary["vacuum_level"]

    # An edge_y_m well above the posts puts BOTH references in open vacuum,
    # so they read the same and the lock cannot fire. The rung says so
    # instead of walking 90 stops and reporting nothing.
    with pytest.raises(RecipeError, match="no metal/vacuum contrast"):
        _walk(
            tmp_path,
            {
                "post_centers_m": [-225.0 * _UM],
                "flank_half_width_m": _FLANK_HALF_M,
                "edge_y_m": 800 * _UM,
            },
        )


def test_the_map_feeds_the_walk_as_two_separate_runs(tmp_path: Path) -> None:
    """Separate programs, chained by their outputs rather than by composition.

    The map measures where the teeth are and how wide; the walk takes those
    numbers. Nothing about either run knows the other exists, which is what
    makes them independently debuggable.
    """
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
    try:
        mapped = engine.run(MapCarrierEdge(), {"span_m": 1200e-6})
        assert mapped.succeeded
        summary = mapped.summary
        assert summary["posts_found"] == 4
        teeth = summary["tooth_observations"]
        frame = summary["carrier_frame"]

        twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
        walked = engine.run(
            InspectFlanks(),
            {
                "post_centers_m": [tooth["center"]["x"] for tooth in teeth],
                "flank_half_widths_m": [tooth["width_m"] / 2.0 for tooth in teeth],
                "edge_y_m": frame["origin"]["y"],
            },
        )
    finally:
        twin.close()

    assert walked.succeeded
    assert walked.summary["lamellae_found"] == 2


def test_each_mapped_post_uses_its_own_flank_half_width(tmp_path: Path) -> None:
    """A narrow measured post must be walked at its measured flank, not a wide neighbour's."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5,
            sample="half_grid",
            lamella_count=0,
            carrier="measured-10gm04",
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(StagePosition(x=-101 * _UM, y=250 * _UM))
    params = InspectFlanks.Params(
        post_centers_m=[-101 * _UM, 100 * _UM],
        flank_half_widths_m=[37.5 * _UM, 40.0 * _UM],
        edge_y_m=-110 * _UM,
        total_frames=48,
    )
    try:
        messages, _summary = run_scripted(
            InspectFlanks().plan(params),
            twin_responder(twin, tally={"frames": 0, "travel_m": 0.0}, survey_contract=_CONTRACT),
        )
    finally:
        twin.close()

    flank_marks = [
        message
        for message in messages
        if isinstance(message, Mark) and message.label == "flank walk"
    ]
    walked_xs = {round(float(message.fields["x_m"]) / _UM, 1) for message in flank_marks}
    assert {-138.5, -63.5, 60.0, 140.0} <= walked_xs
    assert -143.0 not in walked_xs


def test_per_post_flank_widths_must_match_the_mapped_centers() -> None:
    """A width list without a one-to-one center mapping would misplace a walk."""
    with pytest.raises(ValueError, match="one width per post center"):
        InspectFlanks.Params(
            post_centers_m=[-101 * _UM, 100 * _UM],
            flank_half_widths_m=[37.5 * _UM],
        )


@pytest.mark.parametrize("width", (float("nan"), float("inf"), -float("inf")))
def test_per_post_flank_widths_must_be_finite(width: float) -> None:
    """Non-finite geometry must not reach a motion plan."""
    with pytest.raises(ValueError, match="finite"):
        InspectFlanks.Params(post_centers_m=[0.0], flank_half_widths_m=[width])


# -- rotation-native input: the geometry R2 measured, not stage-axis scalars ------


def _native_geometry() -> dict:
    """The sparse recipe's published shape: a carrier line and per-tooth roots."""
    return {
        "carrier_line": {
            "anchor": {"x": -450 * _UM, "y": 0.0},
            "tangent": [1.0, 0.0],
            "outward": [0.0, 1.0],
        },
        "teeth": [
            {
                "departure_root": {"x": -480 * _UM, "y": 0.0},
                "return_root": {"x": -420 * _UM, "y": 0.0},
            }
        ],
    }


def test_native_geometry_is_a_complete_params_payload() -> None:
    """R2's measured carrier line plus tooth roots is a full R3 input."""
    params = InspectFlanks.Params.model_validate(_native_geometry())
    assert params.carrier_line is not None
    assert len(params.teeth) == 1


def test_native_geometry_and_scalar_axes_are_mutually_exclusive() -> None:
    """Measured geometry and legacy stage-axis scalars answer the same question."""
    with pytest.raises(ValueError, match="either"):
        InspectFlanks.Params.model_validate(
            {**_native_geometry(), "post_centers_m": [-450 * _UM]}
        )
    with pytest.raises(ValueError, match="either"):
        InspectFlanks.Params.model_validate({**_native_geometry(), "edge_y_m": 5 * _UM})


def test_native_carrier_line_requires_teeth_and_teeth_require_the_line() -> None:
    """Half a geometry hand-off is a bug upstream, not a walkable input."""
    line_only = {k: v for k, v in _native_geometry().items() if k != "teeth"}
    with pytest.raises(ValueError, match="teeth"):
        InspectFlanks.Params.model_validate(line_only)
    teeth_only = {k: v for k, v in _native_geometry().items() if k != "carrier_line"}
    with pytest.raises(ValueError, match="carrier_line"):
        InspectFlanks.Params.model_validate(teeth_only)


def test_native_roots_must_carry_both_stage_axes() -> None:
    """A root with an unset axis cannot define a flank line."""
    payload = _native_geometry()
    payload["teeth"][0]["departure_root"] = {"x": -480 * _UM}
    with pytest.raises(ValueError, match="x and y"):
        InspectFlanks.Params.model_validate(payload)


def test_native_seating_beyond_thirty_degrees_is_refused() -> None:
    """The per-row contour needs a mostly vertical flank in the frame."""
    payload = _native_geometry()
    payload["carrier_line"]["tangent"] = [0.5, math.sqrt(3) / 2]  # 60° seating
    payload["carrier_line"]["outward"] = [-math.sqrt(3) / 2, 0.5]
    with pytest.raises(ValueError, match="30"):
        InspectFlanks.Params.model_validate(payload)


# What R2 measures is the RENDERED boundary: the post's geometric half-width
# plus the 12 µm support ridge around it — the same 30 + 12 the legacy
# `_FLANK_HALF_M` encodes.
_RIDGE_M = 12 * _UM


def _native_truth_geometry(sample: HalfGridSample) -> dict:
    """R2's published geometry, derived from ground truth for the test only."""
    boxes = sample.post_shapes
    ux, uy = boxes[0].ux, boxes[0].uy
    nx, ny = -uy, ux
    teeth = []
    for box in boxes:
        base_x, base_y = box.cx - box.half_v * nx, box.cy - box.half_v * ny
        half_face = box.half_u + _RIDGE_M
        teeth.append(
            {
                "departure_root": {
                    "x": base_x - half_face * ux,
                    "y": base_y - half_face * uy,
                },
                "return_root": {
                    "x": base_x + half_face * ux,
                    "y": base_y + half_face * uy,
                },
            }
        )
    anchor = boxes[0]
    return {
        "carrier_line": {
            "anchor": {
                "x": anchor.cx - anchor.half_v * nx,
                "y": anchor.cy - anchor.half_v * ny,
            },
            "tangent": [ux, uy],
            "outward": [nx, ny],
        },
        "teeth": teeth,
    }


def test_the_measured_geometry_walks_a_rotated_mount(tmp_path: Path) -> None:
    """The whole point of the native input: a 13° seating changes nothing.

    The walk follows the measured outward normal from each measured root, so
    the same two lamellae come back on the same teeth and the same flanks as
    an unrotated run — attributed by tooth index, not by a stage-x bucket
    that a rotated mount no longer has.
    """
    rotation = math.radians(13.0)
    sample = HalfGridSample(seed=5, lamella_count=2, rotation_rad=rotation)
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5, sample="half_grid", lamella_count=2, carrier_rotation_rad=rotation,
            models={"cold_feg": False},  # the walk's numbers were measured at a steady current
        )
    )
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
    try:
        result = engine.run(InspectFlanks(), _native_truth_geometry(sample))
    finally:
        twin.close()

    summary = result.summary
    assert summary["lamellae_found"] == 2
    geometry = _native_truth_geometry(sample)
    expected = set()
    for post, box in zip(sample.lamella_posts, sample.lamella_shapes, strict=True):
        roots = geometry["teeth"][post]
        to_departure = math.hypot(
            box.cx - roots["departure_root"]["x"], box.cy - roots["departure_root"]["y"]
        )
        to_return = math.hypot(
            box.cx - roots["return_root"]["x"], box.cy - roots["return_root"]["y"]
        )
        expected.add((post, "departure" if to_departure < to_return else "return"))
    assert {(f["tooth_index"], f["flank"]) for f in summary["lamellae"]} == expected

    shapes = dict(zip(sample.lamella_posts, sample.lamella_shapes, strict=True))
    for finding in summary["lamellae"]:
        box = shapes[finding["tooth_index"]]
        assert math.hypot(
            finding["flank_x_m"] - box.cx, finding["center_y_m"] - box.cy
        ) < 20 * _UM


def test_the_native_walk_refuses_unverified_scan_rotation(tmp_path: Path) -> None:
    """Scan rotation is an instrument state, seating is a measurement.

    The measured geometry is expressed in stage coordinates at zero scan
    rotation. A frame acquired with the scan rotated would silently shear
    every contour against it, so the native walk verifies each frame's own
    metadata the way the sparse R2 recipe does, instead of trusting that
    nobody touched the column.
    """
    from dataclasses import replace as dataclass_replace

    rotation = math.radians(13.0)
    sample = HalfGridSample(seed=5, lamella_count=2, rotation_rad=rotation)
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5, sample="half_grid", lamella_count=2, carrier_rotation_rad=rotation
        )
    )
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=350 * _UM))
    recipe = InspectFlanks()
    params = recipe.Params.model_validate(_native_truth_geometry(sample))
    base = twin_responder(twin, tally={"frames": 0, "travel_m": 0.0}, survey_contract=_CONTRACT)

    def respond_with_rotated_scan(msg):
        reply = base(msg)
        if isinstance(msg, Acquire):
            reply = [
                dataclass_replace(
                    frame,
                    metadata=frame.metadata.model_copy(update={"scan_rotation_rad": 0.05}),
                )
                for frame in reply
            ]
        return reply

    try:
        with pytest.raises(RecipeError, match="scan rotation"):
            run_scripted(recipe.plan(params), respond_with_rotated_scan)
    finally:
        twin.close()


def test_the_params_form_can_render_the_walk(qtbot) -> None:
    """The recipe is offered in the console, so its schema has to render.

    ``post_centers_m`` is a list, which is not a field type the generated
    form has a widget for — it must be skipped rather than crash the dock.
    """
    from autoacem.qtui.forms import ParamsForm

    form = ParamsForm(InspectFlanks.Params.model_json_schema())
    qtbot.addWidget(form)
    values = form.values()
    assert values["flank_half_width_m"] == pytest.approx(42e-6)
    assert values["min_thin_ratio"] == pytest.approx(3.0)


def test_flank_budget_caps_references_and_walk_together(tmp_path: Path) -> None:
    """Reference scans and both flanks spend one shared top-level budget."""
    params = {
        **_all_posts(),
        "post_centers_m": _all_posts()["post_centers_m"][:1],
        "total_frames": 10,
    }
    result = _walk(tmp_path, params)

    summary = result.summary
    assert result.succeeded
    assert summary["total_frames"] == 10
    assert summary["reference_frames"] == 2
    assert summary["walk_frames"] == 8
    assert summary["termination"] == "budget_exhausted"
    assert summary["unused_frames"] == 0


def test_flank_walk_clips_diagonal_targets_to_the_contract_circle(tmp_path: Path) -> None:
    """A radial envelope is narrower than the axis box near its diagonal."""
    contract = SurveyContract.for_testing(radius_m=400 * _UM)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=0))
    store = DataStore(tmp_path)
    engine = Engine(twin, store, EventBus(), survey_contract=contract)
    twin.set_field_of_view(22.4 * _UM)
    try:
        result = engine.run(
            InspectFlanks(),
            {
                "post_centers_m": [350 * _UM],
                "flank_half_width_m": 20 * _UM,
                "total_frames": 40,
            },
        )
    finally:
        twin.close()

    assert result.succeeded
    frames = [frame for key in result.data_keys for frame in store.get_frames(key)]
    assert frames
    assert all(
        math.hypot(float(frame.metadata.stage.x), float(frame.metadata.stage.y))
        <= contract.stage_envelope.radius_m + 1e-12
        for frame in frames
    )
    assert result.summary["walk_frames"] < 22
