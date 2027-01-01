"""A carrier that is not parallel to a stage axis.

A FIB lift-out grid is glued to a holder and the holder goes into the column at
whatever rotation it goes in at, so the flat edge is not generally along a
stage axis. These tests pin the twin's ability to *pose* that question — the
survey recipes are the same as on a straight carrier, only the world and its
execution/scoring adapters.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin_samples import MEASURED_10GM04, HalfGridSample
from autoacem.config import TwinBackendConfig
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _window(half_um: float, n: int, cx_um: float = 0.0, cy_um: float = 0.0):
    """Two ascending axes centred on a point, in metres."""
    xs = np.linspace(cx_um - half_um, cx_um + half_um, n) * _UM
    ys = np.linspace(cy_um - half_um, cy_um + half_um, n) * _UM
    return xs, ys


def _rendered_edge_angle_deg(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
    """Fit the flat edge: per column, the highest row that still reads metal.

    ``ys`` ascends and metal fills low y, so the boundary is the LAST metal row.
    Columns whose metal runs to the top of the window are posts, not the flat
    edge, and are dropped.

    A rotated window can still graze a *neighbouring* post's support ridge
    without its column reaching the window top, and that ridge is a high-
    leverage outlier for the fit below: it sits far above the flat edge, so
    a handful of such columns can drag a least-squares slope well off the
    true angle. A post stands 190 um proud of the flat edge, so a column
    whose topmost-metal row is well above the median is a post or its ridge,
    not the edge this function is trying to measure, and is dropped too.
    """
    pts_x: list[float] = []
    pts_y: list[float] = []
    for col in range(field.shape[1]):
        column = field[:, col]
        metal = np.where(column > 0.5)[0]
        if metal.size == 0 or metal.max() == column.size - 1:
            continue
        pts_x.append(float(xs[col]))
        pts_y.append(float(ys[metal.max()]))
    assert len(pts_x) >= 8, "the window did not contain enough flat edge to fit"
    xs_a = np.asarray(pts_x)
    ys_a = np.asarray(pts_y)
    # A post stands 190 um proud of the flat edge, so a column standing well
    # above the median is a post or its support ridge, not the edge this is
    # fitting. Without this the ridge of a neighbouring post leverages the fit.
    keep = ys_a <= float(np.median(ys_a)) + 30.0 * _UM
    assert keep.sum() >= 8, "the window was mostly posts"
    slope = np.polyfit(xs_a[keep], ys_a[keep], 1)[0]
    return float(np.degrees(np.arctan(slope)))


def test_zero_rotation_renders_exactly_what_it_always_did() -> None:
    """The insertion must be non-breaking, not merely close.

    Every number in DESIGN.md §3.6-§3.9 was measured at zero rotation. A
    transform that is correct but not bit-identical would silently move all of
    them, so this is an equality assertion and not an approximation.
    """
    xs, ys = _window(400.0, 128)
    two_arg = HalfGridSample(5, 2).render(xs, ys)
    explicit_zero = HalfGridSample(5, 2, 0.0).render(xs, ys)
    assert np.array_equal(two_arg, explicit_zero)


@pytest.mark.parametrize("degrees", [10.0, 30.0, 45.0])
def test_the_rendered_flat_edge_sits_at_the_requested_angle(degrees: float) -> None:
    """The carrier turns; nothing else has to know."""
    xs, ys = _window(160.0, 192, cx_um=-450.0, cy_um=0.0)
    field = HalfGridSample(5, 2, math.radians(degrees)).render(xs, ys)
    assert _rendered_edge_angle_deg(field, xs, ys) == pytest.approx(degrees, abs=1.5)


def test_a_rotated_carrier_still_renders_the_same_material_levels() -> None:
    """Rotation is a coordinate change, so no new level may appear."""
    xs, ys = _window(400.0, 128)
    flat = HalfGridSample(5, 2, 0.0).render(xs, ys)
    turned = HalfGridSample(5, 2, math.radians(30.0)).render(xs, ys)
    assert turned.shape == flat.shape
    assert turned.min() >= 0.0
    assert turned.max() <= flat.max() + 1e-9


def test_an_oriented_post_agrees_with_the_old_box_when_nothing_is_rotated() -> None:
    """The rotated ground truth must reproduce the unrotated one exactly at zero."""
    sample = HalfGridSample(5, 2, 0.0)
    for shape, box in zip(sample.post_shapes, sample.post_boxes, strict=True):
        assert shape.aabb() == pytest.approx(box, abs=1e-12)
        assert (shape.ux, shape.uy) == pytest.approx((1.0, 0.0), abs=1e-12)


def test_an_oriented_post_turns_with_the_carrier() -> None:
    """The rectangle rotates; it does not grow."""
    turned = HalfGridSample(5, 2, math.radians(30.0)).post_shapes
    flat = HalfGridSample(5, 2, 0.0).post_shapes
    for a, b in zip(turned, flat, strict=True):
        # Same rectangle, turned: extents are invariant, the axis is not.
        assert (a.half_u, a.half_v) == pytest.approx((b.half_u, b.half_v))
        assert math.degrees(math.atan2(a.uy, a.ux)) == pytest.approx(30.0)
        # And the centre has moved onto the rotated edge.
        assert (a.cx, a.cy) != pytest.approx((b.cx, b.cy))


def test_silhouette_uses_the_exact_13_degree_mount_transform_without_inflation() -> None:
    rotation = math.radians(13.0)
    offset_x = 83 * _UM
    offset_y = -47 * _UM
    flat = HalfGridSample(seed=5, lamella_count=0, profile=MEASURED_10GM04)
    mounted = HalfGridSample(
        seed=91,
        lamella_count=4,
        rotation_rad=rotation,
        profile=MEASURED_10GM04,
        mount_offset_x_m=offset_x,
        mount_offset_y_m=offset_y,
    )
    flat_path = np.asarray(flat.carrier_silhouette_m())
    mounted_path = np.asarray(mounted.carrier_silhouette_m())
    c, s = math.cos(rotation), math.sin(rotation)
    expected = np.column_stack(
        (
            c * flat_path[:, 0] - s * flat_path[:, 1] + offset_x,
            s * flat_path[:, 0] + c * flat_path[:, 1] + offset_y,
        )
    )

    np.testing.assert_allclose(mounted_path, expected, rtol=0.0, atol=1e-15)
    # Every segment length is rotation/translation invariant; an AABB-based
    # outline would inflate at least the post flanks and tips at 13 degrees.
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(mounted_path, axis=0), axis=1),
        np.linalg.norm(np.diff(flat_path, axis=0), axis=1),
        rtol=0.0,
        atol=1e-15,
    )


def test_the_axis_aligned_hull_of_a_turned_post_is_much_bigger_than_the_post() -> None:
    """Why the scorer cannot keep using boxes — the number that forces the order."""
    shape = HalfGridSample(5, 2, math.radians(30.0)).post_shapes[0]
    x0, y0, x1, y1 = shape.aabb()
    true_area = (2 * shape.half_u) * (2 * shape.half_v)
    assert (x1 - x0) * (y1 - y0) / true_area == pytest.approx(2.51, abs=0.02)


def test_the_axis_aligned_accessors_refuse_a_rotated_carrier() -> None:
    """A silent lie is the failure mode this whole increment exists to remove."""
    sample = HalfGridSample(5, 2, math.radians(30.0))
    with pytest.raises(ValueError, match="post_shapes"):
        _ = sample.post_boxes
    with pytest.raises(ValueError, match="lamella_shapes"):
        _ = sample.lamella_boxes
    # The sites are digests of those boxes and lie the same way — post_sites
    # is carrier-frame x with no y at all. Each names *itself* before naming
    # the replacement, so the traceback blames the accessor the caller
    # actually touched rather than one it never called.
    with pytest.raises(ValueError, match="post_sites.*post_shapes"):
        _ = sample.post_sites
    with pytest.raises(ValueError, match="lamella_sites.*lamella_shapes"):
        _ = sample.lamella_sites


def test_an_oriented_lamella_window_agrees_with_the_old_box_at_zero() -> None:
    sample = HalfGridSample(5, 2, 0.0)
    for shape, box in zip(sample.lamella_shapes, sample.lamella_boxes, strict=True):
        assert shape.aabb() == pytest.approx(box, abs=1e-12)


from autoacem.sim.edge_search import lamellae_imaged, posts_imaged


def test_the_scorer_is_unchanged_on_an_unrotated_carrier() -> None:
    """The regression gate: every published survey number was measured here."""
    sample = HalfGridSample(5, 2, 0.0)
    fov = 22.4 * _UM
    on_post = [(sample.post_shapes[1].cx, sample.post_shapes[1].cy)]
    assert posts_imaged(sample, on_post, fov) == [1]
    far_away = [(2.0e-3, 2.0e-3)]
    assert posts_imaged(sample, far_away, fov) == []


def test_a_frame_in_an_empty_corner_of_the_hull_is_not_credited() -> None:
    """The whole point of the increment, as one assertion.

    A corner of a rotated post's axis-aligned hull is vacuum. The old interval
    test called that "imaged tooth 0"; the separating-axis test does not.
    """
    sample = HalfGridSample(5, 2, math.radians(30.0))
    shape = sample.post_shapes[0]
    x0, _y0, _x1, y1 = shape.aabb()
    # The hull corner furthest from the rectangle's own axis, nudged inside.
    corner = [(x0 + 3 * _UM, y1 - 3 * _UM)]
    assert posts_imaged(sample, corner, 1e-9) == []
    # ...while the rectangle's own centre still is.
    assert posts_imaged(sample, [(shape.cx, shape.cy)], 1e-9) == [0]


def test_a_lamella_window_is_scored_as_the_rectangle_it_is() -> None:
    sample = HalfGridSample(5, 2, math.radians(30.0))
    shape = sample.lamella_shapes[0]
    assert lamellae_imaged(sample, [(shape.cx, shape.cy)], 1e-9) == [0]
    x0, _y0, _x1, y1 = shape.aabb()
    assert lamellae_imaged(sample, [(x0 + 1e-7, y1 - 1e-7)], 1e-9) == []


from autoacem.recipes import FindCarrierEdge
from autoacem.sim.edge_search import Scenario, run_rung, run_trial


def test_a_scenario_can_ask_the_rotated_question_at_all() -> None:
    """Until now the world the column actually presents was inexpressible."""
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM,
                        rotation_rad=math.radians(20.0))
    outcome = run_trial(
        scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
    )
    assert outcome.scenario.rotation_rad == pytest.approx(math.radians(20.0))
    assert outcome.frames > 0


def test_the_edge_error_is_a_perpendicular_distance_not_a_y_offset() -> None:
    """abs(anchor_y) measures distance to y = 0 — a line the carrier is not on.

    The flat edge passes through the origin at the carrier's angle, so the
    honest error is the anchor's distance from that line: |anchor . n|, with n
    the edge normal. abs(anchor_y) is not that error scaled by anything: for
    an anchor sitting exactly on the turned edge it equals
    abs(x * tan(theta)), growing with how far along the edge the anchor sits.
    (The quantity that does equal the error over cos(theta) is
    abs(y - x * tan(theta)).) The assertions below show the split concretely:
    this anchor lands within 10 um of the true edge while its abs(y) exceeds
    100 um.
    """
    degrees = 45.0
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM,
                        rotation_rad=math.radians(degrees))
    outcome = run_trial(
        scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
    )
    if not outcome.edge_found:
        pytest.skip("this park did not anchor; the metric is only defined for an anchor")
    normal = (-math.sin(math.radians(degrees)), math.cos(math.radians(degrees)))
    expected = abs(outcome.anchor_x_m * normal[0] + outcome.anchor_y_m * normal[1])
    assert outcome.flat_edge_error_m == pytest.approx(expected, abs=1e-12)
    # The assertion above is only self-consistency: it recomputes "expected"
    # from the very anchor run_trial fed into _flat_edge_error, so a twin that
    # silently dropped carrier_rotation_rad and an error formula that dropped
    # rotation_rad would agree with each other and pass this just as well. A
    # quantity that could not agree without the twin actually being turned:
    # the anchor's distance to the TRUE (45 degree) edge must be small, while
    # its distance to the UNROTATED line y = 0 must be large. A search run
    # against an unturned twin would anchor near y = 0 and fail the second
    # assertion; a formula evaluated at rotation 0 on that same anchor would
    # then also read close to zero, not far — so nothing can make both of
    # these hold at once except a twin that was really seated at 45 degrees.
    assert expected < 10 * _UM, "the anchor should sit close to the real, rotated edge"
    assert abs(outcome.anchor_y_m) > 100 * _UM, (
        "the same anchor should be far from the unrotated line y = 0 — "
        "otherwise the twin was never actually turned"
    )


def test_a_rotated_anchor_still_straddles_the_scoring_truth() -> None:
    """straddles_truth is rendered from a SEPARATE HalfGridSample construction
    than the twin the search walked (edge_search.py's scoring ``sample``, not
    the twin's own). If that scoring sample were not threaded with the same
    rotation, it would be looking at a different world than the one the
    search actually anchored on: a genuine anchor on the real, turned edge
    would land off the (wrongly unrotated) boundary the scorer checks against,
    and straddles_truth would read False for a run that got the right answer.
    """
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM,
                        rotation_rad=math.radians(45.0))
    outcome = run_trial(
        scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
    )
    if not outcome.edge_found:
        pytest.skip("this park did not anchor; straddling is only defined for an anchor")
    assert outcome.straddles_truth is True


def test_run_rung_also_walks_the_carrier_it_was_actually_told_about() -> None:
    """run_rung builds its own TwinBackendConfig, a separate construction from
    run_trial's — nothing that drives run_trial exercises it. Before this
    test, nothing anywhere called run_rung at a nonzero rotation, so a
    dropped ``carrier_rotation_rad`` at that second call site would have
    failed nothing in the suite.
    """
    degrees = 45.0
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM,
                        rotation_rad=math.radians(degrees))
    params = FindCarrierEdge.Params(pattern="ray_geometric", step_m=200 * _UM, max_frames=80)
    run = run_rung(scenario, FindCarrierEdge(), params, survey_contract=_CONTRACT)
    if not run.succeeded:
        pytest.skip("this park did not anchor; the metric is only defined for an anchor")
    anchor_x = run.summary["anchor_x_m"]
    anchor_y = run.summary["anchor_y_m"]
    normal = (-math.sin(math.radians(degrees)), math.cos(math.radians(degrees)))
    perpendicular = abs(anchor_x * normal[0] + anchor_y * normal[1])
    assert perpendicular < 10 * _UM, "the anchor should sit close to the real, rotated edge"
    assert abs(anchor_y) > 100 * _UM, (
        "the same anchor should be far from the unrotated line y = 0 — "
        "otherwise run_rung's own twin was never actually turned"
    )


def test_rotated_mount_translation_is_shared_by_trial_render_and_truth() -> None:
    degrees = 45.0
    rotation = math.radians(degrees)
    offset_x = 83 * _UM
    offset_y = -47 * _UM
    base_scenario = Scenario(
        seed=5,
        park_x_m=-450 * _UM,
        park_y_m=350 * _UM,
        rotation_rad=rotation,
    )
    shifted_scenario = Scenario(
        seed=5,
        park_x_m=base_scenario.park_x_m + offset_x,
        park_y_m=base_scenario.park_y_m + offset_y,
        rotation_rad=rotation,
    )
    common = {
        "seed": 5,
        "sample": "half_grid",
        "lamella_count": 2,
        "carrier_rotation_rad": rotation,
        "stage_travel_m": 2e-3,
        "time_scale": 0.0,
    }
    base = run_trial(
        base_scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
        twin_config=TwinBackendConfig(**common),
    )
    shifted = run_trial(
        shifted_scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
        twin_config=TwinBackendConfig(
            **common,
            mount_offset_x_m=offset_x,
            mount_offset_y_m=offset_y,
        ),
    )

    assert base.edge_found and shifted.edge_found
    assert shifted.frames == base.frames
    assert shifted.travel_m == pytest.approx(base.travel_m)
    assert shifted.anchor_x_m == pytest.approx(base.anchor_x_m + offset_x)
    assert shifted.anchor_y_m == pytest.approx(base.anchor_y_m + offset_y)
    assert shifted.flat_edge_error_m == pytest.approx(base.flat_edge_error_m, abs=1e-12)
    assert shifted.straddles_truth == base.straddles_truth is True
    assert shifted.posts_imaged == base.posts_imaged
    assert shifted.lamellae_imaged == base.lamellae_imaged


def test_run_rung_accepts_the_same_exact_offset_world_as_run_trial() -> None:
    rotation = math.radians(45.0)
    offset_x = 83 * _UM
    offset_y = -47 * _UM
    scenario = Scenario(
        seed=5,
        park_x_m=-450 * _UM + offset_x,
        park_y_m=350 * _UM + offset_y,
        rotation_rad=rotation,
    )
    params = FindCarrierEdge.Params(pattern="ray_geometric", step_m=200 * _UM, max_frames=80)
    config = TwinBackendConfig(
        seed=5,
        sample="half_grid",
        lamella_count=2,
        carrier_rotation_rad=rotation,
        stage_travel_m=2e-3,
        mount_offset_x_m=offset_x,
        mount_offset_y_m=offset_y,
        time_scale=0.0,
    )

    run = run_rung(
        scenario,
        FindCarrierEdge(),
        params,
        survey_contract=_CONTRACT,
        twin_config=config,
    )

    assert run.succeeded
    normal = (-math.sin(rotation), math.cos(rotation))
    relative_x = run.summary["anchor_x_m"] - offset_x
    relative_y = run.summary["anchor_y_m"] - offset_y
    assert abs(relative_x * normal[0] + relative_y * normal[1]) < 10 * _UM


def test_run_rung_rejects_a_twin_config_for_a_different_scenario() -> None:
    scenario = Scenario(seed=5, park_x_m=0.0, park_y_m=0.0)
    params = FindCarrierEdge.Params(max_frames=8)
    wrong = TwinBackendConfig(seed=6, sample="half_grid", lamella_count=2)

    with pytest.raises(ValueError, match="exact Scenario half-grid world"):
        run_rung(
            scenario,
            FindCarrierEdge(),
            params,
            survey_contract=_CONTRACT,
            twin_config=wrong,
        )


def test_zero_rotation_leaves_the_error_metric_exactly_where_it_was() -> None:
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM)
    outcome = run_trial(
        scenario,
        "ray_geometric",
        step_m=200 * _UM,
        max_frames=80,
        survey_contract=_CONTRACT,
    )
    assert outcome.flat_edge_error_m == pytest.approx(abs(outcome.anchor_y_m), abs=1e-12)


def test_bench_search_accepts_a_seated_carrier(capsys) -> None:
    """The headless benchmark has to be able to ask, or nothing can be tuned."""
    from autoacem.cli import main

    assert main(["bench-search", "--legacy-unbounded", "--trials", "2", "--pattern",
                 "ray_geometric", "--max-frames", "20", "--rotation-deg", "20"]) == 0
    printed = capsys.readouterr().out
    assert "20 deg" in printed or "rotation" in printed.lower()


def test_bench_search_refuses_an_impossible_rotation_like_any_other_bad_flag(
    capsys,
) -> None:
    """A seating outside +/-180 degrees is an operator typo, not a traceback.

    The twin's config bounds the rotation to +/-pi, so without a check of its
    own the command printed its header and then escaped main() as a raw
    pydantic ValidationError from deep inside the sweep. House style is the
    unknown-pattern branch a few lines above it: say what is wrong on stderr
    and return 1.
    """
    from autoacem.cli import main

    assert main(["bench-search", "--legacy-unbounded", "--trials", "2", "--pattern",
                 "ray_geometric", "--max-frames", "20", "--rotation-deg", "200"]) == 1
    captured = capsys.readouterr()
    assert "rotation" in captured.err.lower()
