"""The measured 10GM04 morphology as a swappable world.

Two claims are pinned here. First, the vendor stand-in world is pixel-for-pixel
what it was before the profile existed. The digests canonicalise normalised intensity
to one part per million and geometry to one picometre because NumPy's ufuncs
can differ by a few float64 ulps across platforms. Second, the measured world
actually carries the measured morphology: uneven pitch, two post width classes,
an offset chord, end walls.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope, carrier_detector_signal
from autoacem.adapters.twin_samples import (
    MEASURED_10GM04,
    VENDOR_STANDIN,
    GridProfile,
    HalfGridSample,
    PostSpec,
    grid_profile,
)
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import ScanSettings, StagePosition
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_CANONICAL_INTENSITY_SCALE = 1_000_000
_CANONICAL_GEOMETRY_SCALE = 1_000_000_000_000


def _digest(sample: HalfGridSample, xs: np.ndarray, ys: np.ndarray) -> str:
    field = sample.render(xs, ys)
    canonical = np.rint(field * _CANONICAL_INTENSITY_SCALE).astype("<i8")
    return hashlib.sha256(np.ascontiguousarray(canonical).tobytes()).hexdigest()


def _shape_digest(shapes) -> str:
    flat = np.asarray([(b.cx, b.cy, b.half_u, b.half_v, b.ux, b.uy) for b in shapes])
    canonical = np.rint(flat * _CANONICAL_GEOMETRY_SCALE).astype("<i8")
    return hashlib.sha256(np.ascontiguousarray(canonical).tobytes()).hexdigest()[:16]


# Captured from the renderer as it was before grid profiles, with the exact
# grids below. These pin the refactor that introduced GridProfile: the vendor
# world must render the SAME PIXELS it did before. Raw float64
# bytes are not a portable golden: ``np.sin`` and ``np.hypot`` differ by a
# few ulps between macOS/arm64 and Linux/x86_64. The one-part-per-million
# canonicalisation above is over five orders of magnitude tighter than any
# material-level separation while remaining identical on both platforms.
# If a future NumPy change breaks it, compare the arrays before regenerating:
#
#   from tests.test_grid_profile import _digest, _shape_digest, _GRIDS
#   s = HalfGridSample(seed=SEED, lamella_count=LAM, rotation_rad=ROT)
#   _digest(s, *_GRIDS["coarse"]); _digest(s, *_GRIDS["fine"])
_GRIDS = {
    "coarse": (np.linspace(-1.6e-3, 1.6e-3, 801), np.linspace(-1.6e-3, 0.4e-3, 501)),
    "fine": (np.linspace(-800e-6, 800e-6, 3201), np.linspace(-80e-6, 220e-6, 601)),
}
_GOLDEN = {
    (5, 2, 0.0): (
        "614267dfc1197919fa6b5be8cf7cdd7d1c966af6fb9c86620ce63998345b030d",
        "e7ab03c38d7ca475b0acff103ff648bcd875ed96987e2cc4a6fd2e0a719ba332",
        "566aa198468fa1c9",
        "cfbcb904cb0ce797",
    ),
    (5, 2, 0.3): (
        "9b1e0e38bda18da6da2e4f764d1e7508f031c68fd8623b37cfe2e55d3f501358",
        "76feeb17aef4bfeeb423059f52e1e98cf7a3785f9d31b1890ac14f843f680e9d",
        "6b1dcbef29c598a1",
        "f696d1bc54c6a82f",
    ),
    (7, 4, 0.0): (
        "357e37cd8ea22548ebd89af08635a6fc678f025f6bb21be5e4e878e62e898aa6",
        "23df582d9443570e7cc17bade573650b607144be6c637dc331655d6ff41e127c",
        "566aa198468fa1c9",
        "e11152891b82c186",
    ),
    (0, 0, -1.2): (
        "d1859e2d2b643623f0da68ed19641695164158b370f81a79dd4370ed1ece912d",
        "a00164460b0c7a0fa9d0e7a64b7d9cd47f8c74994841fe6456a88fde7c19e988",
        "02bf8f967d4583d6",
        "e3b0c44298fc1c14",
    ),
}


@pytest.mark.parametrize(("seed", "lamellae", "rotation"), sorted(_GOLDEN))
def test_the_vendor_world_matches_the_pre_profile_render(seed, lamellae, rotation) -> None:
    """The default profile preserves pre-profile pixels to one part per million."""
    coarse, fine, posts, lamellae_hash = _GOLDEN[(seed, lamellae, rotation)]
    sample = HalfGridSample(seed=seed, lamella_count=lamellae, rotation_rad=rotation)
    assert sample.profile is VENDOR_STANDIN
    assert _digest(sample, *_GRIDS["coarse"]) == coarse
    assert _digest(sample, *_GRIDS["fine"]) == fine
    assert _shape_digest(sample.post_shapes) == posts
    assert _shape_digest(sample.lamella_shapes) == lamellae_hash


def test_the_vendor_profile_is_the_old_constants() -> None:
    """The stand-in as data equals the stand-in as constants, term for term."""
    assert VENDOR_STANDIN.disc_radius_m == pytest.approx(1.525e-3)
    assert VENDOR_STANDIN.chord_offset_m == 0.0
    assert VENDOR_STANDIN.wall_inner_x_m is None
    assert VENDOR_STANDIN.chord_half_length_m == pytest.approx(1.525e-3)
    xs = [post.x_center_m for post in VENDOR_STANDIN.posts]
    assert xs == pytest.approx([-675e-6, -225e-6, 225e-6, 675e-6])
    for post in VENDOR_STANDIN.posts:
        assert post.half_width_m == pytest.approx(30e-6)
        assert post.height_m == pytest.approx(190e-6)


def test_the_measured_profile_carries_the_micrograph() -> None:
    """The micrograph as geometry: uneven pitch, two width classes, walls."""
    posts = MEASURED_10GM04.posts
    xs = [post.x_center_m for post in posts]
    assert xs == pytest.approx([-456e-6, -101e-6, 100e-6, 454e-6])
    gaps = np.diff(xs)
    # Uneven on purpose: an inner pair close together, an outer pair not.
    # Derived from the canonical x tuple.
    assert gaps == pytest.approx([355e-6, 201e-6, 354e-6])
    assert gaps.max() - gaps.min() > 100e-6, "a uniform pitch would be the old stand-in"
    widths = [2 * post.half_width_m for post in posts]
    # Two width classes: wide outer posts, narrow inner ones.
    assert widths == pytest.approx([110e-6, 51e-6, 56e-6, 108e-6])
    assert MEASURED_10GM04.disc_radius_m == pytest.approx(1498.5e-6)
    assert MEASURED_10GM04.chord_offset_m == pytest.approx(110e-6)
    assert MEASURED_10GM04.chord_half_length_m == pytest.approx(1494.5e-6, abs=0.1e-6)
    assert MEASURED_10GM04.wall_inner_x_m == pytest.approx(1075e-6)
    assert MEASURED_10GM04.wall_height_m == pytest.approx(380e-6)


def test_grid_profile_resolves_names_and_refuses_strangers() -> None:
    """One resolver, so the set of worlds that exist is one dictionary."""
    assert grid_profile("vendor") is VENDOR_STANDIN
    assert grid_profile("measured-10gm04") is MEASURED_10GM04
    with pytest.raises(ValueError, match="measured-10gm04"):
        grid_profile("half-remembered-grid")


def test_the_measured_render_has_walls_the_vendor_render_does_not() -> None:
    """The end walls are metal above the chord, from |x| = 1075 um to the rim."""
    measured = HalfGridSample(seed=5, lamella_count=2, profile=MEASURED_10GM04)
    vendor = HalfGridSample(seed=5, lamella_count=2)
    x = np.array([1200e-6])
    y = np.array([200e-6])
    assert float(measured.render(x, y)[0, 0]) > 0.9, "a wall is bulk metal"
    assert float(vendor.render(x, y)[0, 0]) == pytest.approx(0.0), (
        "the vendor world ends at its flat edge"
    )
    walls = measured.wall_shapes
    assert len(walls) == 2
    assert vendor.wall_shapes == []
    # The box is the INSCRIBED rectangle: its outer edge sits where the rim
    # is narrowest over the wall's height (the wall top), so every corner is
    # metal — the rim arc bulges past it lower down, never the reverse.
    profile = MEASURED_10GM04
    inscribed = math.sqrt(
        profile.disc_radius_m**2
        - (profile.wall_height_m - profile.chord_offset_m) ** 2
    )
    for wall in walls:
        x0, y0, x1, y1 = wall.aabb()
        assert min(abs(x0), abs(x1)) == pytest.approx(1075e-6)
        assert max(abs(x0), abs(x1)) == pytest.approx(inscribed)
        assert max(abs(x0), abs(x1)) < measured.chord_half_length_m
        # Stage frame: the mount pins the disc centre at the origin, so the
        # wall stands on the edge at -offset and tops out offset lower than
        # its carrier-frame height.
        assert y0 == pytest.approx(-profile.chord_offset_m)
        assert y1 == pytest.approx(profile.wall_height_m - profile.chord_offset_m)


def test_the_carrier_is_mounted_by_its_disc_centre() -> None:
    """The stage's reachable range is centred on the DISC CENTRE, so that
    is what sits at the stage origin — and the flat edge lands chord-offset BELOW it on the measured world, exactly through
    it on the vendor stand-in."""
    measured = HalfGridSample(seed=5, lamella_count=2, profile=MEASURED_10GM04)
    vendor = HalfGridSample(seed=5, lamella_count=2)
    assert vendor.flat_edge_y_m == 0.0
    assert measured.flat_edge_y_m == pytest.approx(-110e-6)
    x = np.array([0.0])
    # Straddle the edge at its mounted height, not at the origin.
    assert float(measured.render(x, np.array([-120e-6]))[0, 0]) > 0.9
    assert float(measured.render(x, np.array([-100e-6]))[0, 0]) == pytest.approx(0.0)
    # A frame at the origin is pure vacuum on the measured world: the old
    # "the origin straddles at every seating" identity is a vendor fact.
    assert float(measured.render(x, np.array([0.0]))[0, 0]) == pytest.approx(0.0)
    # Seated, the edge line keeps its perpendicular distance to the origin —
    # rotation is about the pinned disc centre.
    seated = HalfGridSample(seed=5, lamella_count=2, rotation_rad=0.7, profile=MEASURED_10GM04)
    (ax, ay), (bx, by) = seated.flat_edge_segment_m()
    ux, uy = bx - ax, by - ay
    norm = math.hypot(ux, uy)
    assert norm == pytest.approx(2 * MEASURED_10GM04.chord_half_length_m)
    distance = abs(ax * (-uy / norm) + ay * (ux / norm))
    assert distance == pytest.approx(110e-6)


def test_the_measured_chord_is_not_a_diameter() -> None:
    """The disc centre sits ~110 um on the vacuum side of the edge, so the
    rim pulls IN below the chord: a point just inside the vendor rim below
    its edge is already vacuum on the measured world."""
    measured = HalfGridSample(seed=5, lamella_count=2, profile=MEASURED_10GM04)
    vendor = HalfGridSample(seed=5, lamella_count=2)
    # Stage (1500, -170): carrier (1500, -60) on the measured world, where
    # the rim reaches only ~1489 um; the vendor rim at its own -170 um is
    # ~1515 um out. One point, two worlds, opposite answers.
    probe = (np.array([1500e-6]), np.array([-170e-6]))
    assert float(vendor.render(*probe)[0, 0]) > 0.9
    assert float(measured.render(*probe)[0, 0]) == pytest.approx(0.0)


def test_the_measured_bottom_is_a_cut_not_the_rim() -> None:
    """The metal ends at a second flat 1174 um below the edge (stage:
    -1284 um) — the stand-up cut the micrograph shows
    — well short of where the rim would be. The vendor world keeps its rim."""
    measured = HalfGridSample(seed=5, lamella_count=2, profile=MEASURED_10GM04)
    x = np.array([0.0])
    assert float(measured.render(x, np.array([-1260e-6]))[0, 0]) > 0.9
    assert float(measured.render(x, np.array([-1310e-6]))[0, 0]) == pytest.approx(0.0)
    vendor = HalfGridSample(seed=5, lamella_count=2)
    assert float(vendor.render(x, np.array([-1310e-6]))[0, 0]) > 0.9, (
        "the vendor disc still reaches its rim at -1525 um"
    )


def _silhouette_contains(
    silhouette: tuple[tuple[float, float], ...],
    point: tuple[float, float],
) -> bool:
    values = np.asarray(silhouette)
    return bool(np.any(np.all(np.isclose(values, point, rtol=0.0, atol=1e-15), axis=1)))


def test_carrier_silhouette_is_closed_finite_and_seed_independent() -> None:
    first = HalfGridSample(seed=1, lamella_count=0, profile=MEASURED_10GM04)
    second = HalfGridSample(seed=999, lamella_count=4, profile=MEASURED_10GM04)

    first_path = first.carrier_silhouette_m()
    second_path = second.carrier_silhouette_m()

    assert len(first_path) > 40
    assert first_path[0] == first_path[-1]
    assert np.isfinite(np.asarray(first_path)).all()
    assert first_path == second_path


def test_measured_silhouette_uses_real_teeth_walls_rim_and_bottom_cut() -> None:
    sample = HalfGridSample(seed=5, lamella_count=2, profile=MEASURED_10GM04)
    path = sample.carrier_silhouette_m()
    profile = MEASURED_10GM04

    # At zero rotation and mount offset, _to_stage shifts carrier y by the
    # chord offset because the stage origin is the disc centre.
    def stage_point(x_m: float, carrier_y_m: float) -> tuple[float, float]:
        return (x_m, carrier_y_m - profile.chord_offset_m)

    for post in profile.posts:
        for corner in (
            stage_point(post.x_center_m - post.half_width_m, 0.0),
            stage_point(post.x_center_m - post.half_width_m, post.height_m),
            stage_point(post.x_center_m + post.half_width_m, post.height_m),
            stage_point(post.x_center_m + post.half_width_m, 0.0),
        ):
            assert _silhouette_contains(path, corner)

    half_chord = profile.chord_half_length_m
    wall_outer = math.sqrt(
        profile.disc_radius_m**2
        - (profile.wall_height_m - profile.chord_offset_m) ** 2
    )
    bottom_x = math.sqrt(
        profile.disc_radius_m**2
        - (profile.bottom_cut_depth_m + profile.chord_offset_m) ** 2
    )
    for point in (
        stage_point(-half_chord, 0.0),
        stage_point(-wall_outer, profile.wall_height_m),
        stage_point(wall_outer, profile.wall_height_m),
        stage_point(half_chord, 0.0),
        stage_point(bottom_x, -profile.bottom_cut_depth_m),
        stage_point(-bottom_x, -profile.bottom_cut_depth_m),
    ):
        assert _silhouette_contains(path, point)

    stage_path = np.asarray(path)
    on_rim = np.isclose(
        np.hypot(stage_path[:, 0], stage_path[:, 1]),
        profile.disc_radius_m,
        rtol=0.0,
        atol=1e-12,
    )
    assert np.count_nonzero(on_rim) > 40, "both side boundaries are sampled rim arcs"
    bottom_right = np.array(stage_point(bottom_x, -profile.bottom_cut_depth_m))
    bottom_left = np.array(stage_point(-bottom_x, -profile.bottom_cut_depth_m))
    right_index = np.flatnonzero(
        np.all(np.isclose(stage_path, bottom_right, rtol=0.0, atol=1e-15), axis=1)
    ).item()
    np.testing.assert_allclose(stage_path[right_index + 1], bottom_left, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    "profile",
    (
        replace(
            VENDOR_STANDIN,
            name="invalid-chord",
            chord_offset_m=VENDOR_STANDIN.disc_radius_m,
        ),
        replace(
            VENDOR_STANDIN,
            name="invalid-cut",
            bottom_cut_depth_m=2.0 * VENDOR_STANDIN.disc_radius_m,
        ),
        replace(
            VENDOR_STANDIN,
            name="invalid-wall-height",
            wall_inner_x_m=0.75 * VENDOR_STANDIN.disc_radius_m,
            wall_height_m=2.0 * VENDOR_STANDIN.disc_radius_m,
        ),
        replace(
            VENDOR_STANDIN,
            name="zero-height-wall",
            wall_inner_x_m=0.75 * VENDOR_STANDIN.disc_radius_m,
            wall_height_m=0.0,
        ),
        replace(
            VENDOR_STANDIN,
            name="overlapping-posts",
            posts=(
                PostSpec(x_center_m=-0.1e-3, half_width_m=0.2e-3, height_m=0.4e-3),
                PostSpec(x_center_m=0.1e-3, half_width_m=0.2e-3, height_m=0.3e-3),
            ),
        ),
        replace(
            VENDOR_STANDIN,
            name="degenerate-post",
            posts=(PostSpec(x_center_m=0.0, half_width_m=0.0, height_m=0.2e-3),),
        ),
    ),
)
def test_carrier_silhouette_rejects_profiles_that_have_no_exterior_boundary(
    profile: GridProfile,
) -> None:
    with pytest.raises(ValueError, match="invalid carrier silhouette profile"):
        HalfGridSample(seed=5, lamella_count=0, profile=profile).carrier_silhouette_m()


def test_the_truth_boxes_and_the_render_describe_one_world() -> None:
    """Accessor and CSG must not drift: EVERY point of a drawn box is metal
    (corners included — a box whose corner hangs in vacuum is the lie the
    wall boxes once told), and just outside a post's flank is vacuum — at a
    seating angle, so the stage-frame accessors are exercised too."""
    sample = HalfGridSample(
        seed=5, lamella_count=0, rotation_rad=0.5, profile=MEASURED_10GM04
    )
    for box in [*sample.post_shapes, *sample.wall_shapes]:
        centre = float(sample.render(np.array([box.cx]), np.array([box.cy]))[0, 0])
        assert centre > 0.9, "the middle of a drawn box is bulk metal"
        # Corners, pulled 3 um inside the box so edge softness gets no vote.
        vx, vy = -box.uy, box.ux
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            u = su * (box.half_u - 3e-6)
            v = sv * (box.half_v - 3e-6)
            px = box.cx + u * box.ux + v * vx
            py = box.cy + u * box.uy + v * vy
            level = float(sample.render(np.array([px]), np.array([py]))[0, 0])
            assert level > 0.9, f"a truth-box corner sits in vacuum at ({px}, {py})"
    # A whisker past a post's flank (width + ridge) there is vacuum, at the
    # post's mid-height where no dot row or edge softness interferes.
    post = MEASURED_10GM04.posts[1]
    clear = post.half_width_m + 12e-6 + 6e-6
    c, s = math.cos(0.5), math.sin(0.5)
    px, py = post.x_center_m + clear, post.height_m / 2.0
    assert (
        float(sample.render(np.array([c * px - s * py]), np.array([s * px + c * py]))[0, 0])
        < 0.1
    )


def test_lamellae_hang_off_their_own_posts_flank() -> None:
    """Per-post widths reach the windows: the weld sits on each post's own
    flank line, not on a shared 42 um constant."""
    sample = HalfGridSample(seed=5, lamella_count=4, profile=MEASURED_10GM04)
    for window, post_index in zip(sample.lamella_boxes, sample.lamella_posts, strict=True):
        post = MEASURED_10GM04.posts[post_index]
        flank = post.half_width_m + 12e-6
        x0, _y0, x1, _y1 = window
        inner = min(abs(x0 - post.x_center_m), abs(x1 - post.x_center_m))
        assert inner == pytest.approx(flank - 1.5e-6, abs=1e-9), "welded 1.5 um onto the metal"


def test_the_twin_config_reaches_the_stage() -> None:
    """TwinBackendConfig.carrier picks the world the beam actually sees.

    Stage (454, 20) um is inside measured post 4 (carrier y = 130 um of its
    167) and between the vendor posts above the edge, so one DF-S frame
    separates the worlds: metal reads dark, vacuum bright.
    """
    frames = {}
    for carrier in ("vendor", "measured-10gm04"):
        twin = TwinMicroscope(
            TwinBackendConfig(
                seed=5, sample="half_grid", lamella_count=2, carrier=carrier
            )
        )
        try:
            twin.set_field_of_view(22.4e-6)
            twin.move_stage(StagePosition(x=454e-6, y=20e-6))
            frame = twin.acquire_stem_frames(
                ScanSettings(size_px=32, dwell_time_s=1e-6), ["DF-S"]
            )[0]
        finally:
            twin.close()
        frames[carrier] = float(np.asarray(frame.data, dtype=float).mean())
    vacuum_level = carrier_detector_signal(np.zeros(1), "DF-S")[0]
    metal_level = carrier_detector_signal(np.ones(1), "DF-S")[0]
    midpoint = (vacuum_level + metal_level) / 2.0
    span = frames["vendor"] if frames["vendor"] > 0 else 1.0
    assert frames["measured-10gm04"] / span < 1.0, "metal is darker than vacuum on DF-S"
    assert frames["measured-10gm04"] < midpoint * span < frames["vendor"] * 1.01


def test_rung_one_anchors_on_the_measured_grid() -> None:
    """The edge search is geometry-agnostic and works on the real morphology."""
    from autoacem.sim.edge_search import Scenario, run_trial

    outcome = run_trial(
        Scenario(
            seed=5,
            park_x_m=-450e-6,
            park_y_m=350e-6,
            lamella_count=2,
            carrier="measured-10gm04",
        ),
        "ray_geometric",
        survey_contract=SurveyContract.for_testing(),
    )
    assert outcome.hit, outcome.error
    # Scored against the measured world's own truth, not the stand-in's.
    assert outcome.flat_edge_error_m is not None
