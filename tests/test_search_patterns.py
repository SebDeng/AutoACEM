"""Search patterns, and the twin harness that picked between them.

The geometry claim these tests pin down: the carrier's flat edge is a
half-plane boundary spanning millimetres, so a search should pay for
*distance*, not area. A square spiral pays for area and its reach on a fixed
frame budget is therefore tiny - which is not a slow search, it is a search
that cannot reach the target at all. See :mod:`autoacem.analysis.search`.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from autoacem.analysis.search import (
    PATTERN_NAMES,
    Probe,
    RayPattern,
    make_pattern,
    spiral_offsets,
)
from autoacem.config import TwinBackendConfig
from autoacem.recipes.find_carrier_edge import FindCarrierEdge
from autoacem.sim import SearchCancelled as ExportedSearchCancelled
from autoacem.sim import edge_search
from autoacem.sim.edge_search import (
    Scenario,
    SearchCancelled,
    TrialOutcome,
    TrialTermination,
    run_trial,
    sweep,
)
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_CONTRACT = SurveyContract.for_testing(radius_m=990 * _UM)


def test_search_cancellation_is_public_from_the_sim_facade() -> None:
    """Consumers can catch the runner's cancellation at the package boundary."""
    assert ExportedSearchCancelled is SearchCancelled


def _walk(pattern, limit: int = 500) -> list[tuple[float, float]]:
    """Every offset a pattern proposes, given no feedback."""
    offsets: list[tuple[float, float]] = []
    while len(offsets) < limit:
        offset = pattern.next_offset([Probe(dx=x, dy=y) for x, y in offsets])
        if offset is None:
            break
        offsets.append(offset)
    return offsets


# -- the patterns themselves -----------------------------------------------------


def test_spiral_walk_is_unchanged() -> None:
    """The original walk is a baseline, so it has to stay bit-identical."""
    assert list(spiral_offsets(9)) == [  # the origin plus one complete ring
        (0, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
        (-1, 0),
    ]
    assert list(spiral_offsets(1)) == [(0, 0)]
    assert len(list(spiral_offsets(40))) == 40


def test_ray_star_probes_the_origin_then_each_radius_in_turn() -> None:
    pattern = RayPattern(step_m=100 * _UM, max_frames=13, rays=4, growth=1.0)
    offsets = _walk(pattern)

    assert offsets[0] == (0.0, 0.0)
    radii = [round(math.hypot(dx, dy) / _UM) for dx, dy in offsets[1:]]
    # Nearest-first: every direction at 100 um before any at 200 um. The
    # anchor found is then the nearest boundary, not the furthest ray's.
    assert radii == [100] * 4 + [200] * 4 + [300] * 4


def test_ray_star_radius_doubles_when_growth_compounds() -> None:
    pattern = RayPattern(step_m=100 * _UM, max_frames=13, rays=4, growth=2.0)
    radii = [round(math.hypot(dx, dy) / _UM) for dx, dy in _walk(pattern)[1:]]
    assert radii == [100] * 4 + [200] * 4 + [400] * 4


def test_a_star_needs_enough_rays_to_cover_a_half_plane() -> None:
    with pytest.raises(ValueError, match="at least three rays"):
        RayPattern(step_m=100 * _UM, max_frames=40, rays=2)


def test_every_half_plane_contains_a_ray_of_the_default_star() -> None:
    """The property that makes four rays enough for a flat edge.

    For any direction the metal could lie in, some ray points into that
    half-plane - so a star always has a stop that lands on the carrier.
    """
    pattern = RayPattern(step_m=100 * _UM, max_frames=5, rays=4)
    directions = [(dx, dy) for dx, dy in _walk(pattern)[1:]]
    for degrees in range(0, 360, 5):
        normal = (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))
        assert any(dx * normal[0] + dy * normal[1] > 1e-9 for dx, dy in directions)


def test_reach_is_what_separates_the_patterns_on_a_fixed_budget() -> None:
    """The whole argument in one assertion: same 80 frames, wildly different reach.

    A spiral spends its budget on area, so 80 stops at 200 um buy less than a
    millimetre; a doubling star spends it on distance and leaves the carrier
    behind entirely.
    """
    budget = 80
    step = 200 * _UM
    spiral = make_pattern("spiral", step_m=step, max_frames=budget)
    linear = make_pattern("ray", step_m=step, max_frames=budget)
    geometric = make_pattern("ray_geometric", step_m=step, max_frames=budget)

    assert spiral.reach_m() < 1.5e-3
    assert linear.reach_m() > 3 * spiral.reach_m()
    assert geometric.reach_m() > 100 * spiral.reach_m()


def test_make_pattern_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown search pattern"):
        make_pattern("zigzag", step_m=100 * _UM, max_frames=40)
    # The shipped three must never disappear - every number in DESIGN.md 3.6
    # was measured on them. The registry is allowed to GAIN candidates, which
    # is the whole point of it, so this is containment and not equality.
    assert {"spiral", "ray", "ray_geometric"} <= set(PATTERN_NAMES)


@pytest.mark.parametrize("name", PATTERN_NAMES)
@pytest.mark.parametrize("budget", [0, 1, 4])
def test_a_pattern_never_proposes_more_stops_than_its_budget(name: str, budget: int) -> None:
    """A reserved bisection budget can leave the walk fewer than one full ring."""
    pattern = make_pattern(name, step_m=100 * _UM, max_frames=budget, rays=4)

    assert len(_walk(pattern)) <= budget


# Which registered patterns promise to cover every half-plane, and which
# deliberately do not. A candidate cannot be registered without landing in one
# of these lists, because the tests below mean different things for each.
_COVERS_EVERY_HALF_PLANE = ("spiral", "ray", "ray_geometric", "ray_offset")
_GIVES_UP_COVERAGE = ("flip",)


def test_every_registered_pattern_is_classified_by_its_coverage() -> None:
    """Registering a pattern forces the coverage question to be answered."""
    assert set(_COVERS_EVERY_HALF_PLANE) | set(_GIVES_UP_COVERAGE) == set(PATTERN_NAMES)
    assert not set(_COVERS_EVERY_HALF_PLANE) & set(_GIVES_UP_COVERAGE)


# -- the harness, and what it measured -------------------------------------------


def test_every_pattern_anchors_on_a_real_boundary() -> None:
    """The pattern-independent contract: the anchor straddles metal and vacuum.

    Checked against the noise-free sample, not against the classifier that
    made the claim. *Which* boundary differs by pattern - a star's diagonal
    rays reach post height and legitimately anchor on a post flank - so this
    is the assertion that holds for all three, unlike "the anchor is on the
    flat edge".
    """
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM)
    for name in _COVERS_EVERY_HALF_PLANE:
        outcome = run_trial(
            scenario,
            name,
            step_m=150 * _UM,
            max_frames=80,
            legacy_unbounded=True,
        )
        assert outcome.hit, f"{name}: found={outcome.edge_found} err={outcome.error}"


def test_commit_and_flip_pays_for_the_coverage_it_gave_up() -> None:
    """Two rays cannot cover every half-plane. This is what that costs here.

    The rays>=3 guard is *measured* rather than argued. On the same park the
    covering patterns anchor from (step 150 um, 80-frame budget): ray_geometric hits
    in 17 frames over 6.25 mm and ray_offset in 11 over 2.52 mm, while flip
    spends all 79 frames and 462 mm of stage travel and never finds the edge.

    One park is not a claim, since any claim carries a spread, so this pins the
    *behaviour* (it gives up rather than anchoring somewhere wrong) and leaves
    the average case to the benchmark.
    """
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM)
    flip = run_trial(scenario, "flip", step_m=150 * _UM, max_frames=80, legacy_unbounded=True)

    assert not flip.hit
    assert not flip.edge_found
    assert flip.error is not None and "park closer" in flip.error


def test_the_spiral_runs_out_of_reach_before_the_star_does() -> None:
    """Not slower - unable. This is the robustness half of the measurement."""
    far = Scenario(seed=5, park_x_m=200 * _UM, park_y_m=1500 * _UM)
    spiral = run_trial(far, "spiral", step_m=120 * _UM, max_frames=80, legacy_unbounded=True)
    star = run_trial(
        far,
        "ray_geometric",
        step_m=120 * _UM,
        max_frames=80,
        rays=4,
        legacy_unbounded=True,
    )

    assert not spiral.hit
    assert spiral.error is not None and "park closer" in spiral.error
    assert star.hit


def test_bf_s_cannot_search_at_survey_dwell_but_can_with_dose() -> None:
    """The measured BF-S regime, and the dose that buys a way out of it.

    BF-S carries ~5% contrast on a FIB grid. At survey dwell that is below the
    classifier's noise-relative lock, so the search does not return a bad
    answer - it correctly refuses to invent levels. Twenty times the dwell puts
    the same contrast far enough above the noise to lock.
    """
    park = {"seed": 5, "park_x_m": -450 * _UM, "park_y_m": 350 * _UM}
    starved = Scenario(detector="BF-S", dwell_time_s=1e-6, **park)
    fed = Scenario(detector="BF-S", dwell_time_s=20e-6, **park)

    assert not run_trial(starved, "ray_geometric", step_m=200 * _UM, survey_contract=_CONTRACT).hit
    assert run_trial(fed, "ray_geometric", step_m=200 * _UM, survey_contract=_CONTRACT).hit
    # DF-S needs none of that: it is the edge finder at survey dwell.
    assert run_trial(
        Scenario(detector="DF-S", **park),
        "ray_geometric",
        step_m=200 * _UM,
        survey_contract=_CONTRACT,
    ).hit


def test_a_search_that_starts_on_the_carrier_does_not_invent_an_edge() -> None:
    """Standing in vacuum once is what makes the vacuum level mean vacuum.

    Levels are relative, so a run that starts on the grid body and has not
    left it can lock onto an intra-metal contrast - a post's label dot is
    etched thinner metal, 0.45 against bulk 1.0 - and report a metal/vacuum
    boundary with no vacuum anywhere in the frame. This park reproduced
    exactly that: an anchor claimed after two frames, 82% bulk and 18% dot,
    zero vacuum. The recipe now withholds an EDGE anchor until some frame in
    the run has classified VACUUM.
    """
    on_the_grid_body = Scenario(seed=7497, park_x_m=-439 * _UM, park_y_m=-32 * _UM)
    for name in PATTERN_NAMES:
        outcome = run_trial(
            on_the_grid_body,
            name,
            step_m=200 * _UM,
            max_frames=80,
            legacy_unbounded=True,
        )
        # Either it finds a real boundary or it admits it did not. What it
        # must never do is claim one that ground truth cannot see.
        assert outcome.straddles_truth or not outcome.edge_found, (
            f"{name} anchored at "
            f"({outcome.anchor_x_m}, {outcome.anchor_y_m}) with no vacuum in view"
        )
        assert outcome.hit, f"{name}: {outcome.error}"


# -- the stage's travel envelope -------------------------------------------------

# Parked 1.5 mm out at the shipped 200 um step the doubling star walks a ray
# to (200, 3100) um - 3.11 mm from the stage origin - and is still scored a
# hit. A 2 mm envelope is the first one this run crosses at a stop worth
# naming: its first ten stops all sit inside 2 mm and the eleventh,
# (200, 2300) um, is 2.31 mm out.
_FAR_PARK = Scenario(seed=5, park_x_m=200 * _UM, park_y_m=1500 * _UM)
_LEGAL_PARK = Scenario(seed=1, park_x_m=600 * _UM, park_y_m=300 * _UM)


def test_a_run_that_leaves_the_travel_envelope_is_a_failure_not_a_hit() -> None:
    """The harness's stage was infinite, so it credited runs no column can make.

    Every Move in production passes `PlanDriver._guard_stage_move`, which
    refuses a target outside the column's travel; the benchmark answers plan
    messages itself and therefore had no such guard, while
    `find_carrier_edge` neither reads the limits nor clips itself. The
    measured consequence is this park: an anchor claimed, a hit recorded, and
    a ray walked out to 3.11 mm on a stage that does not go there.

    Beyond the envelope a trial FAILS rather than being penalised, because a
    run that cannot physically execute is not a slow success, and averaging it
    into a hit rate makes the rate a statement about no machine at all.
    """
    outcome = run_trial(
        _LEGAL_PARK,
        "ray_geometric",
        step_m=200 * _UM,
        survey_contract=_CONTRACT,
    )

    assert not outcome.hit
    assert outcome.termination is TrialTermination.SURVEY_ENVELOPE_REFUSED


def test_no_stop_of_a_guarded_run_lies_outside_the_envelope() -> None:
    """The stops are the run's evidence, so they must be places it really was.

    The plan announces a stop (`Mark`) before it asks to move there, so the
    refused position is already in the watcher's hands when the guard fires -
    and `stops` is what scores tooth and lamella coverage. A stop that was
    marked, refused, and never imaged must not appear here, or the envelope
    would remove the impossible hit and leave the impossible coverage.
    """
    unguarded = run_trial(_LEGAL_PARK, "ray_geometric", step_m=200 * _UM, legacy_unbounded=True)
    guarded = run_trial(
        _LEGAL_PARK,
        "ray_geometric",
        step_m=200 * _UM,
        survey_contract=_CONTRACT,
    )

    # Not a vacuous assertion: the same run without the guard goes 3.11 mm out.
    assert max(math.hypot(x, y) for x, y in unguarded.stops) > 990 * _UM
    assert guarded.stops
    assert max(math.hypot(x, y) for x, y in guarded.stops) <= 990 * _UM


def test_explicit_legacy_mode_reproduces_the_historical_unbounded_path() -> None:
    """Every number published in DESIGN.md 3.6 was measured without this guard.

    The named legacy opt-out preserves the same park, frame count, travel and
    anchor while keeping normal calls contract-bound. Outcomes are compared
    whole because what must remain identical is the trial, not a summary.
    """
    baseline = run_trial(_FAR_PARK, "ray_geometric", step_m=200 * _UM, legacy_unbounded=True)

    assert baseline.hit
    assert baseline.frames == 23
    assert baseline.travel_m == pytest.approx(18.1584e-3, abs=1e-7)
    assert (
        run_trial(
            _FAR_PARK,
            "ray_geometric",
            step_m=200 * _UM,
            legacy_unbounded=True,
        )
        == baseline
    )


@pytest.mark.parametrize(
    ("survey_contract", "legacy_unbounded"),
    [(None, False), (_CONTRACT, True)],
)
def test_sweep_validates_contract_mode_before_empty_iteration(
    survey_contract: SurveyContract | None,
    legacy_unbounded: bool,
) -> None:
    with pytest.raises(ValueError):
        sweep(
            [],
            [],
            survey_contract=survey_contract,
            legacy_unbounded=legacy_unbounded,
        )


def test_sweep_derives_the_configured_twin_world_for_each_scenario(monkeypatch) -> None:
    """A Lab comparison must keep configured world facts as scenarios vary."""
    template = TwinBackendConfig(
        sample="half_grid",
        seed=1,
        lamella_count=0,
        carrier="vendor",
        carrier_response="idealized",
        time_scale=0.0,
        stage_travel_m=777 * _UM,
        mount_offset_x_m=125 * _UM,
        mount_offset_y_m=-75 * _UM,
        holder="single_tilt",
    )
    scenarios = [
        Scenario(
            seed=17,
            park_x_m=0.0,
            park_y_m=200 * _UM,
            lamella_count=3,
            rotation_rad=0.2,
            carrier="measured-10gm04",
        ),
        Scenario(
            seed=23,
            park_x_m=0.0,
            park_y_m=250 * _UM,
            lamella_count=1,
            rotation_rad=-0.3,
            carrier="vendor",
        ),
    ]
    seen: list[TwinBackendConfig] = []

    def record_trial(scenario: Scenario, pattern: str, **settings: object) -> TrialOutcome:
        config = settings["twin_config"]
        assert isinstance(config, TwinBackendConfig)
        seen.append(config)
        return TrialOutcome(
            pattern=pattern,
            scenario=scenario,
            edge_found=False,
            straddles_truth=False,
            frames=0,
            travel_m=0.0,
            anchor_x_m=None,
            anchor_y_m=None,
            flat_edge_error_m=None,
        )

    monkeypatch.setattr(edge_search, "run_trial", record_trial)

    edge_search.sweep(
        scenarios,
        ["ray_geometric"],
        survey_contract=_CONTRACT,
        twin_config_template=template,
    )

    assert [config.seed for config in seen] == [17, 23]
    assert [config.lamella_count for config in seen] == [3, 1]
    assert [config.carrier for config in seen] == ["measured-10gm04", "vendor"]
    assert [config.carrier_rotation_rad for config in seen] == pytest.approx([0.2, -0.3])
    for config in seen:
        assert config.carrier_response == "idealized"
        assert config.stage_travel_m == pytest.approx(777 * _UM)
        assert config.mount_offset_x_m == pytest.approx(125 * _UM)
        assert config.mount_offset_y_m == pytest.approx(-75 * _UM)
        assert config.holder == "single_tilt"


# --- the design space, opened so it can be measured -------------------------
#
# Offset rings and commit-and-flip are not among the shipped patterns, and the
# rays>=3 guard is a worst-case rule for an average-case question, so its cost
# has to be measured rather than argued. These tests make both expressible and
# pin the shipped behaviour as it was.


def _offsets(pattern, count):
    """The first ``count`` offsets a pattern proposes, in micrometres."""
    out = []
    for _ in range(count):
        off = pattern.next_offset([])
        if off is None:
            break
        out.append((round(off[0] * 1e6, 6), round(off[1] * 1e6, 6)))
    return out


def test_the_shipped_star_still_walks_the_offsets_it_always_walked() -> None:
    """A registry refactor must not move a single stop.

    Every number in DESIGN.md 3.6 was measured on these offsets, so they are
    written out here by hand from the documented rule - origin, then each
    radius probed at 0, 90, 180 and 270 degrees, the radius doubling - rather
    than captured from whatever the code happens to emit.
    """
    star = make_pattern("ray_geometric", step_m=100e-6, max_frames=13, rays=4)
    assert _offsets(star, 20) == [
        (0.0, 0.0),
        (100.0, 0.0),
        (0.0, 100.0),
        (-100.0, 0.0),
        (-0.0, -100.0),
        (200.0, 0.0),
        (0.0, 200.0),
        (-200.0, 0.0),
        (-0.0, -200.0),
        (400.0, 0.0),
        (0.0, 400.0),
        (-400.0, 0.0),
        (-0.0, -400.0),
    ]
    linear = make_pattern("ray", step_m=100e-6, max_frames=9, rays=4)
    assert _offsets(linear, 20) == [
        (0.0, 0.0),
        (100.0, 0.0),
        (0.0, 100.0),
        (-100.0, 0.0),
        (-0.0, -100.0),
        (200.0, 0.0),
        (0.0, 200.0),
        (-200.0, 0.0),
        (-0.0, -200.0),
    ]
    spiral = make_pattern("spiral", step_m=100e-6, max_frames=4)
    assert _offsets(spiral, 4) == [
        (0.0, 0.0),
        (-100.0, 100.0),
        (0.0, 100.0),
        (100.0, 100.0),
    ]


def test_the_registry_is_the_only_list_of_pattern_names() -> None:
    """A new pattern appears everywhere by being registered, or nowhere.

    A candidate that wins becomes an ordinary registered pattern with no
    further wiring. That is only true if the name list is derived rather than
    hand-written in three places.
    """
    from autoacem.analysis.search import PATTERN_FACTORIES

    assert tuple(PATTERN_FACTORIES) == PATTERN_NAMES
    for name in PATTERN_NAMES:
        assert make_pattern(name, step_m=100e-6, max_frames=9, rays=4).name == name


def test_offset_rings_turn_each_radius_so_it_probes_new_directions() -> None:
    """Offset rings: ring k is rotated by k * phase_step.

    The shipped star re-probes the same four directions at every radius. An
    offset star spends the same budget on directions it has not tried, which
    is a different bet on where the boundary is, and nobody has measured which
    bet is better because the code could not express the second one.
    """
    star = make_pattern("ray_offset", step_m=100e-6, max_frames=9, rays=4)
    offs = _offsets(star, 9)
    assert offs[0] == (0.0, 0.0)
    # ring 0 keeps the shipped directions
    assert offs[1] == (100.0, 0.0)
    # ring 1 is turned by half a sector - 45 degrees for a four-ray star - so
    # its stops fall between ring 0's, not on top of them
    x, y = offs[5]
    assert x == pytest.approx(200.0 * math.cos(math.pi / 4), abs=1e-6)
    assert y == pytest.approx(200.0 * math.sin(math.pi / 4), abs=1e-6)


def test_commit_and_flip_is_two_rays_and_says_what_it_gives_up() -> None:
    """A half-plane can hide from two rays. Measure it, do not argue.

    The guard stays where it is for every shipped name; the flip pattern opts
    out of it explicitly, so the cost of doing so is a measurement rather than
    an assumption.
    """
    flip = make_pattern("flip", step_m=100e-6, max_frames=7)
    offs = _offsets(flip, 7)
    assert offs[0] == (0.0, 0.0)
    assert offs[1] == (100.0, 0.0)
    assert offs[2] == (-100.0, 0.0)
    assert offs[3] == (200.0, 0.0)

    with pytest.raises(ValueError, match="at least three rays"):
        RayPattern(step_m=100e-6, max_frames=9, rays=2)


def test_the_recipe_accepts_every_registered_pattern_and_nothing_else() -> None:
    """The recipe form was the one place a new pattern could not reach.

    Its ``pattern`` field was a hand-written Literal of three names, so a
    candidate could be registered, appear in the lab and in bench-search, and
    still be rejected by the recipe that actually runs it.
    """
    for name in PATTERN_NAMES:
        assert FindCarrierEdge.Params(pattern=name).pattern == name
    with pytest.raises(ValidationError, match="unknown search pattern"):
        FindCarrierEdge.Params(pattern="corkscrew")
