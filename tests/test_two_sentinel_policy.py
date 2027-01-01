import math
from itertools import pairwise

import pytest

from autoacem.analysis.carrier import FrameClass
from autoacem.analysis.two_sentinel import (
    LocalBoundarySeed,
    SentinelState,
    classify_sentinel_pair,
    outward_scout_offsets,
    reduce_frame_class,
    sentinel_positions,
)
from autoacem.instrument.types import StagePosition


@pytest.mark.parametrize(
    ("minus", "plus", "kind", "candidates", "confirm", "metal_side", "vacuum_side"),
    [
        ("metal", "vacuum", "tooth_flank", (), False, "minus", "plus"),
        ("vacuum", "metal", "tooth_flank", (), False, "plus", "minus"),
        ("edge", "edge", "main_edge", (), False, None, None),
        ("metal", "metal", "main_edge", ("minus", "plus"), False, None, None),
        ("edge", "metal", "main_edge", ("plus",), False, "plus", None),
        ("metal", "edge", "main_edge", ("minus",), False, "minus", None),
        ("vacuum", "vacuum", "ambiguous", (), True, None, None),
        ("edge", "vacuum", "ambiguous", (), True, None, "plus"),
        ("vacuum", "edge", "ambiguous", (), True, None, "minus"),
    ],
)
def test_two_sentinel_truth_table(minus, plus, kind, candidates, confirm, metal_side, vacuum_side):
    decision = classify_sentinel_pair(SentinelState(minus), SentinelState(plus))
    assert decision.kind == kind
    assert decision.tooth_candidate_sides == candidates
    assert decision.requires_confirmation is confirm
    assert decision.metal_side == metal_side
    assert decision.vacuum_side == vacuum_side


def test_bulk_and_thin_reduce_to_metal():
    assert reduce_frame_class(FrameClass.BULK) is SentinelState.METAL
    assert reduce_frame_class(FrameClass.THIN) is SentinelState.METAL


def test_sentinel_positions_rotate_with_the_observed_tangent():
    seed = LocalBoundarySeed.from_components(
        position=StagePosition(x=100e-6, y=-40e-6),
        tangent=(math.cos(math.radians(13)), math.sin(math.radians(13))),
        inward=(-math.sin(math.radians(13)), math.cos(math.radians(13))),
        evidence_id="edge:3",
    )
    minus, plus = sentinel_positions(seed, 190e-6)
    assert minus.x == pytest.approx(100e-6 - 190e-6 * math.cos(math.radians(13)))
    assert minus.y == pytest.approx(-40e-6 - 190e-6 * math.sin(math.radians(13)))
    assert plus.x == pytest.approx(100e-6 + 190e-6 * math.cos(math.radians(13)))
    assert plus.y == pytest.approx(-40e-6 + 190e-6 * math.sin(math.radians(13)))
    distance = math.hypot(minus.x - plus.x, minus.y - plus.y)
    assert distance == pytest.approx(380e-6)


def test_outward_scout_offsets_cover_asymmetric_clipped_interval():
    """The offset SET keeps every coverage guarantee; only the visit order changed."""
    low = -170e-6
    high = 430e-6
    maximum_gap = 200e-6

    offsets = outward_scout_offsets(low, high, maximum_gap)

    assert offsets == pytest.approx((0.0, 200e-6, 400e-6, high, low))
    assert offsets[0] == 0.0
    assert low in offsets
    assert high in offsets
    assert len(offsets) == len(set(offsets))
    ordered = sorted(offsets)
    assert all(right - left <= maximum_gap for left, right in pairwise(ordered))


def test_outward_scout_offsets_walk_each_side_once_with_linear_travel():
    """Depth-first: out one side, one return jump, out the other side.

    The alternating proposal this replaces crossed the whole covered span on
    every step — quadratic stage travel over the band. The walk order must
    change direction at most once, and its total travel stays within twice
    the interval span (the alternating order needs several times that here).
    """
    low = -990e-6
    high = 990e-6
    maximum_gap = 190e-6

    offsets = outward_scout_offsets(low, high, maximum_gap)

    assert low in offsets
    assert high in offsets
    ordered = sorted(offsets)
    tolerance = maximum_gap * (1.0 + 1e-9)  # one ulp of float multiples
    assert all(right - left <= tolerance for left, right in pairwise(ordered))

    steps = [second - first for first, second in pairwise(offsets)]
    direction_changes = sum(
        1 for first, second in pairwise(steps) if (first > 0) != (second > 0)
    )
    assert direction_changes <= 1
    assert sum(abs(step) for step in steps) <= 2.0 * (high - low)
