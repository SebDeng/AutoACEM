"""A detector is rings; a ring is sectors; a segment is a name a recipe writes."""

from __future__ import annotations

import math
from itertools import pairwise

import pytest
from pydantic import ValidationError

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import (
    ACEM_DETECTORS,
    DetectorGeometry,
    RingGeometry,
    TwinBackendConfig,
    find_segment,
)
from autoacem.instrument.microscope import Microscope


def _by_name() -> dict[str, DetectorGeometry]:
    return {d.name: d for d in ACEM_DETECTORS}


def test_the_default_table_is_this_columns_three_detectors() -> None:
    # The column enumerates BF-S, DF-S and HAADF, and nothing else.
    assert [d.name for d in ACEM_DETECTORS] == ["HAADF", "BF-S", "DF-S"]
    by_name = _by_name()
    assert by_name["HAADF"].provisional is False  # the one measured row
    assert by_name["HAADF"].angles_at(0.140) == pytest.approx((61e-3, 200e-3))
    assert all(by_name[n].provisional for n in ("BF-S", "DF-S"))
    # The outer edges the column reads at a camera length of 140 mm. A
    # 30 mrad probe covers all of BF-S and DF-S's inner part; DF-S straddles
    # the disc edge, which is where the column's DPC is.
    assert by_name["BF-S"].angles_at(0.140) == pytest.approx((0.0, 9.81e-3))
    assert by_name["DF-S"].angles_at(0.140) == pytest.approx((10.13e-3, 51.71e-3))
    # No two detectors claim the same metal.
    bands = sorted(d.angles_at(0.140) for d in ACEM_DETECTORS)
    assert all(a[1] <= b[0] for a, b in pairwise(bands))
    assert TwinBackendConfig().detectors == ACEM_DETECTORS
    # The table and the detectors the twin renders must not drift apart.
    assert TwinMicroscope(TwinBackendConfig()).list_stem_detectors() == [
        "HAADF",
        "BF-S",
        "DF-S",
    ]


def test_segment_names_are_the_names_autoscript_returned() -> None:
    by_name = _by_name()
    assert by_name["HAADF"].segment_names() == ("HAADF/Single",)
    assert by_name["BF-S"].segment_names() == (
        "BF-S/Inner1",
        "BF-S/Inner2",
        "BF-S/Inner3",
        "BF-S/Inner4",
        "BF-S/Outer1",
        "BF-S/Outer2",
        "BF-S/Outer3",
        "BF-S/Outer4",
    )
    assert by_name["DF-S"].segment_names()[-1] == "DF-S/Outer4"
    # Eight bright-field and eight dark-field segments, plus HAADF's one Single.
    assert len([n for d in ACEM_DETECTORS for n in d.segment_names()]) == 17


def test_a_segment_resolves_to_its_ring_and_its_sector() -> None:
    bf = _by_name()["BF-S"]
    seg = bf.segment("BF-S/Outer3")
    assert seg is not None
    assert (seg.detector, seg.ring, seg.index, seg.segments) == ("BF-S", "Outer", 3, 4)
    assert (seg.inner_rad, seg.outer_rad) == pytest.approx((5e-3, 9.81e-3))
    assert seg.azimuth_range_rad == pytest.approx((math.pi, 1.5 * math.pi))
    assert seg.azimuth_centre_rad == pytest.approx(1.25 * math.pi)
    assert seg.name == "BF-S/Outer3"
    assert seg.angles_at(0.270) == pytest.approx((5e-3 * 140 / 270, 9.81e-3 * 140 / 270))
    assert bf.segment("Outer3") is not None  # the bare local name resolves too
    assert bf.segment("DF-S/Outer3") is None  # another detector's does not
    assert bf.segment("Outer5") is None
    haadf = _by_name()["HAADF"].segment("HAADF/Single")
    assert haadf is not None and haadf.segments == 1 and haadf.name == "HAADF/Single"


def test_the_ring_argument_narrows_the_angles() -> None:
    bf = _by_name()["BF-S"]
    assert bf.angles_at(0.140, ring="Inner") == pytest.approx((0.0, 5e-3))
    assert bf.angles_at(0.140, ring="Outer") == pytest.approx((5e-3, 9.81e-3))
    assert bf.angles_at(0.140) == pytest.approx((0.0, 9.81e-3))
    assert bf.angles_at(0.280) == pytest.approx((0.0, 4.905e-3))
    assert bf.ring("Inner") is not None and bf.ring("Middle") is None
    # Two rings, one band: the whole detector runs from the first ring's
    # inner edge to the last ring's outer one, and nothing in between is
    # counted twice or left out.
    both = DetectorGeometry(
        name="pair",
        rings=(
            RingGeometry(name="Inner", inner_rad=5e-3, outer_rad=20e-3),
            RingGeometry(name="Outer", inner_rad=20e-3, outer_rad=90e-3),
        ),
    )
    assert both.angles_at(0.140) == pytest.approx((5e-3, 90e-3))
    assert both.angles_at(0.070) == pytest.approx((10e-3, 180e-3))
    with pytest.raises(ValueError, match="no ring named"):
        bf.angles_at(0.140, ring="Middle")
    # A camera length is a positive distance: zero divides, a negative
    # reflects every angle through the optic axis.
    for impossible in (0.0, -0.140):
        with pytest.raises(ValueError, match="camera length must be positive"):
            bf.angles_at(impossible)


def test_the_numbering_sense_and_the_azimuth_are_config_not_code() -> None:
    ccw = RingGeometry(name="Inner", inner_rad=0.0, outer_rad=10e-3, segments=4)
    cw = RingGeometry(name="Inner", inner_rad=0.0, outer_rad=10e-3, segments=4, clockwise=True)
    turned = RingGeometry(
        name="Inner",
        inner_rad=0.0,
        outer_rad=10e-3,
        segments=4,
        azimuth_rad=math.pi / 2,
    )
    assert ccw.sector_width_rad == pytest.approx(math.pi / 2)
    assert ccw.azimuth_range_rad(1) == pytest.approx((0.0, math.pi / 2))
    assert ccw.azimuth_range_rad(2) == pytest.approx((math.pi / 2, math.pi))
    # Clockwise runs the other way from the same starting edge.
    assert cw.azimuth_range_rad(2) == pytest.approx((-math.pi / 2, -math.pi))
    assert turned.azimuth_range_rad(1) == pytest.approx((math.pi / 2, math.pi))
    # NOT folded into [0, 2*pi): the centre of a wrapping sector has to stay
    # on the side of the circle the sector is on.
    assert ccw.azimuth_range_rad(4) == pytest.approx((1.5 * math.pi, 2.0 * math.pi))
    with pytest.raises(ValueError, match="outside 1"):
        ccw.azimuth_range_rad(5)
    with pytest.raises(ValueError, match="outside 1"):
        ccw.azimuth_range_rad(0)
    # And the centres a clockwise ring hands iDPC run backwards around the
    # circle without folding: -pi/4, -3pi/4, -5pi/4, -7pi/4, each the middle
    # of its own sector rather than the far side of the one opposite.
    turned_back = DetectorGeometry(
        name="cw",
        rings=(
            RingGeometry(name="Only", inner_rad=0.0, outer_rad=10e-3, segments=4, clockwise=True),
        ),
    )
    centres = []
    for index in (1, 2, 3, 4):
        segment = turned_back.segment(f"Only{index}")
        assert segment is not None
        centres.append(segment.azimuth_centre_rad)
    assert centres == pytest.approx(
        [-math.pi / 4, -3 * math.pi / 4, -5 * math.pi / 4, -7 * math.pi / 4]
    )


def test_a_detector_refuses_a_shape_no_metal_has() -> None:
    with pytest.raises(ValidationError):
        RingGeometry(name="bad", inner_rad=0.2, outer_rad=0.1)
    with pytest.raises(ValidationError):
        DetectorGeometry(name="empty", rings=())
    with pytest.raises(ValidationError, match="two rings named"):
        DetectorGeometry(
            name="twice",
            rings=(
                RingGeometry(name="Inner", inner_rad=0.0, outer_rad=0.01),
                RingGeometry(name="Inner", inner_rad=0.01, outer_rad=0.02),
            ),
        )


def test_a_detector_table_refuses_two_rows_with_one_name() -> None:
    """A detector name is a handle, and a handle resolves to one piece of metal.

    ``find_segment`` and the renderer's row lookup both take the FIRST match,
    so a table with two "BF-S" rows would silently read half the metal: the
    whole detector summing one row's segments while the other row's angles
    answered nothing.
    """
    doubled = ACEM_DETECTORS + (
        DetectorGeometry(
            name="BF-S",
            rings=(RingGeometry(name="Inner", inner_rad=0.0, outer_rad=5e-3, segments=4),),
        ),
    )
    with pytest.raises(ValidationError, match="two detectors named 'BF-S'"):
        TwinBackendConfig(detectors=doubled)
    # And the shipped table passes its own rule.
    assert TwinBackendConfig(detectors=ACEM_DETECTORS).detectors == ACEM_DETECTORS


def test_a_detectors_rings_tile_one_band() -> None:
    # ``angles_at`` reports a detector as [innermost inner, outermost outer]
    # and the whole detector's signal is the sum of its segments, so rings
    # that overlap would be counted twice and rings with a gap between them
    # would claim metal that is not there.
    with pytest.raises(ValidationError, match="overlap"):
        DetectorGeometry(
            name="doubled",
            rings=(
                RingGeometry(name="Inner", inner_rad=0.0, outer_rad=50e-3),
                RingGeometry(name="Outer", inner_rad=10e-3, outer_rad=30e-3),
            ),
        )
    with pytest.raises(ValidationError, match="two detectors, not one"):
        DetectorGeometry(
            name="holed",
            rings=(
                RingGeometry(name="Inner", inner_rad=0.0, outer_rad=10e-3),
                RingGeometry(name="Outer", inner_rad=100e-3, outer_rad=110e-3),
            ),
        )
    # Declaration order is the segment-numbering order, not a sort key: rings
    # written outermost-first still tile the same band.
    reversed_order = DetectorGeometry(
        name="backwards",
        rings=(
            RingGeometry(name="Outer", inner_rad=10e-3, outer_rad=25e-3),
            RingGeometry(name="Inner", inner_rad=0.0, outer_rad=10e-3),
        ),
    )
    assert reversed_order.angles_at(0.140) == pytest.approx((0.0, 25e-3))
    assert reversed_order.segment_names()[0] == "backwards/Outer"
    # Every shipped row abuts, so the table survives its own rule.
    for detector in ACEM_DETECTORS:
        assert DetectorGeometry(**detector.model_dump()) == detector
        edges = [(r.inner_rad, r.outer_rad) for r in detector.rings]
        assert all(a[1] == b[0] for a, b in pairwise(edges))


def test_find_segment_reads_the_whole_table() -> None:
    assert find_segment(ACEM_DETECTORS, "DF-S/Inner1") is not None
    assert find_segment(ACEM_DETECTORS, "HAADF/Single") is not None
    assert find_segment(ACEM_DETECTORS, "HAADF") is None  # a detector is not a segment
    assert find_segment(ACEM_DETECTORS, "BF-S/Middle2") is None
    assert find_segment(ACEM_DETECTORS, "NOPE/Inner1") is None
    # Not even when a detector's one ring is spelled like the detector: the
    # bare name is the whole piece of metal, and "BF/BF" is its segment.
    same = (
        DetectorGeometry(
            name="BF", rings=(RingGeometry(name="BF", inner_rad=0.0, outer_rad=0.01),)
        ),
    )
    assert find_segment(same, "BF") is None
    assert same[0].segment_names() == ("BF/BF",)
    assert find_segment(same, "BF/BF") is not None


def test_the_abc_lists_no_segments_and_the_analytic_twin_has_none() -> None:
    class _Bare(TwinMicroscope):
        def list_stem_segments(self) -> list[str]:  # a backend without the surface
            return Microscope.list_stem_segments(self)

    assert _Bare(TwinBackendConfig()).list_stem_segments() == []
    analytic = TwinMicroscope(TwinBackendConfig())
    # The analytic renderer produces one field per detector and has no
    # diffraction plane to divide into sectors, so it offers none.
    assert analytic.list_stem_segments() == []


def test_the_wave_twin_lists_seventeen_segments() -> None:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            supercell=(2, 2),
            smatrix_interpolation=2,
            seed=1,
        )
    )
    assert twin.list_stem_detectors() == ["HAADF", "BF-S", "DF-S"]
    segments = twin.list_stem_segments()
    assert len(segments) == 17
    assert segments[:2] == ["HAADF/Single", "BF-S/Inner1"]
    assert segments[-1] == "DF-S/Outer4"
    assert twin.segment_geometry("DF-S/Outer4") is not None
    assert twin.segment_geometry("DF-S") is None  # a detector, not a segment
    assert twin.detector_geometry("DF-S") is not None
