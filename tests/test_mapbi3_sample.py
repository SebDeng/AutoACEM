"""Tetragonal MAPbI3 on the twin's stage: the I4/mcm slab, its columns, and the spec that names it."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import ATOMIC_SAMPLES, SampleSpec, TwinBackendConfig
from autoacem.physics.wave.structure import MAPBI3, MAPBI3_SITES_FRAC, mapbi3_slab


def _nearest_iodine(crystal, pb_xyz: np.ndarray, count: int = 6) -> np.ndarray:
    a = crystal.cell_a[0]
    iodine = crystal.positions_a[crystal.numbers == 53]
    delta = iodine - pb_xyz
    delta[:, :2] = (delta[:, :2] + a / 2.0) % a - a / 2.0
    return np.sort(np.linalg.norm(delta, axis=1))[:count]


def test_three_unit_cells_are_the_papers_slab() -> None:
    crystal = mapbi3_slab((1, 1), 3)
    counts = {int(z): int((crystal.numbers == z).sum()) for z in np.unique(crystal.numbers)}
    # Four formula units per cell: 4 Pb, 12 I, 4 CH3NH3 (C, N and six H each).
    assert counts == {1: 72, 6: 12, 7: 12, 53: 36, 82: 12}
    assert crystal.cell_a == pytest.approx((MAPBI3.a_a, MAPBI3.a_a))
    # Pb planes at 0 and c/2 of every cell, and no atom placed twice.
    pb_z = sorted(set(np.round(crystal.positions_a[crystal.numbers == 82][:, 2], 4)))
    assert pb_z == pytest.approx([k * MAPBI3.c_a / 2.0 for k in range(6)])
    assert len(np.unique(np.round(crystal.positions_a, 5), axis=0)) == len(crystal.numbers)
    # The last heavy atoms are the MA / apical-I plane c/4 below the fourth Pb
    # plane; only the molecules' hydrogens reach past it, by under a bond.
    assert crystal.z_min_a == 0.0
    heavy = crystal.positions_a[crystal.numbers > 1][:, 2].max()
    assert heavy == pytest.approx(2.75 * MAPBI3.c_a)
    assert 2.75 * MAPBI3.c_a < crystal.z_max_a < 2.75 * MAPBI3.c_a + 1.1
    assert crystal.metadata["thickness_uc"] == 3 and crystal.metadata["material"] == "mapbi3"


def test_every_lead_has_six_iodine_at_the_bond_length() -> None:
    crystal = mapbi3_slab((1, 1), 2)
    lead = crystal.positions_a[crystal.numbers == 82]
    interior = lead[(lead[:, 2] > 1.0) & (lead[:, 2] < crystal.z_max_a - MAPBI3.c_a / 2.0)]
    assert len(interior) >= 4
    for pb in interior:
        bonds = _nearest_iodine(crystal, pb)
        assert bonds.min() > 3.15 and bonds.max() < 3.17
    # The octahedral tilt the 8h parameter implies is the tetragonal phase's 8.7 degrees.
    a = MAPBI3.a_a
    tilt = math.degrees(math.atan((0.25 - MAPBI3.halide_x) * math.sqrt(2) * a / (a / (2 * math.sqrt(2)))))
    assert tilt == pytest.approx(8.7, abs=0.1)


def test_the_projected_cell_has_the_papers_column_sites() -> None:
    crystal = mapbi3_slab((1, 1), 1)
    a = crystal.cell_a[0]
    xy = crystal.positions_a[:, :2]
    # Pb-I columns at (0, 0) and (1/2, 1/2): Pb and the apical I share them exactly.
    for site in MAPBI3_SITES_FRAC["PbI"]:
        here = np.linalg.norm(xy - np.array(site) * a, axis=1) < 1e-6
        assert sorted(crystal.numbers[here].tolist()) == [53, 53, 82, 82]
    # The equatorial I splits into a pair 0.96 A apart astride each cubic I site.
    equatorial = xy[(crystal.numbers == 53) & (np.abs(crystal.positions_a[:, 2] % (MAPBI3.c_a / 2)) < 1e-6)]
    assert len(np.unique(np.round(equatorial, 4), axis=0)) == 8
    for site in MAPBI3_SITES_FRAC["I"]:
        pair = equatorial[np.linalg.norm(equatorial - np.array(site) * a, axis=1) < 1.0]
        assert len(pair) == 2
        assert np.linalg.norm(pair[0] - pair[1]) == pytest.approx(0.959, abs=0.005)
        assert np.allclose(pair.mean(axis=0), np.array(site) * a, atol=1e-6)
    # The MA cavities: C and N straddle (1/2, 0) and (0, 1/2), 1.49 A apart, in the plane
    # (a molecule on the cell edge has one end folded to the far side, so fold the distance).
    for site in MAPBI3_SITES_FRAC["MA"]:
        delta = (xy - np.array(site) * a + a / 2.0) % a - a / 2.0
        near = np.linalg.norm(delta, axis=1) < 1.0
        cn = delta[near & np.isin(crystal.numbers, (6, 7))]
        assert len(cn) == 4  # two molecules per c: C + N each
        assert np.allclose(cn.mean(axis=0), 0.0, atol=1e-6)
        assert np.allclose(np.sort(np.linalg.norm(cn, axis=1)), 0.745, atol=1e-3)
    # The spacings an image shows: Pb-I to I 3.13 A, Pb-I to MA 4.42 A.
    assert a / (2 * math.sqrt(2)) == pytest.approx(3.13, abs=0.01)
    assert a / 2 == pytest.approx(4.42, abs=0.01)


def test_orientation_and_hydrogens_are_the_two_knobs() -> None:
    cross = mapbi3_slab((1, 1), 1)
    axial = mapbi3_slab((1, 1), 1, ma_orientation="axial")
    bare = mapbi3_slab((1, 1), 1, hydrogens=False)
    assert len(bare.numbers) == len(cross.numbers) - 24
    cn = lambda c: c.positions_a[np.isin(c.numbers, (6, 7))]
    # Cross: the C-N axis lies in the plane, so C and N project 1.49 A apart.
    dz_cross = np.ptp(cn(cross)[:, 2].reshape(-1, 2), axis=1)
    assert np.allclose(dz_cross, 0.0)
    # Axial: C and N project onto the same point, 1.49 A apart along the beam.
    dz_axial = np.abs(np.diff(cn(axial)[:, 2].reshape(-1, 2), axis=1))
    assert np.allclose(dz_axial, 1.49)
    assert np.allclose(cn(axial)[0::2, :2], cn(axial)[1::2, :2])
    assert axial.metadata["ma_orientation"] == "axial"
    with pytest.raises(ValueError, match="cross"):
        mapbi3_slab((1, 1), 1, ma_orientation="random")
    with pytest.raises(ValueError, match="thickness_uc"):
        mapbi3_slab((1, 1), 0)


def test_the_spec_and_the_backend_build_it() -> None:
    assert "mapbi3" in ATOMIC_SAMPLES
    sample = AtomicSample.from_spec(SampleSpec(kind="mapbi3", repeats=(2, 2), rotation_rad=0.0))
    assert sample.crystal.metadata["thickness_uc"] == 3  # the default is the paper's 3.8 nm
    assert sample.crystal.cell_a == pytest.approx((2 * MAPBI3.a_a, 2 * MAPBI3.a_a))
    assert len(sample.crystal.numbers) == 4 * 144
    config = TwinBackendConfig(
        physics="wave", sample="mapbi3", supercell=(3, 3), thickness_uc=2, ma_orientation="axial"
    )
    spec = config.sample_spec()
    assert (spec.kind, spec.repeats, spec.thickness_uc, spec.ma_orientation) == (
        "mapbi3",
        (3, 3),
        2,
        "axial",
    )
    built = AtomicSample.from_spec(spec).crystal
    assert built.metadata["thickness_uc"] == 2 and built.metadata["ma_orientation"] == "axial"
    with pytest.raises(ValidationError, match="thickness_uc"):
        SampleSpec(kind="mos2", thickness_uc=3)
    with pytest.raises(ValidationError, match="ma_orientation"):
        SampleSpec(kind="bilayer", ma_orientation="axial")
    with pytest.raises(ValidationError):
        SampleSpec(kind="mapbi3", thickness_uc=0)


def test_a_point_defect_removes_one_atom_from_the_named_cell() -> None:
    pristine = mapbi3_slab((3, 3), 3)
    one_i = mapbi3_slab((3, 3), 3, defects=(("I", 1, 2),))
    assert len(one_i.numbers) == len(pristine.numbers) - 1
    gone = one_i.metadata["defects"][0]
    assert gone["species"] == "I" and gone["cell"] == (1, 2) and gone["atoms"] == 1
    x, y, z = gone["position_a"]
    assert (x / MAPBI3.a_a, y / MAPBI3.a_a, z) == pytest.approx((1.2883, 2.2117, 0.0))
    assert not np.any(np.all(np.isclose(one_i.positions_a, [x, y, z]), axis=1))
    one_pb = mapbi3_slab((3, 3), 3, defects=(("Pb", 0, 0),))
    assert int((one_pb.numbers == 82).sum()) == int((pristine.numbers == 82).sum()) - 1
    one_ma = mapbi3_slab((3, 3), 3, defects=(("MA", 2, 0),))
    assert len(one_ma.numbers) == len(pristine.numbers) - 8  # C, N and six H
    assert one_ma.metadata["defects"][0]["atoms"] == 8
    both = mapbi3_slab((3, 3), 3, defects=(("I", 1, 2), ("Pb", 0, 0)))
    assert len(both.numbers) == len(pristine.numbers) - 2
    with pytest.raises(ValueError, match="outside"):
        mapbi3_slab((3, 3), 3, defects=(("I", 3, 0),))
    with pytest.raises(ValueError, match="point defect"):
        mapbi3_slab((3, 3), 3, defects=(("S", 0, 0),))
    spec = SampleSpec(kind="mapbi3", repeats=(3, 3), point_defects=(("I", 1, 1),), rotation_rad=0.0)
    assert AtomicSample.from_spec(spec).crystal.metadata["defects"][0]["cell"] == (1, 1)
    config = TwinBackendConfig(
        physics="wave", sample="mapbi3", supercell=(3, 3), point_defects=(("Pb", 2, 2),)
    )
    assert config.sample_spec().point_defects == (("Pb", 2, 2),)
    with pytest.raises(ValidationError, match="point_defects"):
        SampleSpec(kind="bilayer", point_defects=(("I", 0, 0),))
