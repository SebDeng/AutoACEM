"""Commensurate twisted bilayers: the coincidence cell, the twist, and the moire it shows."""

from __future__ import annotations

import math
from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import SampleSpec, TMDName, TwinBackendConfig
from autoacem.physics import Aberrations
from autoacem.physics.wave.detectors import Annular
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.scan import scan_signal
from autoacem.physics.wave.smatrix import build_smatrix
from autoacem.physics.wave.structure import (
    TMD,
    Crystal,
    commensurate_angles,
    mos2_monolayer,
    structure_hash,
    twisted_bilayer,
)
from autoacem.physics.wave.units import wavelength_a

_HT_V = 80e3
_APERTURE_RAD = 30e-3
_BAND_RAD = 0.240
_NYQUIST_A = wavelength_a(_HT_V) / (4.0 * _APERTURE_RAD)


def _layer_azimuth_deg(crystal: Crystal, z_ref: float, a_a: float, metal_z: int) -> float:
    """The azimuth of that layer's metal-metal nearest neighbours, mod 60 degrees.

    A hexagonal lattice's nearest neighbours all lie at one azimuth mod 60, so
    this reads a layer's orientation straight off the atoms with no fitting.
    """
    lx, ly = crystal.cell_a
    chosen = (crystal.numbers == metal_z) & (np.abs(crystal.positions_a[:, 2] - z_ref) < 0.1)
    points = crystal.positions_a[chosen][:, :2]
    delta = points[:, None, :] - points[None, :, :]
    delta[..., 0] -= lx * np.round(delta[..., 0] / lx)  # minimum image: the cell is periodic
    delta[..., 1] -= ly * np.round(delta[..., 1] / ly)
    radius = np.hypot(delta[..., 0], delta[..., 1])
    neighbours = (radius > 0.9 * a_a) & (radius < 1.1 * a_a)
    azimuth = np.degrees(np.arctan2(delta[..., 1][neighbours], delta[..., 0][neighbours])) % 60.0
    assert azimuth.std() < 1e-6, "a hexagonal layer has exactly one nearest-neighbour azimuth"
    return float(azimuth.mean())


def _bond_azimuth_deg(crystal: Crystal, z_ref: float, a_a: float, metal_z: int) -> float:
    """The azimuth of that layer's metal-to-chalcogen bonds, mod 120 degrees.

    A metal sits at the centre of three chalcogen columns 120 degrees apart, so
    this reads the orientation of the three-fold BASIS — the thing that tells R
    from H — where :func:`_layer_azimuth_deg` reads the six-fold metal lattice
    and cannot. The z window is +/- 2 A, which holds one layer's metal plane
    and both its chalcogen planes and reaches neither of the other layer's.
    """
    lx, ly = crystal.cell_a
    in_layer = np.abs(crystal.positions_a[:, 2] - z_ref) < 2.0
    metals = crystal.positions_a[in_layer & (crystal.numbers == metal_z)][:, :2]
    chalcogens = crystal.positions_a[in_layer & (crystal.numbers != metal_z)][:, :2]
    delta = chalcogens[:, None, :] - metals[None, :, :]
    delta[..., 0] -= lx * np.round(delta[..., 0] / lx)  # minimum image
    delta[..., 1] -= ly * np.round(delta[..., 1] / ly)
    radius = np.hypot(delta[..., 0], delta[..., 1])
    bond = a_a / math.sqrt(3.0)
    bonds = (radius > 0.9 * bond) & (radius < 1.1 * bond)
    azimuth = np.degrees(np.arctan2(delta[..., 1][bonds], delta[..., 0][bonds])) % 120.0
    assert azimuth.std() < 1e-6, "a 2H layer has exactly one metal-chalcogen azimuth mod 120"
    return float(azimuth.mean())


def _reduce_deg(separation: float) -> float:
    """A twist between two hexagonal layers, folded into [0, 30] degrees."""
    folded = separation % 60.0
    return min(folded, 60.0 - folded)


def test_the_commensurate_family_is_the_hexagonal_coincidence_lattice() -> None:
    """N = m^2 + mn + n^2 cells per layer, period a*sqrt(N), cos t = (m^2+4mn+n^2)/2N."""
    table = commensurate_angles(6)
    assert table == sorted(table, key=lambda row: row[2])  # by angle, nearest first
    by_index = {(m, n): (theta, period) for m, n, theta, period in table}
    assert (4, 2) not in by_index  # not coprime: the same lattice as (2, 1)
    for (m, n), expected_deg in (
        ((2, 1), 21.787),
        ((3, 2), 13.174),
        ((5, 1), 42.103),
        ((4, 3), 9.430),
        ((5, 4), 7.341),
    ):
        theta, period = by_index[(m, n)]
        assert math.degrees(theta) == pytest.approx(expected_deg, abs=1e-3)
        assert period == pytest.approx(3.16 * math.sqrt(m * m + m * n + n * n), rel=1e-9)
        assert 0.0 < theta < math.pi / 3.0  # the full range, never folded
    # The lattice constant is an argument, not a constant in the function.
    assert commensurate_angles(3, a_a=2.46)[0][3] == pytest.approx(2.46 * math.sqrt(19))


def test_the_full_range_angle_keeps_the_R_and_H_families_apart() -> None:
    """Folding theta into [0, 30] would merge two different bilayers into one row.

    The 2H basis is three-fold, so theta and 60 - theta are the R-type
    (parallel) and H-type (antiparallel) stacks. Reduced, the 45 rows of
    ``commensurate_angles(12)`` would collapse onto 35 distinct angles: ten
    R/H pairs sharing a value while differing in N — (5, 1) has 31 cells per
    layer and (7, 4) has 93, and they are not the same sample.
    """
    table = commensurate_angles(12)
    assert len(table) == 45
    assert len({round(math.degrees(theta), 9) for _, _, theta, _ in table}) == 45
    reduced = {round(min(math.degrees(t), 60.0 - math.degrees(t)), 9) for _, _, t, _ in table}
    assert len(reduced) == 35  # what folding would have cost
    by_index = {(m, n): theta for m, n, theta, _ in table}
    assert math.degrees(by_index[(5, 1)]) == pytest.approx(42.103, abs=1e-3)
    assert math.degrees(by_index[(7, 4)]) == pytest.approx(17.897, abs=1e-3)
    assert 5 * 5 + 5 * 1 + 1 * 1 == 31
    assert 7 * 7 + 7 * 4 + 4 * 4 == 93


def test_a_five_one_bilayer_is_372_atoms_in_its_moire_rectangle() -> None:
    crystal = twisted_bilayer("mos2", "mos2", 5, 1)
    a = TMD["mos2"].a_a
    period = a * math.sqrt(31)
    assert len(crystal.numbers) == 372  # 2 cells x 31 x 3 atoms x 2 layers
    assert crystal.cell_a == pytest.approx((period, period * math.sqrt(3.0)))
    assert (crystal.numbers == 42).sum() == 124  # 62 metals per layer
    assert (crystal.numbers == 16).sum() == 248
    planes = sorted(np.unique(np.round(crystal.positions_a[:, 2], 6)).tolist())
    assert planes == pytest.approx([-1.59, 0.0, 1.59, 6.15 - 1.59, 6.15, 6.15 + 1.59])
    assert crystal.metadata["twist_index"] == (5, 1)
    assert math.degrees(crystal.metadata["twist_rad"]) == pytest.approx(42.103, abs=1e-3)
    assert crystal.metadata["family"] == "H"  # antiparallel: 60 - 42.10 = 17.90 is (7, 4)
    assert crystal.metadata["period_a"] == pytest.approx(period)
    assert crystal.metadata["moire_cells"] == 31
    assert crystal.metadata["layers"] == ("mos2", "mos2")
    assert crystal.metadata["strain"] == pytest.approx(0.0)


def test_the_two_layers_are_rotated_by_exactly_the_reported_twist() -> None:
    """A metal sublattice fixes its rotation mod 60, and theta lives in (0, 60).

    So the difference of the two azimuths recovers the whole reported angle,
    H-type rows included — no folding. The family label is then pinned against
    the ATOMS rather than against itself: the metal-to-chalcogen bond direction
    is three-fold, so it fixes the rotation mod 120, and the raw twist has to
    come back out of it. The metal check already refuses a relabelled fold
    (60 - theta wearing theta's name); the bond check refuses the swap that
    fold stands for — a top layer turned one further 60 degrees is the other
    family, leaves the six-fold metal sublattice, and so a HAADF frame,
    untouched, and moves this azimuth by exactly 60.
    """
    for m, n, expected_deg in ((5, 1, 42.103), (3, 2, 13.174), (2, 1, 21.787)):
        crystal = twisted_bilayer("mos2", "mos2", m, n)
        bottom = _layer_azimuth_deg(crystal, 0.0, TMD["mos2"].a_a, 42)
        top = _layer_azimuth_deg(crystal, 6.15, TMD["mos2"].a_a, 42)
        twist_deg = math.degrees(crystal.metadata["twist_rad"])
        assert twist_deg == pytest.approx(expected_deg, abs=1e-3)
        assert (bottom - top) % 60.0 == pytest.approx(twist_deg, abs=1e-6)
        bottom_bond = _bond_azimuth_deg(crystal, 0.0, TMD["mos2"].a_a, 42)
        top_bond = _bond_azimuth_deg(crystal, 6.15, TMD["mos2"].a_a, 42)
        assert (bottom_bond - top_bond) % 120.0 == pytest.approx(twist_deg, abs=1e-6)
        assert crystal.metadata["family"] == ("R" if twist_deg < 30.0 else "H")


def test_stacking_moves_the_top_layer_by_one_bond_and_nothing_else() -> None:
    """AA puts metal over metal at the shared origin; AB puts it one bond away."""
    bond = TMD["mos2"].a_a / math.sqrt(3.0)
    for stacking, expected in (("AA", 0.0), ("AB", bond)):
        crystal = twisted_bilayer("mos2", "mos2", 5, 1, stacking=stacking)
        lx, ly = crystal.cell_a
        top = crystal.positions_a[
            (crystal.numbers == 42) & (np.abs(crystal.positions_a[:, 2] - 6.15) < 0.1)
        ][:, :2].copy()
        top[:, 0] -= lx * np.round(top[:, 0] / lx)
        top[:, 1] -= ly * np.round(top[:, 1] / ly)
        assert float(np.hypot(top[:, 0], top[:, 1]).min()) == pytest.approx(expected, abs=1e-6)
        assert len(crystal.numbers) == 372  # the shift does not change what is in the cell
        assert crystal.metadata["stacking"] == stacking


def test_a_heterostructure_is_built_on_the_bottom_lattice_and_reports_its_strain() -> None:
    close = twisted_bilayer("mos2", "ws2", 5, 1)
    assert close.metadata["strain"] == pytest.approx((3.160 - 3.153) / 3.153, rel=1e-9)
    assert abs(close.metadata["strain"]) < 0.005  # 0.22 %: a real, nearly lattice-matched pair
    assert set(close.numbers.tolist()) == {16, 42, 74}
    assert close.cell_a[0] == pytest.approx(3.160 * math.sqrt(31))  # the BOTTOM layer's constant
    far = twisted_bilayer("mos2", "mose2", 5, 1)
    assert far.metadata["strain"] == pytest.approx((3.160 - 3.290) / 3.290, rel=1e-9)
    assert far.metadata["strain"] < -0.03  # ~4 %: a qualitative sample, as the docstring says
    assert set(far.numbers.tolist()) == {16, 34, 42}
    # Each layer keeps its own chalcogen height, so the stack is not a fiction of one material.
    top_se = far.positions_a[(far.numbers == 34) & (far.positions_a[:, 2] > 6.15)]
    assert top_se[:, 2].max() == pytest.approx(6.15 + TMD["mose2"].chalcogen_height_a)


def test_a_twist_that_is_not_commensurate_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="coprime"):
        twisted_bilayer("mos2", "mos2", 4, 2)
    with pytest.raises(ValueError, match="m > n"):
        twisted_bilayer("mos2", "mos2", 2, 5)
    with pytest.raises(ValueError, match="nbse2"):
        twisted_bilayer("nbse2", "mos2", 5, 1)
    with pytest.raises(ValueError, match="stacking"):
        twisted_bilayer("mos2", "mos2", 5, 1, stacking="ABC")
    with pytest.raises(ValueError, match="interlayer_a"):
        twisted_bilayer("mos2", "mos2", 5, 1, interlayer_a=0.0)
    with pytest.raises(ValueError, match="a_a"):
        commensurate_angles(6, a_a=-3.16)


def test_metadata_rides_beside_the_atoms_without_touching_their_identity() -> None:
    """A twist angle recorded next to the atoms cannot change the wave through them."""
    plain = mos2_monolayer((2, 2))
    tagged = Crystal(plain.numbers, plain.positions_a, plain.cell_a, {"note": "same atoms"})
    assert structure_hash(tagged) == structure_hash(plain)
    assert tagged == plain
    assert plain.metadata == {}
    with pytest.raises(TypeError):
        tagged.metadata["note"] = "mutable"  # type: ignore[index]
    # And it survives the operations that rebuild a Crystal.
    assert tagged.translated(1.0).metadata["note"] == "same atoms"


def test_the_config_puts_a_bilayer_on_the_stage() -> None:
    assert set(get_args(TMDName)) == set(TMD)
    spec = SampleSpec(kind="bilayer", layers=("mos2", "ws2"), twist=(5, 1), stacking="AB")
    assert spec.is_atomic
    sample = AtomicSample.from_spec(spec)
    assert len(sample.crystal.numbers) == 372
    assert sample.crystal.metadata["layers"] == ("mos2", "ws2")
    # The default is the R-type imaging fixture, not a 42-degree H-type stack.
    assert SampleSpec(kind="bilayer").twist == (3, 2)
    assert TwinBackendConfig(physics="wave", sample="bilayer").twist == (3, 2)
    assert TwinBackendConfig(
        physics="wave", sample="bilayer", twist=(5, 1)
    ).sample_spec().twist == (5, 1)
    with pytest.raises(ValidationError, match="coprime"):
        SampleSpec(kind="bilayer", twist=(4, 2))
    with pytest.raises(ValidationError):
        SampleSpec(kind="bilayer", layers=("mos2", "graphene"))


_Frame = tuple[np.ndarray, tuple[float, float], float, float]


def _supercell_frame(m: int, n: int) -> _Frame:
    """One whole-supercell HAADF frame of the (m, n) bilayer at the Nyquist pitch.

    f = 4, not 2: these tests are about periodicity and orientation, where
    PRISM's window bias does not reach. On an Apple M1 the (3, 2)
    cell costs 0.5 s to build and 0.9 s to scan, the (5, 1) cell 1.5 s and
    3.5 s (the (5, 1) cell is 70 s at f = 2).
    """
    crystal = twisted_bilayer("mos2", "mos2", m, n)
    grid = Grid.for_structure(crystal, _HT_V, _BAND_RAD, multiple_of=4)
    smatrix = build_smatrix(crystal, grid, _HT_V, _APERTURE_RAD, interpolation=4)
    lx, ly = crystal.cell_a
    npx = max(4, math.ceil(lx / _NYQUIST_A))
    npy = max(4, math.ceil(ly / _NYQUIST_A))
    xs = np.arange(npx) * (lx / npx)
    ys = np.arange(npy) * (ly / npy)
    positions = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    signal = scan_signal(smatrix, positions, Aberrations(), Annular(0.061, 0.200))
    image = np.asarray(signal, dtype=np.float64).reshape(npy, npx)
    return (
        image,
        (lx, ly),
        float(crystal.metadata["period_a"]),
        float(math.degrees(crystal.metadata["twist_rad"])),
    )


def _satellite_strength(frame: _Frame) -> tuple[float, float, float]:
    """(|g| of the strongest long-period peak, its amplitude / DC, envelope swing).

    The moire satellite is the coincidence lattice's own {100}, |g| =
    2/(L*sqrt(3)). The rectangular setting holds two coincidence cells, so
    every reflection with an odd index sum is extinct and this ring band
    contains nothing else — the argmax is the satellite or there is no peak.
    """
    image, (lx, ly), period_a, _ = frame
    spectrum = np.fft.fft2(image)
    gx = np.fft.fftfreq(image.shape[1], d=lx / image.shape[1])
    gy = np.fft.fftfreq(image.shape[0], d=ly / image.shape[0])
    g = np.hypot(gy[:, None], gx[None, :])
    satellite = 2.0 / (period_a * math.sqrt(3.0))
    ring = (g > 0.5 * satellite) & (g < 1.6 * satellite)
    amplitude = np.where(ring, np.abs(spectrum), 0.0)
    iy, ix = np.unravel_index(int(np.argmax(amplitude)), amplitude.shape)
    envelope = np.fft.ifft2(np.where(g < 1.6 * satellite, spectrum, 0.0)).real
    return (
        float(g[iy, ix]) / satellite,
        float(amplitude[iy, ix] / abs(spectrum[0, 0])),
        float((envelope.max() - envelope.min()) / image.mean()),
    )


def _beat_a(twist_deg: float) -> float:
    """The metal-sublattice beat a viewer calls "the moire": a / (2 sin(phi/2)).

    The metal lattice is six-fold, so a twist of theta and one of 60 - theta
    beat identically; phi is the folded angle and the beat exists for every
    commensurate cell, whether or not it equals the coincidence period.
    """
    phi = _reduce_deg(twist_deg)
    return TMD["mos2"].a_a / (2.0 * math.sin(math.radians(phi) / 2.0))


def _reflection_strength(frame: _Frame, spacing_a: float) -> float:
    """Strongest reflection within 3 % of the {100} of a lattice of that spacing."""
    image, (lx, ly), _, _ = frame
    spectrum = np.fft.fft2(image)
    gx = np.fft.fftfreq(image.shape[1], d=lx / image.shape[1])
    gy = np.fft.fftfreq(image.shape[0], d=ly / image.shape[0])
    g = np.hypot(gy[:, None], gx[None, :])
    target = 2.0 / (spacing_a * math.sqrt(3.0))
    shell = (g > 0.97 * target) & (g < 1.03 * target)
    return float(np.where(shell, np.abs(spectrum), 0.0).max() / abs(spectrum[0, 0]))


@pytest.fixture(scope="module")
def moire_image() -> _Frame:
    """The (3, 2) bilayer: 13.17 degrees, R-type, 228 atoms, beat = coincidence cell.

    a/(2 sin(theta/2)) = 13.77 A and L = 13.77 A, which is what makes this the
    frame that shows a moire. Only the n = m - 1 family has beat = cell.
    """
    return _supercell_frame(3, 2)


@pytest.fixture(scope="module")
def flat_image() -> _Frame:
    """The (5, 1) bilayer: 42.10 degrees, H-type, 372 atoms, beat != coincidence cell.

    Its metal sublattices beat at a/(2 sin(17.897/2)) = 10.16 A, which is not
    its 17.59 A coincidence cell. The frame therefore carries a moire — every
    twisted bilayer does — but at the beat, sqrt(3) times the satellite radius,
    with NOTHING at the coincidence period itself. That is the control the
    (3, 2) satellite thresholds are calibrated against.
    """
    return _supercell_frame(5, 1)


def test_the_frame_carries_two_hundred_rings_rotated_by_the_twist(
    moire_image: _Frame,
) -> None:
    """A {100} ring is six-fold, so an FFT reads the rotation only mod 60, folded.

    That is min(theta, 60 - theta): 13.174 degrees for this R-type cell, where
    it happens to be theta itself; an H-type cell would read as 60 - theta and
    be indistinguishable here, which is exactly why the family label comes off
    the builder and not off a frame. The tolerance is abs=0.05 against a
    measured 13.1740 vs a true 13.1736 — the 4.5e-4 gap is the two roundings
    to 3 decimals below, and 0.05 is a hundred times that and still a hundred
    times smaller than the 13-degree signal.
    """
    image, (lx, ly), _, twist_deg = moire_image
    power = np.abs(np.fft.fft2(image - image.mean()))
    gx = np.fft.fftfreq(image.shape[1], d=lx / image.shape[1])
    gy = np.fft.fftfreq(image.shape[0], d=ly / image.shape[0])
    g = np.hypot(gy[:, None], gx[None, :])
    target = 2.0 / (TMD["mos2"].a_a * math.sqrt(3.0))
    shell = (g > 0.97 * target) & (g < 1.03 * target)
    where = np.argwhere(shell)
    strongest = np.argsort(power[shell])[::-1][:12]
    azimuths = sorted(
        {round(math.degrees(math.atan2(gy[iy], gx[ix])) % 60.0, 3) for iy, ix in where[strongest]}
    )
    # Two layers, two {100} ring families, and nothing else at that radius.
    assert len(azimuths) == 2, azimuths
    assert _reduce_deg(azimuths[1] - azimuths[0]) == pytest.approx(_reduce_deg(twist_deg), abs=0.05)


def test_the_frame_carries_moire_satellites_at_the_superlattice_spacing(
    moire_image: _Frame,
) -> None:
    """The long period is the coincidence cell's own {100}: |g| = 2/(L*sqrt(3)).

    Measured: the satellite carries 0.00324 of
    the DC amplitude and the low-pass envelope swings 3.0 % of the mean,
    against 0.00061 and 0.5 % for the (5, 1) control below — so these
    thresholds sit at the middle of a factor of five, and the test below
    holds the other end.
    """
    radius, strength, swing = _satellite_strength(moire_image)
    assert radius == pytest.approx(1.0, rel=1e-6)
    assert strength > 0.002
    assert swing > 0.015


def test_a_cell_whose_beat_is_not_its_period_shows_no_satellite_at_its_cell_period(
    flat_image: _Frame,
) -> None:
    """(5, 1) has a moire — at 10.16 A, its beat — and nothing at its 17.59 A cell.

    The negative half of the argument, stated precisely. Nothing in the frame
    repeats on the coincidence period, so the satellite measurement returns
    0.00061 of DC and 0.5 % of the mean, a factor of five below the thresholds
    the (3, 2) frame clears; without this they would be a floor and not a
    discrimination. But the beat is emphatically there — 0.0103 of DC at
    sqrt(3) times the satellite radius, seventeen times the satellite and three
    times the (3, 2) satellite — and this test asserts it rather than letting a
    band edge hide it, because "no moire" would be the wrong lesson to draw.
    """
    _, strength, swing = _satellite_strength(flat_image)
    assert strength < 0.002
    assert swing < 0.015
    beat_a = _beat_a(flat_image[3])
    assert beat_a == pytest.approx(10.158, abs=1e-3)
    assert beat_a == pytest.approx(flat_image[2] / math.sqrt(3.0), rel=1e-4)  # not the cell
    assert _reflection_strength(flat_image, beat_a) > 0.005  # measured 0.0103
