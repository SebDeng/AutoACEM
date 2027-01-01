"""Amorphous carbon as atoms: where it lands, how much of it, and what it does to a signal."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin_samples import AtomicSample
from autoacem.config import ContaminationSpec, SampleSpec, TwinBackendConfig
from autoacem.physics import Aberrations
from autoacem.physics.wave.detectors import Annular, angular_pixel
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.scan import diffraction_series, scan_signal
from autoacem.physics.wave.smatrix import build_smatrix
from autoacem.physics.wave.structure import (
    Crystal,
    _face_stream,
    contaminate,
    contamination_field,
    contamination_fields,
    mos2_monolayer,
    structure_hash,
)
from autoacem.physics.wave.units import wavelength_a

_HT_V = 80e3
_APERTURE_RAD = 30e-3
_BAND_RAD = 0.240
_NYQUIST_A = wavelength_a(_HT_V) / (4.0 * _APERTURE_RAD)
_CARBON_Z = 6


def _minimum_image_distance(points: np.ndarray, cell_a: tuple[float, float]) -> float:
    lx, ly = cell_a
    delta = points[:, None, :] - points[None, :, :]
    delta[..., 0] -= lx * np.round(delta[..., 0] / lx)
    delta[..., 1] -= ly * np.round(delta[..., 1] / ly)
    radius = np.sqrt((delta**2).sum(axis=-1))
    np.fill_diagonal(radius, np.inf)
    return float(radius.min())


def _haadf_mean(crystal: Crystal) -> float:
    grid = Grid.for_structure(crystal, _HT_V, _BAND_RAD, multiple_of=2)
    smatrix = build_smatrix(crystal, grid, _HT_V, _APERTURE_RAD, interpolation=2)
    lx, ly = crystal.cell_a
    npx = max(4, math.ceil(lx / _NYQUIST_A))
    npy = max(4, math.ceil(ly / _NYQUIST_A))
    xs = np.arange(npx) * (lx / npx)
    ys = np.arange(npy) * (ly / npy)
    positions = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
    return float(
        np.asarray(scan_signal(smatrix, positions, Aberrations(), Annular(0.061, 0.200))).mean()
    )


def _lattice_equivalent_probes(cell_a: tuple[float, float]) -> np.ndarray:
    """Six probe sites of the (6, 4) supercell that are the SAME site of the lattice.

    Integer offsets from the cell centre in units of the unit cell ``(a, b)``,
    so every one of them sits on the crystallographically identical spot — a Mo
    column. That matters more than it sounds: the clean lattice's cv is not a
    property of the lattice but of where the probe stands. Measured over 25
    positions in one unit cell of the (6, 4) cell, the
    clean monolayer runs 0.0327 on the column and 0.28 to 0.56 half a lattice
    constant off it, which is why an arbitrary probe grid makes a clean lattice
    look like a contaminated one. On these six the clean cv is identical to
    6e-8, so averaging over them is averaging over film realisations under the
    probe and nothing else.
    """
    lx, ly = cell_a
    a, b = lx / 6.0, ly / 4.0
    offsets = ((0, 0), (1, 1), (2, 0), (-1, 1), (1, -1), (-2, 0))
    return np.array(
        [((lx / 2.0 + i * a) % lx, (ly / 2.0 + j * b) % ly) for i, j in offsets], dtype=np.float64
    )


def _azimuthal_variation(crystal: Crystal, positions_a: np.ndarray) -> float:
    """Mean over probe positions of the sector cv, 31-45 mrad, twelve sectors.

    Just outside the 30 mrad bright-field disc, where a periodic lattice puts a
    smooth diffuse tail and an amorphous film puts speckle. The coefficient of
    variation across the sectors is the number Ronchigram-based aberration
    measurement lives on.

    The MEAN OF THE PER-POSITION CVS, not the cv of an averaged pattern:
    averaging patterns first smooths the very speckle the statistic is there to
    find. Each position contributes an independent look at the film under an
    otherwise identical probe, so six of them turn a one-realisation number
    into an estimate.

    Per-pixel MEANS, not sector sums. The diffraction plane's angular pixel is
    not square on an a x a*sqrt(3) cell -- 1.907 mrad along y against 2.202
    along x -- so the twelve sectors of this band hold 64 to 69 pixels each,
    and a sum over them varies by the sector's area before the sample has
    scattered anything. Measured on that geometry: a
    perfectly isotropic pattern gives a sum-based cv of 0.0298 (uniform) and
    0.0301 (a 1/theta^2 tail), against 0.0000 and 0.0037 once each sector is
    divided by its own pixel count. Dividing turns the statistic from an
    artefact floor plus physics into physics.
    """
    positions = np.asarray(positions_a, dtype=np.float64).reshape(-1, 2)
    grid = Grid.for_structure(crystal, _HT_V, _BAND_RAD)
    (block,) = diffraction_series(
        crystal,
        grid,
        _HT_V,
        _APERTURE_RAD,
        Aberrations(),
        positions,
        0.090,
        chunk=len(positions),
    )
    patterns = np.asarray(block, dtype=np.float64)
    dy, dx = angular_pixel((grid.ny, grid.nx), grid, _HT_V)
    centre = (patterns.shape[-2] - 1) // 2
    theta_y = (np.arange(patterns.shape[-2]) - centre) * dy
    theta_x = (np.arange(patterns.shape[-1]) - centre) * dx
    theta = np.hypot(theta_y[:, None], theta_x[None, :])
    phi = np.arctan2(theta_y[:, None], theta_x[None, :])
    band = (theta > 0.031) & (theta < 0.045)
    sector = ((phi[band] % (2.0 * np.pi)) / (2.0 * np.pi / 12)).astype(int)
    pixels = np.bincount(sector, minlength=12)
    cvs = []
    for pattern in patterns:
        means = np.bincount(sector, pattern[band], minlength=12) / pixels
        cvs.append(means.std() / means.mean())
    return float(np.mean(cvs))


def test_the_field_covers_the_fraction_asked_for_at_the_mean_thickness_asked_for() -> None:
    cell = (25.28, 27.37)
    field = contamination_field(cell, thickness_a=10.0, coverage=0.4, patch_a=20.0, seed=7)
    covered = field > 0.0
    assert covered.mean() == pytest.approx(0.4, abs=0.02)
    assert field[covered].mean() == pytest.approx(
        10.0, rel=1e-9
    )  # the mask's mean, by construction
    assert field.min() == 0.0
    assert 1.5 < field.max() / 10.0 < 4.0  # thin edges, thick centres: a real spread
    # Full coverage covers the thinnest pixel too, so a caller reading
    # ``field > 0`` as the coverage is not handed (N - 1) / N.
    everywhere = contamination_field(cell, thickness_a=10.0, coverage=1.0, patch_a=20.0, seed=7)
    assert (everywhere > 0.0).all()
    assert everywhere.mean() == pytest.approx(10.0, rel=1e-9)
    # Nothing asked for is nothing built.
    assert not contamination_field(cell, thickness_a=10.0, coverage=0.0, patch_a=20.0, seed=7).any()
    assert not contamination_field(cell, thickness_a=0.0, coverage=0.4, patch_a=20.0, seed=7).any()


def test_the_field_is_periodic_so_a_tiled_cell_has_no_seam() -> None:
    """FFT-filtered white noise wraps exactly; a real-space blur would step at the edge.

    The statistic is the jump across the wrap against the jumps between
    neighbouring columns inside — for a field that really is periodic those are
    the same draw, so the ratio sits near one. It is POOLED over the sixteen
    fixtures rather than asserted per fixture, because per fixture it is a mean
    over six or seven edge pixels and has a tail: over 400 fixtures (two cells,
    a hundred seeds, both axes) a correct periodic field exceeded 3x its own
    interior mean once, at 3.454 on the large cell, so a per-fixture bound at 3
    would be a false statement about the code. None of the 400 passed 4.0,
    which is where the loose per-fixture guard below sits; the pooled bound is
    the actual claim.

    Measured: pooled over the sixteen fixtures, each
    field normalised by its own interior mean, the ratio is 0.993 for the
    shipped FFT filter against 4.611 for the same recipe with a real-space,
    edge-clamped Gaussian. Over ten independent four-seed blocks: 0.72-1.26
    against 4.19-5.72 — two populations that do not come close to touching.
    """
    seam_all: list[np.ndarray] = []
    interior_all: list[np.ndarray] = []
    for cell in ((25.28, 27.37), (9.48, 10.95)):
        for seed in (7, 11, 23, 101):
            field = contamination_field(
                cell, thickness_a=10.0, coverage=0.6, patch_a=6.0, seed=seed
            )
            for axis in (0, 1):
                interior = np.abs(np.diff(field, axis=axis))
                seam = np.abs(np.take(field, 0, axis) - np.take(field, -1, axis))
                scale = interior.mean()
                seam_all.append(seam / scale)
                interior_all.append(interior.ravel() / scale)
                assert seam.mean() < 4.0 * scale, (cell, seed, axis)
    assert np.concatenate(seam_all).mean() < 2.0 * np.concatenate(interior_all).mean()


def test_the_sampler_hits_the_density_and_never_breaks_the_minimum_distance() -> None:
    """277 carbons for 40 % of a 692 A^2 cell at 1 nm and 0.10 per A^3.

    Measured: 277 placed of the 277 wanted, closest
    pair 1.4023 A, and 14 carbons within 1.4 A of the x = 0 edge against 24
    within 1.4 A of the far one — the film crosses the boundary, so the
    minimum-image distance below is a claim about the sample and not about
    the arithmetic.
    """
    base = mos2_monolayer((8, 5))
    dirty = contaminate(base, thickness_a=10.0, coverage=0.4, patch_a=20.0, seed=7)
    carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
    field = contamination_field(base.cell_a, thickness_a=10.0, coverage=0.4, patch_a=20.0, seed=7)
    pixel_area = base.area_a2 / field.size
    expected = 0.10 * float(field.sum()) * pixel_area
    assert expected == pytest.approx(277, abs=3)
    assert len(carbon) == pytest.approx(expected, rel=0.10)
    assert _minimum_image_distance(carbon, base.cell_a) >= 1.4 - 1e-9
    # The film crosses the cell edge, which is what makes the wrap in that
    # distance a claim about the sample and not about the arithmetic.
    assert (carbon[:, 0] < 1.4).sum() > 0 and (carbon[:, 0] > base.cell_a[0] - 1.4).sum() > 0
    assert dirty.metadata["contamination"]["atoms"] == len(carbon)
    assert dirty.metadata["contamination"]["faces"] == ("top",)


def test_the_thinnest_lowest_coverage_film_still_gets_every_atom_asked_for() -> None:
    """The hardest fixture for the candidate pool, and it fills.

    The pool is thinned by each candidate's thickness over the field's peak,
    so what strains it is low COVERAGE — a sparse field has a high
    peak-to-mean — and not a thin film. This is the worst case measured: 25 %
    coverage on the (8, 5) cell. At ``_POISSON_OVERSAMPLE = 16`` it placed 69
    of 70 at a 4 A mean and 126 of 140 at 8 A; at the 32 the twin ships, both
    fill exactly. Across a 27-fixture sweep every
    shortfall at 16 was a 25 % coverage row and none was a 60 % or a full one,
    which is the coverage claim as directly as it can be made. Nothing at 0.10
    per A^3 is packing-limited — that limit is
    :func:`test_a_density_past_the_jamming_limit_saturates_and_says_so`.
    """
    base = mos2_monolayer((8, 5))
    for thickness in (4.0, 8.0):
        dirty = contaminate(base, thickness_a=thickness, coverage=0.25, patch_a=10.0, seed=11)
        record = dirty.metadata["contamination"]
        assert record["atoms"] == record["target"], (thickness, record)
        carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
        assert record["atoms"] == len(carbon)
        assert _minimum_image_distance(carbon, base.cell_a) >= 1.4 - 1e-9


def test_a_density_past_the_jamming_limit_saturates_and_says_so() -> None:
    """Asking for more carbon than a 1.4 A exclusion can hold gets what fits.

    A one-pass rejection sampler saturates at the RANDOM SEQUENTIAL ADSORPTION
    density, not at close packing: bulk 3-D RSA jams at a volume fraction of
    about 0.384, which for 1.4 A spheres is 0.267 per A^3. Measured on the
    (8, 5) cell at 12 A full coverage, asked against
    placed, at the shipped pool: 0.10 -> 0.1000, 0.20 -> 0.2000, 0.26 ->
    0.2197, 0.35 -> 0.2248, 0.45 -> 0.2325, 1.00 -> 0.2455 per A^3. The ask is
    refused from 0.26 upward, which is where the RSA ceiling starts to bite.
    The shipped pool stops a little under that ceiling — 0.2325 here against
    the 0.267 the sampler reaches with a pool twelve times larger (0.2443 at
    64, 0.2532 at 128, 0.2713 at 384) — so this asserts the saturation band
    rather than the asymptote, and either way the metadata says what landed.
    """
    base = mos2_monolayer((8, 5))
    field = contamination_field(base.cell_a, thickness_a=12.0, coverage=1.0, patch_a=20.0, seed=7)
    volume = float(field.sum()) * base.area_a2 / field.size
    dirty = contaminate(
        base, thickness_a=12.0, coverage=1.0, patch_a=20.0, seed=7, density_per_a3=0.45
    )
    carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
    record = dirty.metadata["contamination"]
    assert record["atoms"] == len(carbon) < record["target"]  # both numbers, honestly
    assert record["atoms"] / record["target"] < 0.7
    # The RSA band, well under the 0.45 asked. The 0.28 ceiling is set by the
    # shipped pool, not by the physics: raise _POISSON_OVERSAMPLE and the
    # sampler climbs towards the 0.267 RSA limit (0.2713 at a pool of 384), so
    # this bound wants 0.30 if that constant ever moves up.
    assert 0.20 < len(carbon) / volume < 0.28
    assert _minimum_image_distance(carbon, base.cell_a) >= 1.4 - 1e-9


def test_the_film_sits_in_the_slab_above_the_surface_with_the_gap_asked_for() -> None:
    base = mos2_monolayer((3, 2))
    dirty = contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, gap_a=3.3)
    carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
    field = contamination_field(base.cell_a, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11)
    assert carbon[:, 2].min() >= base.z_max_a + 3.3 - 1e-9
    assert carbon[:, 2].max() <= base.z_max_a + 3.3 + field.max() + 1e-9
    assert (dirty.numbers == 42).sum() == (base.numbers == 42).sum()  # the lattice is untouched


def test_the_gap_never_undercuts_the_exclusion_distance() -> None:
    """A carbon may not approach the lattice closer than two carbons may approach.

    The exclusion test only sees the atoms this sampler places, so nothing in
    it would notice a carbon landing on a surface chalcogen; the gap is
    floored at ``min_distance_a`` instead.
    """
    base = mos2_monolayer((3, 2))
    dirty = contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, gap_a=0.5)
    carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
    assert carbon[:, 2].min() >= base.z_max_a + 1.4 - 1e-9


def test_both_faces_can_carry_independent_films() -> None:
    base = mos2_monolayer((3, 2))
    dirty = contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, side="both")
    carbon = dirty.positions_a[dirty.numbers == _CARBON_Z]
    above = carbon[carbon[:, 2] > base.z_max_a]
    below = carbon[carbon[:, 2] < base.z_min_a]
    assert len(above) > 0 and len(below) > 0
    assert dirty.metadata["contamination"]["faces"] == ("bottom", "top")
    fields = contamination_fields(
        base.cell_a, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11, side="both"
    )
    # Independent, not mirrored: the two faces of a real flake do not agree.
    assert not np.allclose(fields["top"], fields["bottom"])
    only_top = contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=11)
    assert len(only_top.numbers) < len(dirty.numbers)


def test_the_field_and_the_sampler_never_share_a_draw() -> None:
    """Two children of ``SeedSequence``, not one integer used twice.

    Building ``default_rng(seed)`` in both consumers would hand them the same
    numbers, and the film's shape would then move whenever the sampler's draw
    count changed. The second assertion is that consequence, pinned through the
    public API: four times the density is four times the candidates, and the
    thickness field underneath is untouched.
    """
    assert not np.array_equal(
        _face_stream(7, 0).standard_normal(8), _face_stream(7, 1).standard_normal(8)
    )
    base = mos2_monolayer((3, 2))
    light = contaminate(
        base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=7, density_per_a3=0.05
    )
    heavy = contaminate(
        base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=7, density_per_a3=0.20
    )
    # 99 against 25: four times the candidates, off by one rounding.
    assert heavy.metadata["contamination"]["target"] == pytest.approx(
        4 * light.metadata["contamination"]["target"], rel=0.05
    )
    assert (
        light.metadata["contamination"]["mean_thickness_a"]
        == heavy.metadata["contamination"]["mean_thickness_a"]
    )


def test_no_coverage_leaves_the_crystal_and_its_cache_key_exactly_as_they_were() -> None:
    base = mos2_monolayer((3, 2))
    assert contaminate(base, thickness_a=10.0, coverage=0.0, patch_a=6.0, seed=1) is base
    dirty = contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=1)
    # The film IS the structure, so the S-matrix cache cannot hand back the clean one.
    assert structure_hash(dirty) != structure_hash(base)
    assert structure_hash(dirty) == structure_hash(
        contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=1)
    )
    assert structure_hash(dirty) != structure_hash(
        contaminate(base, thickness_a=8.0, coverage=0.6, patch_a=6.0, seed=2)
    )


def test_the_spec_puts_a_film_on_the_stage_and_defaults_to_none() -> None:
    assert SampleSpec(kind="mos2").contamination is None
    assert ContaminationSpec().coverage == 0.0  # every existing spec is unchanged
    spec = SampleSpec(
        kind="mos2",
        repeats=(3, 2),
        vacancy_fraction=0.0,
        contamination=ContaminationSpec(coverage=0.6, thickness_a=8.0, patch_a=6.0, seed=11),
    )
    sample = AtomicSample.from_spec(spec)
    assert (sample.crystal.numbers == _CARBON_Z).sum() > 0
    assert (
        TwinBackendConfig(
            physics="wave", sample="mos2", sample_contamination=ContaminationSpec(coverage=0.5)
        )
        .sample_spec()
        .contamination.coverage
        == 0.5
    )


def test_haadf_rises_under_a_carbon_film() -> None:
    """A weak, slowly varying background, not a new lattice.

    Measured (3 x 2 cell, f = 2, 240 mrad band):
    0.004279 clean, 0.004738 under 62 carbons at 60 % coverage and a 1 nm mean
    thickness — a rise of 10.72 %. The window below excludes both "nothing
    happened" and "the film is brighter than the crystal".
    """
    base = mos2_monolayer((3, 2))
    dirty = contaminate(base, thickness_a=10.0, coverage=0.6, patch_a=6.0, seed=11)
    ratio = _haadf_mean(dirty) / _haadf_mean(base)
    assert 1.03 < ratio < 1.40


def test_an_amorphous_film_puts_speckle_where_a_lattice_puts_a_smooth_tail() -> None:
    """The Ronchigram signature the aberration measurement is built on.

    Just outside the bright-field disc a clean monolayer scatters into a
    smooth diffuse tail while an amorphous film speckles. Measured on the
    (6, 4) cell with the probe ON A COLUMN, averaged over six lattice-
    equivalent sites: clean 0.0327, a bare 2 nm a-C
    film 0.4776, the film over the lattice 0.1634 — 14.6x and 5.0x the clean
    lattice. Over seeds 3/7/11/42/101 the bare film runs 0.377 to 0.561
    (11.5-17.1x) and the film on the lattice 0.136 to 0.221 (4.2-6.8x), so the
    bounds below hold for every seed measured and not only for this one.

    ON A COLUMN is load-bearing. The clean lattice's cv is a property of where
    the probe stands, not of the lattice: over 25 positions in one unit cell it
    runs 0.0327 on the Mo column and 0.28 to 0.56 half a lattice constant off
    it, which is a clean crystal speckling as hard as a contaminated one. The
    six sites here are integer unit-cell offsets, so they are the same
    crystallographic point and the clean cv is identical across them to 6e-8;
    what varies between them is the film, which is the point.

    The film is measured on its own as well as on the lattice because in that
    band the lattice scatters 0.0303 of the beam against the film's 0.0012 —
    twenty five times more — so on the lattice the speckle is diluted rather
    than absent, and the two numbers together say something neither says
    alone.
    """
    base = mos2_monolayer((6, 4))
    cell = base.cell_a
    empty = Crystal(np.zeros(0, dtype=np.int64), np.zeros((0, 3)), cell)
    film = contaminate(empty, thickness_a=10.0, coverage=1.0, patch_a=12.0, seed=11)
    both = contaminate(base, thickness_a=10.0, coverage=1.0, patch_a=12.0, seed=11)
    probes = _lattice_equivalent_probes(cell)
    lattice_cv = _azimuthal_variation(base, probes)
    film_cv = _azimuthal_variation(film, probes)
    both_cv = _azimuthal_variation(both, probes)
    assert lattice_cv < 0.07
    assert film_cv > 0.18 and film_cv > 5.0 * lattice_cv
    assert both_cv > 0.065 and both_cv > 2.0 * lattice_cv
