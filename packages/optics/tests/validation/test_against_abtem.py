"""Cross-checks of the MIT kernel against abTEM (GPL, validation-only dependency).

Four tiers: a single-atom projected potential, the probe (whose
second test also pins the defocus sign mapping), a MoS2 HAADF frame and a
single-position CBED pattern.

Three conventions have to be translated at the boundary, and each is pinned by
a constant below that the tests themselves check, not by memory of the API: the
array axis order, the aberration coefficient mapping, and the sign of
``defocus``. abTEM is also asked for a hard aperture (``soft=False``) because
ours is hard; with its default softened rim the CBED correlation falls from
1.000 to 0.985, which is the aperture edge model and not the physics under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.wave.detectors import Annular
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.potential import single_atom_potential, slice_edges
from autoacem_optics.wave.probe import probe_wave
from autoacem_optics.wave.scan import ronchigram, scan_signal
from autoacem_optics.wave.smatrix import build_smatrix
from autoacem_optics.wave.structure import Crystal, mos2_monolayer

# The oracle is optional: bound here, as names rather than import statements, so
# that a run without the extra reports this module skipped instead of erroring.
abtem = pytest.importorskip("abtem", reason="install the validation extra")
Atoms = pytest.importorskip("ase", reason="install the validation extra").Atoms

_HT = 80e3
_ALPHA_MRAD = 30.0
_SLICE_A = 1.0

#: abTEM lays its arrays out as (x, y) where ours are (y, x): on a deliberately
#: non-square cell its arrays come back shaped (nx, ny) — asserted in the
#: potential test — and their axis metadata names axis 0 "x [Å]". Every abTEM
#: array below is therefore transposed once, where it is read, by :func:`_yx`.
ABTEM_AXES_ARE_XY = True

#: abTEM's aberration phase is the same series as ours: (2 pi / lambda) times
#: 1/2 alpha^2 C10 + 1/3 alpha^3 C21 cos(phi - phi21) + 1/4 alpha^4 C30 + ...,
#: carried as exp(-i chi). Matching it term by term against
#: Re[B2 omega^2 conj(omega)] gives C21 = 3 |B2| and phi21 = -arg(B2). The factor
#: is not cosmetic: at C21 = |B2| the comatic probe correlates 0.604 with ours,
#: at C21 = 3 |B2| it correlates 0.99994.
ABTEM_COMA_PER_B2 = 3.0

#: Sign mapping established by test_defocused_probe_pins_the_defocus_sign:
#: abTEM's ``defocus`` (Å) equals ABTEM_DEFOCUS_SIGN * c1_m * 1e10, our positive
#: c1_m being overfocus. Recorded here so the mapping is a fact, not a guess —
#: abTEM stores C10 and defines ``defocus`` as -C10, while our C1 is +C10.
ABTEM_DEFOCUS_SIGN = -1.0


def _yx(array: np.ndarray) -> np.ndarray:
    """An abTEM array in our (row = y, column = x) order."""
    return array.T if ABTEM_AXES_ARE_XY else array


def _atoms(crystal: Crystal) -> Atoms:
    """The crystal as an ASE cell whose slicing coincides with ours.

    Our slices are ``potential.slice_edges``: they start at the crystal's
    ``z_min_a`` and step by the slice thickness. abTEM instead cuts the ASE
    cell's z extent into equal slices of its own, so the cell here is built from
    those very edges — the lowest atom on z = 0, the cell as deep as the edges
    reach — and the two partitions coincide. Deriving the depth here instead
    would be a second implementation of the kernel's rounding; without the
    alignment at all, a 2 Å vacuum pad turns abTEM's 4 slices of 1 Å into 8 of
    0.8975 Å and moves every atom to a different depth.
    """
    positions = crystal.positions_a.copy()
    positions[:, 2] -= crystal.z_min_a
    edges = slice_edges(crystal, _SLICE_A)
    depth = float(edges[-1] - edges[0])
    return Atoms(
        numbers=crystal.numbers,
        positions=positions,
        cell=[crystal.cell_a[0], crystal.cell_a[1], depth],
        pbc=True,
    )


def _potential(crystal: Crystal, grid: Grid) -> abtem.Potential:
    return abtem.Potential(
        _atoms(crystal),
        gpts=(grid.nx, grid.ny),
        slice_thickness=_SLICE_A,
        projection="infinite",
        parametrization="lobato",
    )


def test_single_atom_projected_potential_matches_abtem_lobato() -> None:
    # Deliberately not square: the cell is 12 x 16 Å at 0.1 Å, so the two axis
    # orders have different shapes and the transpose below cannot be a no-op.
    grid = Grid(nx=120, ny=160, lx_a=12.0, ly_a=16.0)
    ours = single_atom_potential(42, grid)
    atoms = Atoms("Mo", positions=[(0.0, 0.0, 1.0)], cell=[12.0, 16.0, 2.0], pbc=True)
    pot = abtem.Potential(
        atoms,
        gpts=(grid.nx, grid.ny),
        slice_thickness=2.0,
        projection="infinite",
        parametrization="lobato",
    )
    built = np.asarray(pot.build().compute().array)
    assert built.shape == (1, grid.nx, grid.ny)  # (slice, x, y): ABTEM_AXES_ARE_XY
    theirs = _yx(built[0])
    # Compare away from the singular centre pixel: relative error on a ring.
    yy, xx = np.mgrid[0 : grid.ny, 0 : grid.nx]
    r = np.hypot(np.minimum(xx, grid.nx - xx) * grid.dx_a, np.minimum(yy, grid.ny - yy) * grid.dy_a)
    ring = (r > 0.3) & (r < 2.0)
    rel = np.abs(ours[ring] - theirs[ring]) / np.abs(theirs[ring])
    detail = f"median {np.median(rel):.3g}, max {rel.max():.3g}"
    assert np.median(rel) < 2e-3, detail  # measured 1.6e-4
    assert rel.max() < 3e-3, detail  # measured 7.0e-4: no pixel of the ring is an outlier


def _abtem_probe(
    grid: Grid,
    position_a: tuple[float, float],
    *,
    defocus_a: float = 0.0,
    aberrations: dict[str, float] | None = None,
) -> np.ndarray:
    """abTEM's complex vacuum probe on our grid, in our axis order."""
    probe = abtem.Probe(
        energy=_HT,
        semiangle_cutoff=_ALPHA_MRAD,
        soft=False,
        extent=(grid.lx_a, grid.ly_a),
        gpts=(grid.nx, grid.ny),
        defocus=defocus_a,
        aberrations=aberrations or {},
    )
    return _yx(np.asarray(probe.build(position_a).compute().array))


def test_probe_intensity_matches_abtem() -> None:
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    centre = (12.8, 12.8)
    ours = np.abs(probe_wave(grid, _HT, _ALPHA_MRAD * 1e-3, Aberrations(), centre)) ** 2
    assert ours.sum() == pytest.approx(1.0, rel=1e-5)
    theirs = np.abs(_abtem_probe(grid, centre)) ** 2
    theirs /= theirs.sum()  # abTEM normalises its own way; both are then fractions
    correlation = np.corrcoef(ours.ravel(), theirs.ravel())[0, 1]
    # measured 1 - 1.0e-12. A correlation deficit is QUADRATIC in the relative
    # error of the arrays it compares, so complex64's ~1e-7 is not a 1e-7 floor
    # here — it is ~1e-14, and a gate at 1e-7 was seven decades of slack. Read
    # the other way: the measured 1e-12 deficit is a relative error of ~1.4e-6,
    # about a dozen float32 epsilons of FFT round-off, which is where two
    # complex64 codes should land. 1e-10 keeps two decades above the
    # measurement and is still far above anything round-off can produce.
    assert correlation > 1.0 - 1e-10, f"probe correlation 1 - {1.0 - correlation:.3g}"


def test_defocused_probe_pins_the_defocus_sign() -> None:
    """The sign lives in the phase, so the score here is a complex overlap.

    Negating chi maps psi(r) to conj(psi(-r)), so the two defocus signs give
    vacuum *intensities* that differ at most by a point inversion — and the
    comatic term's own sign flip is that same inversion, so a defocused,
    comatic probe has the same intensity either way (measured: both signs
    correlate 0.999943). The complex wave does carry the sign; the
    phase-invariant overlap |<ours, theirs>| separates them 0.999999 to 0.436.
    """
    grid = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    centre = (12.8, 12.8)
    c1_m, b2_m = 30e-10, 2e-7
    ours = probe_wave(grid, _HT, _ALPHA_MRAD * 1e-3, Aberrations(c1_m=c1_m, b2_m=b2_m), centre)
    ours = ours / np.linalg.norm(ours)
    coma = {"C21": ABTEM_COMA_PER_B2 * b2_m * 1e10, "phi21": 0.0}
    overlap = {}
    for sign in (+1.0, -1.0):
        theirs = _abtem_probe(grid, centre, defocus_a=sign * c1_m * 1e10, aberrations=coma)
        theirs = theirs / np.linalg.norm(theirs)
        overlap[sign] = float(abs(np.vdot(ours, theirs)))
    best = max(overlap, key=lambda sign: overlap[sign])
    assert best == ABTEM_DEFOCUS_SIGN, f"overlaps {overlap}"
    assert overlap[best] > 0.99999, f"overlaps {overlap}"  # measured 0.9999993
    assert overlap[-best] < 0.5, f"overlaps {overlap}"  # measured 0.4356, so the sign is decided


@pytest.mark.parametrize(
    ("interpolation", "min_correlation", "mean_rel"),
    [(1, 0.9999, 0.01), (2, 0.99, 0.10)],
)
def test_mos2_haadf_frame_matches_abtem_multislice(
    interpolation: int, min_correlation: float, mean_rel: float
) -> None:
    """The frame, and the absolute fraction of the beam the annulus collects.

    The band limit is set from 240 mrad rather than from the detector's own 200
    so the annulus edge sits at 82 % of the antialias cutoff. At the cutoff the
    two codes' masks disagree — abTEM's tapers, ours cuts hard — and comparing
    there is comparing the taper: on a 203.4 mrad band our mean ran 4.4 % high,
    falling to 3.3 %, 2.1 % and 1.8 % as the outer angle was walked back to 180,
    150 and 120 mrad. Not all 4.4 points were the band edge: asking for 240
    mrad also refines the grid (144 x 160 -> 180 x 192), and the walk-back
    series above puts about 1.8 of them on that finer sampling rather than on
    the margin. With the margin the exact ``interpolation=1`` path lands
    0.16 % low, so the two agree on the absolute fraction and not only the shape.

    ``WaveRenderer`` applies this margin as ``_THETA_MARGIN``, so the shipped
    twin builds the band this test validates.

    One more difference belongs to us and not to the oracle: our annular mask
    is AREA-WEIGHTED (DESIGN §3.15) and abTEM's bins by pixel centre, which
    on this configuration moves our mean by -0.56 % at f = 1 and -2.46 % at
    f = 2 (measured against our own boolean mask on
    the same scan). The recorded agreement therefore reads about 0.7 % low at
    f = 1 and 4.3 % high at f = 2, both inside the mean_rel below. If a
    future measurement puts the f = 1 row outside 1 %, the honest fix is to
    widen THAT number with the measurement written here — not to go back to a
    mask that reads a 10 mrad ring 20 % high.

    Read the f = 1 row for what it now is. It compares what we SHIP against
    the oracle, which is the comparison worth keeping, but 0.56 of the 0.71
    points it spends is detector convention rather than physics, so 71 % of
    the gate is consumed before the propagator is asked anything. A PRISM
    regression of 0.3 % or less hides inside that offset, and a 0.3 %
    improvement is invisible. The row still catches a gross error; it no
    longer resolves a small one, and the correlation gate above is the more
    sensitive half of this test.
    """
    crystal = mos2_monolayer((3, 2))
    grid = Grid.for_structure(crystal, _HT, theta_max_rad=0.240, multiple_of=2)
    sm = build_smatrix(
        crystal,
        grid,
        _HT,
        _ALPHA_MRAD * 1e-3,
        interpolation=interpolation,
        slice_thickness_a=_SLICE_A,
    )
    n = 12
    xs = np.linspace(0.0, crystal.cell_a[0], n, endpoint=False)
    ys = np.linspace(0.0, crystal.cell_a[1], n, endpoint=False)
    positions = np.array([(x, y) for y in ys for x in xs])
    ours = scan_signal(sm, positions, Aberrations(), Annular(0.061, 0.200)).reshape(n, n)

    probe = abtem.Probe(energy=_HT, semiangle_cutoff=_ALPHA_MRAD, soft=False)
    detector = abtem.AnnularDetector(inner=61, outer=200)  # mrad, as our radians are
    measured = probe.scan(
        _potential(crystal, grid), scan=abtem.CustomScan(positions), detectors=detector
    ).compute()
    # A CustomScan is a list of positions, not an image: (P,) in the order given.
    theirs = np.asarray(measured.array).reshape(n, n)
    correlation = np.corrcoef(ours.ravel(), theirs.ravel())[0, 1]
    # Measured with the boolean mask: f = 1 correlated 0.999995 and ran
    # 0.16 % low on 167 beams; f = 2 correlated 0.998975 and ran 6.9 % high
    # on 41. Area-weighted, 2026-09-05: f = 1 correlates 0.999990 and runs
    # 0.712 % low; f = 2 correlates 0.999020 and runs 4.27 % high. Nothing
    # but the interpolation differs between the two rows, so what is left at
    # f = 2 is the price of PRISM's L/f window and belongs to our
    # approximation, not to the oracle.
    assert correlation > min_correlation, f"HAADF correlation {correlation:.6f}"
    assert ours.mean() == pytest.approx(theirs.mean(), rel=mean_rel), (
        f"HAADF mean ratio {ours.mean() / theirs.mean():.4f}"
    )


def test_cbed_pattern_matches_abtem() -> None:
    crystal = mos2_monolayer((3, 2))
    grid = Grid.for_structure(crystal, _HT, theta_max_rad=0.120, multiple_of=1)
    mo = tuple(crystal.positions_a[crystal.numbers == 42][0, :2])
    ours, _pixel = ronchigram(
        crystal,
        grid,
        _HT,
        _ALPHA_MRAD * 1e-3,
        Aberrations(),
        mo,
        0.060,
        slice_thickness_a=_SLICE_A,
    )

    probe = abtem.Probe(energy=_HT, semiangle_cutoff=_ALPHA_MRAD, soft=False)
    waves = probe.multislice(_potential(crystal, grid), scan=[mo]).compute()
    # "full" keeps abTEM's pattern on the wave's own reciprocal grid rather than
    # downsampling it, so it can be cropped exactly as Pixelated.crop crops ours.
    patterns = waves.diffraction_patterns(max_angle="full", parity="none")
    # The reciprocal axes pin the centring our crop assumes: numpy's fftshift,
    # zero frequency at index n // 2 of each axis.
    kx_axis, ky_axis = patterns.base_axes_metadata
    assert round(-kx_axis.offset / kx_axis.sampling) == grid.nx // 2
    assert round(-ky_axis.offset / ky_axis.sampling) == grid.ny // 2
    full = _yx(np.squeeze(np.asarray(patterns.array)))
    hy, hx = (ours.shape[0] - 1) // 2, (ours.shape[1] - 1) // 2
    cy, cx = grid.ny // 2, grid.nx // 2
    theirs = full[cy - hy : cy + hy + 1, cx - hx : cx + hx + 1]

    a = ours / ours.sum()
    b = theirs / theirs.sum()
    correlation = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    # measured 1 - 2.9e-8: a relative error of ~2.4e-4, three orders of
    # magnitude above float32 round-off, so this is not a precision floor but a
    # real difference between the two multislices — how the potential is
    # sampled and sliced, where our full-bandwidth construction and abTEM's
    # part company. The gate stays 1.5 decades above it to leave that
    # difference room to move with the grid and the abTEM version.
    assert correlation > 1.0 - 1e-6, f"CBED correlation 1 - {1.0 - correlation:.3g}"
