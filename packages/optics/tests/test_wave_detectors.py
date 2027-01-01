"""Detectors integrate one diffraction pattern; angles follow from the window's own grid."""

from __future__ import annotations

import time

import numpy as np
import pytest

from autoacem_optics import Aberrations
from autoacem_optics.wave.detectors import (
    _MASK_SUPERSAMPLE,
    Annular,
    Pixelated,
    Segmented,
    angles,
    angular_pixel,
    diffraction_patterns,
)
from autoacem_optics.wave.grid import Grid
from autoacem_optics.wave.probe import probe_wave
from autoacem_optics.wave.structure import mos2_monolayer
from autoacem_optics.wave.units import wavelength_a


def _vacuum(grid: Grid) -> np.ndarray:
    return probe_wave(grid, 80e3, 0.030, Aberrations(), (grid.lx_a / 2, grid.ly_a / 2))[None]


def test_vacuum_pattern_is_the_aperture_disc_with_unit_sum() -> None:
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    pat = diffraction_patterns(_vacuum(grid))
    assert pat.shape == (1, 128, 128) and pat.dtype == np.float32
    assert float(pat.sum()) == pytest.approx(1.0, rel=1e-5)
    theta, _ = angles((128, 128), grid, 80e3)
    assert theta.shape == (128, 128) and theta[0, 0] == 0.0
    assert theta[0, 1] == pytest.approx(wavelength_a(80e3) / 12.8)
    inside = theta <= 0.030 + 1e-9
    assert float(pat[0][inside].sum()) == pytest.approx(1.0, rel=1e-5)
    assert float(pat[0][~inside].sum()) == pytest.approx(0.0, abs=1e-6)


def test_annular_and_segmented_partition_the_disc() -> None:
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    pat = diffraction_patterns(_vacuum(grid))
    theta, phi = angles((128, 128), grid, 80e3)
    # 40 mrad, not the aperture's own 30: an area-weighted mask keeps only
    # the fraction of an edge pixel that is inside, so a mask cut AT the
    # aperture loses the outer part of the pixels the disc's rim lives in
    # (measured: 0.9761 of the beam, not 1.0). A mask that encloses the disc
    # collects all of it, and that is what a partition test has to compare.
    bf = Annular(0.0, 0.015).integrate(pat, theta, phi)
    rest = Annular(0.015, 0.040).integrate(pat, theta, phi)
    assert bf.shape == (1,)
    assert float(bf[0] + rest[0]) == pytest.approx(1.0, rel=1e-5)
    # A quarter of the disc's area: measured 0.2553 against the exact 0.2500,
    # 2.1 % over, where the boolean mask this replaced read 0.2644, 5.8 %
    # over. What is left is the disc's rim, which this pattern samples on a
    # 1.9 mrad pixel; the mask no longer adds to it.
    assert float(bf[0]) == pytest.approx(0.25, rel=0.03)
    seg = Segmented(4, 0.0, 0.040).integrate(pat, theta, phi)
    assert seg.shape == (1, 4)
    assert float(seg.sum()) == pytest.approx(1.0, rel=1e-5)
    assert np.allclose(seg[0], 0.25, atol=1e-6)  # a round disc splits evenly
    haadf = Annular(0.061, 0.200).integrate(pat, theta, phi)
    assert float(haadf[0]) == pytest.approx(0.0, abs=1e-6)  # nothing scattered in vacuum


def _sector_grid() -> tuple[np.ndarray, np.ndarray]:
    """An 8 x 8 angle grid from ``angles``, deliberately not square.

    An area-weighted mask reads its pixel size off ``theta``'s own corner,
    so a hand-built constant ``theta`` would name a pixel the grid does not
    have. The cell is 4 x 5 A at 80 kV: 10.44 mrad per column, 8.35 per row.
    """
    grid = Grid(nx=8, ny=8, lx_a=4.0, ly_a=5.0)
    return angles((8, 8), grid, 80e3)


def test_segment_zero_starts_at_the_azimuth_and_runs_counter_clockwise() -> None:
    theta, phi = _sector_grid()
    pat = np.zeros((1, 8, 8), dtype=np.float32)
    pat[0, 0, 2] = 1.0  # +x direction, phi = 0, two columns out
    seg = Segmented(4, 0.0, 0.040, azimuth_rad=-np.pi / 4).integrate(pat, theta, phi)
    assert np.argmax(seg[0]) == 0
    pat[:] = 0.0
    pat[0, 2, 0] = 1.0  # +y direction, phi = pi/2
    seg = Segmented(4, 0.0, 0.040, azimuth_rad=-np.pi / 4).integrate(pat, theta, phi)
    assert np.argmax(seg[0]) == 1
    # Two pixels out, not one: the whole pixel has to stay inside its sector
    # for the argmax to mean anything, and the sub-cells of a pixel one step
    # from the origin spread +/- 38 degrees about its centre.
    assert float(seg[0].max()) == pytest.approx(1.0)


def test_an_area_weighted_mask_refuses_an_angle_grid_it_cannot_measure() -> None:
    """The pixel comes off theta's own corner, so theta must be an angles() grid."""
    theta, phi = _sector_grid()
    for bad in (np.zeros((8, 8)), np.full((8, 8), np.nan), np.full((8, 8), -1.0)):
        with pytest.raises(ValueError, match="angles"):
            Annular(0.0, 0.040).weights(bad, phi)
    with pytest.raises(ValueError, match="2 x 2"):
        Annular(0.0, 0.040).weights(theta[:1], phi[:1])
    with pytest.raises(ValueError, match="2 x 2"):
        Segmented(4, 0.0, 0.040).weights(theta[:, :1], phi[:, :1])


def test_a_mask_weighs_the_area_of_a_ring_not_the_pixels_it_covers() -> None:
    """A ring's total weight is its area, to 1e-3, however the edge falls."""
    square = Grid(nx=256, ny=256, lx_a=25.6, ly_a=25.6)
    # Not square, and the second one on purpose: a pixel's area is dy * dx,
    # and on this grid they differ by 6.7 % — enough that a mask weighing
    # dx^2 would miss the analytic area by 60 x the tolerance below.
    oblong = Grid(nx=256, ny=240, lx_a=25.6, ly_a=24.0)
    for grid, shape in ((square, (256, 256)), (oblong, (240, 256))):
        theta, phi = angles(shape, grid, 80e3)
        dy, dx = float(theta[1, 0]), float(theta[0, 1])
        for inner, outer in [
            (0.0, 0.010),
            (0.010, 0.025),
            (0.035, 0.060),
            (0.060, 0.110),
            (0.061, 0.200),
        ]:
            weights = Annular(inner, outer).weights(theta, phi)
            assert weights.dtype == np.float32
            assert weights.shape == shape
            assert float(weights.min()) >= 0.0 and float(weights.max()) <= 1.0
            area = float(weights.sum()) * dy * dx
            exact = np.pi * (outer**2 - inner**2)
            assert area == pytest.approx(exact, rel=1e-3), f"{inner}-{outer}: {area / exact}"
        # The four sectors of a ring partition that ring exactly.
        ring = Annular(0.010, 0.025).weights(theta, phi)
        sectors = Segmented(4, 0.010, 0.025).weights(theta, phi)
        assert sectors.shape == (4, *shape)
        assert np.allclose(sectors.sum(axis=0), ring, atol=1e-6)
    assert Annular(0.0, 0.010).channels == 1
    assert Segmented(4, 0.0, 0.010).channels == 4


def _dense_weights(detector: Annular | Segmented, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """The same masks, written the obvious way: the whole (s*s, wy, wx) grid at once.

    This is the reference the streaming implementation replaced, kept here
    rather than in the kernel because it peaks at 608 MB on a 480 x 480
    window and the kernel must not. Every weight is a count over ``s*s``, so
    "as good as" is not the claim — the two must agree bit for bit.
    """
    s = _MASK_SUPERSAMPLE
    tx, ty = theta * np.cos(phi), theta * np.sin(phi)
    dy, dx = float(theta[1, 0]), float(theta[0, 1])
    steps = (np.arange(s, dtype=np.float64) + 0.5) / s - 0.5
    sub_x = tx[None, None] + (steps * dx).reshape(1, s, 1, 1)
    sub_y = ty[None, None] + (steps * dy).reshape(s, 1, 1, 1)
    flat = (s * s, *theta.shape)
    sub_theta = np.sqrt(sub_x**2 + sub_y**2).reshape(flat)
    radial = (sub_theta >= detector.inner_rad) & (sub_theta < detector.outer_rad)
    if isinstance(detector, Annular):
        return radial.mean(axis=0).astype(np.float32)
    sub_phi = np.arctan2(sub_y, sub_x).reshape(flat)
    turn = detector.azimuth_rad - sub_phi if detector.clockwise else sub_phi - detector.azimuth_rad
    index = np.floor((turn % (2.0 * np.pi)) / (2.0 * np.pi / detector.count))
    index = index.astype(int) % detector.count
    out = np.empty((detector.count, *theta.shape), dtype=np.float32)
    for k in range(detector.count):
        out[k] = (radial & (index == k)).mean(axis=0)
    origin = theta == 0.0
    if bool(np.any(origin)):
        total = radial.mean(axis=0).astype(np.float32)
        out[:, origin] = total[origin] / detector.count
    return out


def test_streaming_the_sub_cells_gives_the_dense_masks_bit_for_bit() -> None:
    """The kernel accumulates one sub-cell at a time; the answer may not move.

    A materialised ``(s*s, wy, wx)`` grid peaks at 257 MB for one annulus
    and 608 MB for four quadrants on a 480 x 480 window, which
    ``scan_signal`` reaches at interpolation 1; streamed the same masks peak
    at 13 and 22 MB. Because every weight is a count over 64 — exact in
    float32 either way — that costs no accuracy at all, which is what
    ``array_equal`` below is asserting rather than ``allclose``.
    """
    grid = Grid(nx=48, ny=48, lx_a=4.8, ly_a=5.4)
    theta, phi = angles((48, 48), grid, 80e3)
    for inner, outer in [(0.0, 0.040), (0.040, 0.090)]:  # one ring through the origin
        annulus = Annular(inner, outer)
        assert np.array_equal(annulus.weights(theta, phi), _dense_weights(annulus, theta, phi))
        for clockwise in (False, True):
            quadrants = Segmented(4, inner, outer, azimuth_rad=0.3, clockwise=clockwise)
            assert np.array_equal(
                quadrants.weights(theta, phi), _dense_weights(quadrants, theta, phi)
            )
    # Not a vacuous comparison: the origin ring really does carry weights
    # strictly between 0 and 1, and its origin pixel really is split.
    w = Annular(0.0, 0.040).weights(theta, phi)
    assert 0.0 < float(w[w < 1.0].max()) < 1.0
    q = Segmented(3, 0.0, 0.040).weights(theta, phi)
    assert float(q[0, 0, 0]) == pytest.approx(float(q[1, 0, 0])) == pytest.approx(float(q[2, 0, 0]))
    assert float(q[:, 0, 0].sum()) == pytest.approx(float(w[0, 0]))


def test_a_prism_window_no_longer_quantises_a_bright_field_ring() -> None:
    """The whole point: an exact ceiling a coarse window used to miss by 20 %.

    A vacuum probe on the shipped default's PRISM window — 8 x 5 MoS2,
    interpolation 4, a 120 x 120 window whose angular pixel is 6.6 x 6.1
    mrad — puts a fraction ``(alpha_ring / alpha)^2`` of the beam inside a
    bright-field ring, exactly, because the probe's intensity is uniform
    over the aperture disc in the far field. The boolean mask read 0.1304
    against 0.1111 on BF-S/Inner (+17.4 %) and 0.3043 against 0.2500 on a
    0-15 mrad ring (+21.7 %). Measured area-weighted:
    +1.90 % and +1.55 %.

    What is left is not the mask but the beam count. ``probe.beam_indices``
    lights a beam whose pixel *centre* is inside the aperture, so this
    window carries 69 beams of 1/69 each where the exact 30 mrad disc holds
    70.114 pixel-areas: an area-weighted numerator over a beam-counted
    denominator reads 70.114/69 = 1.01615, and the first ring measures
    1.01622 at s = 64 — five digits. The lever on it is that aperture test,
    not ``_MASK_SUPERSAMPLE``; the mask's own quadrature converges normally
    (a ring's weight over its analytic area: 1.00283, 1.00082, 0.99882,
    1.00007 at s = 8, 16, 32, 64), and less than 1.3e-14 of the pattern
    lies beyond the aperture, so window truncation is not it either.

    Margin, because there is not much: the gate is 2 %, the shipped s = 8
    reads 1.01902 — 0.10 pp of headroom — and the s -> infinity limit is
    1.01615, 0.38 pp. s = 8 is also the least favourable of the sweep above
    s = 2 (1.0109, 1.0190, 1.0170, 1.0149, 1.0162 at s = 4, 8, 16, 32, 64).
    If this test ever fails, look at the beam count against the disc's area
    in pixels first: a Grid rounding change moves that ratio, and no value
    of s will move it back.
    """
    crystal = mos2_monolayer((8, 5))
    grid = Grid.for_structure(crystal, 80e3, theta_max_rad=0.240, multiple_of=4)
    wy, wx = grid.ny // 4, grid.nx // 4
    window = Grid(nx=wx, ny=wy, lx_a=wx * grid.dx_a, ly_a=wy * grid.dy_a)
    theta, phi = angles((wy, wx), window, 80e3)
    probe = probe_wave(
        window, 80e3, 0.030, Aberrations(), (window.lx_a / 2, window.ly_a / 2)
    )
    pat = diffraction_patterns(probe[None])
    assert float(pat.sum()) == pytest.approx(1.0, rel=1e-5)
    for inner, outer in [(0.0, 0.010), (0.010, 0.025)]:
        ceiling = (outer**2 - inner**2) / 0.030**2
        quadrants = Segmented(4, inner, outer).integrate(pat, theta, phi)[0]
        assert quadrants.shape == (4,)
        # A round beam on a centred ring: every quadrant reads the same.
        assert float(quadrants.max() / quadrants.min()) == pytest.approx(1.0, rel=1e-5)
        total = float(quadrants.sum())
        assert abs(total / ceiling - 1.0) < 0.02, f"{inner}-{outer}: {total / ceiling}"


def test_a_clockwise_ring_numbers_its_sectors_the_other_way() -> None:
    theta, phi = _sector_grid()
    pat = np.zeros((1, 8, 8), dtype=np.float32)
    pat[0, 2, 0] = 1.0  # +y direction, phi = pi/2
    ccw = Segmented(4, 0.0, 0.040, azimuth_rad=-np.pi / 4).integrate(pat, theta, phi)
    cw = Segmented(
        4, 0.0, 0.040, azimuth_rad=-np.pi / 4, clockwise=True
    ).integrate(pat, theta, phi)
    assert int(np.argmax(ccw[0])) == 1  # counter-clockwise: the second sector
    # Clockwise walks the SAME leading edge the other way, which is what
    # config.RingGeometry.azimuth_range_rad means by ``clockwise``: its
    # 1-based index 3 spans -225 to -315 degrees, i.e. 135 down to 45, and
    # that is where phi = 90 falls. 1-based 3 is this kernel's 0-based 2.
    assert int(np.argmax(cw[0])) == 2
    assert float(cw.sum()) == pytest.approx(float(ccw.sum()))


def test_pixelated_crop_is_centred_and_within_the_max_angle() -> None:
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    pat = diffraction_patterns(_vacuum(grid))
    theta, _ = angles((128, 128), grid, 80e3)
    crop = Pixelated(0.040).crop(pat, theta)
    assert crop.ndim == 3 and crop.shape[1] == crop.shape[2]
    assert crop.shape[1] < 128
    c = crop.shape[1] // 2
    assert crop[0, c, c] == pytest.approx(float(pat[0, 0, 0]))
    assert float(crop.sum()) == pytest.approx(1.0, rel=1e-4)


def test_the_origin_pixel_splits_evenly_across_the_segments() -> None:
    # All the intensity in the unscattered beam: every segment must see its
    # share, whatever the count, or a vacuum DPC signal would not be zero.
    # Three sectors do not divide the 64 sub-samples an area-weighted mask
    # uses, so the even split is an explicit rule at theta = 0 and not an
    # accident of the sampling.
    ky, kx = np.meshgrid(np.fft.fftfreq(8), np.fft.fftfreq(8), indexing="ij")
    theta = np.sqrt(ky**2 + kx**2)
    phi = np.arctan2(ky, kx)
    pat = np.zeros((1, 8, 8))
    pat[0, 0, 0] = 1.0
    seg = Segmented(3, 0.0, 1.0).integrate(pat, theta, phi)
    assert seg.shape == (1, 3)
    assert np.all(seg[0] == np.float32(1.0) / np.float32(3.0))  # exactly, not merely close
    assert float(seg.sum()) == pytest.approx(1.0)
    # An inner angle that clears the origin pixel's whole area excludes it,
    # so nothing is shared. The pixel is 0.125 wide here and its farthest
    # sub-sample sits at 0.077, so 0.2 clears it; an inner angle BELOW that
    # no longer excludes it, because an area-weighted mask asks what
    # fraction of the pixel is inside and not where its centre fell.
    outer = Segmented(3, 0.2, 1.0).integrate(pat, theta, phi)
    assert float(outer.sum()) == 0.0


def test_vacuum_segments_are_balanced_so_differential_signals_vanish() -> None:
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    pat = diffraction_patterns(_vacuum(grid))
    theta, phi = angles((128, 128), grid, 80e3)
    seg = Segmented(4, 0.0, 0.030 + 1e-9).integrate(pat, theta, phi)
    total = Annular(0.0, 0.030 + 1e-9).integrate(pat, theta, phi)
    assert float(seg.sum()) == pytest.approx(float(total[0]), rel=1e-6)
    # The DC pixel once landed wholly in segment 0: s0 - s2 was 3.8e-3, 1.5 % of the
    # total. What is left is float32 round-off in the pattern itself (~1e-8).
    assert float(seg[0, 0]) == pytest.approx(float(seg[0, 2]), abs=1e-6)
    assert float(seg[0, 1]) == pytest.approx(float(seg[0, 3]), abs=1e-6)


def test_a_reduced_window_has_a_coarser_step_and_the_same_nyquist() -> None:
    # The S-matrix hands detectors a window smaller than the grid: same pixel pitch,
    # so a shorter window means a coarser reciprocal step and an unchanged corner.
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    full, _ = angles((128, 128), grid, 80e3)
    half, _ = angles((64, 64), grid, 80e3)
    assert half.shape == (64, 64)
    assert half[0, 1] == 2.0 * full[0, 1]
    assert half.max() == full.max()


def test_pixelated_refuses_a_non_positive_max_angle() -> None:
    with pytest.raises(ValueError):
        Pixelated(-0.01)
    with pytest.raises(ValueError):
        Pixelated(0.0)


def test_angular_pixel_is_the_step_of_the_angle_grid() -> None:
    grid = Grid(nx=128, ny=64, lx_a=12.8, ly_a=10.0)
    theta, _ = angles((64, 128), grid, 80e3)
    dy, dx = angular_pixel((64, 128), grid, 80e3)
    assert dx == pytest.approx(float(theta[0, 1]))
    assert dy == pytest.approx(float(theta[1, 0]))
    assert dx == pytest.approx(wavelength_a(80e3) / 12.8)
    assert dy == pytest.approx(wavelength_a(80e3) / 10.0)
    # An S-matrix window is shorter, so its reciprocal step is coarser.
    half_dy, half_dx = angular_pixel((32, 64), grid, 80e3)
    assert (half_dy, half_dx) == pytest.approx((2.0 * dy, 2.0 * dx))


def test_resample_onto_a_coarser_camera_conserves_the_intensity() -> None:
    """Area-weighted binning: what the camera collects is what the pattern had."""
    rng = np.random.default_rng(0)
    pattern = rng.random((27, 27)).astype(np.float32)
    source = 4.0e-3
    # 9 pixels of 3 x the source pixel span exactly the source's own extent.
    binned, camera_pixel = Pixelated(1.0).resample(
        pattern, (source, source), (9, 9), max_angle_rad=27 * source / 2.0
    )
    assert binned.shape == (9, 9)
    assert camera_pixel == pytest.approx((3.0 * source, 3.0 * source))
    assert float(binned.sum()) == pytest.approx(float(pattern.sum()), rel=1e-6)
    # Stacks resample together, and each one on its own agrees.
    stack, _ = Pixelated(1.0).resample(
        np.stack([pattern, 2.0 * pattern]),
        (source, source),
        (9, 9),
        max_angle_rad=27 * source / 2.0,
    )
    assert stack.shape == (2, 9, 9)
    assert np.allclose(stack[0], binned, rtol=1e-6)
    assert np.allclose(stack[1], 2.0 * binned, rtol=1e-6)


def test_resample_onto_a_finer_camera_reproduces_the_pattern() -> None:
    """Bilinear, against a direct evaluation of the same function on the fine grid."""
    source = 4.0e-3
    sigma = 8.0 * source
    axis = (np.arange(27) - 13.0) * source
    gaussian = lambda y, x: np.exp(-((x / sigma) ** 2 + (y / sigma) ** 2))
    pattern = gaussian(axis[:, None], axis[None, :]).astype(np.float32)
    max_angle = 27 * source / 2.0
    fine, camera_pixel = Pixelated(max_angle).resample(pattern, (source, source), (64, 64))
    # The resample conserves intensity, so per-pixel values scale with pixel
    # area; undo that to compare against the function itself.
    density = np.asarray(fine, dtype=np.float64) * (source * source) / (
        camera_pixel[0] * camera_pixel[1]
    )
    fine_axis = (np.arange(64) - 63.0 / 2.0) * camera_pixel[1]
    direct = gaussian(fine_axis[:, None], fine_axis[None, :])
    interior = slice(3, 61)
    assert np.abs(density[interior, interior] - direct[interior, interior]).max() < 1.5e-2
    assert float(fine.sum()) == pytest.approx(float(pattern.sum()), rel=0.01)


def test_resample_refuses_a_pattern_without_an_angular_pixel() -> None:
    pattern = np.ones((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="angular pixel"):
        Pixelated(0.05).resample(pattern, (0.0, 1e-3), (4, 4))
    with pytest.raises(ValueError, match="camera shape"):
        Pixelated(0.05).resample(pattern, (1e-3, 1e-3), (0, 4))
    # A non-positive explicit max angle is refused too. Left through, a negative
    # one gives a negative camera pixel whose two weight matrices cancel in the
    # pattern, so nothing downstream would notice until the angle axis was wrong.
    for bad in (-0.01, 0.0):
        with pytest.raises(ValueError, match="max_angle_rad must be positive"):
            Pixelated(0.05).resample(pattern, (1e-3, 1e-3), (4, 4), max_angle_rad=bad)


def test_a_vacuum_probe_survives_the_crop_and_the_resample() -> None:
    grid = Grid(nx=128, ny=128, lx_a=12.8, ly_a=12.8)
    patterns = diffraction_patterns(_vacuum(grid))
    theta, _ = angles((128, 128), grid, 80e3)
    cropped = Pixelated(0.040).crop(patterns, theta)
    pixel = angular_pixel((128, 128), grid, 80e3)
    camera, camera_pixel = Pixelated(0.040).resample(cropped, pixel, (64, 64))
    assert camera.shape == (1, 64, 64) and camera.dtype == np.float32
    assert camera_pixel == pytest.approx((2 * 0.040 / 64, 2 * 0.040 / 64))
    # The whole 30 mrad probe is inside 40 mrad, so the camera holds all of it.
    assert float(camera.sum()) == pytest.approx(1.0, rel=0.01)


def test_binning_lands_an_off_centre_delta_in_the_pixel_that_covers_it() -> None:
    """The geometry, not just the total: a reversed weight matrix conserves the sum.

    Rectangular throughout — 27 x 18 source, dy != dx, onto a 9 x 6 camera — so
    a transposed weight matrix is a shape error and a reversed one moves the
    delta. Both bins are 3 -> 1 with the pixel edges aligned, and each delta
    sits mid-bin, so exactly one camera pixel covers it, with weight one.
    """
    source = (4.0e-3, 6.0e-3)
    max_angle = 27 * source[0] / 2.0  # == 18 * source[1] / 2: both axes tile exactly
    for iy, ix in ((4, 13), (19, 1)):
        pattern = np.zeros((27, 18), dtype=np.float32)
        pattern[iy, ix] = 1.0
        camera, pixel = Pixelated(1.0).resample(
            pattern, source, (9, 6), max_angle_rad=max_angle
        )
        assert camera.shape == (9, 6)
        assert pixel == pytest.approx((3.0 * source[0], 3.0 * source[1]))
        assert pixel[0] != pixel[1]  # each axis keeps its own pixel
        assert np.argwhere(camera > 1e-6).tolist() == [[iy // 3, ix // 3]]
        assert float(camera[iy // 3, ix // 3]) == pytest.approx(1.0)


def test_resample_of_a_camera_sized_stack_costs_two_matmuls() -> None:
    """Not one three-operand einsum: numpy leaves that unoptimised and it is 10000x slower."""
    camera = Pixelated(0.05)
    pixel = (1e-4, 1e-4)
    # (4, 241, 241): 0.6 ms as two matmuls, 6.3 s as an unoptimised einsum.
    # (16, 481, 481) is a chunk of the shipped 480 x 480 grid onto EMPAD's
    # shape: 11 ms against 100 s. Both bounds are ~20x the measured time.
    for stack_shape, budget_s in (((4, 241, 241), 0.020), ((16, 481, 481), 0.200)):
        stack = np.zeros(stack_shape, dtype=np.float32)
        stack[..., stack_shape[-2] // 2, stack_shape[-1] // 2] = 1.0
        camera.resample(stack, pixel, (128, 128))  # warm the BLAS up
        start = time.perf_counter()
        camera.resample(stack, pixel, (128, 128))
        elapsed = time.perf_counter() - start
        assert elapsed < budget_s, f"{stack_shape} took {elapsed * 1e3:.0f} ms"
