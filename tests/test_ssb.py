"""Single side band ptychography on a twin scan: columns where the crystal put them, positive."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.ptycho_calibration import com_field, fit_rotation
from autoacem.analysis.ssb import (
    SSBResult,
    camera_angles,
    count_electrons,
    ssb_reconstruct,
    stack_series,
)
from autoacem.config import TwinBackendConfig
from autoacem.events import EventBus
from autoacem.instrument.types import FourDSettings
from autoacem.physics.aberrations import Aberrations
from autoacem.plans import Acquire4D, PlanDriver
from autoacem.recipes.engine import RecipeContext
from autoacem.session import Session

SIZE, STEP_A = 20, 0.4


def _scan(tmp_path: Path, defocus_m: float):
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=1,
            supercell=(4, 3),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=21.3e-3,
            smatrix_interpolation=2,
            camera_length_m=0.27,
            probe_current_a=1e-8,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(SIZE * STEP_A * 1e-10)
    twin.set_defocus(defocus_m)
    bus = EventBus()
    session = Session.scratch(tmp_path / f"df{defocus_m:+.1e}", events=bus)
    ctx = RecipeContext(
        microscope=twin, datastore=session.datastore, events=bus, data_keys=[], recipe_name="ssb"
    )

    def plan():
        return (
            yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=SIZE, dwell_time_s=1e-3), prefix="ssb"
            )
        )

    result = PlanDriver(ctx).drive(plan())
    frames = session.datastore.read_frames(result.key)
    data = stack_series(frames, (SIZE, SIZE))
    positions_m = np.array([f.metadata.extra["scan_position_m"] for f in frames])
    sample = twin._wave._sample
    positions_a = sample.points_to_crystal_a(positions_m[:, 0], positions_m[:, 1]).reshape(SIZE, SIZE, 2)
    return data, positions_a, frames[0].metadata.extra, sample.crystal


def _projected_columns_a(crystal, area_a: tuple[float, float, float, float]) -> np.ndarray:
    """Column positions (Å, crystal frame) inside ``(x0, x1, y0, y1)``: the cell tiled, coincident
    projections (to 0.02 Å) merged."""
    x0, x1, y0, y1 = area_a
    lx, ly = crystal.cell_a
    xy = crystal.positions_a[:, :2]
    tiles = [
        xy + np.array([i * lx, j * ly])
        for i in range(math.floor(x0 / lx) - 1, math.ceil(x1 / lx) + 2)
        for j in range(math.floor(y0 / ly) - 1, math.ceil(y1 / ly) + 2)
    ]
    pos = np.vstack(tiles)
    pos = pos[(pos[:, 0] >= x0) & (pos[:, 0] < x1) & (pos[:, 1] >= y0) & (pos[:, 1] < y1)]
    return np.unique(np.round(pos / 0.02) * 0.02, axis=0)


def _column_contrast(phase: np.ndarray, positions_a: np.ndarray, crystal) -> float:
    """Mean phase at the projected columns, in units of the image's standard deviation."""
    x0, y0 = positions_a[0, 0]
    dx = positions_a[0, 1, 0] - x0
    dy = positions_a[1, 0, 1] - y0
    cols_a = _projected_columns_a(
        crystal, (x0 + 1.5, positions_a[0, -1, 0] - 1.5, y0 + 1.5, positions_a[-1, 0, 1] - 1.5)
    )
    ix = np.rint((cols_a[:, 0] - x0) / dx).astype(int)
    iy = np.rint((cols_a[:, 1] - y0) / dy).astype(int)
    assert len(ix) >= 4
    return float((phase[iy, ix] - phase.mean()).mean() / phase.std())


def _reconstruct(data, positions_a, extra, aberrations=None, **kwargs) -> SSBResult:
    dx = float(positions_a[0, 1, 0] - positions_a[0, 0, 0])
    dy = float(positions_a[1, 0, 1] - positions_a[0, 0, 1])
    return ssb_reconstruct(
        data,
        scan_step_a=(dy, dx),
        angular_pixel_rad=tuple(extra["angular_pixel_rad"]),
        aperture_rad=float(extra["aperture_rad"]),
        ht_v=80e3,
        aberrations=aberrations,
        **kwargs,
    )


def test_a_focused_scan_puts_positive_phase_on_the_columns(tmp_path: Path) -> None:
    data, positions_a, extra, crystal = _scan(tmp_path, 0.0)
    result = _reconstruct(data, positions_a, extra)
    assert result.shape == (SIZE, SIZE) and result.pixel_a == pytest.approx((STEP_A, STEP_A), abs=1e-6)
    # The 21.3 mrad disc on the EMPAD at 270 mm is 12.6 px of radius: ~500 pixels.
    assert 450 < result.bright_field_pixels < 550
    assert result.cutoff_inv_a == pytest.approx(2 * 21.3e-3 / 0.04176, rel=0.01)
    # Nothing beyond 2 alpha: the trotter count is zero at the scan's corner frequency.
    assert result.trotter_pixels[0, 0] == 0
    assert result.trotter_pixels.max() > 0
    phase = result.phase
    # Columns are the bright places, well above the image's scatter ...
    assert _column_contrast(phase, positions_a, crystal) > 1.5
    assert phase.max() > 0.2 and phase.max() > -2 * phase.min()
    # ... and on the other side band they are not: the conjugate spectrum is the wrong convention.
    conj = result.object_fourier.copy()
    conj[1:, :] = np.conj(conj[1:, :])
    conj[0, 1:] = np.conj(conj[0, 1:])
    assert _column_contrast(np.angle(np.fft.ifft2(conj)), positions_a, crystal) < 0.5
    # The image is on the scan raster the right way round: flipped in y it no longer fits.
    assert _column_contrast(phase[::-1, :], positions_a, crystal) < 1.5
    # The phase offset leaves the columns in place.
    assert _column_contrast(result.phase_with_offset(0.8), positions_a, crystal) > 1.0
    np.testing.assert_allclose(result.phase_with_offset(0.0), phase)


def test_the_aberration_correction_takes_the_defocus_back_out(tmp_path: Path) -> None:
    data, positions_a, extra, crystal = _scan(tmp_path, -10e-9)
    corrected = _reconstruct(data, positions_a, extra, Aberrations(c1_m=-10e-9))
    uncorrected = _reconstruct(data, positions_a, extra)
    opposite = _reconstruct(data, positions_a, extra, Aberrations(c1_m=+10e-9))
    assert _column_contrast(corrected.phase, positions_a, crystal) > 1.5
    # The defocused probe blurs the uncorrected image and the wrong sign destroys it.
    assert corrected.phase.max() > 1.8 * uncorrected.phase.max()
    assert _column_contrast(opposite.phase, positions_a, crystal) < 0.5


def test_a_turned_camera_is_read_with_the_rotation_the_field_measures(tmp_path: Path) -> None:
    data, positions_a, extra, crystal = _scan(tmp_path, 0.0)
    pixel = tuple(extra["angular_pixel_rad"])
    # The twin's frame: neither turned nor mirrored, and the centre-of-mass field says so.
    plain = fit_rotation(*com_field(data, pixel))
    assert not plain.flipped and min(plain.rotation_deg, 360.0 - plain.rotation_deg) < 3.0
    # A quarter turn of every frame moves a pixel's (x, y) to (y, -x); the field reads +90
    # degrees, and that number, handed to SSB as it is, puts the columns back.
    turned = np.rot90(data, k=1, axes=(2, 3))
    fit = fit_rotation(*com_field(turned, pixel))
    assert not fit.flipped and fit.rotation_deg == pytest.approx(90.0, abs=3.0)
    corrected = _reconstruct(turned, positions_a, extra, camera_rotation_rad=math.radians(fit.rotation_deg))
    uncorrected = _reconstruct(turned, positions_a, extra)
    assert _column_contrast(corrected.phase, positions_a, crystal) > 1.5
    assert _column_contrast(corrected.phase, positions_a, crystal) > _column_contrast(
        uncorrected.phase, positions_a, crystal
    )
    # A mirrored frame is no rotation's to undo, and the fit says which state it is in.
    mirrored = fit_rotation(*com_field(data[:, :, ::-1, :], pixel))
    assert mirrored.flipped


def test_a_half_turn_with_the_opposite_defocus_is_exactly_the_negated_phase(tmp_path: Path) -> None:
    data, positions_a, extra, crystal = _scan(tmp_path, -10e-9)
    truth = _reconstruct(data, positions_a, extra, Aberrations(c1_m=-10e-9))
    half = _reconstruct(np.rot90(data, k=2, axes=(2, 3)), positions_a, extra, Aberrations(c1_m=+10e-9))
    np.testing.assert_allclose(half.phase, -truth.phase, atol=1e-5 * float(np.abs(truth.phase).max()))
    # ... which is why band power cannot tell them apart and the phase's skewness must.
    assert _column_contrast(truth.phase, positions_a, crystal) > 1.5
    assert _column_contrast(half.phase, positions_a, crystal) < -1.5


def test_the_camera_axes_and_the_refusals() -> None:
    ty, tx = camera_angles((4, 6), (0.001, 0.002))
    np.testing.assert_allclose(ty, [-0.0015, -0.0005, 0.0005, 0.0015])
    np.testing.assert_allclose(tx, [-0.005, -0.003, -0.001, 0.001, 0.003, 0.005])
    small = np.ones((4, 4, 16, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="ny, nx, ky, kx"):
        ssb_reconstruct(small[0], scan_step_a=0.5, angular_pixel_rad=1e-3, aperture_rad=0.02, ht_v=80e3)
    with pytest.raises(ValueError, match="disc"):
        ssb_reconstruct(small, scan_step_a=0.5, angular_pixel_rad=0.02, aperture_rad=0.01, ht_v=80e3)
    with pytest.raises(ValueError, match="positive"):
        ssb_reconstruct(small, scan_step_a=-0.5, angular_pixel_rad=1e-3, aperture_rad=0.02, ht_v=80e3)
    with pytest.raises(ValueError, match="no counts"):
        ssb_reconstruct(np.zeros_like(small), scan_step_a=0.5, angular_pixel_rad=1e-3, aperture_rad=0.01, ht_v=80e3)
    with pytest.raises(ValueError, match="fill"):
        stack_series([], (2, 2))


def test_counting_rounds_camera_counts_to_electrons_and_drops_the_readout_noise() -> None:
    rng = np.random.default_rng(3)
    truth = rng.poisson(0.3, size=(4, 4, 32, 32)).astype(np.float32)
    counts = truth * 155.06 + rng.normal(0.0, 6.2, truth.shape)
    counted = count_electrons(counts, 155.06)
    np.testing.assert_array_equal(counted, truth)
    assert counted.dtype == np.float32 and counted.min() >= 0.0
    # An offset is taken off first; a bad gain is refused.
    np.testing.assert_array_equal(count_electrons(counts + 10.0, 155.06, offset_counts=10.0), truth)
    with pytest.raises(ValueError, match="gain"):
        count_electrons(counts, 0.0)
