"""A rotated sample turns its diffraction pattern on the camera, and its segments' azimuths.

The kernel computes the pattern in the crystal's frame — positions, tilt and
aberrations are turned into it — so the renderer has to turn the pattern back
into the column's frame on the camera, and turn the column's segment azimuths
into the crystal's. Without that, a crystal drawn at 46.4 deg puts a 46.5 deg
rotation between the camera's centre-of-mass field and the specimen's potential
gradient, which a reconstruction reads as a rotation of the scan frame.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import FourDSettings
from autoacem.physics.wave.detectors import Pixelated, Segmented
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.potential import projected_potential_slices


def _twin(rotation_rad: float) -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(3, 2),
            rotation_rad=rotation_rad,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=21.3e-3,
            camera_length_m=0.270,
            smatrix_interpolation=2,
        )
    )
    twin.set_field_of_view(1.0e-9)
    twin.set_defocus(0.0)
    return twin


def test_a_rotated_resample_conserves_intensity_and_turns_a_spot_by_the_rotation() -> None:
    h, w = 61, 91
    pixel = (0.8e-3, 1.2e-3)  # an anisotropic pattern pixel, like the kernel's
    yy, xx = np.indices((h, w))
    ty = (yy - (h - 1) / 2.0) * pixel[0]
    tx = (xx - (w - 1) / 2.0) * pixel[1]
    disc = (np.hypot(ty, tx) < 20e-3).astype(np.float64)
    spot_angle = 25e-3
    spot = np.exp(-((tx - spot_angle) ** 2 + ty**2) / (2 * (1.5e-3) ** 2))
    pattern = disc + 5.0 * spot
    camera = Pixelated(40e-3)
    still, pix = camera.resample(pattern[None], pixel, (64, 64))
    rho = 0.6
    turned, pix2 = camera.resample(pattern[None], pixel, (64, 64), rotation_rad=rho)
    assert pix == pix2
    # Intensity is conserved through the rotation to well under a percent.
    assert turned.sum() == pytest.approx(still.sum(), rel=5e-3)
    # The disc's radius is unchanged; the spot moved from azimuth 0 to azimuth rho.
    cy, cx = np.indices((64, 64))
    ay = (cy - 31.5) * pix[0]
    ax = (cx - 31.5) * pix[1]
    disc_only, _ = camera.resample(disc[None], pixel, (64, 64), rotation_rad=rho)
    for image in (
        still[0] - 5.0 * camera.resample(spot[None], pixel, (64, 64))[0][0],
        disc_only[0],
    ):
        inside = image > 0.5 * np.median(image[np.hypot(ay, ax) < 10e-3])
        assert np.hypot(ay, ax)[inside].max() == pytest.approx(20e-3, abs=2 * pix[0])
    bright = turned[0] - np.where(np.hypot(ay, ax) < 20e-3, np.median(turned[0]), 0.0)
    peak = np.unravel_index(np.argmax(bright), bright.shape)
    azimuth = math.atan2(ay[peak], ax[peak])
    assert azimuth == pytest.approx(rho, abs=math.atan2(pix[0], spot_angle) * 1.5)
    # Zero rotation is the exact area-weighted path, byte for byte.
    zero, _ = camera.resample(pattern[None], pixel, (64, 64), rotation_rad=0.0)
    assert np.array_equal(zero, still)


def _frame_rotation_deg(twin: TwinMicroscope, size: int = 12) -> tuple[float, float]:
    """The rotation between the camera's CoM field and the specimen's world-frame gradient."""
    series = twin.acquire_4d(
        FourDSettings(camera="EMPAD", size_px=size, dwell_time_s=1e-2)
    ).collect()
    sample = twin._sample
    crystal = sample.crystal
    rot = float(sample.rotation_rad)
    grid = Grid.for_structure(crystal, 80e3, 0.13)
    potential = np.asarray(projected_potential_slices(crystal, grid)).sum(axis=0)
    ny, nx = potential.shape
    lx, ly = crystal.cell_a
    px, py = lx / nx, ly / ny
    gy, gx = np.gradient(potential, py, px)
    positions = np.array([f.metadata.extra["scan_position_m"] for f in series.frames])
    xy = sample.points_to_crystal_a(positions[:, 0], positions[:, 1])

    def sample_periodic(field: np.ndarray, xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
        fx = (xa / px) % nx
        fy = (ya / py) % ny
        i0 = np.floor(fx).astype(int)
        j0 = np.floor(fy).astype(int)
        tx, ty = fx - i0, fy - j0
        i1, j1 = (i0 + 1) % nx, (j0 + 1) % ny
        return (
            field[j0, i0] * (1 - tx) * (1 - ty)
            + field[j0, i1] * tx * (1 - ty)
            + field[j1, i0] * (1 - tx) * ty
            + field[j1, i1] * tx * ty
        )

    gcx = sample_periodic(gx, xy[:, 0], xy[:, 1])
    gcy = sample_periodic(gy, xy[:, 0], xy[:, 1])
    c, s = math.cos(rot), math.sin(rot)
    gradient = np.stack([c * gcx - s * gcy, s * gcx + c * gcy], axis=1)  # world frame
    yy, xx = np.indices((128, 128))
    mask = np.hypot(yy - 63.5, xx - 63.5) < 12.6 + 6
    com = []
    for frame in series.frames:
        data = np.asarray(frame.data, dtype=np.float64) * mask
        total = data.sum()
        com.append(((data * (xx - 63.5)).sum() / total, (data * (yy - 63.5)).sum() / total))
    matrix, *_ = np.linalg.lstsq(gradient, np.array(com), rcond=None)
    matrix = matrix.T
    u, _s, vt = np.linalg.svd(matrix)
    nearest = u @ vt
    return math.degrees(math.atan2(nearest[1, 0], nearest[0, 0])), float(np.linalg.det(nearest))


@pytest.mark.parametrize("rotation_deg", [0.0, 20.0, -46.4])
def test_the_camera_frame_is_the_columns_whatever_the_crystals_rotation(
    rotation_deg: float,
) -> None:
    """The CoM of the camera pattern follows the potential gradient in the WORLD frame.

    If the renderer did not turn the pattern back, a crystal rotated by rho
    would put a rotation of -rho between the two.
    """
    angle, handedness = _frame_rotation_deg(_twin(math.radians(rotation_deg)))
    assert handedness == pytest.approx(1.0)
    assert abs(angle) < 5.0, (
        f"CoM vs gradient rotated by {angle:.1f} deg at rotation {rotation_deg}"
    )


def test_the_segment_azimuths_are_turned_into_the_crystals_frame() -> None:
    """A column-frame segment at azimuth phi cuts the crystal-frame pattern at phi - rho."""
    rho = 0.4
    still = _twin(0.0)._wave._ring_detectors(0.140)
    turned = _twin(rho)._wave._ring_detectors(0.140)
    seen = 0
    for a, b in zip(still, turned, strict=True):
        if isinstance(a, Segmented):
            assert isinstance(b, Segmented)
            assert b.azimuth_rad == pytest.approx(a.azimuth_rad - rho)
            assert (b.count, b.inner_rad, b.outer_rad) == (a.count, a.inner_rad, a.outer_rad)
            seen += 1
    assert seen >= 2  # BF-S and DF-S rings


def test_how_the_crystal_is_turned_is_the_4d_scans_truth_not_its_record(tmp_path) -> None:
    """The crystal's turn is what a reconstruction's orientation is scored against: the twin's
    truth for every frame of the scan, not the series record an operator stores (§3.42)."""
    twin = _twin(0.25)
    stream = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-5))
    assert "sample_rotation_rad" not in stream.record
    series = stream.collect()
    assert twin.frame_truth(series.frames[0])["sample_rotation_rad"] == pytest.approx(0.25)
    assert twin.frame_truth(series.frames[-1])["sample_rotation_rad"] == pytest.approx(0.25)
