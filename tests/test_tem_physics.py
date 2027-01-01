"""TEM image physics in the twin (DESIGN §3.29): the optics, the transfer grid, the camera.

Three layers, as the code has them. ``tem_optics`` is pure physics and is
checked against itself, the literature's sizes, and the wave kernel.
``TransferGridSample`` is checked against its own ground truth. The twin's
``acquire_camera`` is checked end to end: the pattern a SAED exposure records
gives back the twist the world was built with, and the Ceta is refused in
diffraction by every layer that can refuse it.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from autoacem.adapters import tem_optics as t
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_transfer_grid import TransferGridSample
from autoacem.config import (
    TransferGridSpec,
    TwinBackendConfig,
    TwinCameraResponse,
    TwinTemConfig,
    TwinTemOpticsConfig,
)
from autoacem.errors import AdapterError, NotSupportedError, SafetyError
from autoacem.events import EventBus
from autoacem.instrument.microscope import is_ceta, refuse_ceta_in_diffraction
from autoacem.instrument.types import CameraSettings, OpticalMode, StagePosition
from autoacem.physics.wave.grid import Grid
from autoacem.physics.wave.multislice import propagate
from autoacem.physics.wave.potential import projected_potential_slices
from autoacem.physics.wave.structure import graphene, tmd_monolayer
from autoacem.plans.driver import PlanDriver
from autoacem.plans.messages import AcquireCamera
from autoacem.recipes.engine import RecipeContext

_HT = 300e3
_GRAPHENE_A = 2.46


# -- the optics ------------------------------------------------------------------


def test_elastic_mean_free_paths_have_the_literature_sizes() -> None:
    carbon = t.Phase.amorphous("c", t.AMORPHOUS_CARBON)
    gold = t.Phase.polycrystal("au", t.GOLD)
    # Amorphous carbon at 300 kV: a few hundred nm; gold: ~10 nm.
    assert 150.0 < 1.0 / t.mu_elastic(carbon, _HT) < 400.0
    assert 6.0 < 1.0 / t.mu_elastic(gold, _HT) < 20.0
    # Faster electrons scatter less.
    assert t.mu_elastic(carbon, 80e3) > 2.0 * t.mu_elastic(carbon, _HT)
    # Lenz: the inelastic share falls as 20 / Z.
    assert t.inelastic_cross_section_a2(6, _HT) / t.elastic_cross_section_a2(6, _HT) == (
        pytest.approx(20.0 / 6.0)
    )


def test_a_cross_section_inside_and_outside_an_angle_add_to_the_whole() -> None:
    total = t.elastic_cross_section_a2(79, _HT)
    inside = t.elastic_cross_section_within_a2(79, _HT, 10e-3)
    outside = t.elastic_cross_section_a2(79, _HT, 10e-3)
    assert inside + outside == pytest.approx(total)
    assert inside > 0.0 and outside > 0.0
    # A heavy atom throws more of its scattering wide than a light one: the
    # reason HAADF sees gold and a small objective aperture sees carbon.
    carbon_inside = t.elastic_cross_section_within_a2(6, _HT, 10e-3)
    assert carbon_inside / t.elastic_cross_section_a2(6, _HT) > inside / total


def test_a_powder_scatters_into_its_rings_about_what_its_atoms_scatter() -> None:
    """The 1/2 in the ring formula: the rings carry the incoherent total, less the
    forward scattering a crystal hands to its direct beam."""
    q, per_nm = t.powder_rings(t.GOLD, _HT, 6.0)
    incoherent = t.mu_elastic(t.Phase.polycrystal("au", t.GOLD), _HT)
    assert 0.7 * incoherent < per_nm.sum() < incoherent
    # Gold's first rings: 111 then 200, at d = 2.354 and 2.039 Å.
    assert 1.0 / q[0] == pytest.approx(4.078 / math.sqrt(3.0), rel=1e-6)
    assert 1.0 / q[1] == pytest.approx(4.078 / 2.0, rel=1e-6)
    assert per_nm[0] > per_nm[1]


def _ring(phase: t.Phase, q0: float) -> float:
    spots = t.layer_reflections(phase, _HT, (0.0, 0.0), 1.2)
    radius = np.hypot(spots.q[:, 0], spots.q[:, 1])
    return float(spots.intensity[np.isclose(radius, q0, rtol=1e-4)].mean())


def test_graphene_counts_its_layers_in_the_ring_ratio() -> None:
    """Monolayer: inner {1-100} brighter than outer {2-1-10}. AB bilayer: reversed.
    AA: the monolayer's ratio, four times as bright."""
    g = graphene()
    b = _GRAPHENE_A * math.sqrt(3.0)
    inner, outer = 2.0 / (_GRAPHENE_A * math.sqrt(3.0)), 2.0 / _GRAPHENE_A
    mono = t.Phase.stack("1", [t.Layer(g)])
    ab = t.Phase.stack("ab", [t.Layer(g), t.Layer(g, shift_a=(0.0, b / 3.0), z_a=3.35)])
    aa = t.Phase.stack("aa", [t.Layer(g), t.Layer(g, z_a=3.35)])
    assert _ring(mono, inner) / _ring(mono, outer) > 1.0
    assert _ring(ab, inner) / _ring(ab, outer) < 1.0
    assert _ring(aa, inner) == pytest.approx(4.0 * _ring(mono, inner), rel=1e-9)
    assert _ring(aa, inner) / _ring(aa, outer) == pytest.approx(
        _ring(mono, inner) / _ring(mono, outer), rel=1e-9
    )


@pytest.mark.parametrize("crystal", [graphene(), tmd_monolayer("mos2")], ids=["C", "MoS2"])
def test_kinematic_spots_agree_with_a_plane_wave_through_the_wave_kernel(crystal) -> None:
    """A cross-check: gamma * lambda * F / A against multislice, first order."""
    grid = Grid.for_structure(crystal, _HT, 0.08)
    slices = projected_potential_slices(crystal, grid, 1.0)
    exit_wave = propagate(np.ones((grid.ny, grid.nx)), slices, grid, _HT, 1.0)
    spectrum = np.abs(np.fft.fft2(exit_wave)) ** 2 / (grid.nx * grid.ny) ** 2
    phase = t.Phase.stack("x", [t.Layer(crystal)])
    spots = t.layer_reflections(phase, _HT, (0.0, 0.0), 0.5)
    lx, ly = crystal.cell_a
    for (qx, qy), kinematic in zip(spots.q, spots.intensity, strict=True):
        h, k = round(qx * lx), round(qy * ly)
        multislice = spectrum[k % grid.ny, h % grid.nx]
        assert multislice == pytest.approx(kinematic, rel=0.10)


def test_a_tilt_stretches_the_pattern_by_one_over_cos_across_its_axis() -> None:
    g = t.Phase.stack("1", [t.Layer(graphene())])
    flat = t.layer_reflections(g, _HT, (0.0, 0.0), 0.6)
    beta = math.radians(25.0)
    tilted = t.layer_reflections(g, _HT, (0.0, beta), 0.6 / math.cos(beta) + 0.01)
    flat_x = np.sort(np.unique(np.round(np.abs(flat.q[:, 0]), 6)))
    tilted_x = np.sort(np.unique(np.round(np.abs(tilted.q[:, 0]), 6)))
    assert tilted_x[: flat_x.size] == pytest.approx(flat_x / math.cos(beta), abs=2e-6)
    # Beta leaves y alone.
    assert np.sort(np.unique(np.round(np.abs(tilted.q[:, 1]), 6)))[:3] == pytest.approx(
        np.sort(np.unique(np.round(np.abs(flat.q[:, 1]), 6)))[:3]
    )


def test_a_tilt_changes_a_bilayers_spots_and_not_a_flat_monolayers() -> None:
    """Every graphene atom of a monolayer sits at z = 0, so a tilt moves its spots and
    keeps their intensities. Two layers 3.35 Å apart interfere along the rod."""
    g = graphene()
    b = _GRAPHENE_A * math.sqrt(3.0)
    alpha = math.radians(20.0)
    mono = t.Phase.stack("1", [t.Layer(g)])
    ab = t.Phase.stack("ab", [t.Layer(g), t.Layer(g, shift_a=(0.0, b / 3.0), z_a=3.35)])
    for phase, changes in ((mono, False), (ab, True)):
        flat = t.layer_reflections(phase, _HT, (0.0, 0.0), 0.9)
        tilted = t.layer_reflections(phase, _HT, (alpha, 0.0), 1.2)
        # Alpha stretches y by 1 / cos: undo it to pair each spot with its flat self.
        back = tilted.q * np.array([1.0, math.cos(alpha)])
        ratios = []
        for q, intensity in zip(flat.q, flat.intensity, strict=True):
            k = int(np.argmin(np.hypot(*(back - q).T)))
            assert np.hypot(*(back[k] - q)) < 1e-9
            ratios.append(tilted.intensity[k] / intensity)
        ratios = np.array(ratios)
        assert bool(np.max(np.abs(ratios - 1.0)) > 0.05) is changes


def test_the_amorphous_distribution_is_normalised() -> None:
    carbon = t.Phase.amorphous("c", t.AMORPHOUS_CARBON)
    theta = np.geomspace(1e-6, 0.2, 20000)
    density = t.amorphous_density_rad2(carbon, _HT, theta)
    assert np.trapezoid(density * 2.0 * np.pi * theta, theta) == pytest.approx(1.0, abs=0.01)


def test_bright_field_darkens_with_mass_thickness_and_dark_field_lights_a_reflection() -> None:
    carbon = t.Phase.amorphous("c", t.AMORPHOUS_CARBON)
    thickness = np.array([[0.0, 20.0, 100.0]])
    opaque = np.zeros_like(thickness)
    bf = t.transmitted_image(
        [(carbon, thickness)], opaque, ht_v=_HT, tilt_rad=(0.0, 0.0),
        aperture=t.Aperture(radius_rad=3e-3),
    )
    assert bf[0, 0] == pytest.approx(1.0)
    assert bf[0, 0] > bf[0, 1] > bf[0, 2] > 0.0
    # Dark field on a graphene {1-100} reflection: the flake lights, vacuum does not.
    flake = t.Phase.stack("1", [t.Layer(graphene())])
    theta = t.wavelength(_HT) * 2.0 / (_GRAPHENE_A * math.sqrt(3.0))
    spots = t.layer_reflections(flake, _HT, (0.0, 0.0), 0.5)
    qx, qy = spots.q[0]
    lam = t.wavelength(_HT)
    df = t.transmitted_image(
        [(flake, np.array([[0.0, 1.0]]))], np.zeros((1, 2)), ht_v=_HT, tilt_rad=(0.0, 0.0),
        aperture=t.Aperture(radius_rad=1e-3, center_rad=(qx * lam, qy * lam)),
    )
    assert math.hypot(qx * lam, qy * lam) == pytest.approx(theta)
    assert df[0, 0] == 0.0
    assert df[0, 1] > 0.0


def test_the_display_view_clips_faint_signal_in_natural_and_keeps_it_in_high_contrast() -> None:
    frame = np.full((32, 32), 3.0)
    frame[0, 0] = 16000.0
    frame[10:12, 10:12] = 60.0
    natural = t.display_view(frame, "natural")
    high = t.display_view(frame, "high_contrast")
    assert natural[10, 10] <= 1  # faint signal beside a bright peak is black
    assert high[10, 10] > 100
    with pytest.raises(ValueError, match="levels"):
        t.display_view(frame, "manual")


# -- the transfer grid --------------------------------------------------------------


def _grid(**spec: object) -> TransferGridSample:
    return TransferGridSample(4, TransferGridSpec(**spec))  # type: ignore[arg-type]


def test_the_twist_distribution_is_what_the_spec_says() -> None:
    world = _grid(flake_count=60, bilayer_fraction=1.0, twist_mean_deg=7.0, twist_sigma_deg=0.0)
    twists = [r["twist_deg"] for r in world.truth() if r["kind"] == "bilayer"]
    assert len(twists) > 40
    assert twists == pytest.approx([7.0] * len(twists))
    spread = _grid(flake_count=200, bilayer_fraction=1.0, twist_mean_deg=10.0, twist_sigma_deg=2.0)
    values = np.array([r["twist_deg"] for r in spread.truth() if r["kind"] == "bilayer"])
    assert values.mean() == pytest.approx(10.0, abs=0.5)
    assert values.std() == pytest.approx(2.0, abs=0.4)


def test_truth_and_region_at_agree() -> None:
    world = _grid(flake_count=20)
    for region in world.regions():
        hull = region.inside[-1]
        cx, cy = hull.center
        xs = np.linspace(cx - hull.radius_m, cx + hull.radius_m, 41)
        xx, yy = np.meshgrid(xs, xs + (cy - cx))
        inside = np.argwhere(region.mask(xx, yy) > 0.99)
        if inside.size == 0:
            continue
        j, i = inside[len(inside) // 2]
        found = world.region_at(float(xx[j, i]), float(yy[j, i]))
        assert found is region


def test_flake_edges_run_along_crystal_directions() -> None:
    world = _grid(flake_count=5)
    for truth in world.truth():
        if truth["kind"] != "monolayer":
            continue
        corners = np.array(truth["outline_m"])
        edges = np.diff(np.vstack([corners, corners[:1]]), axis=0)
        edges = edges[np.hypot(edges[:, 0], edges[:, 1]) > 1e-9]
        base = truth["base_orientation_deg"]
        for ex, ey in edges:
            # An edge's normal is base + 30 k degrees.
            normal = (math.degrees(math.atan2(ey, ex)) - 90.0 - base) % 30.0
            assert min(normal, 30.0 - normal) < 1e-6


def test_the_world_is_seeded() -> None:
    a = _grid(flake_count=15).truth()
    b = _grid(flake_count=15).truth()
    assert a == b
    c = TransferGridSample(5, TransferGridSpec(flake_count=15)).truth()
    assert c != a


# -- the twin's camera --------------------------------------------------------------


def _tem_twin(models: dict[str, bool] | None = None, **optics: object) -> TwinMicroscope:
    config = TwinBackendConfig(
        models=models or {},
        sample="transfer_grid",
        seed=4,
        ht_v=_HT,
        transfer_grid=TransferGridSpec(
            flake_count=12, bilayer_fraction=1.0, multilayer_fraction=0.0,
            twist_mean_deg=7.0, twist_sigma_deg=0.0, film="none",
        ),
        tem=TwinTemConfig(optics=TwinTemOpticsConfig(**optics)),  # type: ignore[arg-type]
    )
    twin = TwinMicroscope(config)
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    return twin


def _clear_bilayer_point(twin: TwinMicroscope) -> tuple[float, float, float]:
    """A stage point well inside a bilayer, over a grid opening: (x, y, twist_deg)."""
    world = twin._sample
    for region in world.regions():
        if region.kind != "bilayer":
            continue
        hull = region.inside[-1]
        cx, cy = hull.center
        xs = np.linspace(cx - hull.radius_m, cx + hull.radius_m, 81)
        ys = np.linspace(cy - hull.radius_m, cy + hull.radius_m, 81)
        xx, yy = np.meshgrid(xs, ys)
        ok = (region.mask(xx, yy) > 0.99) & (world.opaque(xs, ys) < 1e-6)
        # Erode: a point whose 5 x 5 neighbourhood is all good.
        good = np.argwhere(ok)
        for j, i in good:
            if ok[max(0, j - 3): j + 4, max(0, i - 3): i + 4].all():
                return float(xx[j, i]), float(yy[j, i]), float(region.twist_deg)
    raise AssertionError("no clear bilayer point in the fixture")


def _saed(twin: TwinMicroscope, camera_length_m: float, **move: float):
    x, y, twist = _clear_bilayer_point(twin)
    twin.move_stage(StagePosition(x=x, y=y, z=0.0, alpha=0.0, beta=0.0, **move))
    twin.set_magnification("SA 2150 x")
    twin.set_beam_diameter(2e-6)
    twin.set_aperture("SA", "10")
    twin.set_projector_mode("diffraction")
    twin.set_camera_length(camera_length_m)
    return twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=2.0)), twist


def _first_order_peaks(
    twin: TwinMicroscope, frame, q_first: float
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuths (degrees) and radii (pixels) of the peaks on the first-order ring.

    Where the pattern's centre falls and the true angular pixel are the twin's to know, not
    the frame's metadata (DESIGN §3.42): the test reads them through ``frame_truth``.
    """
    data = frame.data.astype(np.float64)
    truth = twin.frame_truth(frame)
    cx, cy = truth["center_px"]
    yy, xx = np.mgrid[0: data.shape[0], 0: data.shape[1]]
    radius = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    expected = q_first * t.wavelength(_HT) / truth["angular_pixel_rad"]
    ring = np.abs(radius - expected) < 6.0
    values = np.where(ring, data, 0.0)
    peaks = []
    for _ in range(12):
        j, i = np.unravel_index(int(np.argmax(values)), values.shape)
        window = data[j - 3: j + 4, i - 3: i + 4]
        wy, wx = np.mgrid[j - 3: j + 4, i - 3: i + 4]
        w = np.clip(window - np.median(data), 0.0, None)
        px, py = (w * (wx + 0.5)).sum() / w.sum(), (w * (wy + 0.5)).sum() / w.sum()
        peaks.append((math.degrees(math.atan2(py - cy, px - cx)), math.hypot(px - cx, py - cy)))
        values[j - 8: j + 9, i - 8: i + 9] = 0.0
    arr = np.array(peaks)
    return arr[:, 0], arr[:, 1]


def test_saed_gives_back_the_twist_the_world_was_built_with() -> None:
    twin = _tem_twin(flucam=TwinCameraResponse(readout_sigma_counts=0.0, psf_sigma_px=0.7))
    frame, twist = _saed(twin, 1.35)
    assert twist == pytest.approx(7.0)
    assert "center_px" not in frame.metadata.extra
    azimuths, _ = _first_order_peaks(twin, frame, 2.0 / (_GRAPHENE_A * math.sqrt(3.0)))
    folded = np.sort(azimuths % 60.0)
    # Two clusters of six peaks, 7 degrees apart (mod 60).
    gaps = np.diff(np.concatenate([folded, folded[:1] + 60.0]))
    assert np.max(gaps) > 40.0
    split = int(np.argmax(np.diff(folded))) + 1
    a, b = folded[:split].mean(), folded[split:].mean()
    separation = min(abs(b - a), 60.0 - abs(b - a))
    assert separation == pytest.approx(7.0, abs=0.1)


def test_a_longer_camera_length_spreads_the_same_pattern_wider() -> None:
    short_twin, long_twin = _tem_twin(), _tem_twin()
    short, _ = _saed(short_twin, 0.34)
    long, _ = _saed(long_twin, 1.35)
    ratio = (
        short_twin.frame_truth(short)["angular_pixel_rad"]
        / long_twin.frame_truth(long)["angular_pixel_rad"]
    )
    assert ratio == pytest.approx(1.35 / 0.34)


def test_the_twins_camera_length_carries_the_columns_calibration_error() -> None:
    """d-spacings read with the nominal camera length come out 2.6 % low."""
    twin = _tem_twin(flucam=TwinCameraResponse(readout_sigma_counts=0.0))
    frame, _ = _saed(twin, 1.35)
    q_first = 2.0 / (_GRAPHENE_A * math.sqrt(3.0))
    _, radii = _first_order_peaks(twin, frame, q_first)
    extra = frame.metadata.extra
    truth = twin.frame_truth(frame)
    # The column reports its camera length's read and no scale; the rest is the twin's
    # (DESIGN §3.42).
    assert "angular_pixel_rad" not in extra and "camera_length" not in extra
    assert frame.metadata.camera_length_m == pytest.approx(1.35)
    assert "true_m" in truth["camera_length"]
    lam = t.wavelength(_HT)
    true_q = np.median(radii) * truth["angular_pixel_rad"] / lam
    nominal_q = np.median(radii) * truth["angular_pixel_nominal_rad"] / lam
    assert true_q == pytest.approx(q_first, rel=2e-3)
    assert (1.0 / nominal_q) / (1.0 / q_first) == pytest.approx(1.0 / 1.026, rel=2e-3)


def test_the_beam_stop_covers_the_direct_beam() -> None:
    twin = _tem_twin()
    open_frame, _ = _saed(twin, 1.35)
    twin.set_beam_stop("inserted")
    stopped = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=2.0))
    assert "center_px" not in open_frame.metadata.extra
    cx, cy = (int(v) for v in twin.frame_truth(open_frame)["center_px"])
    assert open_frame.data[cy, cx] > 10 * stopped.data[cy, cx]
    assert stopped.metadata.extra["saturated_fraction"] == 0.0


def test_an_objective_aperture_left_in_cuts_the_pattern() -> None:
    twin = _tem_twin()
    free, _ = _saed(twin, 1.35)
    twin.set_aperture("objective", "10")
    cut = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=2.0))
    cols = cut.data.shape[1]
    assert cut.data[:, : cols // 8].max() < free.data[:, : cols // 8].max()


def test_lm_imaging_shows_the_grid_bars_dark_and_the_openings_bright() -> None:
    twin = _tem_twin()
    twin.set_magnification("LM 460 x")
    twin.set_beam_diameter(3.42e-3)
    frame = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    assert frame.metadata.extra["plane"] == "tem-image"
    pixel = frame.metadata.pixel_size_m
    assert frame.metadata.field_of_view_m == pytest.approx(pixel * frame.data.shape[1])
    world = twin._sample
    rows, cols = frame.data.shape
    # Camera (col, row) -> stage, with +X stage = image left.
    us = (np.arange(cols) + 0.5 - cols / 2) * pixel
    vs = (np.arange(rows) + 0.5 - rows / 2) * pixel
    opaque = world.opaque(-us[::-1], vs)[:, ::-1]
    bars = frame.data[opaque > 0.99]
    openings = frame.data[opaque < 0.01]
    assert bars.mean() < 0.1 * openings.mean()


def test_the_sa_aperture_shows_as_its_disc_in_imaging() -> None:
    # The draw this test was measured on: one shared stream (keyed_noise off, DESIGN §3.44).
    twin = _tem_twin(models={"keyed_noise": False})
    x, y, _ = _clear_bilayer_point(twin)
    twin.move_stage(StagePosition(x=x, y=y, z=0.0, alpha=0.0, beta=0.0))
    twin.set_magnification("SA 46000 x")
    twin.set_beam_diameter(10e-6)
    free = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    twin.set_aperture("SA", "10")
    masked = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=4))
    rows, cols = masked.data.shape
    assert "apertures" not in masked.metadata.extra
    radius_px = twin.frame_truth(masked)["apertures"]["SA"]["diameter_at_specimen_m"] / 2.0
    radius_px /= masked.metadata.pixel_size_m
    assert masked.data[rows // 2, cols // 2] == pytest.approx(
        free.data[rows // 2, cols // 2], rel=0.2
    )
    assert masked.data[0, 0] < 0.05 * free.data[0, 0]
    assert 0 < radius_px < cols / 2


def test_closed_valves_or_a_blanked_beam_give_a_dark_frame_and_no_dose() -> None:
    twin = _tem_twin()
    twin.set_column_valves(False)
    frame = twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0, binning=8))
    assert "lit" not in frame.metadata.extra and "dose_e_per_a2" not in frame.metadata.extra
    truth = twin.frame_truth(frame)
    assert truth["lit"] is False
    assert truth["dose_e_per_a2"] == 0.0
    assert float(frame.data.max()) < 30.0  # readout only
    assert "tem_exposures" not in twin.dose_ledger()
    twin.set_column_valves(True)
    twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=1.0, binning=8))
    ledger = twin.dose_ledger()
    assert ledger["tem_exposures"] == 1 and ledger["tem_electrons"] > 0


def test_the_flucam_needs_the_screen_and_the_ceta_needs_it_out() -> None:
    twin = _tem_twin()
    twin.set_screen_inserted(False)
    with pytest.raises(AdapterError, match="screen"):
        twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.1))
    frame = twin.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=0.1, binning=8))
    assert frame.data.shape == (512, 512)
    twin.set_screen_inserted(True)
    with pytest.raises(AdapterError, match="screen"):
        twin.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=0.1))


def test_a_tem_exposure_needs_tem_mode_and_a_tem_camera() -> None:
    twin = _tem_twin()
    with pytest.raises(NotSupportedError, match="not a TEM camera"):
        twin.acquire_camera(CameraSettings(camera="EMPAD", exposure_s=0.1))
    twin.set_optical_mode(OpticalMode.STEM)
    with pytest.raises(NotSupportedError, match="TEM mode"):
        twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.1))


def test_a_tem_exposure_does_not_move_the_stem_stream() -> None:
    plain = TwinMicroscope(TwinBackendConfig(seed=11))
    before = plain._rng.bit_generator.state
    twin = TwinMicroscope(TwinBackendConfig(seed=11))
    twin.set_optical_mode(OpticalMode.TEM)
    twin.set_column_valves(True)
    twin.set_screen_inserted(True)
    twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.1, binning=8))
    assert twin._rng.bit_generator.state == before


def test_the_tem_frames_are_seeded() -> None:
    a, _ = _saed(_tem_twin(), 0.34)
    b, _ = _saed(_tem_twin(), 0.34)
    assert np.array_equal(a.data, b.data)


def test_a_saed_and_an_lm_frame_stay_inside_their_time_budgets() -> None:
    twin = _tem_twin()
    twin.set_magnification("LM 46 x")
    twin.set_beam_diameter(3.42e-3)
    start = time.perf_counter()
    twin.acquire_camera(CameraSettings(camera="Flucam", exposure_s=0.5))
    lm = time.perf_counter() - start
    start = time.perf_counter()
    _saed(_tem_twin(), 0.34)
    saed = time.perf_counter() - start
    # Generous for a shared CI runner; a laptop does each in ~0.2 s.
    assert lm < 3.0
    assert saed < 3.0


# -- the Ceta rule, at every layer ------------------------------------------------------


def test_the_ceta_rule_itself() -> None:
    assert is_ceta("BM-Ceta") and is_ceta("ceta") and not is_ceta("Flucam")
    refuse_ceta_in_diffraction("BM-Ceta", "imaging")
    refuse_ceta_in_diffraction("Flucam", "diffraction")
    for projector in ("diffraction", None):
        with pytest.raises(SafetyError, match="never recorded on the Ceta"):
            refuse_ceta_in_diffraction("BM-Ceta", projector)


def test_the_twin_refuses_the_ceta_in_diffraction_before_anything_else() -> None:
    twin = _tem_twin()
    twin.set_projector_mode("diffraction")
    clock = twin.twin_time_s
    with pytest.raises(SafetyError, match="never recorded on the Ceta"):
        twin.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=1.0))
    assert twin.twin_time_s == clock
    # Even outside TEM mode, the rule is the first answer.
    twin.set_optical_mode(OpticalMode.STEM)
    with pytest.raises(SafetyError):
        twin.acquire_camera(CameraSettings(camera="BM-Ceta", exposure_s=1.0))


def test_the_driver_charges_a_camera_exposure_and_previews_it_dry() -> None:
    twin = _tem_twin()

    def plan():
        return (yield AcquireCamera(CameraSettings(camera="Flucam", exposure_s=0.5, binning=8)))

    def context() -> RecipeContext:
        return RecipeContext(
            microscope=twin, datastore=None, events=EventBus(), data_keys=[]  # type: ignore[arg-type]
        )

    dry = PlanDriver(context(), dry_run=True)
    frame = dry.drive(plan())
    assert frame.metadata.extra["dry_run"] is True
    assert dry.exposed_s == pytest.approx(0.5)
    assert "tem_exposures" not in twin.dose_ledger()
    real = PlanDriver(context())
    frame = real.drive(plan())
    assert frame.data.shape == (128, 128)
    assert real.exposed_s == pytest.approx(0.5)
    assert twin.dose_ledger()["tem_exposures"] == 1
