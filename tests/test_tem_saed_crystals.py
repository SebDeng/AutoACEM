"""SAED of a 3D crystal on the twin (DESIGN §3.29, "SAED of a 3D crystal"; ``adapters.twin_saed``).

The trial's lamella in TEM diffraction: SrTiO3 [001] at D 340 mm shows its square net on the
FluCam's raw frame at 34, 48 and 68 px ({100}, {110}, {200}), read as 3.79/2.68/1.90 A with the
nominal camera length where 3.905/2.761/1.953 A are expected, 2.6 % low. Silicon down [110] shows
its 002 only by double diffraction, and more of it the thicker the crystal. The Pt cap stays
amorphous.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters import tem_optics, twin_kikuchi, twin_saed, twin_tem_camera
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_weather import still
from autoacem.config import create_microscope, load_config
from autoacem.instrument.types import CameraSettings, Frame, OpticalMode, StagePosition
from autoacem_optics.wave import bloch, kikuchi, tables

TRIAL = Path(__file__).resolve().parents[1] / "configs" / "twin-trial.yaml"
UM = 1e-6
DEG = math.pi / 180.0
HT = 300e3
SAED = CameraSettings(camera="Flucam", exposure_s=0.1)
#: SrTiO3's {100}, {110}, {200}, A (a = 3.905 A).
STO_D = (3.905, 3.905 / math.sqrt(2.0), 3.905 / 2.0)
STO_TABLE = "kikuchi-srtio3-001-300kv.npz"
#: The convention's unit of beam tilt, radians (``config.py``'s ``beam_tilt_rad_per_unit``).
BEAM_TILT_RAD_PER_UNIT = 0.29


def _mid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _centre(mic: TwinMicroscope, x: float, y: float) -> None:
    for _ in range(4):
        here, drive = mic.stage_pose(), mic.get_stage()
        tx = drive.x + (x - here.x_m) * math.cos(here.beta_rad)
        ty = drive.y + (y - here.y_m)
        mic.move_stage(StagePosition(x=tx - 3 * UM, y=ty - 3 * UM))
        mic.move_stage(StagePosition(x=tx, y=ty))
        z = mic.eucentric_z()
        mic.move_stage(StagePosition(z=z - 3 * UM))
        mic.move_stage(StagePosition(z=z))


def _tilt(mic: TwinMicroscope, alpha_deg: float, beta_deg: float) -> None:
    x, y = mic.stage_pose().x_m, mic.stage_pose().y_m
    mic.move_stage(StagePosition(alpha=alpha_deg * DEG, beta=(beta_deg - 2.0) * DEG))
    mic.move_stage(StagePosition(beta=beta_deg * DEG))
    _centre(mic, x, y)


def _saed_twin(
    *, part: str = "window", off_deg: tuple[float, float] = (0.0, 0.0), models=None, lamella=None
) -> TwinMicroscope:
    """The trial's twin over the middle of lamella 0's ``part``, the window's mean turn
    ``off_deg`` off the zone (at the window's middle the bend's slope is zero, and its
    ripple averages out over SA 40), in TEM diffraction at D 340 mm through SA 40. Held
    still: a pattern is compared with another of the same area (DESIGN §3.36)."""
    config = still(load_config(TRIAL))
    update = {}
    if models is not None:
        update["models"] = models
    if lamella is not None:
        update["lamella"] = config.backend.lamella.model_copy(update=lamella)
    if update:
        config = config.model_copy(update={"backend": config.backend.model_copy(update=update)})
    mic = create_microscope(config)
    sample = mic._sample
    _centre(mic, *_mid(sample.lamella_parts()[0][part]))
    za, zb = sample.zone_tilt_deg
    _tilt(mic, za + off_deg[0], zb + off_deg[1])
    mic.set_optical_mode(OpticalMode.TEM)
    mic.set_column_valves(True)
    mic.set_screen_inserted(True)
    mic.unblank_beam()
    mic.set_magnification("SA 11000 x")
    mic.set_beam_diameter(5e-6)
    mic.set_aperture("SA", "40")
    mic.set_projector_mode("diffraction")
    mic.set_camera_length(0.34)
    return mic


def _shot(mic: TwinMicroscope) -> tuple[Frame, dict]:
    """One SAED, and what the twin knows of it that its metadata does not say (DESIGN §3.42):
    where the direct beam falls, the true angular pixel, the crystal and the phases."""
    frame = mic.acquire_camera(SAED)
    return frame, mic.frame_truth(frame)


def _peaks(
    frame, truth: dict, radius_px: float, count: int, width: float = 3.0
) -> list[tuple[float, float, float]]:
    """The ``count`` brightest spots within ``width`` px of ``radius_px`` from the direct beam
    (where the twin's ``truth`` has it): ``(azimuth deg, radius px, counts above the ring's
    surroundings)``, by azimuth."""
    data = frame.data.astype(np.float64)
    cx, cy = truth["center_px"]
    yy, xx = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    around = (np.abs(r - radius_px) > width + 2) & (np.abs(r - radius_px) < width + 6)
    background = float(np.median(data[around]))
    values = np.where(np.abs(r - radius_px) < width, data, -np.inf)
    found = []
    for _ in range(count):
        j, i = np.unravel_index(int(np.argmax(values)), values.shape)
        w = np.clip(data[j - 2 : j + 3, i - 2 : i + 3] - background, 0.0, None)
        wy, wx = np.mgrid[j - 2 : j + 3, i - 2 : i + 3]
        px, py = (w * (wx + 0.5)).sum() / w.sum(), (w * (wy + 0.5)).sum() / w.sum()
        azimuth = math.degrees(math.atan2(py - cy, px - cx)) % 360.0
        found.append((azimuth, math.hypot(px - cx, py - cy), float(w.sum())))
        values[max(0, j - 6) : j + 7, max(0, i - 6) : i + 7] = -np.inf
    return sorted(found)


def _ring_px(truth: dict, d_a: float) -> float:
    """Where spacing ``d_a`` falls, px, by the true angular pixel (the twin's truth)."""
    return tem_optics.wavelength(HT) / d_a / truth["angular_pixel_rad"]


def _gaps_deg(azimuths: list[float]) -> np.ndarray:
    a = np.sort(np.asarray(azimuths) % 360.0)
    return np.diff(np.concatenate([a, a[:1] + 360.0]))


@contextmanager
def _seen():
    """Keep what ``twin_saed.pattern`` returned, and what it was given, while inside."""
    kept: list = []
    real = twin_saed.pattern

    def spy(*args, **kwargs):
        made = real(*args, **kwargs)
        kept.append((args, kwargs, made))
        return made

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(twin_saed, "pattern", spy)
        yield kept


@pytest.fixture(scope="module")
def sto_seen():
    """The on-zone SAED, its truth, and the crystal's pattern as ``twin_saed`` worked it out."""
    with _seen() as kept:
        frame, truth = _shot(_saed_twin())
    return frame, truth, kept[-1]


@pytest.fixture(scope="module")
def sto_on_zone(sto_seen):
    return sto_seen[:2]


@pytest.fixture(scope="module")
def sto_two_degrees():
    """The same window 2 deg off its zone in alpha, its truth, and its pattern as worked out."""
    with _seen() as kept:
        mic = _saed_twin(off_deg=(2.0, 0.0))
        frame, truth = _shot(mic)
    return mic, frame, truth, kept[-1]


def test_srtio3_001_shows_its_net_at_the_recorded_spacings(sto_on_zone) -> None:
    frame, truth = sto_on_zone
    extra = frame.metadata.extra
    assert truth["crystal"] is not None and truth["phases"] == []
    # The column's metadata says neither the crystal nor a scale (§3.42): the camera length is
    # the column's read, and the angular pixel, nominal or true, is the truth's.
    assert not set(twin_tem_camera.TEM_TRUTH_KEYS) & set(extra)
    assert frame.metadata.camera_length_m == pytest.approx(0.34)
    assert truth["camera_length"]["nominal_m"] == pytest.approx(0.34)
    assert truth["camera_length"]["true_m"] == pytest.approx(0.34 * 1.026, rel=1e-3)
    lam = tem_optics.wavelength(HT)
    for d, column_px in zip(STO_D, (34.0, 48.0, 68.0), strict=True):
        spots = _peaks(frame, truth, _ring_px(truth, d), 4)
        radius = float(np.mean([r for _, r, _ in spots]))
        # Where a raw frame has them (6.55 px a nominal mrad)...
        assert radius == pytest.approx(column_px, abs=1.0)
        # ...read with the true camera length they are the crystal's own spacings...
        assert lam / (radius * truth["angular_pixel_rad"]) == pytest.approx(d, rel=0.01)
        # ...and with the nominal one 2.6 % low.
        nominal = lam / (radius * truth["angular_pixel_nominal_rad"])
        assert nominal == pytest.approx(d / 1.026, rel=0.01)


def test_on_the_zone_the_pattern_has_4mm_symmetry(sto_on_zone) -> None:
    frame, truth = sto_on_zone
    families = [_peaks(frame, truth, _ring_px(truth, d), 4) for d in STO_D]
    for spots in families:
        assert _gaps_deg([a for a, _, _ in spots]) == pytest.approx([90.0] * 4, abs=1.5)
        level = [s for _, _, s in spots]
        assert max(level) / min(level) < 1.35, level
    # The {110} sit half way between the {100}, and the {200} on the {100}.
    first, second, third = (np.array([a for a, _, _ in f]) for f in families)
    assert ((second - first) % 90.0) == pytest.approx([45.0] * 4, abs=1.5)
    assert ((third - first + 45.0) % 90.0 - 45.0) == pytest.approx([0.0] * 4, abs=1.5)
    # The 100 is weak, kinematically and by the record (lamella B's were not seen); the 110 and
    # 200 are strong.
    weak, strong = np.mean([s for *_, s in families[0]]), np.mean([s for *_, s in families[1]])
    assert weak < 0.1 * strong


def test_two_degrees_off_the_zone_the_symmetry_is_gone(sto_two_degrees) -> None:
    _, frame, truth, _ = sto_two_degrees
    for d in STO_D[1:]:
        level = [s for _, _, s in _peaks(frame, truth, _ring_px(truth, d), 4)]
        assert max(level) / max(min(level), 1.0) > 3.0, (d, level)


def test_off_the_zone_the_spots_lean_the_way_the_flucam_look_has_the_beam(sto_two_degrees) -> None:
    # A crystal turned off its zone excites the reflections on its Laue circle, whose centre is
    # the zone's direction: the diffracted beams' centroid leans against where the beam points
    # in the crystal. The FluCam look and the bend contours take that from
    # ``LamellaHalfGrid.beam_in_crystal``; the SAED must turn the same way.
    mic, frame, truth, (args, _, made) = sto_two_degrees
    slab = args[0]
    theta, weight = made.spots.theta, made.spots.weight
    off = np.hypot(theta[:, 0], theta[:, 1]) > 1e-6  # not the direct beam
    centroid = (theta[off] * weight[off, None]).sum(axis=0) / weight[off].sum()
    fx, fy = slab.first_axis
    in_crystal = np.array([centroid @ (fx, fy), centroid @ (-fy, fx)])
    bx, by = mic._sample.beam_in_crystal(np.array(2.0 * DEG), np.array(0.0))
    beam = np.array([float(bx), float(by)])
    cosine = float(in_crystal @ -beam / np.linalg.norm(in_crystal) / np.linalg.norm(beam))
    assert cosine > 0.3, cosine  # 0.90 on the twin's bent window; 0.48 were it flat
    assert truth["crystal"]["off_zone_mrad"][0] == pytest.approx(34.9, abs=2.0)
    assert "crystal" not in frame.metadata.extra  # the column does not say how far off it is


def test_a_beam_tilt_turns_the_beam_in_the_crystal() -> None:
    # 10 mrad off the zone in alpha the nets have lost their symmetry. A beam tilt the same
    # 10 mrad along alpha's way brings the beam back down the zone (the FluCam look's frame,
    # ``twin_saed.axes``: a convention until the column measures it), and the opposite one
    # doubles the turn.
    def symmetry(tilt_mrad: float) -> list[float]:
        mic = _saed_twin(off_deg=(math.degrees(10e-3), 0.0))
        mic.set_tem_deflector("beam_tilt", 0.0, tilt_mrad * 1e-3 / BEAM_TILT_RAD_PER_UNIT)
        frame, truth = _shot(mic)
        assert truth["beam"]["tilt_rad"][1] == pytest.approx(tilt_mrad * 1e-3)
        # The metadata's beam is the diameter the console reports, and no more (§3.42).
        assert set(frame.metadata.extra["beam"]) == {"diameter_reported_m"}
        out = []
        for d in STO_D[1:]:
            level = [s for *_, s in _peaks(frame, truth, _ring_px(truth, d), 4)]
            out.append(max(level) / max(min(level), 1.0))
        return out

    off, back, further = symmetry(0.0), symmetry(10.0), symmetry(-10.0)
    for i in range(2):  # {110}, {200}: 3.9, 8.7 off; 1.1, 1.2 back; 14, 45 further
        assert back[i] < 1.35 < off[i] < further[i], (off, back, further)


def test_the_crystal_sends_thermal_diffuse_scattering_with_its_kikuchi_bands(sto_seen) -> None:
    _, truth, (args, _, made) = sto_seen
    record = truth["crystal"]
    # The window's whole selected area is crystal: what stays in the beams and what the Bloch
    # waves lose to thermal diffuse scattering share the beam (0.59 and 0.41 at about 100 nm).
    assert record["in_beams"] + record["thermal_diffuse"] == pytest.approx(1.0, abs=0.02)
    assert 0.3 < record["thermal_diffuse"] < 0.55
    # The losses follow the log-ratio rule: SrTiO3 at 300 kV loses on average 22 eV, its halo
    # 0.045 mrad wide, one inelastic event in 132 nm (``twin_saed.energy_loss``).
    cell = kikuchi.cell_of(twin_kikuchi.master_of(STO_TABLE, HT))
    path_a, angle = twin_saed.energy_loss(cell, HT)
    assert path_a / 10.0 == pytest.approx(132.0, abs=2.0)
    assert record["inelastic_angle_mrad"] == pytest.approx(angle * 1e3)
    assert angle * 1e3 == pytest.approx(0.045, abs=0.002)
    expected = -math.expm1(-record["thickness_nm"] * 10.0 / path_a)
    assert record["inelastic_share"] == pytest.approx(expected, abs=0.03)
    # The diffuse scattering lies between and past the spots, and the crystal's Kikuchi table
    # draws its bands into it: at a radius, it is not the same all round.
    assert record["kikuchi"].startswith("computed")
    geometry = args[5]
    rows, cols = geometry.shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    r = np.hypot(xx + 0.5 - geometry.center_px[0], yy + 0.5 - geometry.center_px[1])
    assert float(made.diffuse.sum()) > 0.5 * record["thermal_diffuse"]
    for radius, least in ((40.0, 0.0), (90.0, 0.015), (150.0, 0.03)):
        ring = np.abs(r - radius) < 1.5
        values = made.diffuse[ring]
        assert values.min() > 0.0
        # Against the mean at the same radius (quarter-pixel bins), so the radial fall is out.
        bins = np.round(r[ring] * 4.0).astype(int)
        bins -= bins.min()
        mean = np.bincount(bins, values) / np.maximum(np.bincount(bins), 1)
        relief = values / mean[bins] - 1.0
        assert relief.std() > least, (radius, relief.std())  # 3 % at 90 px, 7 % at 150 px


def test_a_spot_keeps_most_of_its_electrons_near_its_core(sto_on_zone) -> None:
    # Of the electrons in a {110} spot, those that lost energy (54 %) spread as the valence
    # losses' halo, 0.045 mrad: about a fifth of the spot lies outside its 5 x 5 px core within
    # 21 x 21 px. Lenz's atomic angle (0.51 mrad, 81 %) put half outside; with no halo at all
    # the blur alone leaves 3 %.
    frame, truth = sto_on_zone
    data = frame.data.astype(np.float64)
    cx, cy = truth["center_px"]
    yy, xx = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    radius_px = _ring_px(truth, STO_D[1])
    around = (np.abs(r - radius_px) > 14) & (np.abs(r - radius_px) < 20)
    background = float(np.median(data[around]))
    outside = []
    for azimuth, radius, _ in _peaks(frame, truth, radius_px, 4):
        i = int(cx + radius * math.cos(math.radians(azimuth)))
        j = int(cy + radius * math.sin(math.radians(azimuth)))
        core = (data[j - 2 : j + 3, i - 2 : i + 3] - background).sum()
        wide = (data[j - 10 : j + 11, i - 10 : i + 11] - background).sum()
        outside.append(1.0 - core / wide)
    assert 0.1 < float(np.mean(outside)) < 0.33, outside


def test_the_pt_cap_alone_shows_rings_and_no_spots() -> None:
    frame, truth = _shot(_saed_twin(part="cap"))
    assert truth["crystal"] is None
    assert [p["key"] for p in truth["phases"]] == ["Pt deposit"]
    assert "phases" not in frame.metadata.extra  # what is under the aperture is the twin's
    data = frame.data.astype(np.float64)
    cx, cy = truth["center_px"]
    yy, xx = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    sector = (np.degrees(np.arctan2(yy + 0.5 - cy, xx + 0.5 - cx)) % 360.0 // 22.5).astype(int)
    # Where the crystal had its spots, the cap's pattern depends on the radius alone: each
    # ring's sixteen sectors agree within their counting noise.
    for d in STO_D:
        ring = np.abs(r - _ring_px(truth, d)) < 3.0
        means = np.array([data[ring & (sector == k)].mean() for k in range(16)])
        counts = np.array([np.count_nonzero(ring & (sector == k)) for k in range(16)])
        noise = np.sqrt(means.mean() / counts.mean())  # Poisson, one count an electron
        assert means.std() < 4.0 * noise + 0.02 * means.mean(), (d, means)


def test_with_the_model_off_the_lamella_s_crystal_is_amorphous_again() -> None:
    frame, truth = _shot(_saed_twin(models={"saed_crystals": False}))
    assert truth["crystal"] is None
    assert "lamella crystal" in [p["key"] for p in truth["phases"]]
    spots = _peaks(frame, truth, _ring_px(truth, STO_D[1]), 4)
    ring = [s for *_, s in spots]
    assert max(ring) < 0.05 * 38000.0  # the on-zone {110} hold about 38000 counts each


def test_a_second_pattern_of_the_same_area_solves_nothing() -> None:
    mic = _saed_twin()
    mic.acquire_camera(SAED)
    before = twin_saed.cache_info()
    started = time.perf_counter()
    mic.acquire_camera(SAED)
    spent = time.perf_counter() - started
    after = twin_saed.cache_info()
    assert after["directions_solved"] == before["directions_solved"]
    assert after["hits"] > before["hits"]
    assert spent < 2.0  # about 0.25 s on the M5 Max (the first, about 6 s)


def test_the_flucam_s_stand_in_scale_is_kept_with_its_model_off() -> None:
    _, measured = _shot(_saed_twin())
    stand_in, truth = _shot(_saed_twin(models={"flucam_diffraction_scale": False}))
    assert "angular_pixel_rad" not in stand_in.metadata.extra  # the column claims no scale
    # config.py's stand-in: 100 mrad at 140 mm over 1024 px, 12.4 px a nominal mrad at 340 mm.
    assert 1e-3 / truth["angular_pixel_nominal_rad"] == pytest.approx(12.44, abs=0.01)
    assert 1e-3 / measured["angular_pixel_nominal_rad"] == pytest.approx(6.55, abs=1e-9)
    # The true reach is 2.6 % less than the nominal one at the label.
    assert truth["max_angle_rad"] == pytest.approx(0.1 * 0.14 / (0.34 * 1.026), rel=1e-9)


def test_exactly_on_the_zone_each_family_of_beams_is_whole() -> None:
    # A cut at a fixed number of beams went through a shell of equal reflections exactly on
    # SrTiO3 [001] (64 beams: one {200} 2.8 times another at 150 nm). Whole shells keep each
    # family equal at the zone's own direction bin.
    cell = kikuchi.cell_of(twin_kikuchi.master_of(STO_TABLE, HT))
    bins = np.array([[0, 0, round(t / twin_saed.THICKNESS_STEP_A)] for t in (1000.0, 1500.0)])
    families = (
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)],
        [(1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)],
        [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)],
    )
    for found in twin_saed.beams(cell, HT, bins):
        assert len(found[0]) >= twin_saed.N_BEAMS
        for members in families:
            level = [_beam(found, m) for m in members]
            assert min(level) > 0.0 and max(level) / min(level) == pytest.approx(1.0, abs=0.01)


def test_a_spot_s_halo_has_the_losses_angle_and_the_diffuse_canvas_is_drawn() -> None:
    # One spot, half of it inelastic with a 0.3 px halo, and a flat diffuse canvas: the halo
    # keeps the Lorentzian's share near the spot (the pixel's mean, not its centre's value),
    # and the canvas is added as it is.
    shape, pixel, theta_e = (256, 256), 0.15e-3, 0.045e-3
    geometry = tem_optics.PatternGeometry(shape=shape, pixel_rad=pixel, center_px=(128.0, 128.0))
    spots = tem_optics.Spots(np.zeros((1, 2)), np.array([1.0]), np.zeros(1),
                             inelastic_share=0.5, inelastic_angle_rad=theta_e)  # fmt: skip
    diffuse = np.full(shape, 1e-7)
    canvas = tem_optics.saed_pattern(
        [], 0.0, ht_v=HT, tilt_rad=(0.0, 0.0), geometry=geometry, spot_sigma_rad=1e-6,
        spots=spots, diffuse=diffuse,
    )
    assert canvas.sum() == pytest.approx(1.0 + diffuse.sum(), rel=1e-6)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    r = np.hypot(xx + 0.5 - 128.0, yy + 0.5 - 128.0) * pixel
    halo = canvas - diffuse
    near = float(halo[r <= 2.5 * pixel].sum())
    # The elastic half in the spot, and of the inelastic half the share a Lorentzian of
    # 0.045 mrad keeps within 2.5 px: 0.39 cut sharply at 10 mrad, 0.42 rolled off.
    assert near == pytest.approx(0.5 + 0.5 * 0.42, abs=0.02)
    assert float(halo[r > 10 * pixel].sum()) > 0.1  # the rest spreads as the tail


# -- silicon down [110]: double diffraction -------------------------------------------------


@pytest.fixture(scope="module")
def si110() -> bloch.Cell:
    return tables.oriented("Si", (1, 1, 0))


def _beam(found, hkl) -> float:
    rows = [tuple(int(v) for v in row) for row in found[0]]
    return float(found[1][rows.index(hkl)]) if hkl in rows else 0.0


def test_silicon_s_002_down_110_comes_only_by_double_diffraction(si110) -> None:
    pot = bloch.potential(si110, HT, twin_saed.G_MAX)
    r = pot.reach
    assert abs(pot.u[r, r, 2 + r]) < 1e-12  # forbidden: no potential of its own
    assert abs(pot.u[1 + r, -1 + r, 1 + r]) > 0.05
    thin, thick = twin_saed.beams(si110, HT, np.array([[0, 0, 1], [0, 0, 25]]))  # 2 and 50 nm
    for found in (thin, thick):
        # The zone's mirrors: 111-type beams alike, 002 and 00-2 alike. Whole shells keep them
        # exact (a plain cut at 64 beams left 1-11 and -111 1 % apart at 50 nm).
        assert _beam(found, (1, -1, 1)) == pytest.approx(_beam(found, (-1, 1, 1)), rel=1e-6)
        assert _beam(found, (0, 0, 2)) == pytest.approx(_beam(found, (0, 0, -2)), rel=1e-6)
    ratio_thin = _beam(thin, (0, 0, 2)) / _beam(thin, (1, -1, 1))
    ratio_thick = _beam(thick, (0, 0, 2)) / _beam(thick, (1, -1, 1))
    assert ratio_thin < 1e-3
    assert ratio_thick > 0.3
    # 111 is the strongest reflection while the crystal is thin.
    rows = [tuple(int(v) for v in row) for row in thin[0]]
    strongest = rows[int(np.argmax(np.where(np.any(thin[0] != 0, axis=1), thin[1], 0.0)))]
    assert sorted(abs(v) for v in strongest) == [1, 1, 1]


SI_LAMELLA = {"kikuchi_table": "Si [110]", "rocking_table": None, "columns_table": None}


@pytest.fixture(scope="module")
def si_frames(tmp_path_factory):
    """SAEDs of a silicon [110] lamella, its window as the trial's (140 to 60 nm, about 100 nm
    at its middle) and thinned to 30 nm, with no Bloch table kept: an empty tables folder, and
    computing one stops the test. So these SAEDs show that a crystal's first pattern does not
    compute its Kikuchi table (16 minutes for Si [110], DESIGN §3.40)."""
    computed: list = []

    def refuse(*args, **kwargs):
        computed.append(args[:1])
        raise AssertionError(f"an SAED computed a Bloch table: {args[:1]}")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AUTOACEM_BLOCH_TABLES", str(tmp_path_factory.mktemp("bloch")))
        mp.setattr(tables, "_compute", refuse)
        tables._cached.cache_clear()
        window = _shot(_saed_twin(lamella=SI_LAMELLA))
        thin = _shot(_saed_twin(lamella={**SI_LAMELLA, "window_nm": (30.0, 30.0)}))
    tables._cached.cache_clear()
    return window, thin, computed


def test_the_first_saed_of_a_crystal_computes_no_kikuchi_table(si_frames) -> None:
    window, thin, computed = si_frames
    assert computed == []
    for _, truth in (window, thin):
        record = truth["crystal"]
        assert record["table"] == "Si [110]"
        assert record["kikuchi"].startswith("none: the Kikuchi table is not kept yet")
        assert record["in_beams"] > 0.3


def test_a_silicon_lamella_down_110_shows_its_2mm_pattern(si_frames) -> None:
    frame, truth = si_frames[0]
    a = 5.431
    d111, d002, d220 = a / math.sqrt(3.0), a / 2.0, a / math.sqrt(8.0)
    four = _peaks(frame, truth, _ring_px(truth, d111), 4)
    two = _peaks(frame, truth, _ring_px(truth, d002), 2)
    pair = _peaks(frame, truth, _ring_px(truth, d220), 2)
    # The 111s at 70.5 and 109.5 degrees from one another, the 002s and 220s opposite.
    gaps = sorted(_gaps_deg([g for g, _, _ in four]))
    assert gaps == pytest.approx([70.53, 70.53, 109.47, 109.47], abs=2.0)
    assert sorted(_gaps_deg([g for g, _, _ in two])) == pytest.approx([180.0, 180.0], abs=2.0)
    assert sorted(_gaps_deg([g for g, _, _ in pair])) == pytest.approx([180.0, 180.0], abs=2.0)
    # The 002 axis is a mirror: it bisects each pair of 111s.
    axis = two[0][0] % 180.0
    folded = sorted(((g - axis + 90.0) % 180.0) - 90.0 for g, _, _ in four)
    assert folded[0] == pytest.approx(-folded[-1], abs=2.0)
    # The four 111s alike (2mm), and strong: above the 220s.
    level = [s for _, _, s in four]
    assert max(level) / min(level) < 1.35, level
    assert min(level) > max(s for *_, s in pair)
    # The 002s alike, and there: fed by 1-11 and -111 through the window's ~100 nm, where
    # double diffraction has made them about as strong as the 111s (a thin crystal has almost
    # none: the test above).
    forbidden = [s for *_, s in two]
    assert max(forbidden) / min(forbidden) < 1.35, forbidden
    assert min(forbidden) > 0.05 * min(level)


def _si_002_over_111(frame, truth: dict) -> float:
    a = 5.431
    four = _peaks(frame, truth, _ring_px(truth, a / math.sqrt(3.0)), 4)
    two = _peaks(frame, truth, _ring_px(truth, a / 2.0), 2)
    return float(np.mean([s for *_, s in two]) / np.mean([s for *_, s in four]))


def test_each_place_diffracts_through_its_own_thickness(si_frames) -> None:
    # Double diffraction grows with the crystal: the 002 of a window thinned to 30 nm is far
    # weaker against its 111 than on the trial's window of about 100 nm.
    window, thin, _ = si_frames
    assert window[1]["crystal"]["thickness_nm"] == pytest.approx(100.0, abs=15.0)
    assert thin[1]["crystal"]["thickness_nm"] == pytest.approx(30.0, abs=3.0)
    assert _si_002_over_111(*thin) < 0.5 * _si_002_over_111(*window)
