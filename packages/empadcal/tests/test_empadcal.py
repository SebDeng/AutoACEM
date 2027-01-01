"""Every method against a truth that is known, and the ways each one is known to fail."""

from __future__ import annotations

import json

import numpy as np
import pytest

import empadcal as ec
from empadcal.cli import main
from empadcal.geometry import Scan
from synth import HT_KV, disc_pattern, film_scan, write_empad

PX = 0.175  # mrad per pixel of the synthetic film scans
FINE = Scan(0.12, 1.05, 20.0, 2.0)
COARSE = Scan(0.25, 1.05, 20.0, 2.0)


def near(angle: float, truth: float, within: float, period: float = 180.0) -> bool:
    return abs((angle - truth + period / 2) % period - period / 2) < within


@pytest.fixture(scope="module")
def fine():
    """100 nm under focus at a 0.12 nm step."""
    return film_scan(FINE, c10_nm=100, c12_nm=12, azimuth_deg=30)


@pytest.fixture(scope="module")
def coarse():
    """300 nm under focus at a 0.25 nm step: Thon rings inside the scan's Nyquist."""
    return film_scan(COARSE, c10_nm=300, c12_nm=15, azimuth_deg=30, shape=(48, 48))


# --- the file -----------------------------------------------------------------------------------


def test_raw_file_round_trip(tmp_path):
    data = np.random.default_rng(0).random((3, 5, 128, 128)).astype(np.float32)
    path = write_empad(tmp_path, data)
    assert np.array_equal(ec.load_empad(path), data)
    with pytest.raises(ValueError, match="bytes"):
        ec.load_empad(path, shape=(5, 5))


# --- the disc -----------------------------------------------------------------------------------


def test_disc_radius_and_no_clipping():
    edge = ec.fit_edge(disc_pattern(radius=41.7, centre=(63.0, 64.5)))
    assert edge.disc.radius == pytest.approx(41.7, abs=0.15)
    assert (edge.disc.y, edge.disc.x) == pytest.approx((63.0, 64.5), abs=0.1)
    assert not edge.clipped


def test_a_clipped_disc_is_seen_and_its_radius_survives():
    pattern = disc_pattern(radius=41.7, centre=(63.0, 64.5))
    pattern[:, 64 + 34 :] = pattern.min()  # an edge cuts the +x side 8 px short
    edge = ec.fit_edge(pattern)
    assert edge.clipped
    assert min(edge.radius_by_direction, key=edge.radius_by_direction.get) in (-30, 0)
    assert edge.disc.radius == pytest.approx(41.7, abs=0.6)
    # The plain area of the disc, which a quick estimate uses, is wrong by much more.
    assert 41.7 - ec.find_disc(pattern).radius > 1


def test_a_blank_or_edgeless_pattern_has_no_answer(tmp_path):
    for name, pattern in (("blank", np.zeros((128, 128))), ("flat", np.ones((128, 128)))):
        np.save(tmp_path / f"{name}.npy", pattern)
        assert main(["disc", str(tmp_path / f"{name}.npy"), "--json"]) == 2


# --- a crystal's reflections --------------------------------------------------------------------


def crystal_pattern(g_px: float) -> np.ndarray:
    g = g_px * np.array([np.sin(np.radians(135)), np.cos(np.radians(135))])
    return disc_pattern(radius=41.7, spots=((*g, 0.02), (*-g, 0.014)))


@pytest.mark.parametrize("g_px", [11.0, 18.4, 21.6])
def test_reflection_gives_the_angle_per_pixel(g_px):
    _, found = ec.find_reflections(crystal_pattern(g_px))
    assert found[0].g_px == pytest.approx(g_px, rel=0.008)
    assert near(found[0].direction_deg, 135, 1)
    lam = 0.0019687  # nm, 300 kV
    assert ec.mrad_per_px(g_px, 0.1442, HT_KV) == pytest.approx(1e3 * lam / 0.1442 / g_px, rel=1e-3)


def test_bragg_uses_every_frame(tmp_path, capsys):
    """The arcs are faint: the disc can be found in a part of the scan, a reflection cannot."""
    pattern = crystal_pattern(18.4)
    frames = np.random.default_rng(0).poisson(pattern / pattern.sum() * 1500, (48, 48, 128, 128))
    frames[::2, ::2] = 0  # the frames a thinned mean would take
    path = str(write_empad(tmp_path, frames.astype(np.float32)))
    args = ["bragg", path, "--ht-kv", "300", "--mrad-per-px", "0.74", "--d-nm", "0.1442"]
    assert main([*args, "--json"]) == 0
    found = json.loads(capsys.readouterr().out)["reflections"]
    assert min(abs(r["g_px"] - 18.4) for r in found) < 0.5


def test_without_a_crystal_the_arc_score_still_has_peaks(tmp_path, capsys):
    """The disc's own edge makes them, near the centre; only the spacing check refuses them."""
    pattern = disc_pattern(radius=41.7)
    _, found = ec.find_reflections(pattern)
    assert found and max(r.g_px for r in found) < 8
    np.save(tmp_path / "p.npy", pattern)
    args = ["bragg", str(tmp_path / "p.npy"), "--ht-kv", "300", "--mrad-per-px", "0.74"]
    assert main([*args, "--d-nm", "0.1442", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


# --- the frame's scale --------------------------------------------------------------------------


def test_lattice_gives_the_frames_true_field():
    n, true = 512, 36.4 * 0.985
    yy, xx = np.indices((n, n)) * true / n
    rng = np.random.default_rng(0)
    wave = np.cos(2 * np.pi / 0.1442 * (xx * np.cos(0.6) + yy * np.sin(0.6)))
    frame = 1 + 0.1 * wave + 0.3 * rng.standard_normal((n, n))
    peak = ec.lattice_peaks(frame, 36.4)[0]
    assert near(peak.direction_deg, np.degrees(0.6), 0.5)
    assert ec.true_field(36.4, peak, 0.1442) == pytest.approx(true, rel=0.002)
    assert peak.over_ring > 50
    with pytest.raises(ValueError, match="square"):
        ec.lattice_peaks(frame[:, :400], 36.4)


def test_noise_alone_has_lattice_peaks_too():
    """The stated failure: the list is never empty, so its strength has to be read."""
    frame = np.random.default_rng(1).standard_normal((512, 512))
    assert 2 < ec.lattice_peaks(frame, 15.0)[0].over_ring < 10


# --- the scan against a frame -------------------------------------------------------------------


def particles(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A large particle and smaller ones around it; nm."""
    out = np.zeros_like(x)
    for cx, cy, width, height in (
        (2, -1, 2.5, 4.0), (-6, 3, 1.0, 1.0), (4, 7, 0.8, 1.2), (-3, -8, 1.1, 0.8),
        (9, -3, 0.9, 0.9), (-9, -4, 0.8, 0.7),
    ):
        out += height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 2 / width**2)
    return out


def frame_and_scan(mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    """A 256 px frame of 64 nm, and a 40 x 40 scan of steps 0.52 and 0.55 nm turned by 33 deg."""
    rng = np.random.default_rng(3)
    y, x = (np.indices((256, 256)) - 127.5) * 64 / 256
    frame = particles(x, y) + 0.02 * rng.standard_normal(x.shape)
    i, j = np.indices((40, 40)) - 19.5
    u, v = 0.52 * j * (-1 if mirrored else 1), 0.55 * i
    c, s = np.cos(np.radians(33)), np.sin(np.radians(33))
    dark = particles(c * u - s * v + 0.7, s * u + c * v - 0.4)
    return frame, 100 * (dark + 0.05 * rng.standard_normal(dark.shape))


@pytest.mark.parametrize("mirrored", [False, True])
def test_ruler_reads_both_steps(mirrored):
    frame, dark = frame_and_scan(mirrored)
    r = ec.register(dark, frame, field_nm=64, nominal_step_nm=0.6)
    assert r.step_fast_nm == pytest.approx(0.52, rel=0.015)
    assert r.step_slow_nm == pytest.approx(0.55, rel=0.015)
    assert near(r.turn_deg, 33, 1, 360) and abs(r.shear_deg) < 1.5 and r.mirrored is mirrored
    assert r.correlation > 0.95 and r.correlation > r.correlation_at_nominal + 0.01


def test_ruler_is_lost_when_the_frame_has_a_brighter_particle_elsewhere():
    """It starts from the brightest feature of each picture, and one round particle matches another:
    the steps are a third wrong and the correlation stays high."""
    frame, dark = frame_and_scan(False)
    y, x = (np.indices((256, 256)) - 127.5) * 64 / 256
    frame = frame + 12 * np.exp(-((x + 22) ** 2 + (y - 22) ** 2) / 2 / 3**2)
    r = ec.register(dark, frame, field_nm=64, nominal_step_nm=0.6)
    assert abs(r.step_fast_nm - 0.52) > 0.1
    assert r.correlation > 0.9


# --- did the beam move ---------------------------------------------------------------------------


def spot_scan(rate: np.ndarray, seed: int = 0) -> np.ndarray:
    """32 x 32 frames of a small disc, each scaled by ``rate``, with counting noise."""
    pattern = disc_pattern(radius=20) / 1e4 * 5
    return np.random.default_rng(seed).poisson(rate[..., None, None] * pattern).astype(np.float32)


def test_moved_parked_and_the_field_it_cannot_judge():
    i, j = np.indices((32, 32))
    moving = spot_scan(1 + 0.1 * np.sin(j / 4) * np.cos(i / 5))
    assert ec.beam_moved(moving).verdict == "moved"
    parked_and_drifting = spot_scan(1 + 0.2 * i / 32)
    assert ec.beam_moved(parked_and_drifting).verdict == "no structure"
    # A beam moving over a field with nothing in it reads the same as a parked one.
    assert ec.beam_moved(spot_scan(np.ones((32, 32)))).verdict == "no structure"
    assert ec.beam_moved(moving, min_counts=1e9).verdict == "no beam"


# --- the scan and defocus matrices ---------------------------------------------------------------


@pytest.mark.parametrize("scan", [FINE, Scan(0.1, 0.9, -130.0, -3.0, True)])
def test_scan_matrix_round_trip(scan):
    again = Scan.of(scan.matrix())
    assert np.allclose(again.matrix(), scan.matrix()) and again.mirrored is scan.mirrored


def test_phase_slope_reads_c10_and_c12(fine):
    p = ec.phase_slope(fine, FINE, mrad_per_px=PX, ht_kv=HT_KV)
    assert p.trusted
    assert p.defocus.c10_nm == pytest.approx(100, rel=0.05)
    assert p.defocus.c12_nm == pytest.approx(12, abs=4) and near(p.defocus.azimuth_deg, 30, 12)


def test_a_wrong_scan_rotation_is_found_and_a_wrong_mirror_is_refused(fine):
    turned = Scan(0.12, 1.05, 12.0, 2.0)
    p = ec.phase_slope(fine, turned, mrad_per_px=PX, ht_kv=HT_KV)
    assert p.defocus.turn_deg == pytest.approx(8, abs=2)
    assert p.defocus.c10_nm == pytest.approx(100, rel=0.05)
    # Beyond 90 deg the sign of C10 turns over, and nothing in the scan says so.
    p = ec.phase_slope(fine, Scan(0.12, 1.05, 140.0, 2.0), mrad_per_px=PX, ht_kv=HT_KV)
    assert p.trusted and p.defocus.c10_nm == pytest.approx(-100, rel=0.05)
    mirrored = Scan(0.12, 1.05, 20.0, 2.0, True)
    p = ec.phase_slope(fine, mirrored, mrad_per_px=PX, ht_kv=HT_KV)
    assert not p.trusted and p.defocus.c12_nm > abs(p.defocus.c10_nm)


def test_near_focus_the_phase_slope_holds_and_the_shadow_shift_does_not():
    data = film_scan(Scan(0.12, 1.0, 0.0), c10_nm=30, c12_nm=5, azimuth_deg=30)
    p = ec.phase_slope(data, Scan(0.12, 1.0, 0.0), mrad_per_px=PX, ht_kv=HT_KV, most_cycles=8)
    assert p.trusted and p.defocus.c10_nm == pytest.approx(30, abs=3)
    with pytest.raises(ec.NoAnswer):  # a step moves the shadow 23 px, the patch is 32 px
        ec.shadow_shift(data, ec.find_disc(ec.mean_pattern(data)))


def test_phase_slope_fails_at_a_coarse_step_and_its_misfit_says_so(coarse):
    """The film's texture is finer than the scan's Nyquist and aliases."""
    p = ec.phase_slope(coarse, COARSE, mrad_per_px=PX, ht_kv=HT_KV)
    assert abs(p.defocus.c10_nm - 300) > 60
    assert p.misfit > 0.4 and not p.trusted


def test_shadow_shift_and_thon_rings_give_step_and_defocus(coarse):
    shift, _ = ec.shadow_shift(coarse, ec.find_disc(ec.mean_pattern(coarse)))
    assert ec.from_shadow(shift, COARSE, PX).c10_nm == pytest.approx(300, rel=0.02)
    t = ec.thon_geometry(coarse, mrad_per_px=PX, ht_kv=HT_KV, under_focus=True)
    assert t.trusted
    assert t.scan.step_nm == pytest.approx(0.25, rel=0.03)
    assert t.scan.ratio == pytest.approx(1.05, rel=0.03) and not t.scan.mirrored
    assert near(t.scan.rotation_deg, 20, 2, 360)
    assert t.defocus.c10_nm == pytest.approx(300, rel=0.04)


# --- the command line ----------------------------------------------------------------------------


def test_cli_prints_what_empadtune_takes(tmp_path, capsys, fine):
    path = str(write_empad(tmp_path, fine))
    assert main(["disc", path, "--alpha-mrad", "8"]) == 0
    assert "--mrad-per-px 0.17" in capsys.readouterr().out
    args = ["--ht-kv", "300", "--mrad-per-px", str(PX), "--json"]
    steps = ["--step-nm", "0.12", "--rotation-deg", "20", "--ratio", "1.05", "--shear-deg", "2"]
    assert main(["shadow", path, *steps, *args]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "done" and out["trusted"]
    assert out["defocus"]["c10_nm"] == pytest.approx(100, rel=0.05)


def test_cli_exit_status(tmp_path, capsys):
    path = str(write_empad(tmp_path, spot_scan(np.ones((32, 32)))))
    assert main(["moved", path, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "no structure"
    assert main(["moved", str(tmp_path / "scan_x4_y4.raw")]) == 2
    assert "empadcal:" in capsys.readouterr().err
