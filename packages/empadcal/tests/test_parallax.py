"""The parallax fit against known probes, against empadtune's signs, and beyond its range."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from empadcal.cli import main
from empadcal.errors import NoAnswer
from empadcal.geometry import Scan
from empadcal.parallax import parallax_geometry
from empadcal.shadow import phase_slope
from synth import HT_KV, film_scan, write_empad

PX = 0.35  # mrad per pixel; the disc is 46 px in radius
ANGLE = 16.0


def film(scan: Scan, c10_nm: float, **more) -> np.ndarray:
    return film_scan(scan, c10_nm=c10_nm, mrad_per_px=PX, alpha_mrad=ANGLE, **more)


@pytest.fixture(scope="module")
def under():
    """80 nm under focus with 10 nm of C12, the scan turned by 12 deg."""
    return film(Scan(0.15, 1.05, 12.0), 80, c12_nm=10, azimuth_deg=30, electrons=54000)


def same_direction(a: float, b: float, within: float) -> bool:
    return abs((a - b + 90) % 180 - 90) < within


def test_reads_the_probe_and_the_rotation(under):
    p = parallax_geometry(under, Scan(0.15, 1.05, 0.0), mrad_per_px=PX)
    assert p.trusted, p.doubts
    assert p.defocus.c10_nm == pytest.approx(80, abs=3)
    assert p.defocus.c12_nm == pytest.approx(10, abs=2)
    assert same_direction(p.defocus.azimuth_deg, 30, 6)
    assert p.rotation_deg == pytest.approx(12, abs=1.5)


def test_near_focus_it_holds_where_the_phase_slope_is_noise():
    scan = Scan(0.15, 1.0, 0.0)
    data = film(scan, -15, c12_nm=5, electrons=54000)
    p = parallax_geometry(data, scan, mrad_per_px=PX)
    assert p.trusted, p.doubts
    assert p.defocus.c10_nm == pytest.approx(-15, abs=3)
    few = phase_slope(data, scan, mrad_per_px=PX, ht_kv=HT_KV, most_cycles=5)
    assert abs(few.defocus.c10_nm + 15) > 10 and not few.trusted


def test_a_flickering_beam_does_not_read_as_focus(under):
    """Undivided by each frame's counts, this scan reads C10 0.0 nm with a residual of 0.03."""
    flicker = 1 + 0.1 * np.random.default_rng(0).standard_normal((32, 32, 1, 1))
    p = parallax_geometry(under * flicker, Scan(0.15, 1.05, 12.0), mrad_per_px=PX)
    assert p.trusted and p.defocus.c10_nm == pytest.approx(80, abs=3)


def test_dark_frames_at_the_end_are_left_out(under):
    cut = under.copy()
    cut[-3:] = 0.0
    p = parallax_geometry(cut, Scan(0.15, 1.05, 12.0), mrad_per_px=PX)
    assert p.defocus.c10_nm == pytest.approx(80, abs=5)


def test_a_mirrored_scan_is_refused(under):
    p = parallax_geometry(under, Scan(0.15, 1.05, 12.0, mirrored=True), mrad_per_px=PX)
    assert not p.trusted and any("mirrored" in why for why in p.doubts)


def test_too_far_from_focus_it_says_so(tmp_path, capsys):
    """The images shift by most of the scan's field and have nothing left in common."""
    scan = Scan(0.15, 1.0, 0.0)
    data = film(scan, 300)
    assert not parallax_geometry(data, scan, mrad_per_px=PX).trusted
    args = ["--mrad-per-px", str(PX), "--step-nm", "0.15", "--json"]
    assert main(["parallax", str(write_empad(tmp_path, data)), *args]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["trusted"] is False and out["doubts"]


def test_a_small_disc_has_no_answer(under):
    with pytest.raises(NoAnswer, match="too few"):
        parallax_geometry(under[:, :, ::5, ::5], Scan(0.15, 1.05, 12.0), mrad_per_px=PX * 5)


def test_cli_prints_the_probe_and_the_rotation(tmp_path, capsys, under):
    args = ["--mrad-per-px", str(PX), "--step-nm", "0.15", "--ratio", "1.05"]
    assert main(["parallax", str(write_empad(tmp_path, under)), *args]) == 0
    assert "--rotation-deg +1" in capsys.readouterr().out


@pytest.mark.skipif(importlib.util.find_spec("empadtune") is None, reason="empadtune is not here")
def test_signs_and_rotation_are_empadtunes():
    from empadtune.fit import fit
    from empadtune.sim import synthetic_scan

    probe = {"C10": 100e-9 + 0j, "C12": 15e-9 * np.exp(2j * np.radians(40))}
    data = synthetic_scan(probe, step_m=0.4e-9, rad_per_px=PX * 1e-3, aperture_rad=ANGLE * 1e-3,
                          shape=(24, 24), rotation_deg=10.0, slow_over_fast=0.95, oversample=2)
    p = parallax_geometry(data, Scan(0.4, 0.95, 0.0), mrad_per_px=PX)
    assert p.trusted, p.doubts
    assert p.defocus.c10_nm == pytest.approx(100, abs=4)
    assert p.defocus.c12_nm == pytest.approx(15, abs=3)
    assert same_direction(p.defocus.azimuth_deg, 40, 6)
    assert p.rotation_deg == pytest.approx(10, abs=2)
    other = fit(data, step_m=0.4e-9, rad_per_px=PX * 1e-3, rotation_deg=p.rotation_deg,
                slow_over_fast=0.95).values
    mine = p.defocus.c12_nm * np.exp(2j * np.radians(p.defocus.azimuth_deg))
    assert abs(other["C10"] * 1e9 - p.defocus.c10_nm) < 5 and abs(other["C12"] * 1e9 - mine) < 3
