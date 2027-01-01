"""The ptychography lookup table, pinned to worked numbers."""

from __future__ import annotations

import math

import pytest

from autoacem.analysis.ptycho_lookup import (
    MAPBI3_FEATURES,
    TMD_FEATURES,
    TYPICAL_DRIFT_M_PER_S,
    Column,
    column_aperture_rad,
    defocus_for_overlap_m,
    geometry,
    lookup,
    probe_diameter_a,
    row_for_dose,
    row_for_step,
    step_for_dose_a,
)
from autoacem.cli import main

EXAMPLE_80KV = Column(
    ht_v=80e3, aperture_rad=21.3e-3, camera_length_m=0.270, current_a=39.7e-12, frame_s=1e-3
)
HT300 = Column(ht_v=300e3, aperture_rad=30e-3, camera_length_m=0.270, current_a=5e-12)


def test_the_80kv_geometry_is_the_measured_empad() -> None:
    """1.689 mrad/px, 108.1 mrad at the edge, a 12.6 px disc, a 0.193 Å object pixel."""
    g = geometry(EXAMPLE_80KV)
    assert g.angular_pixel_rad * 1e3 == pytest.approx(1.689, abs=0.001)
    assert g.edge_rad * 1e3 == pytest.approx(108.1, abs=0.05)
    assert g.disc_radius_px == pytest.approx(12.61, abs=0.05)
    assert g.object_pixel_a == pytest.approx(0.193, abs=0.001)
    assert g.window_a == pytest.approx(128 * g.object_pixel_a)
    # The published 0.32 Å ceiling at 80 kV holds for this geometry too, at 270 mm.
    assert g.ceiling_a == pytest.approx(0.32, abs=0.005)


def test_the_80kv_dose_arithmetic() -> None:
    """39.7 pA at 1 ms is 2.48e5 electrons per pattern and 8.5e5 e/Å² at 0.540 Å."""
    g = geometry(EXAMPLE_80KV)
    assert g.electrons_per_pattern == pytest.approx(2.48e5, rel=0.01)
    r = row_for_step(EXAMPLE_80KV, 0.540, drift_m_per_s=TYPICAL_DRIFT_M_PER_S)
    assert r.dose_e_per_a2 == pytest.approx(8.5e5, rel=0.01)
    assert r.field_a == pytest.approx(96 * 0.540)
    # 256² at 1 ms is a 65 s scan, 3 Å of drift.
    r256 = row_for_step(
        Column(**{**EXAMPLE_80KV.__dict__, "scan_size": 256}), 0.540, drift_m_per_s=TYPICAL_DRIFT_M_PER_S
    )
    assert r256.scan_s == pytest.approx(65.5, abs=0.1)
    assert r256.drift_a == pytest.approx(3.0, abs=0.05)


def test_300kv_geometry() -> None:
    """14.3 pm at 270 mm; the window is 11.7 Å and SSB's limit 0.33 Å at 30 mrad."""
    g = geometry(HT300)
    assert g.ceiling_a * 100 == pytest.approx(14.3, abs=0.1)
    assert g.disc_radius_px == pytest.approx(17.8, abs=0.1)
    assert g.window_a == pytest.approx(11.7, abs=0.1)
    assert g.ssb_limit_a == pytest.approx(0.328, abs=0.002)
    assert g.airy_diameter_a == pytest.approx(0.80, abs=0.01)
    assert g.depth_of_focus_a / 10 == pytest.approx(2.19, abs=0.02)  # nm, the regime atlas's 2.187
    # The interaction parameter falls with high tension: the same column phases less at 300 kV.
    assert geometry(HT300).sigma_rad_per_v_a < geometry(EXAMPLE_80KV).sigma_rad_per_v_a


def test_the_empad_floor_at_5_pa_forces_the_step() -> None:
    """5 pA at 0.91 ms is 28 400 electrons; 1e3 e/Å² needs a 5.3 Å step and ~27 nm of defocus."""
    g = geometry(HT300)
    assert g.electrons_per_pattern == pytest.approx(28_400, rel=0.005)
    assert step_for_dose_a(g.electrons_per_pattern, 1e3) == pytest.approx(5.33, abs=0.02)
    r = row_for_dose(HT300, 1e3)
    assert r.defocus_m * 1e9 == pytest.approx(26.6, abs=0.3)
    assert not r.focused
    assert r.probe_diameter_a == pytest.approx(16.0, abs=0.1)
    assert not r.fits_window  # 16 Å in an 11.7 Å window
    at_430 = row_for_dose(Column(**{**HT300.__dict__, "camera_length_m": 0.430}), 1e3)
    assert at_430.fits_window  # 18.6 Å window


def test_focused_scan_needs_no_defocus() -> None:
    """A 0.3 Å step under the 0.8 Å Airy disc is 2.7× overlap: the defocus asked for is below the depth of focus."""
    r = row_for_step(HT300, 0.3)
    assert r.focused_overlap == pytest.approx(2.67, abs=0.02)
    assert r.focused
    assert r.dose_e_per_a2 == pytest.approx(3.16e5, rel=0.01)
    assert r.raster_limit_a == pytest.approx(0.6)
    assert all(r.passes(f) for f in MAPBI3_FEATURES)
    half = row_for_step(HT300, 0.5)
    assert not half.passes(MAPBI3_FEATURES[-1])  # the 0.96 Å pair at a 1.0 Å raster limit
    assert half.passes(MAPBI3_FEATURES[-2])  # (800) 1.106 Å still


def test_a_defocused_low_dose_geometry() -> None:
    """13 mrad, C1 −100 nm makes a 26 Å probe; 8 Å at 1.13 pA and 0.91 ms is 100 e/Å²."""
    b = Column(
        ht_v=200e3, aperture_rad=13e-3, camera_length_m=0.430, current_a=1.13e-12, scan_size=64
    )
    assert probe_diameter_a(b, -100e-9) == pytest.approx(26.1, abs=0.2)
    assert geometry(b).window_a == pytest.approx(23.7, abs=0.2)
    r = row_for_step(b, 8.0)
    assert r.dose_e_per_a2 == pytest.approx(100.0, rel=0.02)
    assert r.dose_e_per_a2 * 64 == pytest.approx(6400.0, rel=0.02)
    # The overlap rule asks for 24 Å, i.e. 92 nm — the same geometry as 100 nm to 10 %.
    assert defocus_for_overlap_m(b, 8.0) * 1e9 == pytest.approx(92.0, abs=1.0)
    assert r.window_fill == pytest.approx(24.0 / 23.7, abs=0.02)


def test_tmd_features_against_the_80kv_raster() -> None:
    """At 0.54 Å the raster samples down to 1.08 Å: (100), (110), (200) pass, (210) 1.03 Å does not."""
    r = row_for_step(EXAMPLE_80KV, 0.54)
    names = [f.name for f in TMD_FEATURES if r.passes(f)]
    assert names == ["(100)", "(110)", "(200)"]
    assert TMD_FEATURES[0].spacing_a == pytest.approx(2.737, abs=0.001)
    assert TMD_FEATURES[-1].spacing_a == pytest.approx(0.79, abs=0.001)


def test_column_aperture_names_the_blank() -> None:
    assert column_aperture_rad(80e3) == pytest.approx(21.4e-3)
    assert column_aperture_rad(300e3) == pytest.approx(30e-3)
    with pytest.raises(ValueError, match="200 kV"):
        column_aperture_rad(200e3)


def test_invalid_inputs_refuse() -> None:
    with pytest.raises(ValueError):
        Column(ht_v=300e3, aperture_rad=0.0)
    with pytest.raises(ValueError):
        row_for_step(HT300, -0.3)
    with pytest.raises(ValueError):
        step_for_dose_a(1.0, 0.0)
    with pytest.raises(ValueError, match="material"):
        lookup(HT300, currents_a=(5e-12,), steps_a=(0.3,), material="perovskite")


def test_lookup_text_and_markdown() -> None:
    text = lookup(HT300, currents_a=(5e-12, 10e-12), doses=(1e3,), material="mapbi3")
    assert "300 kV, alpha 30 mrad, EMPAD at 270 mm" in text
    assert "SSB passes" in text
    assert " NO" in text  # the 1e3 row does not fit the 270 mm window
    md = lookup(HT300, currents_a=(5e-12,), steps_a=(0.3,), material="tmd", markdown=True)
    assert md.count("| pA |") == 1 and "|---|" in md
    assert not math.isnan(row_for_step(HT300, 0.3).dose_e_per_a2)


def test_cli_prints_the_table_and_names_the_blank(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ptycho-lookup", "--ht-kv", "300", "--dose", "1e3", "--material", "mapbi3"]) == 0
    out = capsys.readouterr().out
    assert "26." in out and "NO" in out
    assert main(["ptycho-lookup", "--ht-kv", "200", "--step-a", "0.3"]) == 1
    assert "200 kV" in capsys.readouterr().err
