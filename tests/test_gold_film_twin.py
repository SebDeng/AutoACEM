"""The new projected specimen through the real twin acquisition surface."""

from dataclasses import fields

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import GoldFilmSpec, PhysicalProbeConfig, SampleSpec, TwinBackendConfig
from autoacem.instrument.types import ScanRegion, ScanSettings
from autoacem_optics.gold_film import GoldFilm


def test_sample_schema_matches_the_shared_model() -> None:
    assert {f.name for f in fields(GoldFilm)} == set(GoldFilmSpec.model_fields) | {"seed"}
    assert TwinBackendConfig(sample="au_film").sample_spec().gold_film == GoldFilmSpec()


def test_gold_film_acquisition_reports_its_assumptions_and_restores_both_scales() -> None:
    twin = TwinMicroscope(TwinBackendConfig(sample="au_film", seed=42, aperture_rad=0.0214))
    settings = ScanSettings(size_px=128, dwell_time_s=2e-6)
    twin.set_defocus(0)
    for fov, defocus, a1 in [(444e-9, 573e-9, 17e-9), (8e-9, 0, 5e-9)]:
        twin.set_field_of_view(fov)
        twin.set_defocus(defocus)
        baseline = twin.snapshot()
        clean = twin.render_ideal(settings)
        twin.set_control_value("A1.x", a1)
        disturbed = twin.render_ideal(settings)
        assert np.linalg.norm(clean - disturbed) / np.linalg.norm(clean) > 0.001
        twin.restore(baseline)
        np.testing.assert_array_equal(clean, twin.render_ideal(settings))
    frame = twin.acquire_stem_frames(settings, ["HAADF"])[0]
    truth = twin.frame_truth(frame)
    assert truth["sample"]["gold_film"]["nominal_thickness_m"] == 10e-9
    assert truth["projected_imaging"]["probe"] == "physical"
    assert truth["projected_imaging"]["aperture_rad"] == 0.0214
    # The sample and the imaging model are the twin's to know, not the column's (DESIGN §3.42).
    assert "sample" not in frame.metadata.extra
    assert "projected_imaging" not in frame.metadata.extra
    twin.close()


def test_region_is_a_crop_of_the_same_padded_physical_image() -> None:
    twin = TwinMicroscope(TwinBackendConfig(sample="au_film", aperture_rad=0.0214))
    twin.set_field_of_view(314e-9)
    twin.set_defocus(573e-9)
    scan = ScanSettings(size_px=64, dwell_time_s=2e-6)
    whole = twin.render_ideal(scan)
    region = ScanRegion(left=0.25, top=0.125, width=0.5, height=0.5)
    cropped = twin.render_ideal(scan.model_copy(update={"region": region}))
    np.testing.assert_array_equal(cropped, whole[region.pixel_slice(scan.size_px)])


def test_oversized_probe_refuses_before_acquisition_clock_advances() -> None:
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="au_film",
            aperture_rad=0.0214,
            physical_probe=PhysicalProbeConfig(max_grid_px=31),
        )
    )
    before = twin.snapshot().extra["twin_time_s"]
    with pytest.raises(ValueError, match="max_grid_px"):
        twin.acquire_stem_frames(ScanSettings(size_px=64, dwell_time_s=1e-6), ["HAADF"])
    assert twin.snapshot().extra["twin_time_s"] == before


def test_loading_film_selects_physical_probe_and_loading_back_keeps_legacy() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=42))
    twin.set_defocus(0)
    settings = ScanSettings(size_px=32, dwell_time_s=1e-6)
    before = twin.render_ideal(settings)
    twin.load_sample(SampleSpec(kind="au_film", seed=42))
    frame = twin.acquire_stem_frames(settings, ["HAADF"])[0]
    assert twin.frame_truth(frame)["projected_imaging"]["probe"] == "physical"
    twin.load_sample(SampleSpec(seed=42))
    np.testing.assert_array_equal(before, twin.render_ideal(settings))


@pytest.mark.parametrize("control", ["A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y"])
def test_each_low_order_axis_changes_a_defocused_survey_image(control: str) -> None:
    twin = TwinMicroscope(TwinBackendConfig(sample="au_film", aperture_rad=0.0214))
    twin.set_field_of_view(314e-9)
    twin.set_defocus(573e-9)
    settings = ScanSettings(size_px=128, dwell_time_s=2e-6)
    before = twin.render_ideal(settings)
    twin.set_control_value(control, 17e-9 if control.startswith("A1") else 113e-9)
    after = twin.render_ideal(settings)
    assert np.linalg.norm(after - before) / np.linalg.norm(before) > 1e-4
    twin.set_control_value(control, 0)
    np.testing.assert_array_equal(before, twin.render_ideal(settings))


def test_doctor_exercises_the_shipped_physical_probe_and_refuses_bad_sampling(tmp_path) -> None:
    from pathlib import Path

    from autoacem.cli import _check_projected_probe

    config = Path(__file__).resolve().parents[1] / "configs/twin-au-film.yaml"
    assert "survey/fine probe checks pass" in _check_projected_probe(str(config))()
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(config.read_text().replace("max_grid_px: 2049", "max_grid_px: 31"))
    with pytest.raises(ValueError, match="max_grid_px"):
        _check_projected_probe(str(invalid))()


def test_reference_acquisition_records_evidence_and_refuses_out_of_field_before_clock():
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="au_film",
            aperture_rad=0.0214,
            gold_film=GoldFilmSpec(morphology="reference_a"),
        )
    )
    twin.set_defocus(0)
    twin.set_field_of_view(600e-9)
    settings = ScanSettings(size_px=128, dwell_time_s=2e-6)
    frame = twin.acquire_stem_frames(settings, ["HAADF"])[0]
    evidence = twin.frame_truth(frame)["specimen_evidence"]
    assert "specimen_evidence" not in frame.metadata.extra
    assert evidence["name"] == "reference_a"
    assert len(evidence["fixture_sha256"]) == 64
    twin.set_field_of_view(1e-6)
    before = twin.snapshot().extra["twin_time_s"]
    with pytest.raises(ValueError, match="finite 600"):
        twin.acquire_stem_frames(settings, ["HAADF"])
    assert twin.snapshot().extra["twin_time_s"] == before


def test_synthesized_focus_series_records_one_geometry_with_different_optics():
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="au_film",
            seed=41,
            aperture_rad=0.0214,
            gold_film=GoldFilmSpec(morphology="synthesized"),
        )
    )
    twin.set_field_of_view(600e-9)
    settings = ScanSettings(size_px=128, dwell_time_s=2e-6)
    twin.set_defocus(0)
    focused = twin.acquire_stem_frames(settings, ["HAADF"])[0]
    twin.set_defocus(573e-9)
    defocused = twin.acquire_stem_frames(settings, ["HAADF"])[0]
    first = twin.frame_truth(focused)["specimen_evidence"]
    second = twin.frame_truth(defocused)["specimen_evidence"]
    assert first == second
    assert first["morphology_seed"] == 41
    assert first["source_reference"] == "reference_a"
    assert first["unobserved_source_pixels_used"] is False
    assert first["model"] == "contour-quilting-v1"
    assert focused.data.std() > defocused.data.std()


def test_300kv_preset_focus_series_and_metadata_through_twin_surface():
    from pathlib import Path

    from autoacem.cli import _check_projected_probe
    from autoacem.config import load_config

    path = Path(__file__).resolve().parents[1] / "configs/twin-au-film-random-300.yaml"
    assert "30 mrad; survey/fine probe checks pass" in _check_projected_probe(str(path))()
    config = load_config(path).backend.model_copy(update={"time_scale": 0})
    twin = TwinMicroscope(config)
    twin.set_field_of_view(600e-9)
    twin.set_defocus(0)
    for name, value in {"A1.x": 17e-9, "B2.x": 40e-9, "A2.y": 113e-9}.items():
        twin.set_control_value(name, value)
    state = twin.snapshot()
    scan = ScanSettings(size_px=64, dwell_time_s=2e-6)
    focused = twin.render_ideal(scan)
    twin.set_defocus(-573e-9)
    under = twin.render_ideal(scan)
    twin.set_defocus(573e-9)
    over = twin.render_ideal(scan)
    assert np.linalg.norm(focused - under) / np.linalg.norm(focused) > 0.01
    assert np.linalg.norm(under - over) / np.linalg.norm(under) > 1e-4
    twin.restore(state)
    np.testing.assert_array_equal(focused, twin.render_ideal(scan))
    frame = twin.acquire_stem_frames(scan, ["HAADF"])[0]
    optics = twin.frame_truth(frame)["projected_imaging"]
    assert "projected_imaging" not in frame.metadata.extra
    assert optics["ht_v"] == 300000
    assert optics["aperture_rad"] == 0.03
    assert optics["numerics"]["max_grid_px"] == 4097
    assert optics["defocus_sigma_m"] == pytest.approx(0.9116e-9, rel=1e-5)
    twin.close()
