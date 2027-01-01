"""The real-data entry point, on a twin export that wears the real EMPAD's conventions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.empad_export import export_series, write_empad_raw
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import FourDSettings
from autoacem.plans import Acquire4D, PlanDriver
from autoacem.recipes.engine import RecipeContext

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reconstruct_empad

SIZE, STEP_A, DEFOCUS_M = 20, 0.4, -10e-9


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 20 x 20 MoS2 scan at 80 kV, 21.3 mrad, 270 mm, C1 = -10 nm, exported mirrored as the EMPAD writes."""
    root = tmp_path_factory.mktemp("export")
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
    twin.set_defocus(DEFOCUS_M)
    bus = EventBus()
    store = DataStore(root / "store", events=bus)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="site")

    def plan():
        return (
            yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=SIZE, dwell_time_s=1e-3), prefix="site"
            )
        )

    result = PlanDriver(ctx).drive(plan())
    report = export_series(store, result.key, root / "out", name="site_set", ht_v=80e3, mirror=True)
    return Path(report.raw)


def test_the_scan_shape_comes_off_the_file_name() -> None:
    assert reconstruct_empad.scan_shape_from_name(Path("x/scan_x128_y96.raw")) == (96, 128)
    assert reconstruct_empad.scan_shape_from_name(Path("x/frames.raw")) is None


def test_the_real_data_entry_point_reads_the_calibration_and_reconstructs(exported: Path, tmp_path: Path) -> None:
    out = tmp_path / "recon"
    assert reconstruct_empad.main([
        "--raw", str(exported), "--out", str(out), "--label", "site_set",
        "--ht-kv", "80", "--aperture-mrad", "21.3", "--camera-length-mm", "270",
        "--step-a", str(STEP_A), "--defocus-nm", "10", "--cluster-data", "/cluster/data",
    ]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["scan_shape"] == [SIZE, SIZE]
    # The disc is the 21.3 mrad disc on 1.689 mrad/px, centred on the camera.
    disc = report["disc"]
    assert disc["radius_px"] == pytest.approx(12.61, abs=0.6) and abs(disc["disagreement"]) < 0.05
    assert max(abs(v) for v in disc["centre_offset_px"]) < 0.5
    assert disc["used_angular_pixel_rad"] == pytest.approx(disc["nominal_angular_pixel_rad"])
    # Ten nanoamps: far too many electrons per pixel to count; the dose is what the current spent.
    counts = report["counts"]
    assert not counts["counted"] and not counts["counting_advised"]
    assert counts["dose_e_per_a2"] == pytest.approx(counts["electrons_per_pattern"] / STEP_A**2)
    # The mirror assumption held (a thin MoS2 slab: the centre-of-mass fit is decisive), and
    # SSB kept the frame unturned.
    rotation = report["rotation"]
    assert not rotation["com_flipped"] and rotation["com_decisive"] and rotation["applied_deg"] == 0.0
    assert rotation["candidates_deg"][0] == 0.0
    # The column said |C1| = 10 nm; the data say which sign, and the twin set it negative;
    # the columns come out positive, which is what told the pair from its conjugate.
    ssb = report["ssb"]
    assert ssb["chosen_c1_m"] == pytest.approx(DEFOCUS_M) and ssb["sign_confidence"] > 1.5
    assert ssb["phase_skewness"] > 0.05 and not ssb["skewness_ambiguous"]
    assert {(g["rotation_deg"], g["c1_m"]) for g in ssb["grid"]} >= {(0.0, DEFOCUS_M), (0.0, -DEFOCUS_M)}
    assert ssb["cutoff_inv_a"] == pytest.approx(2 * 21.3e-3 / 0.04176, rel=0.01)
    phase = np.load(out / "ssb_phase.npy")
    assert phase.shape == (SIZE, SIZE) and phase.max() > 0.2
    for name in ("ssb_phase.png", "ssb_phase_offset.png", "pacbed.png", "ssb_phase_c1_+10.0nm_rejected.png"):
        assert (out / name).stat().st_size > 100
    # The PtyRAD file carries the numbers read here, in the export's conventions.
    params = yaml.safe_load((out / "ptyrad_params.yaml").read_text())["init_params"]
    assert params["probe_aberrations"]["C10"] == pytest.approx(-100.0)
    assert params["meas_flipT"] == [1, 0, 0] and params["meas_calibration"]["value"] == pytest.approx(12.61, abs=0.01)
    assert params["meas_params"]["path"] == "/cluster/data/site_set/" + exported.name
    assert params["pos_scan_step_size"] == pytest.approx(STEP_A) and params["probe_kv"] == 80.0
    assert report["ptyrad"]["raw_on_cluster"] == params["meas_params"]["path"]


def test_a_wrong_mirror_assumption_is_reported(exported: Path, tmp_path: Path) -> None:
    out = tmp_path / "unmirrored"
    reconstruct_empad.main([
        "--raw", str(exported), "--out", str(out), "--ht-kv", "80", "--aperture-mrad", "21.3",
        "--step-a", str(STEP_A), "--defocus-nm", "10", "--no-mirror", "--no-ptyrad",
    ])
    report = json.loads((out / "report.json").read_text())
    assert report["rotation"]["com_flipped"] and report["inputs"]["mirror_assumed"] is False
    assert "ptyrad" not in report


def test_a_half_turned_camera_is_read_back_by_the_phase_sign(exported: Path, tmp_path: Path) -> None:
    """Told to try 180 degrees only, SSB finds the conjugate pair and the skewness turns it back."""
    out = tmp_path / "half_turn"
    reconstruct_empad.main([
        "--raw", str(exported), "--out", str(out), "--ht-kv", "80", "--aperture-mrad", "21.3",
        "--step-a", str(STEP_A), "--defocus-nm", "10", "--camera-rotation-deg", "180", "--no-ptyrad",
    ])
    report = json.loads((out / "report.json").read_text())
    assert report["rotation"]["applied_deg"] == 0.0 and report["ssb"]["chosen_c1_m"] == pytest.approx(DEFOCUS_M)
    assert report["ssb"]["phase_skewness"] > 0.05


def test_a_dark_raw_and_a_pedestal_come_off_and_the_shape_is_checked(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    frames = rng.random((2, 3, 128, 128)).astype(np.float32) * 10 + 5.0
    raw = tmp_path / "scan_x3_y2.raw"
    write_empad_raw(raw, (f for row in frames for f in row))
    dark = tmp_path / "dark.raw"
    write_empad_raw(dark, [np.full((128, 128), 5.0, dtype=np.float32)] * 4)
    loaded = reconstruct_empad.load_patterns(raw, (2, 3), dark=dark, mirror=False)
    np.testing.assert_allclose(loaded, frames - 5.0, atol=1e-5)
    mirrored = reconstruct_empad.load_patterns(raw, (2, 3), offset_adu=5.0, mirror=True)
    np.testing.assert_allclose(mirrored, (frames - 5.0)[:, :, ::-1, :], atol=1e-5)
    with pytest.raises(ValueError, match="bytes"):
        reconstruct_empad.load_patterns(raw, (3, 3))


def test_a_coarse_defocused_scan_skips_ssb_and_takes_the_displayed_sign(exported: Path, tmp_path: Path) -> None:
    out = tmp_path / "no_ssb"
    assert reconstruct_empad.main([
        "--raw", str(exported), "--out", str(out), "--ht-kv", "80", "--aperture-mrad", "21.3",
        "--step-a", str(STEP_A), "--defocus-nm", "10", "--no-ssb", "--defocus-sign", "-",
        "--cluster-data", "/cluster/data",
    ]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["ssb"] is None and report["rotation"]["applied_deg"] == 0.0
    assert not (out / "ssb_phase.png").exists() and (out / "pacbed.png").exists()
    params = yaml.safe_load((out / "ptyrad_params.yaml").read_text())["init_params"]
    assert params["probe_aberrations"]["C10"] == pytest.approx(-100.0) and params["meas_flipT"] == [1, 0, 0]


def test_the_site_calibration_follows_the_voltage() -> None:
    # The camera table's EMPAD row is 80 kV; at 300 kV the same 270 mm label is 317.4 / 270 mrad/px
    # and a primary gives about 520 ADU.
    assert reconstruct_empad.nominal_angular_pixel_rad(300.0, 270.0) == pytest.approx(1.1756e-3, rel=1e-3)
    assert reconstruct_empad.nominal_angular_pixel_rad(80.0, 270.0) == pytest.approx(1.689e-3, rel=1e-2)
    assert reconstruct_empad.nominal_gain_adu_per_e(300.0) == 520.0
    assert reconstruct_empad.nominal_gain_adu_per_e(80.0) == pytest.approx(155.06)
