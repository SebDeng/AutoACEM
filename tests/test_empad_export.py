"""A twin 4D set in the EMPAD's own layout, and a PtyRAD result read back."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.ptycho_io import read_ptyrad_model
from autoacem.config import TwinBackendConfig
from autoacem.data.empad_export import (
    ADF_TIF_NAME,
    EMPAD_GAP_BYTES,
    EMPAD_NPIX,
    EMPAD_ROWS,
    annular_mask,
    empad_xml,
    export_series,
    ptyrad_params,
    read_empad_raw,
    read_float_tiff,
    virtual_adf,
    write_empad_raw,
    write_float_tiff,
)
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import FourDSettings
from autoacem.plans import Acquire4D, PlanDriver
from autoacem.recipes.engine import RecipeContext


def _xml_fields(path: Path) -> dict:
    """What a reconstruction needs from the EMPAD's xml; a missing element is an error."""
    root = ET.parse(path).getroot()

    def element(where: str) -> ET.Element:
        found = root.find(where)
        assert found is not None, where
        return found

    def number(where: str) -> float:
        return float(element(where).text or "")

    acquire = "scan_parameters[@mode='acquire']"
    iom = "iom_measurements"
    assert element("software_version").text
    return {
        "timestamp_iso": element("timestamp").attrib["isoformat"],
        "raw_file": element("raw_file").attrib["filename"],
        "high_voltage_V": number(f"{iom}/high_voltage"),
        "nominal_camera_length_m": number(f"{iom}/nominal_camera_length"),
        "scan_rotation_deg": number(f"{iom}/scan_rotation"),
        "spot_size_index": int(number(f"{iom}/spot_size_index")),
        "exposure_time_ms": number("exposure_time"),
        "scan_resolution": [
            int(number(f"{acquire}/scan_resolution_{axis}")) for axis in ("y", "x")
        ],
        "scan_size_frac": number(f"{acquire}/scan_size"),
        "fov_xml_m": number(f"{iom}/full_scan_field_of_view/x"),
        "fov_scale_factor": number(f"{iom}/full_scan_field_of_view/scale_factor"),
    }


def test_the_raw_layout_is_the_empads_and_reads_back_in_scan_order(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    patterns = rng.random((6, EMPAD_NPIX, EMPAD_NPIX), dtype=np.float32) * 1000.0
    raw = tmp_path / "scan_x3_y2.raw"
    assert write_empad_raw(raw, patterns) == 6
    assert raw.stat().st_size == 6 * (EMPAD_NPIX * EMPAD_NPIX * 4 + EMPAD_GAP_BYTES)
    assert EMPAD_ROWS * EMPAD_NPIX * 4 == EMPAD_NPIX * EMPAD_NPIX * 4 + EMPAD_GAP_BYTES
    mm = read_empad_raw(raw, (2, 3))
    assert mm.shape == (2, 3, EMPAD_ROWS, EMPAD_NPIX)
    assert np.array_equal(np.asarray(mm[1, 2, :EMPAD_NPIX, :]), patterns[5])  # scan order, y slow
    assert not np.asarray(mm[:, :, EMPAD_NPIX:, :]).any()  # the two metadata rows are zeros
    # The mirrored export is the real camera's frame relative to the scan: flipped top to bottom.
    mirrored = tmp_path / "mirrored.raw"
    write_empad_raw(mirrored, patterns[:1], mirror=True)
    assert np.array_equal(read_empad_raw(mirrored, (1, 1))[0, 0, :EMPAD_NPIX], patterns[0][::-1])
    with pytest.raises(ValueError, match="128x128"):
        write_empad_raw(tmp_path / "bad.raw", [np.zeros((64, 64), np.float32)])
    with pytest.raises(ValueError, match="bytes"):
        read_empad_raw(raw, (3, 3))


def test_the_xml_carries_every_field_a_reconstruction_reads(tmp_path: Path) -> None:
    stamp = datetime(2026, 9, 16, 12, 0, 0, tzinfo=UTC)
    text = empad_xml(
        name="twin_set",
        raw_file="scan_x4_y2.raw",
        high_voltage_v=80e3,
        nominal_camera_length_m=0.270,
        exposure_ms=1.0,
        scan_shape=(2, 4),
        fov_m=2.16e-10 * 4,
        timestamp=stamp,
    )
    path = tmp_path / "twin_set.xml"
    path.write_text(text)
    meta = _xml_fields(path)
    assert meta["raw_file"] == "scan_x4_y2.raw" and meta["high_voltage_V"] == 80000.0
    assert meta["nominal_camera_length_m"] == 0.270 and meta["exposure_time_ms"] == 1.0
    assert meta["scan_resolution"] == [2, 4] and meta["scan_size_frac"] == 1.0
    assert meta["fov_scale_factor"] == 1.0
    # The scan step is fov / scale / nx: the twin's pitch, because scale is 1.
    assert meta["fov_xml_m"] / meta["fov_scale_factor"] / 4 == pytest.approx(2.16e-10)
    assert meta["timestamp_iso"] == "2026-09-16T12:00:00"


def test_a_float_tiff_round_trips_and_is_a_tiff(tmp_path: Path) -> None:
    image = (np.arange(12, dtype=np.float32) * 1.5).reshape(3, 4)
    path = tmp_path / "adf.tif"
    write_float_tiff(path, image)
    blob = path.read_bytes()
    assert blob[:4] == b"II*\x00"
    assert np.array_equal(read_float_tiff(path), image)
    assert read_float_tiff(path).dtype == np.float32
    with pytest.raises(ValueError, match="2-D"):
        write_float_tiff(tmp_path / "bad.tif", np.zeros(4, np.float32))


def test_the_virtual_adf_is_the_vendors_annulus_summed_per_position() -> None:
    mask = annular_mask()
    yy, xx = np.indices((EMPAD_NPIX, EMPAD_NPIX))
    radius = np.hypot(yy - 64.0, xx - 64.0)
    assert mask[64, 64] == 0.0 and mask[64, 64 + 30] == 1.0  # inside the annulus
    assert mask.sum() == pytest.approx(((radius >= 23) & (radius <= 63)).sum())
    ones = np.ones((EMPAD_NPIX, EMPAD_NPIX), np.float32)
    adf = virtual_adf([ones, 2 * ones, 3 * ones, 4 * ones], scan_shape=(2, 2))
    assert adf.shape == (2, 2) and adf.dtype == np.float32
    assert adf[1, 1] == pytest.approx(4 * mask.sum()) and adf[0, 1] == pytest.approx(2 * mask.sum())
    with pytest.raises(ValueError, match="more patterns"):
        virtual_adf([ones] * 5, scan_shape=(2, 2))


def test_ptyrad_params_carry_the_twins_calibration_in_ptyrads_conventions() -> None:
    params = ptyrad_params(
        raw_path="/scratch/twin/scan_x256_y256.raw",
        scan_shape=(256, 256),
        ht_v=80e3,
        aperture_rad=21.3e-3,
        angular_pixel_rad=1.689e-3,
        c1_m=-7.5e-9,
        scan_step_m=0.5396e-10,
        mirror=True,
        output_dir="/scratch/twin/output/",
        prefix="twin",
    )
    init = params["init_params"]
    assert init["probe_kv"] == 80.0 and init["probe_conv_angle"] == pytest.approx(21.3)
    # PtyRAD's C10 is in angstrom with positive = overfocus, as the twin's C1 is.
    assert init["probe_aberrations"] == {"C10": pytest.approx(-75.0)}
    # The bright-field disc's radius in camera pixels: 21.3 mrad over 1.689 mrad a pixel.
    assert init["meas_calibration"] == {"mode": "RBF", "value": pytest.approx(12.61, abs=0.01)}
    assert init["pos_scan_step_size"] == pytest.approx(0.5396)
    assert init["meas_flipT"] == [1, 0, 0]
    assert init["meas_params"] == {
        "path": "/scratch/twin/scan_x256_y256.raw",
        "shape": [65536, 128, 128],
        "offset": 0,
        "gap": 1024,
    }
    assert params["recon_params"]["NITER"] == 600 and params["recon_params"]["prefix"] == "twin"
    unmirrored = ptyrad_params(
        raw_path="x",
        scan_shape=(4, 4),
        ht_v=80e3,
        aperture_rad=21.3e-3,
        angular_pixel_rad=1.689e-3,
        c1_m=0.0,
        scan_step_m=1e-10,
        mirror=False,
        output_dir="o",
        prefix="p",
        layers=2,
        slice_thickness_a=6.15,
    )
    assert unmirrored["init_params"]["meas_flipT"] == [0, 0, 0]
    assert unmirrored["constraint_params"]["obj_zblur"]["std"] == pytest.approx(0.49)


def _wave_config(**updates: object) -> TwinBackendConfig:
    values: dict[str, object] = {
        "physics": "wave",
        "sample": "mos2",
        "seed": 42,
        "supercell": (3, 2),
        "rotation_rad": 0.0,
        "vacancy_fraction": 0.0,
        "ht_v": 80e3,
        "aperture_rad": 21.3e-3,
        "camera_length_m": 0.270,
        "smatrix_interpolation": 2,
    }
    values.update(updates)
    return TwinBackendConfig(**values)  # type: ignore[arg-type]


def test_a_stored_twin_set_exports_as_a_dataset_folder(
    tmp_path: Path,
) -> None:
    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(4 * 0.5396e-10)
    twin.set_defocus(-7.5e-9)
    bus = EventBus()
    store = DataStore(tmp_path / "data", events=bus)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-3))
        )

    result = PlanDriver(ctx).drive(plan())
    report = export_series(
        store,
        result.key,
        tmp_path / "export",
        name="twin_4x4",
        ht_v=80e3,
        mirror=True,
        ptyrad_raw_path="/cluster/twin_4x4/scan_x4_y4.raw",
        ptyrad_output_dir="/cluster/output/twin_4x4/",
    )
    folder = Path(report.folder)
    assert folder.name == "twin_4x4" and report.scan_shape == (4, 4) and report.patterns == 16
    assert report.mirror is True
    # The raw is the store's frames, flipped, in scan order, with the metadata rows.
    mm = read_empad_raw(Path(report.raw), (4, 4))
    frames = store.read_frames(result.key)
    for index, frame in enumerate(frames):
        iy, ix = divmod(index, 4)
        assert np.array_equal(mm[iy, ix, :EMPAD_NPIX, :], np.asarray(frame.data)[::-1, :])
    # The xml reads back with the twin's numbers.
    meta = _xml_fields(Path(report.xml))
    assert meta["scan_resolution"] == [4, 4] and meta["high_voltage_V"] == 80000.0
    assert meta["nominal_camera_length_m"] == pytest.approx(0.270)
    assert meta["exposure_time_ms"] == pytest.approx(1.0)
    assert meta["fov_xml_m"] / meta["fov_scale_factor"] / 4 == pytest.approx(0.5396e-10, rel=1e-6)
    # The ADF tif is the annular sum of the same frames, under the vendor's name.
    assert Path(report.adf).name == ADF_TIF_NAME
    adf = read_float_tiff(Path(report.adf))
    expected = virtual_adf([np.asarray(f.data) for f in frames], scan_shape=(4, 4))
    assert np.allclose(adf, expected, rtol=1e-6)
    # The PtyRAD parameters say what the twin knows, at the cluster's paths.
    params = yaml.safe_load(Path(report.params).read_text())
    init = params["init_params"]
    assert init["meas_params"]["path"] == "/cluster/twin_4x4/scan_x4_y4.raw"
    assert init["meas_params"]["shape"] == [16, 128, 128]
    assert init["probe_aberrations"]["C10"] == pytest.approx(-75.0)
    assert init["meas_calibration"]["value"] == pytest.approx(
        21.3e-3 / (2 * 0.1081 / 128), abs=0.01
    )
    assert init["meas_flipT"] == [1, 0, 0]
    assert params["recon_params"]["output_dir"] == "/cluster/output/twin_4x4/"
    # The truth record and the positions are for scoring what comes back.
    truth = json.loads(Path(report.truth).read_text())
    assert truth["scan_shape"] == [4, 4] and truth["mirror"] is True
    assert truth["defocus_c1_m"] == pytest.approx(-7.5e-9)
    assert truth["probe_current_a"] == pytest.approx(30e-12)
    assert truth["electrons_per_pattern"] == pytest.approx(report.electrons_per_pattern)
    assert truth["camera_response"]["gain_counts_per_e"] == 155.06
    positions = np.load(Path(report.positions))
    assert positions.shape == (16, 2)
    assert positions[1, 0] - positions[0, 0] == pytest.approx(0.5396e-10, rel=1e-6)  # x is fast
    assert positions[4, 1] - positions[0, 1] == pytest.approx(0.5396e-10, rel=1e-6)  # y is slow


def test_a_ptyrad_model_file_reads_back_as_stored(tmp_path: Path) -> None:
    """The layout of a PtyRAD result (``model_iter*.hdf5``), reproduced small."""
    path = tmp_path / "model_iter0010.hdf5"
    rng = np.random.default_rng(3)
    amplitude = rng.random((1, 2, 40, 48), dtype=np.float32)
    phase = rng.random((1, 2, 40, 48), dtype=np.float32)
    probe = (rng.random((3, 16, 16)) + 1j * rng.random((3, 16, 16))).astype(np.complex64)
    crop = rng.integers(0, 20, size=(12, 2)).astype(np.int32)
    shifts = rng.normal(0, 0.3, size=(12, 2)).astype(np.float32)
    with h5py.File(path, "w") as fh:
        fh["optimizable_tensors/obja"] = amplitude
        fh["optimizable_tensors/objp"] = phase
        fh["optimizable_tensors/probe"] = probe
        fh["optimizable_tensors/probe_pos_shifts"] = shifts
        fh["model_attributes/crop_pos"] = crop
        fh["model_attributes/N_scan_slow"] = np.int32(3)
        fh["model_attributes/N_scan_fast"] = np.int32(4)
        fh["model_attributes/dx"] = np.float32(0.1933)
        fh["model_attributes/dk"] = np.float32(0.0404)
        fh["model_attributes/lambd"] = np.float32(0.04176)
        fh["model_attributes/scan_affine"] = np.array([1.0, 0.0, 0.75, 0.0])
        fh["model_attributes/slice_thickness"] = np.float32(6.15)
        fh["avg_losses/loss_single"] = np.float64(0.3231)
        fh["niter"] = np.int64(10)
    result = read_ptyrad_model(path)
    assert result.niter == 10 and result.loss == pytest.approx(0.3231)
    assert result.scan_shape == (3, 4) and result.object_phase.shape == (1, 2, 40, 48)
    assert result.probe.shape == (3, 16, 16) and result.probe.dtype == np.complex64
    assert result.dx_a == pytest.approx(0.1933) and result.dk_inv_a == pytest.approx(0.0404)
    assert result.slice_thickness_a == pytest.approx(6.15)
    assert np.array_equal(result.scan_affine, [1.0, 0.0, 0.75, 0.0])
    assert np.allclose(result.phase, phase[0].sum(axis=0))  # layers summed, first mode
    assert np.allclose(result.positions_px, crop + shifts)
    with h5py.File(tmp_path / "not_ptyrad.hdf5", "w") as fh:
        fh["something_else"] = np.zeros(3)
    with pytest.raises(ValueError, match="not a PtyRAD"):
        read_ptyrad_model(tmp_path / "not_ptyrad.hdf5")
    # PtyRAD stores a parameter that was None as the bytes b"__NONE__": a run with
    # ``pos_scan_affine: null`` (every twin export) reads back as the identity.
    with h5py.File(path, "r+") as fh:
        del fh["model_attributes/scan_affine"]
        fh["model_attributes/scan_affine"] = np.bytes_(b"__NONE__")
    assert np.array_equal(read_ptyrad_model(path).scan_affine, [1.0, 0.0, 0.0, 0.0])


def test_the_cli_exports_a_series_from_a_scratch_data_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoacem.cli import main

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(2 * 0.5396e-10)
    bus = EventBus()
    root = tmp_path / "root"
    store = DataStore(root, events=bus)  # the layout Session.scratch(root) opens
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")

    def plan():
        return (
            yield Acquire4D(settings=FourDSettings(camera="EMPAD", size_px=2, dwell_time_s=1e-4))
        )

    key = PlanDriver(ctx).drive(plan()).key
    rc = main(
        [
            "export-4d",
            str(root),
            key,
            str(tmp_path / "out"),
            "--ht-kv",
            "80",
            "--name",
            "cli_set",
            "--cluster-dir",
            "/cluster/data",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "scratch data root" in out and "patterns: 4" in out
    params = yaml.safe_load((tmp_path / "out" / "cli_set" / "ptyrad_params.yaml").read_text())
    assert params["init_params"]["meas_params"]["path"] == "/cluster/data/cli_set/scan_x2_y2.raw"
    assert params["recon_params"]["output_dir"] == "/cluster/data/cli_set/output/"
    assert read_empad_raw(tmp_path / "out" / "cli_set" / "scan_x2_y2.raw", (2, 2)).shape[0] == 2
    assert (
        main(["export-4d", str(root), "no-such-key", str(tmp_path / "out"), "--ht-kv", "80"]) == 1
    )
    assert "error:" in capsys.readouterr().err


def truth_offsets_are_zero(path: Path) -> bool:
    offsets = json.loads(path.read_text())["scan_offsets_px_yx"]
    return len(offsets) == 2 and all(abs(v) < 1e-6 for row in offsets for v in row)


def test_several_scans_of_one_region_export_as_one_joint_set_with_a_positions_file(
    tmp_path: Path,
) -> None:
    from autoacem.data.empad_export import export_joint, ptyrad_object_pixel_a

    twin = TwinMicroscope(_wave_config())
    twin.set_field_of_view(4 * 0.5396e-10)
    twin.set_defocus(-7.5e-9)
    bus = EventBus()
    store = DataStore(tmp_path / "data", events=bus)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")

    def plan():
        settings = FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-3)
        first = yield Acquire4D(settings=settings, prefix="a")
        second = yield Acquire4D(settings=settings, prefix="b")
        return first, second

    first, second = PlanDriver(ctx).drive(plan())
    report = export_joint(
        store,
        [first.key, second.key],
        tmp_path / "export",
        name="joint_2x4x4",
        ht_v=80e3,
        mirror=True,
        cluster_folder="/cluster/joint_2x4x4",
    )
    assert report.scans == 2 and report.patterns == 32 and report.scan_shape == (4, 4)
    # The raw holds the first scan's frames then the second's, each flipped, in scan order.
    mm = read_empad_raw(Path(report.raw), (8, 4))
    frames = store.read_frames(first.key) + store.read_frames(second.key)
    for index, frame in enumerate(frames):
        iy, ix = divmod(index, 4)
        assert np.array_equal(mm[iy, ix, :EMPAD_NPIX, :], np.asarray(frame.data)[::-1, :])
    assert _xml_fields(Path(report.xml))["scan_resolution"] == [8, 4]
    assert read_float_tiff(Path(report.adf)).shape == (8, 4)
    # PtyRAD is told to read its positions from the file, at the cluster's path.
    params = yaml.safe_load(Path(report.params).read_text())
    init = params["init_params"]
    assert init["pos_source"] == "py4DSTEM"
    assert init["pos_params"] == "/cluster/joint_2x4x4/ptyrad_positions.hdf5"
    assert init["meas_params"]["path"] == "/cluster/joint_2x4x4/scan_x4_y8.raw"
    assert init["meas_params"]["shape"] == [32, 128, 128]
    assert (init["pos_N_scan_slow"], init["pos_N_scan_fast"]) == (8, 4)
    # The positions file is the nominal raster in object pixels, twice, with a placeholder probe.
    with h5py.File(Path(report.folder) / "ptyrad_positions.hdf5", "r") as fh:
        pos = np.asarray(fh["positions_px"][()])
        assert fh["probe"].shape == (1, 128, 128)
    assert pos.shape == (32, 2)
    dx_a = ptyrad_object_pixel_a(80e3, 2 * 0.1081 / 128)
    step_px = 0.5396 / dx_a
    assert pos[1, 1] - pos[0, 1] == pytest.approx(step_px, rel=1e-6)  # x is fast, column 1
    assert pos[4, 0] - pos[0, 0] == pytest.approx(step_px, rel=1e-6)  # y is slow, column 0
    # Two back-to-back scans with no drift sit at the same place: the offsets are zero.
    np.testing.assert_allclose(pos[:16], pos[16:], atol=1e-6)
    assert truth_offsets_are_zero(Path(report.truth))
    # PtyRAD's rule for loaded positions: windows inside a canvas of 1.2 x (range + window),
    # corners at or past zero. Corners = centres - 64; the canvas = 1.2 * (3 steps + 128).
    corners = pos - 64.0
    canvas = 1.2 * np.ceil(3 * step_px + 128)
    assert corners.min() >= 0 and (corners.max(axis=0) + 128 <= canvas).all()
    # The truth says two scans; the visited positions are both scans', concatenated.
    truth = json.loads(Path(report.truth).read_text())
    assert truth["scans"] == 2 and truth["source_series"] == [first.key, second.key]
    assert np.load(Path(report.positions)).shape == (32, 2)
    with pytest.raises(ValueError, match="at least one"):
        export_joint(store, [], tmp_path / "export", name="none", ht_v=80e3)


def test_a_drifting_regions_scans_are_offset_by_the_drift_the_caller_measured(tmp_path: Path) -> None:
    """The twin drifts between two scans. The frames say the raster as commanded, so the joint
    positions carry the accumulated offset only as the caller measured it (on the column, by
    aligning the scans' ADF images; here from the twin's truth, DESIGN §3.42)."""
    from autoacem.config import TwinNoiseConfig
    from autoacem.data.empad_export import export_joint, ptyrad_object_pixel_a

    # 1 nm/s for a 4x4 scan at 1 ms: 16 ms per scan, so the second scan starts 0.16 A on.
    twin = TwinMicroscope(_wave_config(noise=TwinNoiseConfig(drift_velocity_m_per_s=(1e-9, 0.0))))
    twin.set_field_of_view(4 * 0.5396e-10)
    twin.set_defocus(-7.5e-9)
    bus = EventBus()
    store = DataStore(tmp_path / "data", events=bus)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")

    def plan():
        settings = FourDSettings(camera="EMPAD", size_px=4, dwell_time_s=1e-3)
        first = yield Acquire4D(settings=settings, prefix="a")
        second = yield Acquire4D(settings=settings, prefix="b")
        return first, second

    first, second = PlanDriver(ctx).drive(plan())
    # Without the caller's measure the scans start where they were commanded: no offset.
    blind = export_joint(store, [first.key, second.key], tmp_path / "blind", name="blind", ht_v=80e3)
    assert json.loads(Path(blind.truth).read_text())["scan_offsets_px_yx"][1] == [0.0, 0.0]

    def landed(key: str) -> np.ndarray:
        frames = store.read_frames(key, slice(0, 16))
        return np.array([twin.frame_truth(f)["scan_position_m"] for f in frames])

    a, b = landed(first.key), landed(second.key)
    measured = [(0.0, 0.0), tuple(b.mean(axis=0) - a.mean(axis=0))]
    report = export_joint(
        store, [first.key, second.key], tmp_path / "export", name="drifting", ht_v=80e3,
        scan_offsets_m=measured,
    )  # fmt: skip
    truth = json.loads(Path(report.truth).read_text())
    dx_a = ptyrad_object_pixel_a(80e3, 2 * 0.1081 / 128)
    expected_x_px = (b[:, 0].mean() - a[:, 0].mean()) * 1e10 / dx_a
    # The drift moved the second scan by a measurable fraction of a pixel (the sample moves +x,
    # so the probe's positions on it move -x).
    assert abs(expected_x_px) > 0.5
    assert truth["scan_offsets_px_yx"][0] == [0.0, 0.0]
    assert truth["scan_offsets_px_yx"][1][1] == pytest.approx(expected_x_px, rel=1e-6)
    with h5py.File(Path(report.folder) / "ptyrad_positions.hdf5", "r") as fh:
        pos = np.asarray(fh["positions_px"][()])
    assert pos[16, 1] - pos[0, 1] == pytest.approx(expected_x_px, rel=1e-5)  # x offset, column 1


def test_a_counted_export_writes_whole_electrons(tmp_path: Path) -> None:
    from autoacem.data.empad_export import read_empad_raw

    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=3,
            supercell=(3, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=21.3e-3,
            smatrix_interpolation=2,
            camera_length_m=0.27,
            probe_current_a=1e-15,  # about six electrons per millisecond pattern
        )
    )
    bus = EventBus()
    store = DataStore(tmp_path / "store", events=bus)
    ctx = RecipeContext(microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="t")

    def plan():
        return (
            yield Acquire4D(
                settings=FourDSettings(camera="EMPAD", size_px=3, dwell_time_s=1e-3), prefix="cnt"
            )
        )

    result = PlanDriver(ctx).drive(plan())
    adu = export_series(store, result.key, tmp_path / "adu", name="adu", ht_v=80e3)
    counted = export_series(
        store, result.key, tmp_path / "cnt", name="cnt", ht_v=80e3, count_electrons=True
    )
    raw_adu = np.asarray(read_empad_raw(Path(adu.raw), (3, 3))[..., :EMPAD_NPIX, :], dtype=np.float64)
    raw_cnt = np.asarray(read_empad_raw(Path(counted.raw), (3, 3))[..., :EMPAD_NPIX, :], dtype=np.float64)
    # Whole electrons, a handful per pattern, and no pedestal: the ADU raw carries
    # thousands of ADU of clipped readout noise per pattern that the counted one does not.
    assert np.array_equal(raw_cnt, np.rint(raw_cnt)) and raw_cnt.min() >= 0
    assert 0 < raw_cnt.sum(axis=(-2, -1)).mean() < 30
    assert raw_adu.sum(axis=(-2, -1)).mean() > 10_000
    assert json.loads(Path(counted.truth).read_text())["counted_electrons"] is True
    assert json.loads(Path(adu.truth).read_text())["counted_electrons"] is False


def test_ptyrads_save_interval_always_lands_on_the_last_iteration() -> None:
    """A model file exists only at multiples of SAVE_ITERS: the interval must divide niter."""
    from autoacem.data.empad_export import save_interval

    assert save_interval(600) == 50 and save_interval(30) == 30 and save_interval(120) == 40
    assert save_interval(7) == 7 and save_interval(1) == 1 and save_interval(49) == 49
    assert save_interval(100, target=30) == 25

