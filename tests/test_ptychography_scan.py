"""The ptychography recipe: a declared column, a streamed 4D set, an export, and two refusals."""

from __future__ import annotations

import os
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode
from autoacem.plans import Export4D
from autoacem.plans import driver as driver_module
from autoacem.recipes import RECIPES
from autoacem.recipes.engine import Engine
from autoacem.recipes.ptychography_scan import PtychographyScan


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, Engine]:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(3, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=21.3e-3,
            smatrix_interpolation=2,
            camera_length_m=0.14,
        )
    )
    bus = EventBus()
    store = DataStore(tmp_path / "store", events=bus)
    return twin, store, Engine(twin, store, bus)


def test_declarations_defaults_and_registry() -> None:
    assert RECIPES["ptychography_scan"] is PtychographyScan
    assert PtychographyScan.optical_mode is OpticalMode.STEM
    assert PtychographyScan.category == "acquire"
    p = PtychographyScan.Params()
    assert (p.camera, p.size_px, p.dwell_time_s, p.export) == ("EMPAD", 64, 1e-3, "none")
    assert p.camera_length_m is None and p.defocus_m is None and p.probe_current_a is None
    assert p.ht_v == 80e3 and p.mirror is True and p.probe_modes == 10 and p.niter == 600
    settings = PtychographyScan.Params(size_px=4, dwell_time_s=2e-3).fourd_settings()
    assert (settings.camera, settings.size_px, settings.dwell_time_s) == ("EMPAD", 4, 2e-3)
    with pytest.raises(ValueError):
        PtychographyScan.Params(export="tiff")


def test_the_scan_streams_at_the_declared_column_and_restores_it(tmp_path: Path) -> None:
    twin, _store, engine = _stack(tmp_path)
    before = (twin.get_camera_length(), twin.get_defocus())
    result = engine.run(
        PtychographyScan(),
        {
            "size_px": 4,
            "dwell_time_s": 1e-3,
            "camera_length_m": 0.27,
            "defocus_m": -7.5e-9,
            "probe_current_a": 39.7e-12,
        },
    )
    assert result.succeeded, result.summary
    summary = result.summary
    assert summary["scan_shape"] == [4, 4] and summary["positions"] == 16 and summary["complete"]
    assert summary["camera_length_m"] == 0.27 and summary["defocus_m"] == -7.5e-9
    assert summary["declared"] == {"ht_v": 80e3, "probe_current_a": 39.7e-12}
    key = summary["key"]
    assert key.startswith("ptycho-") and result.data_keys == [key]
    # The column is back where it was: the scope put the two axes back.
    assert (twin.get_camera_length(), twin.get_defocus()) == pytest.approx(before)
    # The set is on disk under the key with the stream's record in its attributes.
    frames = DataStore(tmp_path / "store").get_frames(key)
    assert len(frames) == 16 and frames[0].data.shape == (128, 128)
    attrs = DataStore(tmp_path / "store").file_attrs(key)
    assert attrs["scan_shape"] == "4x4" and attrs["camera"] == "EMPAD"
    assert float(attrs["camera_length_m"]) == pytest.approx(0.27)
    assert "dose_e_per_a2" in attrs or "electrons_per_pattern" in attrs


def test_the_export_writes_the_empad_layout_beside_the_run(tmp_path: Path) -> None:
    _twin, _store, engine = _stack(tmp_path)
    result = engine.run(
        PtychographyScan(),
        {
            "size_px": 4,
            "camera_length_m": 0.27,
            "export": "empad-raw",
            "export_dir": tmp_path / "export",
            "export_name": "twin_smoke",
        },
    )
    assert result.succeeded, result.summary
    report = result.summary["export"]
    assert report["patterns"] == 16 and tuple(report["scan_shape"]) == (4, 4) and report["mirror"]
    raw = Path(report["raw"])
    assert raw.name == "scan_x4_y4.raw" and raw.stat().st_size == 16 * 130 * 128 * 4
    assert Path(report["params"]).read_text().count("probe_kv: 80.0") == 1
    assert Path(report["truth"]).is_file() and Path(report["xml"]).is_file()
    # An export without a folder is refused at the parameters, before any writing.
    with pytest.raises(ValueError, match="export_dir"):
        PtychographyScan.Params(size_px=4, export="empad-raw")


def test_a_set_the_disk_cannot_hold_is_refused_before_the_first_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    twin, _store, engine = _stack(tmp_path)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(driver_module.shutil, "disk_usage", lambda path: usage(10, 9, 1))
    clock = twin.twin_time_s
    with pytest.raises(RecipeError, match="refused before the first probe position"):
        engine.run(PtychographyScan(), {"size_px": 8, "camera_length_m": 0.27})
    # Nothing was swept and nothing was written: the lazy stream was closed
    # before its first row, and the series was never opened. The clock moved by
    # the restore's stage command alone, a move to where it already was (0.83 s,
    # DESIGN §3.43).
    assert twin.twin_time_s - clock == pytest.approx(0.83)
    acquisitions = tmp_path / "store" / "acquisitions"
    assert not acquisitions.exists() or not any(acquisitions.glob("ptycho-*"))


def test_export4d_audits_without_arrays_and_names_its_folder(tmp_path: Path) -> None:
    msg = Export4D(key="ptycho-1", folder=tmp_path, name="set", ht_v=80e3)
    audit = msg.audit()
    assert audit == {
        "kind": "Export4D",
        "key": "ptycho-1",
        "folder": str(tmp_path),
        "name": "set",
        "mirror": True,
    }
    assert os.fspath(msg.folder) == str(tmp_path)
    assert np.isfinite(msg.ht_v)


def test_the_params_form_renders_the_recipe(qtbot) -> None:
    """The console builds its form from the schema, so every field type here must render."""
    from autoacem.qtui.forms import ParamsForm

    form = ParamsForm(PtychographyScan.Params.model_json_schema())
    qtbot.addWidget(form)
    values = form.values()
    assert values["camera"] == "EMPAD" and values["size_px"] == 64
    assert values["export"] == "none"
