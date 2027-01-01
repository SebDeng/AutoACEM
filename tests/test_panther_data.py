"""Stored Panther segments: rebuilt on the instrument PC or carried away and rebuilt there.

The segments are the record (DESIGN §3.22): a run stores them, and its dark
frames name them, before it reduces anything; ``data.panther`` makes the
reduction again from the store — through the console's verb or ``autoacem
idpc`` — and exports one self-contained ``.npz``.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.cli import main
from autoacem.config import TwinBackendConfig
from autoacem.data.panther import (
    ReductionParams,
    export_npz,
    find_dark,
    rebuild_idpc,
    segment_keys,
)
from autoacem.events import EventBus
from autoacem.instrument.types import Frame
from autoacem.qtui.verbs import data_kind, verbs_for
from autoacem.recipes import Engine, Idpc
from autoacem.session import Session


def _wave_twin() -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(3, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=30e-3,
            smatrix_interpolation=2,
            smatrix_cache_dir=None,
        )
    )
    twin.set_field_of_view(3e-9)
    twin.set_defocus(0.0)
    return twin


@pytest.fixture()
def stored(tmp_path: Path):
    """One idpc run on the wave twin, in a scratch store."""
    session = Session.scratch(tmp_path / "outputs")
    engine = Engine(_wave_twin(), session.datastore, EventBus())
    result = engine.run(Idpc(), {"size_px": 64, "dwell_time_s": 4e-6, "dark_size_px": 32})
    yield session, result
    session.close()


def test_the_dark_frames_name_their_segments_and_the_images_name_both(stored) -> None:
    session, result = stored
    store = session.datastore
    segments, dark = result.summary["segments_key"], result.summary["dark_key"]
    assert all(f.metadata.extra["segments_key"] == segments for f in store.read_frames(dark))
    image = store.read_frames(result.summary["idpc_key"], 0)[0]
    assert (image.metadata.extra["segments_key"], image.metadata.extra["dark_key"]) == (
        segments,
        dark,
    )
    assert image.metadata.extra["rebuilt"] is False
    assert find_dark(store, segments) == (dark, "recorded")
    assert segment_keys(store) == [segments]


def test_a_rebuild_is_the_run_again_and_another_ring_is_one_call(stored) -> None:
    session, result = stored
    store = session.datastore
    again = rebuild_idpc(store, result.summary["segments_key"])
    assert again.dark_match == "recorded" and again.key is not None
    original = store.read_frames(result.summary["idpc_key"], 0)[0].data
    rebuilt = store.read_frames(again.key, 0)[0].data
    assert np.allclose(rebuilt, original)
    assert store.read_frames(again.key, 0)[0].metadata.extra["rebuilt"] is True
    every = rebuild_idpc(store, result.summary["segments_key"], ReductionParams(ring="All"))
    assert every.key is not None and every.key.startswith("idpc-all-")
    assert len(every.reduced.rings) == 4
    raw = rebuild_idpc(store, result.summary["segments_key"], dark=None, save=False)
    assert raw.key is None and raw.dark_match == "none" and raw.reduced.dark_levels is None


def test_an_unlinked_dark_is_matched_by_time_and_only_before(tmp_path: Path) -> None:
    """Sets stored before the link existed pair with the dark scan just before them."""
    session = Session.scratch(tmp_path / "outputs")
    store = session.datastore
    twin = _wave_twin()
    names = [n for n in twin.list_stem_segments() if not n.startswith("HAADF")]
    from autoacem.instrument.types import ScanSettings

    twin.blank_beam()
    dark = twin.acquire_stem_frames(ScanSettings(size_px=16, dwell_time_s=1e-6), names)
    twin.unblank_beam()
    lit = twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-6), names)

    def at(frames: list[Frame], shift_s: float) -> list[Frame]:
        return [
            Frame(
                data=f.data,
                metadata=f.metadata.model_copy(
                    update={"acquired_at": f.metadata.acquired_at + timedelta(seconds=shift_s)}
                ),
            )
            for f in frames
        ]

    segments = store.put_frames("panther-segments", at(lit, 0.0))
    store.put_frames("panther-dark", at(dark, 300.0))  # after: never its dark
    assert find_dark(store, segments) == (None, "none")
    near = store.put_frames("panther-dark", at(dark, -3.0))
    assert find_dark(store, segments) == (near, "by time")
    session.close()


def test_the_npz_stands_on_its_own(stored, tmp_path: Path) -> None:
    session, result = stored
    store = session.datastore
    rebuild = rebuild_idpc(store, result.summary["segments_key"], save=False)
    written = export_npz(store, rebuild, tmp_path / "set.npz")
    archive = np.load(written)
    assert archive["segments"].shape == (16, 64, 64) and archive["segments"].dtype == np.uint16
    assert list(archive["segment_names"])[:2] == ["BF-S/Inner1", "BF-S/Inner2"]
    assert archive["dark"].shape == (16, 32, 32)
    assert np.allclose(archive["idpc"], rebuild.reduced.idpc)
    metadata = json.loads(str(archive["metadata"]))
    assert metadata["segments_key"] == result.summary["segments_key"]
    assert len(metadata["segments"]) == 16 and metadata["segments"][0]["pixel_size_m"] > 0
    raw = store.read_frames(result.summary["segments_key"])
    assert np.array_equal(archive["segments"][5], raw[5].data)


def test_the_cli_lists_rebuilds_and_exports(stored, tmp_path: Path, capsys) -> None:
    session, result = stored
    root = str(session.datastore.root)
    assert main(["idpc", root, "--list"]) == 0
    assert result.summary["segments_key"] in capsys.readouterr().out
    out = tmp_path / "carried.npz"
    assert main(["idpc", root, "--ring", "All", "--export", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "dark: panther-dark-" in printed and "(recorded)" in printed
    assert "stored: idpc-all-" in printed and out.exists()
    assert main(["idpc", root, "no-such-key"]) == 1


def test_the_console_offers_both_verbs_on_segments_only() -> None:
    assert data_kind({}, "panther-segments-20260927T000000-abcdef") == "panther"
    assert data_kind({}, "idpc-bf-s-20260927T000000-abcdef") == "frame"
    names = [v.name for v in verbs_for("panther", compute=False, in_window=False)]
    assert names == ["open", "idpc", "export_npz"]
    assert "idpc" not in [v.name for v in verbs_for("frame", compute=False, in_window=True)]


def test_the_dialog_reads_the_shared_parameters(qtbot) -> None:
    from autoacem.qtui.idpc_dialog import RebuildIdpcDialog

    dialog = RebuildIdpcDialog("panther-segments-x")
    qtbot.addWidget(dialog)
    assert dialog.params() == ReductionParams()
