"""The park against the frame, the stage map and the registration: pinned to recorded runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zonewalk.geometry import (
    frame_offset_nm,
    has_structure,
    park_at,
    register,
    stage_map_from,
    stage_move_um,
)
from zonewalk.kikuchi import blur

DATA = Path(__file__).parent / "data"
FULL_NM_PER_PX = 5560.0 / 1024


def test_a_park_and_a_frame_offset_are_opposite_in_y() -> None:
    assert frame_offset_nm((0.5, 0.25), 1000.0) == pytest.approx([0.0, 250.0])
    assert frame_offset_nm((0.75, 0.5), 1000.0) == pytest.approx([250.0, 0.0])
    assert park_at(frame_offset_nm((0.31, 0.69), 5560.0), 5560.0) == pytest.approx([0.31, 0.69])


def test_the_vacuum_edge_shows_the_y_flip(records) -> None:
    """Walking the probe down, the camera sees vacuum from park y 0.375 on: a plain bright disc, with its
    contrast steady at 0.207. The frame's vacuum ends at row fraction 0.641, and 1 - 0.641 is 0.359."""
    cal = records["parkcal"]
    edge = cal["frame_edge"]["y_at_x"][1]
    down = [r for r in cal["rows"] if r["axis"] == "y"]
    plain = [r["t"] for r in down if r["bright"] > 115.0 and abs(r["contrast"] - 0.2065) < 0.002]
    first = min(plain)
    assert first == pytest.approx(1.0 - edge, abs=0.02)
    assert abs(first - edge) > 0.2  # read without the flip, it is a quarter of the field wrong


def test_the_stage_map_comes_from_the_test_moves(records) -> None:
    moves = [
        (row["label"][6], [np.array(s) for s in row["stage_um"]], [np.array(s) for s in row["shift_nm"]])
        for row in records["stage_map"]["rows"]
    ]
    assert stage_map_from(moves) == pytest.approx(np.array(records["stage_map"]["map"]), abs=1e-6)


def test_the_shipped_stage_map_is_that_map(records, shipped) -> None:
    assert np.array(shipped.centre.stage_map) == pytest.approx(
        np.array(records["stage_map"]["map"]), abs=1e-12
    )


def test_the_map_gives_the_moves_the_runs_sent(records, shipped) -> None:
    trace = records["centre"]
    stage_map = np.array(shipped.centre.stage_map)
    assert stage_move_um(trace["start_nm"], stage_map) == pytest.approx(
        trace["printed"][0]["stage_um"], abs=0.002
    )
    for run in trace["other_runs"]:
        assert stage_move_um(run["start_nm"], stage_map) == pytest.approx(run["stage_um"], abs=0.002)
    second = stage_move_um(trace["printed"][0]["off_nm"], stage_map)
    assert second == pytest.approx(trace["printed"][1]["stage_um"], abs=0.003)


def test_registering_real_frames_reads_what_the_run_printed(records) -> None:
    """Binned by 4 for the repository. Offline, the full frames read these to the nanometre."""
    trace = records["centre"]
    with np.load(DATA / "haadf_centre_174701_bin4.npz") as stored:
        ref, one, two = stored["ref"].astype(float), stored["one"].astype(float), stored["two"].astype(float)
    nm_per_px = 4.0 * FULL_NM_PER_PX
    for image, printed in ((one, trace["printed"][0]), (two, trace["printed"][1])):
        dx, dy, quality = register(ref, image)
        off = np.array(trace["start_nm"]) + np.array([dx, dy]) * nm_per_px
        assert off == pytest.approx(printed["off_nm"], abs=8.0)
        assert quality > 8.0


def test_a_real_frame_has_structure_and_noise_does_not() -> None:
    with np.load(DATA / "haadf_centre_174701_bin4.npz") as stored:
        ref = stored["ref"].astype(float)
    assert has_structure(ref)
    assert not has_structure(np.random.default_rng(1).normal(0.0, 1.0, ref.shape))


def test_registration_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(3)
    base = blur(rng.normal(0.0, 1.0, (384, 384)), 3.0)
    a = base[50:306, 50:306]
    b = base[50 - 13 : 306 - 13, 50 + 21 : 306 + 21]  # features 21 px left, 13 px down
    dx, dy, quality = register(a, b)
    assert (dx, dy) == pytest.approx((-21.0, 13.0), abs=0.5)
    assert quality > 8.0
