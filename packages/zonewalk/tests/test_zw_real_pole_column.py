"""The pole reader against a second set of recorded looks.

They hold what the first set does not: a star behind a net of HOLZ lines, and a camera that
clips low counts to nothing, so that a short look reads as nothing like a thinned long one. Their by-eye notes are in
``data/flucam_looks_2026-11-06.json``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zonewalk.pole import read_look

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="module")
def looks():
    with np.load(DATA / "flucam_looks_2026-11-06.npz") as data:
        return {k: data[k] for k in data.files}


def test_a_star_behind_a_net_of_holz_lines_is_read_by_a_wider_mask(looks) -> None:
    reading = read_look(looks["look_204405"])
    assert reading.found, reading.why
    # The look is binned by 2: its pixels are twice the frame's. By eye the star is about (+242, -403) frame px.
    x, y = reading.pole_px[0] * 2, reading.pole_px[1] * 2
    assert abs(x - 242) < 15 and abs(y + 403) < 15
    assert reading.bands >= 3
    assert reading.inner_radii > 1.4


def test_the_narrow_mask_alone_misses_that_star(looks) -> None:
    assert not read_look(looks["look_204405"], inner=1.4).found


def test_vacuum_reads_no_pole_at_any_mask(looks) -> None:
    reading = read_look(looks["look_204435"])
    assert not reading.found and "no pole" in reading.why


@pytest.mark.parametrize("run", ["look_204041", "look_204209"])
def test_a_look_whose_median_is_zero_is_too_dim_to_read(looks, run: str) -> None:
    """look_204041 is vacuum at 0.25 s. Read without the check on its median it gives a false pole, 6.66 deg off with four bands."""
    assert float(np.median(looks[run])) == 0.0
    reading = read_look(looks[run])
    assert not reading.found and "too dim" in reading.why


def test_a_near_zone_look_is_read_by_the_narrow_mask() -> None:
    with np.load(DATA / "flucam_looks_2026-11-05.npz") as data:
        reading = read_look(data["205058_raw_a69bm64_p0707"])
    assert reading.found and reading.inner_radii == 1.4
    assert abs(reading.pole_px[0] * 2 + 24) < 6 and abs(reading.pole_px[1] * 2 - 30) < 6
