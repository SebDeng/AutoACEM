"""The arithmetic, and the ledger that holds it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from zonewalk.dose import DoseBook, electrons, over_field, over_spot


def test_a_look_over_100_nm() -> None:
    """(100 nm)^2 is 10^6 A^2, not 10^8: an easy slip by a factor of 100."""
    assert electrons(74.0, 1.0) == pytest.approx(4.62e8, rel=0.01)
    assert over_field(74.0, 1.0, 100.0) == pytest.approx(462.0, rel=0.01)
    assert over_field(74.0, 1.0, 100.0) > 50.0 * 5.0
    assert over_field(5.0, 1.0, 100.0) == pytest.approx(31.0, rel=0.02)


def test_a_defocused_probe_and_a_frame() -> None:
    # A probe defocused to a 30 nm disc: ~6 500 e/A^2.
    assert over_spot(74.0, 1.0, 30.0) == pytest.approx(6500.0, rel=0.02)
    # A registration frame over the 5.56 um field: ~0.15 e/A^2.
    assert over_field(74.0, 1024**2 * 1e-6, 5560.0) == pytest.approx(0.157, rel=0.02)


def test_a_parked_look_spends_its_spot() -> None:
    assert over_spot(74.0, 4.0, 2.0) == pytest.approx(5.88e6, rel=0.01)


def _book(path: Path | None = None) -> DoseBook:
    return DoseBook(same_place_nm=25.0, path=path)


def test_looks_add_up_only_at_one_place() -> None:
    book = _book()
    book.add_look((0.0, 0.0), 100.0)
    book.add_look((10.0, 0.0), 100.0)
    book.add_look((200.0, 0.0), 100.0)
    assert book.at((0.0, 0.0)) == 200.0
    assert book.at((200.0, 0.0)) == 100.0
    assert book.at((100.0, 0.0)) == 0.0
    assert book.peak() == 200.0


def test_a_frame_lands_everywhere() -> None:
    book = _book()
    book.add_look((0.0, 0.0), 100.0)
    book.add_frame(0.5)
    assert book.at((0.0, 0.0)) == 100.5
    assert book.at((500.0, 500.0)) == 0.5
    assert book.peak() == 100.5


def test_a_stage_move_carries_the_places_with_the_specimen() -> None:
    book = _book()
    book.add_look((-600.0, 700.0), 100.0)
    book.moved((600.0, -700.0))
    assert book.at((0.0, 0.0)) == 100.0
    assert book.at((-600.0, 700.0)) == 0.0
    assert book.nearest_look_nm((30.0, 40.0)) == pytest.approx(50.0)
    book.add_look((100.0, 0.0), 7.0)
    assert book.at((100.0, 0.0)) == 7.0
    assert book.peak() == 100.0


def test_the_ledger_outlives_a_run(tmp_path: Path) -> None:
    path = tmp_path / "dose.jsonl"
    book = _book(path)
    book.add_look((1.0, 2.0), 100.0, label="a", run="r1")
    book.add_frame(0.5, label="f", run="r1")
    book.moved((10.0, 0.0))
    again = DoseBook.load(path, same_place_nm=25.0)
    assert again.at((11.0, 2.0)) == 100.5
    assert again.field == 0.5
    assert again.shift_nm == pytest.approx([10.0, 0.0])


def test_a_half_written_last_line_is_left_out(tmp_path: Path) -> None:
    path = tmp_path / "dose.jsonl"
    _book(path).add_look((0.0, 0.0), 100.0)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"kind": "look", "x_nm"')
    assert DoseBook.load(path, same_place_nm=25.0).at((0.0, 0.0)) == 100.0


_HERE = {"x_um": 30.0, "y_um": 338.0, "z_um": 0.8, "alpha_deg": -4.0, "beta_deg": -2.0}


def test_when_the_stage_has_moved_the_old_dose_is_elsewhere_and_it_says_so(tmp_path: Path) -> None:
    path = tmp_path / "dose.jsonl"
    book = _book(path)
    assert book.check_place(_HERE, same_stage_um=0.5, same_tilt_deg=0.05) is None
    book.add_look((0.0, 0.0), 100.0)
    near = {**_HERE, "x_um": 30.2}
    assert book.check_place(near, same_stage_um=0.5, same_tilt_deg=0.05) is None
    assert book.at((0.0, 0.0)) == 100.0
    far = {**_HERE, "x_um": 40.0}
    said = book.check_place(far, same_stage_um=0.5, same_tilt_deg=0.05)
    assert "elsewhere" in said
    assert book.at((0.0, 0.0)) == 0.0
    assert book.shift_nm == pytest.approx(np.zeros(2))
    assert DoseBook.load(path, same_place_nm=25.0).at((0.0, 0.0)) == 0.0


def test_a_tilt_is_a_move_too() -> None:
    book = _book()
    book.note_place(_HERE)
    book.add_look((0.0, 0.0), 100.0)
    tilted = {**_HERE, "alpha_deg": -3.0}
    assert "elsewhere" in book.check_place(tilted, same_stage_um=0.5, same_tilt_deg=0.05)
