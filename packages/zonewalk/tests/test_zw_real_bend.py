"""The bend map and the walk's arithmetic, on recorded readings of a bent lamella."""

from __future__ import annotations

import numpy as np
import pytest

from zonewalk.zone import (
    Cell,
    best_cell,
    broyden,
    choose_target,
    fit_bend,
    has_fresh_square,
    neighbours,
    newton_step,
    patch,
)


def _path(records) -> tuple[np.ndarray, np.ndarray, float]:
    walk = records["walk"]
    field = walk["fov_nm"]
    start = np.array(walk["start_park"])
    positions = np.array([(np.array(r["park"]) - start) * field for r in walk["path"]])
    return positions, np.array([r["pole_mrad"] for r in walk["path"]]), field


def test_nine_readings_give_the_gradients_on_the_record(records) -> None:
    positions, poles, _ = _path(records)
    fit = fit_bend(positions, poles)
    assert fit.n == 9
    assert fit.gradients_deg_per_um == pytest.approx((4.05, 2.17), abs=0.05)
    assert fit.rms_mrad == pytest.approx(5.1, abs=0.05)
    assert fit.zero_nm == pytest.approx((-717.0, -569.0), abs=1.0)


def test_the_on_zone_spot_is_the_bend_centre(records) -> None:
    """The map's extrapolated zero lies 100 to 150 nm from the patch the symmetry scans found."""
    positions, poles, field = _path(records)
    zero = np.array(fit_bend(positions, poles).zero_nm)
    start = np.array(records["walk"]["start_park"])
    for name in ("symscan_172830", "symscan_173035"):
        scan = records["scans"][name]
        best = max(scan["cells"], key=lambda c: c["s90"])
        patch_at = (np.array(scan["centre"]) - start) * field + (best["dx_nm"], best["dy_nm"])
        assert 100.0 < np.hypot(*(patch_at - zero)) < 155.0, name


def test_the_park_test_is_steeper_than_the_fit_so_the_map_is_not_linear(records) -> None:
    """278 nm of probe motion: these readings give 6.2 and 9.8 deg/um."""
    tests = records["park_test"]
    base = np.array(tests["172233_parktest2_0.504_0.503"]["pole_mrad"])
    along_x = np.array(tests["172228_parktest1_0.454_0.503"]["pole_mrad"]) - base
    along_y = np.array(tests["172237_parktest3_0.504_0.553"]["pole_mrad"]) - base
    distance = 0.05 * records["walk"]["fov_nm"]
    assert distance == pytest.approx(278.0, abs=1.0)
    per_um = np.degrees([np.hypot(*along_x), np.hypot(*along_y)]) / distance
    assert per_um == pytest.approx([9.8, 6.2], abs=0.2)
    positions, poles, _ = _path(records)
    assert max(fit_bend(positions, poles).gradients_deg_per_um) < per_um.min()


def test_three_readings_in_a_line_give_no_map() -> None:
    line = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    assert fit_bend(line, np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])) is None
    assert fit_bend(line[:2], np.zeros((2, 2))) is None


def test_the_walks_steps_are_the_ones_it_took(records) -> None:
    """The same readings in, the same Newton and Broyden steps out, to the printed nanometre."""
    walk = records["walk"]
    positions, poles, _ = _path(records)
    settings = walk["settings"]
    slopes = np.column_stack(
        [
            (np.array(walk["hunt_dx_mrad"]) - poles[0]) / settings["step_nm"],
            (np.array(walk["hunt_dy_mrad"]) - poles[0]) / settings["step_nm"],
        ]
    )
    printed = walk["printed_slopes_mrad_per_nm"]
    assert slopes[:, 0] == pytest.approx(printed["x"], abs=1e-4)
    assert slopes[:, 1] == pytest.approx(printed["y"], abs=1e-4)
    for k, step_printed in enumerate(walk["printed_steps_nm"]):
        step = newton_step(slopes, poles[k], settings["fraction"], settings["max_step_nm"])
        assert step == pytest.approx(step_printed, abs=1.0), k
        assert positions[k + 1] - positions[k] == pytest.approx(step, abs=0.01), k
        slopes = broyden(slopes, step, poles[k + 1] - poles[k])


# -- the scan --------------------------------------------------------------------------------------


def _cells(records, name: str) -> tuple[dict[tuple[int, int], Cell], float]:
    scan = records["scans"][name]
    xs = sorted({c["dx_nm"] for c in scan["cells"]})
    step = xs[1] - xs[0]
    cells = {}
    for c in scan["cells"]:
        i, j = round(c["dx_nm"] / step), round(c["dy_nm"] / step)
        cells[(i, j)] = Cell(i, j, c["s90"], c["s180"])
    return cells, step


def test_the_40_nm_scan_finds_a_fresh_place_in_the_patch(records) -> None:
    cells, step = _cells(records, "symscan_173035")
    assert best_cell(cells).s90 == pytest.approx(0.78, abs=0.01)
    on_zone = patch(cells, 0.7)
    assert len(on_zone) >= 15  # most of a 200 nm grid: the patch is at least about 120 nm across
    looks = [np.array([c.i, c.j]) * step for c in cells.values()]
    target = choose_target(cells, origin_nm=np.zeros(2), step_nm=step, s90_min=0.7, looks_nm=looks)
    assert target.how == "the middle of four on-zone looks"
    assert target.mean_s90 >= 0.7
    assert target.nearest_look_nm == pytest.approx(step / np.sqrt(2.0), abs=1e-6)


def test_a_scan_that_never_reaches_the_threshold_has_no_target(records) -> None:
    """The best read 0.66 here, and the next scan, 40 nm over, read 0.75."""
    cells, step = _cells(records, "symscan_174910")
    assert best_cell(cells).s90 == pytest.approx(0.66, abs=0.01)
    assert patch(cells, 0.7) == []
    assert not has_fresh_square(cells, 0.7)
    looks = [np.zeros(2)]
    assert choose_target(cells, origin_nm=np.zeros(2), step_nm=step, s90_min=0.7, looks_nm=looks) is None


def test_the_short_scan_on_a_real_grid_stops_as_soon_as_it_has_a_fresh_square(records) -> None:
    """The hill climb the walk uses, reading a real 5 x 5 grid at 40 nm: 8 looks, not the 24 it took."""
    recorded, _ = _cells(records, "symscan_173035")
    cells = {(0, 0): recorded[(0, 0)]}
    centre = (0, 0)
    looks = 0
    for _ in range(3):
        for key in neighbours(*centre):
            if key not in cells and key in recorded:
                cells[key] = recorded[key]
                looks += 1
        if has_fresh_square(cells, 0.7):
            break
        best = best_cell(cells)
        if (best.i, best.j) == centre:
            break
        centre = (best.i, best.j)
    assert looks == 8
    assert has_fresh_square(cells, 0.7)


def test_with_one_look_on_the_zone_the_target_says_it_is_burnt() -> None:
    cells = {(0, 0): Cell(0, 0, 0.8), (1, 0): Cell(1, 0, 0.3), (0, 1): Cell(0, 1, 0.2)}
    target = choose_target(
        cells, origin_nm=np.array([10.0, 20.0]), step_nm=50.0, s90_min=0.7,
        looks_nm=[np.array([10.0, 20.0])],
    )
    assert "burn" in target.how
    assert target.nearest_look_nm == 0.0
    assert (target.x_nm, target.y_nm) == (10.0, 20.0)


def test_two_neighbours_on_the_zone_give_their_middle() -> None:
    cells = {(0, 0): Cell(0, 0, 0.8), (1, 0): Cell(1, 0, 0.75), (0, 1): Cell(0, 1, 0.2)}
    target = choose_target(
        cells, origin_nm=np.zeros(2), step_nm=50.0, s90_min=0.7,
        looks_nm=[np.zeros(2), np.array([50.0, 0.0])],
    )
    assert (target.x_nm, target.y_nm) == (25.0, 0.0)
    assert target.nearest_look_nm == pytest.approx(25.0)
