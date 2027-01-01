"""The pure parts: registration, the map and its rotation, the legs a move is made of, the picture."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stemnav.geometry import (
    blur,
    fit_map,
    offset_to_pixel,
    pixel_to_offset_nm,
    register,
    rotation,
    stage_move_um,
    structure,
)
from stemnav.plans import capped, legs_for
from stemnav.png import read_png, to_grey, write_png
from stemnav.stagemap import MapRules, StageMap, judge, shape_problems

#: The shipped map at scan rotation 0 (turned from -20 deg).
M0 = np.array([[-0.8441, 0.2835], [-0.2818, -0.9129]])


def _texture(n: int = 512, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return blur(rng.normal(0.0, 1.0, (n, n)), 2.0) + 0.5 * blur(rng.normal(0.0, 1.0, (n, n)), 8.0)


def test_registration_recovers_a_known_shift_in_the_packages_axes() -> None:
    base = _texture()
    a = base[100:356, 100:356]
    b = base[100 - 13 : 356 - 13, 100 + 21 : 356 + 21]  # the features moved 21 px left and 13 px down
    reg = register(a, b)
    assert (reg.dx_px, reg.dy_px) == pytest.approx((-21.0, 13.0), abs=0.3)
    assert reg.quality > 8.0 and reg.ambiguity < 0.5


def test_a_shift_past_half_the_field_is_not_read_as_its_wrap_around() -> None:
    """3 um at a 5.56 um field moves the features about half of it: the padding reads it."""
    base = _texture(800)
    a = base[200:456, 200:456]
    b = base[200:456, 200 - 140 : 456 - 140]  # 140 of 256 px to the right
    reg = register(a, b)
    assert reg.dx_px == pytest.approx(140.0, abs=0.5)
    assert reg.dy_px == pytest.approx(0.0, abs=0.5)


def test_a_lattice_registers_two_ways_and_says_so() -> None:
    n = 256
    y, x = np.mgrid[0:n, 0:n]
    period = 23.0
    lattice = np.cos(2 * np.pi * x / period) + np.cos(2 * np.pi * y / period)
    rng = np.random.default_rng(1)
    a = lattice + 0.05 * rng.normal(size=(n, n))
    b = np.roll(lattice, (5, 7), axis=(0, 1)) + 0.05 * rng.normal(size=(n, n))
    assert register(a, b).ambiguity > 0.75


def test_noise_has_no_structure_and_a_specimen_has() -> None:
    rng = np.random.default_rng(2)
    assert structure(rng.normal(size=(256, 256))) < 0.3
    edge = (np.arange(256)[None, :] > 128) * np.ones((256, 1))  # an edge, as a lamella's
    assert structure(_texture(256) + edge) > 0.3


def test_pixels_and_offsets_turn_into_each_other_about_the_scan_centre() -> None:
    shape, nm = (1024, 1024), 5.43
    assert pixel_to_offset_nm(511.5, 511.5, shape, nm) == pytest.approx([0.0, 0.0])
    assert pixel_to_offset_nm(611.5, 411.5, shape, nm) == pytest.approx([543.0, -543.0])
    back = offset_to_pixel(pixel_to_offset_nm(800.0, 300.0, shape, nm), shape, nm)
    assert back == pytest.approx([800.0, 300.0])


def test_the_stage_move_brings_the_point_to_the_centre() -> None:
    offset = np.array([1200.0, -800.0])
    move = stage_move_um(offset, M0)
    assert offset + M0 @ move * 1e3 == pytest.approx([0.0, 0.0], abs=1e-9)


def test_a_map_is_fitted_from_moves_and_needs_two_directions() -> None:
    moves = np.array([[1.0, 0.0], [0.0, 1.5], [-0.6, 1.1]])
    shifts = (M0 @ moves.T).T * 1e3
    matrix, rms = fit_map(moves, shifts)
    assert matrix == pytest.approx(M0, abs=1e-9) and rms < 1e-6
    with pytest.raises(ValueError, match="two independent"):
        fit_map(np.array([[1.0, 0.0], [2.0, 0.0]]), shifts[:2])


def test_a_map_turns_with_the_scan_rotation_in_the_measured_sense() -> None:
    """From -20 to 0 deg the content turned +20 deg, x toward y (test_stemnav_real)."""
    at_minus_20 = rotation(math.radians(-20.0)) @ M0
    stored = StageMap(
        matrix=tuple(map(tuple, at_minus_20)), scan_rotation_rad=math.radians(-20.0), field_nm=5560.0,
        convention="autoacem", measured_at="", source="",
    )
    assert stored.at(0.0, sense=1) == pytest.approx(M0, abs=1e-12)
    assert not np.allclose(stored.at(0.0, sense=-1), M0, atol=0.1)
    # A positive turn takes x toward y: on the picture, clockwise.
    assert rotation(math.radians(90.0)) @ np.array([1.0, 0.0]) == pytest.approx([0.0, 1.0], abs=1e-12)


def _map(matrix: np.ndarray, *, rotation_deg: float = 0.0, field_nm: float = 5560.0,
         convention: str = "autoacem") -> StageMap:
    return StageMap(
        matrix=tuple(map(tuple, matrix)), scan_rotation_rad=math.radians(rotation_deg), field_nm=field_nm,
        convention=convention, measured_at="2026-11-05", source="test", tilt_deg=(1.0, 0.0),
    )


def test_a_map_is_judged_against_the_scan_now() -> None:
    rules = MapRules()
    same = judge(_map(M0), rules, scan_rotation_rad=0.0, field_nm=5560.0, tilt_deg=(1.0, 0.0))
    assert same.ok and same.rotated_by_deg == 0.0 and same.matrix == pytest.approx(M0)
    turned = judge(_map(M0), rules, scan_rotation_rad=math.radians(30.0), field_nm=5560.0, tilt_deg=None)
    assert turned.ok and turned.rotated_by_deg == pytest.approx(30.0)
    assert turned.matrix == pytest.approx(rotation(math.radians(30.0)) @ M0)
    refused = judge(_map(M0), MapRules(rotate=False), scan_rotation_rad=math.radians(30.0),
                    field_nm=5560.0, tilt_deg=None)
    assert not refused.ok and "calibrate at this rotation" in refused.reasons[0]
    unread = judge(_map(M0), rules, scan_rotation_rad=None, field_nm=5560.0, tilt_deg=None)
    assert not unread.ok


def test_a_mirrored_or_misscaled_map_is_refused_whoever_measured_it() -> None:
    rules = MapRules()
    mirrored = M0 * np.array([1.0, -1.0])  # the y column flipped: frames read the other way up
    assert any("mirror" in p for p in shape_problems(mirrored, rules))
    assert any("outside" in p for p in shape_problems(M0 * 2.0, rules))
    skewed = np.array([[-0.9, -0.8], [0.0, -0.5]])
    assert any("square" in p for p in shape_problems(skewed, rules))
    # The wrong sign is a rotation by 180 deg, not a mirror: only a move can show it.
    assert shape_problems(-M0, rules) == []


def test_a_map_from_another_convention_or_too_far_a_field_is_refused() -> None:
    rules = MapRules()
    other = judge(_map(M0, convention="autoscript-raw"), rules, scan_rotation_rad=0.0, field_nm=5560.0,
                  tilt_deg=None)
    assert not other.ok and "frames" in other.reasons[0]
    far = judge(_map(M0, field_nm=5560.0), rules, scan_rotation_rad=0.0, field_nm=1000.0, tilt_deg=None)
    assert not far.ok and "times apart" in far.reasons[0]


def test_every_axis_that_moves_ends_upward_and_no_leg_is_short() -> None:
    for d in (2.0, 0.05, -0.05, 0.9, 1.1, -3.0, 1.0):
        legs = legs_for(d, 0.0, 1.0, 0.3)
        assert sum(leg[0] for leg in legs) == pytest.approx(d)
        assert legs[-1][0] > 0.0
        assert all(abs(leg[0]) >= 0.3 for leg in legs)
        assert all(leg[1] == 0.0 for leg in legs)  # an axis that does not move is not touched
    assert legs_for(0.4, -0.2, 0.0, 0.3) == [(0.4, -0.2)]
    assert legs_for(0.0, 0.0, 1.0, 0.3) == []


def test_a_long_move_is_shortened_along_its_direction_to_the_cap() -> None:
    move, shortened = capped(np.array([-6.0, 3.0]), 5.0, 1.0, 0.3)
    assert shortened
    assert move[1] / move[0] == pytest.approx(-0.5)
    assert all(max(abs(a), abs(b)) <= 5.0 + 1e-9 for a, b in legs_for(*move, 1.0, 0.3))
    same, shortened = capped(np.array([1.0, -2.0]), 5.0, 1.0, 0.3)
    assert not shortened and same == pytest.approx([1.0, -2.0])


def test_the_picture_is_the_frame_pixel_for_pixel(tmp_path: Path) -> None:
    frame = (_texture(64) * 1000 + 20000).astype(np.uint16)
    frame[3, 50] = 65535
    path = write_png(tmp_path / "f.png", to_grey(frame))
    grey = read_png(path)
    assert grey.shape == frame.shape
    assert (grey == to_grey(frame)).all()
    assert grey[3, 50] == 255  # row 3, column 50: (u, v) = (50, 3)
