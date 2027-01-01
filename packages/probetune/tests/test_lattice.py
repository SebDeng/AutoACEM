"""The image rulers, against real frames of SrTiO3 [001] and against known answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from probetune.errors import ProbetuneError
from probetune.lattice import (
    Lattice,
    NoLattice,
    align,
    fft_limit,
    find_lattice,
    fit_response,
    fold_cell,
    harmonic,
    high_order_score,
    lattice_score,
    peaks_at_spacing,
    read_shape,
    refine_lattice,
    shift_px,
    trusted,
    vertex,
)

_DATA = Path(__file__).parent / "data"
_RECORD = json.loads((_DATA / "fine_2026-11-03.json").read_text("utf-8"))
_FRAMES = np.load(_DATA / "fine_2026-11-03.npz")
_PX = _RECORD["px_nm"]


def _gaussian_columns(
    size: int,
    px_nm: float,
    a1: np.ndarray,
    a2: np.ndarray,
    *,
    motif: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 1.0),),
    sigma_nm: float = 0.035,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Columns on a lattice with cell edges a1, a2 (nm), rendered directly. Each carries the same
    current whatever its width, as a probe's does: a narrower column is a taller one."""
    yy, xx = np.mgrid[:size, :size] * px_nm
    cell = np.linalg.inv(np.column_stack([a1, a2]))
    out = np.zeros((size, size))
    for u0, v0, weight in motif:
        u = cell[0, 0] * xx + cell[0, 1] * yy - u0
        v = cell[1, 0] * xx + cell[1, 1] * yy - v0
        du, dv = u - np.round(u), v - np.round(v)
        dx = a1[0] * du + a2[0] * dv
        dy = a1[1] * du + a2[1] * dv
        out += weight * (0.035 / sigma_nm) ** 2 * np.exp(-(dx**2 + dy**2) / (2 * sigma_nm**2))
    if noise:
        out += np.random.default_rng(seed).normal(0.0, noise, out.shape)
    return out


_SQUARE = (np.array([0.385, 0.068]), np.array([-0.068, 0.385]))  # 0.391 nm, turned off the scan axes


# -- real frames, against what was read from them when they were taken -------------------


@pytest.mark.parametrize("name", ["triangle", "after_a2"])
def test_a_real_frame_reads_as_it_did_when_it_was_taken(name: str) -> None:
    frame = _FRAMES[name].astype(float)
    entry = _RECORD["frames"][name]
    c8 = frame.shape[0] // 8
    g = peaks_at_spacing(frame[c8:-c8, c8:-c8], _PX, 0.3905)
    recorded = np.array(entry["g"])
    # A spot and its Friedel mate are equally bright, so which one comes first is floating-point
    # rounding, and differs between platforms. A run keeps whichever it found.
    assert np.abs(g) == pytest.approx(np.abs(recorded), abs=1e-12)
    for m in (1, 2, 3):
        c = harmonic(frame, _PX, m, recorded)
        assert c == pytest.approx(np.array(entry["c"][str(m)]), abs=1e-12)


@pytest.mark.parametrize("run", ["lattice_tune_A2_192623", "lattice_tune_A2_193104"])
def test_a_recorded_scan_fits_the_way_it_did(run: str) -> None:
    r = _RECORD["runs"][run]
    kick = float(np.abs(r["offsets"]).max())
    fit = fit_response(r["offsets"], r["c"], kick=kick, clip=2 * kick)
    assert fit.best == pytest.approx(np.array(r["best_nm"]), abs=1e-9)
    assert fit.drift == pytest.approx(r["drift"], abs=1e-12)
    assert list(fit.effect) == pytest.approx(r["effect"], abs=1e-9)
    # The first pass was written, A2 (-59.5, +53.5) nm; the second stood within drift, and was not.
    assert fit.clear is r["applied"]


def test_the_clip_held_the_written_a2_to_twice_the_kick() -> None:
    r = _RECORD["runs"]["lattice_tune_A2_192623"]
    fit = fit_response(r["offsets"], r["c"], kick=40.0, clip=80.0)
    assert float(np.hypot(*fit.best)) == pytest.approx(80.0, abs=1e-6)


@pytest.mark.parametrize("scan", _RECORD["scans"], ids=[f"{s['axis']}{i}" for i, s in enumerate(_RECORD["scans"])])
def test_a_recorded_stigmator_or_focus_scan_finds_the_same_best(scan: dict) -> None:
    best, how = vertex(np.array(scan["offsets"], float), np.array(scan["scores"], float))
    assert best == pytest.approx(scan["best"], abs=1e-12) and how == scan["how"]


def test_the_lattice_is_found_with_no_spacing_given() -> None:
    frame = _FRAMES["triangle"].astype(float)
    found = find_lattice(frame, _PX)
    assert found.fold == 4
    assert found.spacing_nm == pytest.approx((0.3905, 0.3905), abs=0.012)
    known = find_lattice(frame, _PX, d_nm=0.3905)
    # The same two lines of spots; which is first, and which way each points, is free.
    assert sorted(np.abs(found.g).ravel()) == pytest.approx(sorted(np.abs(known.g).ravel()), abs=0.05)


def test_a_real_triangle_is_uniform_over_the_field_and_a_real_tail_is_not() -> None:
    frame = _FRAMES["triangle"].astype(float)
    shape = read_shape(frame, _PX, find_lattice(frame, _PX, d_nm=0.3905))
    assert shape[3].size > 0.03 and shape[3].coherence > 0.9
    assert shape[1].coherence < 0.9
    assert shape[3].term == "A2" and shape[1].term == "B2" and shape[2].term == "A1"


def test_the_a2_fix_is_there_in_the_real_frames() -> None:
    before = _FRAMES["triangle"].astype(float)
    after = _FRAMES["after_a2"].astype(float)
    lattice = find_lattice(before, _PX, d_nm=0.3905)
    assert read_shape(after, _PX, lattice)[3].size < 0.5 * read_shape(before, _PX, lattice)[3].size


def test_the_real_triangle_depends_on_the_focus_and_a_tuned_probe_does_not() -> None:
    """Why a fine tune reads m = 3 through focus. The same corrector state, 8 nm of objective apart."""
    px = _RECORD["px_nm_wide"]

    def m3(name: str) -> float:
        frame = _FRAMES[name].astype(float)
        return read_shape(frame, px, find_lattice(frame, px, d_nm=0.3905))[3].size

    # A2 uncorrected. One focus reads nearly nothing, the other a clear triangle.
    assert m3("before_plus4") < 0.02
    assert m3("before_minus4") > 0.03
    assert m3("before_minus4") > 3 * m3("before_plus4")
    # A2 corrected: under the floor at both.
    assert m3("after_minus4") < 0.02 and m3("after_plus4") < 0.02


def test_a_lattice_from_another_field_is_refined_to_read_a_real_triangle() -> None:
    """The 11 Mx stack's g on a 3 Mx frame: the calibration differs by about 0.4 %, which smears a
    cell. Refined on that frame it reads what the frame's own lattice reads."""
    wide = _FRAMES["before_minus4"].astype(float)
    px = _RECORD["px_nm_wide"]
    small = _FRAMES["triangle"].astype(float)
    from_stack = find_lattice(small, _PX, d_nm=0.3905)
    own = find_lattice(wide, px, d_nm=0.3905)
    refined = refine_lattice(wide, px, from_stack)
    assert np.abs(refined.g - from_stack.g).max() < 0.08
    assert refined.fold == from_stack.fold
    # The same line of spots, the same way round: the fold is a property of the lattice it came from.
    own_m3 = read_shape(wide, px, own)[3].size
    assert read_shape(wide, px, refined)[3].size == pytest.approx(own_m3, abs=0.006)


def test_one_lattice_per_field_reads_both_real_foci_alike() -> None:
    """The frames of a scan share one lattice, found at the first of them."""
    px = _RECORD["px_nm_wide"]
    minus = _FRAMES["before_minus4"].astype(float)
    plus = _FRAMES["before_plus4"].astype(float)
    shared = find_lattice(minus, px, d_nm=0.3905)
    assert read_shape(plus, px, shared)[3].size < 0.02
    assert read_shape(minus, px, shared)[3].size > 0.03


def test_the_high_order_score_rises_with_a_real_lattice_and_not_with_noise() -> None:
    frame = _FRAMES["triangle"].astype(float)
    noise = np.random.default_rng(1).normal(0.0, 1.0, frame.shape)
    assert high_order_score(frame, _PX) > high_order_score(noise, _PX) + 1.0


# -- it needs no particular crystal ------------------------------------------------------


@pytest.mark.parametrize(
    ("a1", "a2", "d"),
    [
        (np.array([0.385, 0.068]), np.array([-0.068, 0.385]), 0.391),  # STO
        (np.array([0.54, 0.07]), np.array([-0.07, 0.54]), 0.545),  # a longer cubic cell
        (np.array([0.27, 0.05]), np.array([-0.05, 0.27]), 0.275),  # a shorter one
    ],
)
def test_the_score_and_the_lattice_finder_do_not_need_to_know_the_crystal(a1, a2, d) -> None:
    img = _gaussian_columns(384, 0.0195, a1, a2, sigma_nm=0.03, noise=0.02)
    assert high_order_score(img, 0.0195) > 2.0
    found = find_lattice(img, 0.0195)
    assert found.spacing_nm == pytest.approx((d, d), abs=0.015)
    assert found.fold == 4


def test_a_hexagonal_lattice_does_not_trust_its_three_fold() -> None:
    a1 = np.array([0.316, 0.0]) @ _rot(12)
    a2 = np.array([0.158, 0.2737]) @ _rot(12)
    # Two sublattices, as MoS2 [0001] projects: every column has a three-fold neighbourhood.
    img = _gaussian_columns(
        512, 0.0195, a1, a2, motif=((0.0, 0.0, 1.0), (1 / 3, 1 / 3, 0.6)), sigma_nm=0.05
    )
    found = find_lattice(img, 0.0195)
    assert found.fold == 3
    assert not trusted(3, found.fold)
    assert trusted(1, found.fold) and trusted(2, found.fold)
    shape = read_shape(img, 0.0195, found)
    # Round columns read round, in real space, though the bins of this cell are not square.
    assert shape[1].size < 0.02 and shape[2].size < 0.02
    # Whatever m = 3 is here may be the crystal's own, so it is not to be tuned on.
    assert not shape[3].trusted
    assert shape[1].trusted and shape[2].trusted


def _rot(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def test_the_operator_can_say_the_site_has_less_symmetry_than_the_lattice() -> None:
    img = _gaussian_columns(384, 0.0195, *_SQUARE)
    assert find_lattice(img, 0.0195).fold == 4
    assert find_lattice(img, 0.0195, site_fold=2).fold == 2
    assert not trusted(2, 2) and trusted(3, 2)
    assert not any(trusted(m, 1) for m in (1, 2, 3))


def test_a_frame_with_no_lattice_says_so() -> None:
    noise = np.random.default_rng(2).normal(0.0, 1.0, (384, 384))
    with pytest.raises(NoLattice) as caught:
        find_lattice(noise, 0.0195)
    assert isinstance(caught.value, ProbetuneError)


def test_one_direction_of_fringes_is_not_a_lattice() -> None:
    yy, xx = np.mgrid[:384, :384] * 0.0195
    fringes = 1 + np.cos(2 * np.pi * (xx * 2.0 + yy * 1.0))
    with pytest.raises(NoLattice, match="one direction"):
        find_lattice(fringes, 0.0195)


# -- it reads what is there ----------------------------------------------------------------


def test_round_columns_on_a_square_lattice_read_no_shape() -> None:
    img = _gaussian_columns(512, 0.0195, *_SQUARE, noise=0.01)
    lattice = find_lattice(img, 0.0195)
    shape = read_shape(img, 0.0195, lattice)
    for m in (1, 2, 3):
        assert shape[m].size < 0.02, m


def test_the_cell_folds_a_column_to_its_middle() -> None:
    img = _gaussian_columns(512, 0.0195, *_SQUARE)
    cell = fold_cell(img, 0.0195, find_lattice(img, 0.0195).g, 64)
    assert np.unravel_index(int(np.argmax(cell)), cell.shape) == (32, 32)


def test_a_fit_within_the_drift_says_so() -> None:
    offsets = [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (0, 0)]
    # A strong response against small references, then the same response with noisy references.
    clean = [(0.03 + x * 1e-3, 0.02 + y * 1e-3) for x, y in offsets]
    assert fit_response(offsets, clean, kick=30.0, clip=60.0).clear
    noisy = [*clean[:-1], (0.03 + 0.05, 0.02)]
    assert not fit_response(offsets, noisy, kick=30.0, clip=60.0).clear


def test_a_frame_lands_where_it_was_shifted() -> None:
    img = _gaussian_columns(256, 0.0195, *_SQUARE, noise=0.01)
    moved = np.roll(np.roll(img, 3, 0), 5, 1)
    dx, dy, strength = shift_px(img, moved)
    assert (dx, dy) == (5.0, 3.0) and strength > 3
    stacked = align([img, moved, np.roll(img, -2, 1)])
    assert stacked == pytest.approx(img, abs=0.05)


def test_a_blurred_lattice_scores_lower() -> None:
    sharp = _gaussian_columns(384, 0.0195, *_SQUARE, sigma_nm=0.025, noise=0.02)
    soft = _gaussian_columns(384, 0.0195, *_SQUARE, sigma_nm=0.06, noise=0.02)
    assert high_order_score(sharp, 0.0195) > high_order_score(soft, 0.0195) + 0.5
    assert lattice_score(sharp, 0.0195)[1]


def test_the_fft_limit_follows_the_columns_width() -> None:
    sharp = _gaussian_columns(768, 0.0195, *_SQUARE, sigma_nm=0.022, noise=0.03)
    soft = _gaussian_columns(768, 0.0195, *_SQUARE, sigma_nm=0.06, noise=0.03)
    lattice = find_lattice(sharp, 0.0195)
    assert fft_limit(sharp, 0.0195, lattice) < fft_limit(soft, 0.0195, lattice)


def test_a_lattice_knows_its_own_spacing() -> None:
    lattice = Lattice(np.array([[2.0, 0.0], [0.0, 2.5]]), 2)
    assert lattice.spacing_nm == pytest.approx((0.5, 0.4))
    assert not lattice.is_square
