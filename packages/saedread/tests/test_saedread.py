"""Every reader against synthetic frames with known truth, and the ways each is known to fail."""

import json
import math

import numpy as np
import pytest

from saedread import (
    Cell,
    NoReading,
    beam_shape,
    fit_net,
    match_pairs,
    match_zones,
    read_hexagonal,
    read_pattern,
    repeated_reflections,
    stigmator_zero,
    wavelength_a,
)
from saedread.cli import main
from saedread_synthetic import (
    WEAK_NET,
    add_spot,
    hexagonal_pattern,
    net_pattern,
    noisy_frames,
)

K = 250.0  # d (A) times radius (px) of the synthetic camera
# An invented cell, no real material.
LARGE = Cell(17.0, 6.1, 24.0, 90.0, 101.0, 90.0, conditions=("h0l:h+l=2n",))
SILICON = Cell(5.431, 5.431, 5.431, conditions=("hkl:h+k=2n", "hkl:k+l=2n"))


def net_of(cell, hkl_a, hkl_b, turn_deg=23.0):
    """Two reflections as vectors on the frame (px)."""
    a, b = (np.array(h) @ cell.reciprocal() * K for h in (hkl_a, hkl_b))
    angle = math.acos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    t = math.radians(turn_deg)
    return (np.linalg.norm(a) * np.array([math.sin(t), math.cos(t)]),
            np.linalg.norm(b) * np.array([math.sin(t + angle), math.cos(t + angle)]))


# One frame: the net, the zone, the mistilt


def test_the_net_and_its_zone_are_read_from_a_low_count_frame():
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    p = read_pattern(net_pattern(a, b, (50, -30)))
    assert p.centre == pytest.approx((250, 265), abs=0.3)
    d = [K / x for x in p.net.lengths_px]
    best = match_zones(LARGE, d[0], d[1], p.net.angle_deg)[0]
    assert best.zone == (0, 1, 0) and best.fits
    assert best.scale == pytest.approx(1, abs=0.01)


def test_column_noise_is_taken_off():
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    clean = net_pattern(a, b, (50, -30))
    striped = clean + np.random.default_rng(1).normal(0, 15, 512)
    with_it, without = read_pattern(striped, stripes=True).net, read_pattern(striped).net
    assert with_it.indexed.sum() > 5 * without.indexed.sum()
    assert with_it.lengths_px == pytest.approx(read_pattern(clean).net.lengths_px, rel=0.01)


@pytest.mark.parametrize("centre", [(60, 35), (-25, 40), (-130, 165)])
def test_the_laue_circle_gives_the_mistilt_even_from_an_arc(centre):
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    p = read_pattern(net_pattern(a, b, centre, height=80))
    assert p.laue.found
    assert math.dist(p.laue.centre_px, centre) < max(3, 0.02 * math.hypot(*centre))


def test_uneven_reflections_make_the_mistilt_rough_and_often_unread():
    """Structure factors differ from spot to spot. Then the circle is often not found, and where it
    is, its centre can be a fifth of the mistilt off."""
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    centre = (-50, 65)
    read = [read_pattern(net_pattern(a, b, centre, height=80, seed=s, uneven=True)).laue
            for s in range(8)]
    off = [math.dist(c.centre_px, centre) / math.hypot(*centre) for c in read if c.found]
    assert 1 <= len(off) < 8
    assert max(off) < 0.3


def test_on_zone_there_is_no_circle_to_find():
    """Intensities fall with angle, and the best small circle takes that for a mistilt: here it is
    20 px long, and only the score of the shuffled intensities says that it is nothing."""
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    p = read_pattern(net_pattern(a, b, (0, 0.01), height=80))
    assert p.laue.radius_px > 10
    assert not p.laue.found


def test_a_centred_net_is_reduced_to_its_primitive_cell():
    a, b = np.array([37.0, 52.0]), np.array([37.0, -52.0])
    g = np.array([i * a + j * b for i in range(-3, 4) for j in range(-3, 4) if (i, j) != (0, 0)])
    net = fit_net(g, np.ones(len(g)))
    assert net.indexed.all()
    assert net.lengths_px == pytest.approx((math.hypot(37, 52),) * 2)
    assert net.angle_deg == pytest.approx(2 * math.degrees(math.atan2(37, 52)))


def test_too_few_spots_and_spots_on_a_line_are_refused():
    with pytest.raises(NoReading):
        fit_net(np.array([[10.0, 0], [0, 10.0]]), np.ones(2))
    with pytest.raises(NoReading):
        fit_net(np.array([[10.0, 0], [20.0, 0], [-10.0, 0]]), np.ones(3))


def test_wavelength():
    assert [wavelength_a(kv) for kv in (80, 200, 300)] == pytest.approx(
        [0.04176, 0.02508, 0.01969], abs=2e-5)


# Zones of a cell


def test_silicon_110_by_its_net_at_any_scale():
    for wrong in (1.0, 1.3):
        best = match_zones(SILICON, 3.136 * wrong, 3.136 * wrong, 70.53, max_index=3)
        assert sorted(map(abs, best[0].zone)) == [0, 1, 1]
        assert best[0].scale == pytest.approx(wrong, abs=0.001)
        # a cubic cell has six such zones, and a ratio and an angle cannot tell them apart
        assert sum(m.fits for m in best) >= 6
    assert match_zones(SILICON, 3.136, 3.136, 180 - 70.53, max_index=3)[0].fits


def test_a_large_cell_fits_a_wrong_net_when_the_scale_is_free():
    """The way `zones` lies: of a cell it does not come from, a net still finds zones."""
    foreign = (6.9, 5.2, 78.0)
    assert any(m.fits for m in match_zones(LARGE, *foreign))
    assert not any(m.fits for m in match_zones(LARGE, *foreign, scale_tol=0.05))


def test_conditions():
    hkl = np.array([(1, 0, 0), (1, 0, 1), (0, 1, 0), (1, 1, 0)])
    assert LARGE.allowed(hkl).tolist() == [False, True, True, True]
    assert SILICON.allowed(np.array([(1, 1, 1), (1, 0, 0), (2, 0, 0)])).tolist() == [
        True, False, True]
    with pytest.raises(ValueError, match="cannot read"):
        Cell(5, 5, 5, conditions=("odd",)).allowed(hkl)


def test_pairs_find_a_net_whose_shortest_reflections_were_not_seen():
    """Given 202 and 10-3, a net four times coarser than that of their zone, [010]."""
    a, b = (np.array(h) @ LARGE.reciprocal() for h in ((2, 0, 2), (1, 0, -3)))
    da, db = 1 / np.linalg.norm(a), 1 / np.linalg.norm(b)
    angle = math.degrees(math.acos(a @ b * da * db))
    assert not [m for m in match_zones(LARGE, da, db, min(angle, 180 - angle), scale_tol=0.02)
                if m.zone == (0, 1, 0) and m.fits]
    third = 1 / np.linalg.norm(a + b)
    found = match_pairs(LARGE, da, db, angle, scale=(0.98, 1.02), tol=0.005, angle_tol_deg=0.3,
                        checks=((third, 1, 1),))
    assert (0, 1, 0) in {m.zone for m in found}
    assert not match_pairs(LARGE, da, db, angle, scale=(0.98, 1.02), tol=0.005, angle_tol_deg=0.3,
                           checks=((1.3 * third, 1, 1),))


# Reflections in every frame


def test_a_weak_net_is_found_among_hits_and_stripes():
    found = repeated_reflections(noisy_frames(True, 1), r_max_px=220)
    strong = [s for s in found.reflections if s.z > 4]
    assert len(strong) == 2 * len(WEAK_NET)
    for radius, _ in WEAK_NET:
        assert sum(abs(s.r_px - radius) < 1.5 for s in strong) >= 2
    assert max(found.by_chance) <= 3


def test_noise_alone_passes_a_few_and_the_null_says_so():
    counts = [repeated_reflections(noisy_frames(False, s), r_max_px=220) for s in range(2, 7)]
    assert sum(len(c.reflections) for c in counts) <= sum(sum(c.by_chance) for c in counts) + 3
    assert sum(sum(c.by_chance) for c in counts) >= 1
    assert all(s.z < 3.5 for c in counts for s in c.reflections)


def test_one_frame_of_hits_gives_false_spots_that_two_frames_do_not():
    """The way a single frame lies: `pattern`'s spots on an empty frame are the hits."""
    frames = noisy_frames(False, 5)
    with pytest.raises(NoReading):
        repeated_reflections(frames[:1])
    p = read_pattern(frames[0], r_min_px=40)
    assert len(p.spots) >= 10
    assert p.net.indexed.sum() < 0.6 * len(p.spots)


def test_a_frame_that_is_not_square_reports_its_own_pixels():
    frames = noisy_frames(True, 1, beam=(200.0, 330.0), shape=(400, 560))
    found = repeated_reflections(frames, r_max_px=190)
    assert found.centre == pytest.approx((200, 330), abs=0.5)
    best = [s for s in found.reflections if s.z > 4 and abs(s.r_px - 70) < 2]
    assert sorted(s.column for s in best) == pytest.approx([260, 400], abs=1.5)


# The direct beam's shape


def ellipse(major, minor, axis_deg, shape=(256, 256), centre=(120.0, 140.0), height=5000.0):
    y, x = np.indices(shape, dtype=float)
    t = math.radians(axis_deg)
    u = (x - centre[1]) * math.cos(t) + (y - centre[0]) * math.sin(t)
    v = (y - centre[0]) * math.cos(t) - (x - centre[1]) * math.sin(t)
    return height * np.exp(-0.5 * ((u / major) ** 2 + (v / minor) ** 2))


def test_round_and_long_beams():
    s = beam_shape(ellipse(3, 3, 0))
    assert s.ellipticity < 0.03 and s.centre == pytest.approx((120, 140), abs=0.05)
    s = beam_shape(ellipse(5, 2, 30) + 300)
    assert s.ellipticity == pytest.approx(0.6, abs=0.03)
    assert s.axis_deg == pytest.approx(30, abs=1)
    assert not s.clipped


def test_a_clipped_beam_reads_too_large_and_is_flagged():
    full = ellipse(5, 2, 30, height=60000)
    whole, clipped = beam_shape(full), beam_shape(np.minimum(full, 3000))
    assert clipped.clipped and not whole.clipped
    assert clipped.major_px > 1.3 * whole.major_px


def test_the_stigmator_zero_is_where_the_long_axis_turns():
    def frame(value):
        astigmatism = 20 * (value - 0.03)  # along this component; the axis is at 25 or -65 deg
        return ellipse(4 * math.exp(astigmatism), 4 * math.exp(-astigmatism), 25)

    shapes = [(v, beam_shape(frame(v))) for v in (0.0, 0.02, 0.05)]
    zero = stigmator_zero([(v, s.ellipticity, s.axis_deg) for v, s in shapes])
    assert zero == pytest.approx(0.03, abs=0.003)
    with pytest.raises(NoReading, match="never turns"):
        stigmator_zero([(0.0, 0.5, 10), (0.05, 0.4, 12)])


# A hexagonal layer


def test_one_grain_is_one_six_fold_set():
    h = read_hexagonal(hexagonal_pattern([17]), 78.6)
    assert h.one_grain and h.r100_measured
    assert h.r100.six_fold[1] == pytest.approx(17, abs=0.5)
    assert h.r110.six_fold[1] == pytest.approx(47, abs=0.5)
    assert len(h.r100.spots) == len(h.r110.spots) == 6
    assert h.halo < 20


def test_three_grains_in_a_halo_are_not_one():
    h = read_hexagonal(hexagonal_pattern([5, 22, 41], halo=900), 78.6)
    assert not h.one_grain and len(h.r100.spots) == 18
    assert h.halo > 200


def test_a_fixed_radius_misses_the_outer_ring():
    """The illumination moves the scale at one camera length: here by 8 %."""
    frame = hexagonal_pattern([17], r100=72)
    h = read_hexagonal(frame, 78.6)
    assert h.r100.radius_px == pytest.approx(72, abs=0.7) and h.one_grain
    assert read_hexagonal(frame, 78.6, fixed=True).r110.counts < 0.02 * h.r110.counts


def test_an_empty_hole_keeps_the_guess():
    h = read_hexagonal(hexagonal_pattern([]), 78.6)
    assert not h.r100_measured and not h.one_grain
    assert h.r100.radius_px == 78.6


# The command line


def run(capsys, *args):
    code = main([*map(str, args), "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_the_commands_end_to_end(tmp_path, capsys):
    a, b = net_of(LARGE, (1, 0, -1), (0, 0, 2))
    np.save(tmp_path / "one.npy", net_pattern(a, b, (60, 35), height=80))
    code, out = run(capsys, "pattern", tmp_path / "one.npy", "--camera-constant", K, "--kv", 300,
                    "--png", tmp_path / "one.png")
    assert code == 0 and not out["warnings"]
    assert out["laue"]["mistilt_mrad"] == pytest.approx(
        math.hypot(60, 35) * 19.69 / K, rel=0.25)
    assert (tmp_path / "one.png").read_bytes().startswith(b"\x89PNG")
    d1, d2 = out["net"]["d_a"]
    cell = ("--cell", 17, 6.1, 24, 90, 101, 90, "--condition", "h0l:h+l=2n")
    code, out = run(capsys, "zones", "--d1", d1, "--d2", d2, "--angle", out["net"]["angle_deg"],
                    *cell, "--scale-tol", 0.05)
    assert code == 0 and out["best"][0]["zone"] == [0, 1, 0]
    code, out = run(capsys, "pairs", "--da", d1, "--db", d2, "--angle", 50, *cell,
                    "--check", "3.0:1,1")
    assert code == 0 and out["pairs"] == []

    frames = noisy_frames(True, 1)
    paths = [tmp_path / f"f{i}.npy" for i in range(3)]
    for path, frame in zip(paths, frames, strict=True):
        np.save(path, frame)
    code, out = run(capsys, "repeat", *paths, "--camera-constant", K, "--r-px", 12, 220)
    assert code == 0 and len(out["reflections"]) >= 8
    code, out = run(capsys, "beam", *paths)
    assert code == 0 and len(out["frames"]) == 3
    assert main(["stig", "--json", "--", "-0.1:0.5:10", "0.1:0.5:-80"]) == 0
    assert json.loads(capsys.readouterr().out)["value"] == pytest.approx(0)
    np.save(tmp_path / "hex.npy", hexagonal_pattern([17]))
    code, out = run(capsys, "hexagonal", tmp_path / "hex.npy", "--r100", 78.6,
                    "--png", tmp_path / "hex.png")
    assert code == 0 and out["one_grain"]


def test_the_command_line_says_what_it_cannot_do(tmp_path, capsys):
    empty = np.zeros((64, 64))
    add_spot(empty, 32, 32, 1000, 2)
    np.save(tmp_path / "empty.npy", empty)
    code, out = run(capsys, "pattern", tmp_path / "empty.npy", "--camera-constant", K, "--kv", 300)
    assert code == 2 and out["status"] == "failed"
    with pytest.raises(SystemExit):  # the camera constant has no default
        main(["pattern", str(tmp_path / "empty.npy"), "--kv", "300"])
