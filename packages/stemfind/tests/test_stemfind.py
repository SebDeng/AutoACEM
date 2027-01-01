import json
import math

import numpy as np
import pytest

import stemfind as sf
import stemfind_scenes as scenes
from stemfind import cli
from stemfind.image import filled, gaussian, label, opened
from stemfind.lattice import fcc_reflections, noise_limit

N = 512


@pytest.fixture
def rng():
    return np.random.default_rng(7)


# the image operations


def test_regions_are_told_apart_and_gaps_filled():
    m = np.zeros((9, 12), bool)
    m[1:6, 1:6] = True
    m[3, 3] = False  # a gap
    m[6, 6] = True  # touches the block at a corner only
    m[2:4, 9:12] = True  # cut by the border
    assert label(m)[1] == 3
    assert label(m, diagonal=True)[1] == 2
    assert filled(m)[3, 3] and filled(m).sum() == m.sum() + 1
    assert not opened(m)[6, 6]


def test_label_follows_a_bent_region():
    m = np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 0, 1]], bool)
    lab, n = label(m)
    assert n == 2
    assert lab[0, 0] == lab[0, 2] != lab[0, 4]


def test_gaussian_keeps_a_constant_and_the_sum_of_a_dot():
    assert np.allclose(gaussian(np.full((20, 30), 3.0), 4), 3)
    a = np.zeros((41, 41))
    a[20, 20] = 1
    assert gaussian(a, 2).sum() == pytest.approx(1)
    assert gaussian(a, 2)[20, 20] == pytest.approx(1 / (8 * math.pi), rel=0.01)


# the same place after a change of high tension

OLD = np.array([[150, 125.0], [350, 165], [210, 330]])


def test_holes_carry_a_point_through_the_turn(rng):
    how = {"deg": 150.0, "scale": 0.99, "shift": (545, 345)}
    new = scenes.turned(OLD, **how)
    a = scenes.film_with_holes(N, [(x, y, 60) for x, y in OLD], rng)
    b = scenes.film_with_holes(N, [(x, y, 59.6) for x, y in new], rng)
    m = sf.match_holes(sf.dark_holes(a), sf.dark_holes(b))
    assert m.clear
    assert m.turn_deg == pytest.approx(150.0, abs=0.1)
    assert m.scale == pytest.approx(0.99, abs=0.002)
    assert m.carry(260, 210) == pytest.approx(
        scenes.turned(np.array([[260, 210.0]]), **how)[0], abs=0.5)


def test_a_hole_cut_by_the_frame_is_still_centred(rng):
    a = scenes.film_with_holes(N, [(20, 200, 60), (300, 300, 60)], rng)
    left, whole = sorted(sf.dark_holes(a), key=lambda c: c.x)
    assert (left.x, left.y) == pytest.approx((20, 200), abs=0.7)
    assert left.seen < 0.7
    assert whole.seen == 1


def circles(points, r=60.0):
    return [sf.Circle(float(x), float(y), r, 0.0, 1.0) for x, y in points]


def test_a_false_hole_in_each_frame_does_not_break_the_pairing():
    new = scenes.turned(OLD, 40, 1.02, (50, -30))
    m = sf.match_holes(circles([*OLD, (460, 60)]), circles([(30, 480), *new]))
    assert m.clear and m.turn_deg == pytest.approx(40, abs=0.01)
    assert m.pairs == ((0, 1), (1, 2), (2, 3))


def test_a_regular_array_of_holes_does_not_say_the_turn():
    """Four holes on a square fit four turns equally: the answer must not read as clear."""
    square = np.array([[150, 150.0], [350, 150], [150, 350], [350, 350]])
    m = sf.match_holes(circles(square), circles(scenes.turned(square, 20, 1, (60, -80))))
    assert len(m.pairs) == 4 and m.rms_px < 1e-6
    assert m.rival_rms_px < 1e-6
    assert not m.clear


def test_two_holes_are_never_clear_and_a_mirror_shows():
    assert not sf.match_holes(circles(OLD[:2]), circles(OLD[:2])).clear
    isosceles = np.array([[200, 100.0], [100, 330], [300, 330]])
    m = sf.match_holes(circles(isosceles), circles(isosceles))
    assert m.clear and m.mirror_rms_px < 1e-6
    with pytest.raises(sf.NotFound):
        sf.match_holes(circles(OLD[:1]), circles(OLD))
    with pytest.raises(sf.NotFound):
        sf.match_holes(circles(OLD), circles(OLD * 2))


# a particle through a tilt series

NEAR = {"half_px": 60, "search_px": 200}


def scene(spots, rng, noise=0.2):
    return scenes.add_blobs(np.ones((N, N)), spots) + noise * rng.standard_normal((N, N))


def test_locate_finds_the_neighbourhood(rng):
    spots = rng.uniform(20, N - 20, (40, 2))
    f = sf.locate(scene(spots, rng), scene(spots + [37.4, -22.7], rng), (250, 240), **NEAR)
    assert f.sure
    assert (f.x, f.y) == pytest.approx((287.4, 217.3), abs=0.5)


def rim_pair(rng, contrast):
    """Six particles on the rim of a hole that moves less than they do, and the first one's move."""
    spots = np.array([[260, 250.0], [300, 262], [222, 258], [268, 205], [330, 200], [200, 190]])
    move = np.array([30.0, 4.0])

    def frame(s, x):
        hole = scenes.film_with_holes(N, [(x, 2260, 2000)], rng, noise=0)
        return contrast * hole + scene(s, rng)

    return frame(spots, 260), frame(spots + move, 262), tuple(spots[0]), spots[0] + move


def test_locate_is_not_drawn_along_the_rim_of_a_hole(rng):
    a, b, at, truth = rim_pair(rng, contrast=1.5)
    f = sf.locate(a, b, at, **NEAR)
    assert f.sure and (f.x, f.y) == pytest.approx(truth, abs=3)
    # whole-frame correlation follows the rim instead
    a, b = ((q - q.mean()) * np.outer(np.hanning(N), np.hanning(N)) for q in (a, b))
    c = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
    dx = np.unravel_index(int(np.argmax(c)), c.shape)[1]
    assert abs((dx + N // 2) % N - N // 2 - 30) > 20


def test_a_rim_far_stronger_than_the_particles_is_a_tie(rng):
    a, b, at, _ = rim_pair(rng, contrast=4)
    f = sf.locate(a, b, at, **NEAR)
    assert not f.sure and f.by.startswith("a tie")


def test_look_alike_neighbourhoods_tie_unless_the_strongest_was_predicted(rng):
    group = np.array([[0, 0.0], [25, 10], [-18, 22], [5, -30]])
    a = scene(np.vstack([group + [150, 250], group + [330, 250]]), rng, 0.05)
    b = scene(np.vstack([group + [160, 250], group + [340, 250]]), rng, 0.05)
    lone = {"half_px": 50, "search_px": 250}
    f = sf.locate(a, b, (150, 250), **lone)
    assert not f.sure and f.by.startswith("a tie")
    places = sorted([(160, 250), (340, 250)], key=lambda p: math.dist(p, (f.x, f.y)))
    assert math.dist(places[0], (f.x, f.y)) < 1
    assert sf.locate(a, b, (150, 250), expect=places[0], **lone).sure
    assert not sf.locate(a, b, (150, 250), expect=places[1], **lone).sure


def test_follow_stops_when_the_particle_is_gone(rng):
    spots = rng.uniform(20, N - 20, (40, 2))
    frames = [scene(spots + [9 * i, -6 * i], rng) for i in range(3)]
    frames += [scene(rng.uniform(20, N - 20, (40, 2)), rng), frames[2]]
    steps = sf.follow(frames, (250, 240), tilts_deg=[0, 5, 10, 15, 20], **NEAR)
    assert [s.sure for s in steps] == [True, True, False]
    assert (steps[1].x, steps[1].y) == pytest.approx((268, 228), abs=0.7)


def test_a_square_that_leaves_the_frame_is_refused(rng):
    a = rng.standard_normal((N, N))
    with pytest.raises(sf.NotFound):
        sf.locate(a, a, (30, 250), **NEAR)


# the lattice of one particle

AU = fcc_reflections(0.4078)
WAVES = [(AU["111"], 20.0), (AU["200"], 74.7), (AU["220"], 110.0)]


def test_spacings_and_angles_of_a_particle(rng):
    a = scenes.particle(N, 24.0, (300, 220), 4, WAVES, rng, 0.4)
    r = sf.read_lattice(a, 24.0, crop_nm=10)
    assert math.dist((r.x, r.y), (300, 220)) < 40
    assert len(r.reflections) == 3
    got = {min(AU, key=lambda n: abs(AU[n] - s.d_nm)): s for s in r.reflections}
    for (d, deg), name in zip(WAVES, ("111", "200", "220"), strict=True):
        assert got[name].d_nm == pytest.approx(d, rel=0.005)
        assert got[name].angle_deg == pytest.approx(deg, abs=0.5)
        assert got[name].is_local(r.limit)
    assert sorted(t for *_, t in r.angles()) == pytest.approx([35.3, 54.7, 90], abs=0.8)


def test_noise_alone_seldom_shows_a_lattice(rng):
    hits = sum(bool(sf.read_lattice(rng.standard_normal((128, 128)), 5.0, crop_nm=5,
                                    chance=0.1).reflections) for _ in range(100))
    assert hits <= 20
    draws = rng.exponential(size=(4000, 300)).max(axis=1) / math.log(2)
    assert np.mean(draws > noise_limit(300, 0.05)) == pytest.approx(0.05, abs=0.015)


def test_a_pattern_of_the_scan_is_not_the_particles_lattice(rng):
    """Fringes printed over the whole frame look like a lattice in the particle's crop."""
    a = scenes.particle(N, 24.0, (300, 220), 3, [], rng, 0.4)
    x, _ = scenes.grid(N)
    a += 0.4 * np.cos(2 * math.pi * x * (24.0 / N) / 0.21)
    r = sf.read_lattice(a, 24.0, crop_nm=8)
    assert r.reflections[0].d_nm == pytest.approx(0.21, rel=0.01)
    assert not r.reflections[0].is_local(r.limit)


def test_pixels_too_large_for_the_spacing_are_refused(rng):
    with pytest.raises(sf.NotFound, match="cannot show"):
        sf.read_lattice(rng.standard_normal((128, 128)), 20.0)


# the beam's edge


@pytest.mark.parametrize(("at", "r"), [((210, 285), 264), ((250, 200), 40)])
def test_beam_edge(rng, at, r):
    b = sf.find_beam(scenes.beam(N, at, r, 5, rng))
    assert b.round_edge
    assert (b.circle.x, b.circle.y) == pytest.approx(at, abs=0.5)
    assert b.radius_px == pytest.approx(r, abs=0.7)
    assert b.width_px == pytest.approx(2.563 * 5, abs=1)
    assert (b.circle.seen < 1) == (r > 200)


def test_dim_specimen_inside_the_beam_is_not_its_edge(rng):
    x, y = scenes.grid(N)
    member = np.where((abs(x - 200) < 90) & (abs(y - 260) < 70), 1.0, 0.27)
    b = sf.find_beam(scenes.beam(N, (230, 250), 200, 4, rng, member=member))
    assert b.radius_px == pytest.approx(200, abs=1)


def test_a_beam_that_fills_the_frame_has_no_edge(rng):
    assert sf.find_beam(scenes.beam(N, (256, 256), 2000, 5, rng)).circle is None


def test_a_square_opening_is_not_a_round_edge(rng):
    """Lit only through a window of an opaque membrane, the window's outline is not the beam's."""
    x, y = scenes.grid(N)
    member = np.where((abs(x - 250) < 120) & (abs(y - 250) < 70), 1.0, 0.02)
    b = sf.find_beam(scenes.beam(N, (256, 256), 900, 5, rng, member=member))
    assert b.circle is not None and not b.round_edge


# windows, holes, and where they are on the stage

CHIP = [
    (100, 120, 40, 4000, [(85, 105, 7, 5200), (118, 140, 8, 5200)]),
    (100, 360, 40, 4100, []),
    (260, 120, 40, 4200, [(262, 118, 9, 5400)]),
    (260, 360, 40, 4000, [(240, 350, 7, 5100), (280, 375, 8, 5100)]),
    (420, 120, 40, 9000, []),
]


def test_windows_and_their_holes(rng):
    found = sf.find_windows(scenes.chip(N, CHIP, rng))
    assert [w.name for w in found] == list("ABCDE")
    for w, (x, y, _half, film, holes) in zip(found, CHIP, strict=True):
        assert (w.x, w.y) == pytest.approx((x, y), abs=0.5)
        assert w.film == pytest.approx(film, rel=0.01)
        assert w.is_open == (film == 9000)
        seen = sorted((h.x, h.y) for h in w.holes)
        assert np.allclose(np.array(seen).reshape(-1, 2),
                           np.array([h[:2] for h in holes]).reshape(-1, 2), atol=0.5)
    assert found[0].holes[0].open == pytest.approx(0.24, abs=0.01)


def test_a_tear_hides_the_holes_of_its_window(rng):
    """The brightest part of a window sets its scale: beside a tear, holes half as bright go."""
    x, y, half, film, holes = CHIP[0]
    torn = [(x, y, half, film, [*holes, (78, 145, 9, 9000)]), *CHIP[1:]]
    found = sf.find_windows(scenes.chip(N, torn, rng))
    assert len(found[0].holes) == 1
    assert found[0].holes[0].x == pytest.approx(78, abs=1)


def field(rng):
    points = np.array([c + d for c in rng.uniform(150, 870, (6, 2))
                       for d in rng.uniform(-45, 45, (4, 2))])
    start = sf.start_map((511.5, 511.5), (20.0, -15.0), 120.0, y_up=True)
    true = sf.start_map((511.5, 511.5), (20.2, -15.1), 118.2, y_up=True, turn_deg=-0.4)
    return points, start, sf.to_stage(points, true) + rng.normal(0, 0.1, points.shape)


def test_the_map_is_fitted_from_sightings(rng):
    points, start, seen = field(rng)
    fit = sf.fit_map(points, seen[rng.random(24) < 0.85], start)
    assert fit.nm_per_px == pytest.approx(118.2, abs=0.4)
    assert fit.turn_deg == pytest.approx(-0.4, abs=0.2)
    assert fit.median_um < 0.2
    seen[:4] += [1.1, 0.7]  # one window lies apart from the rest
    n, shift = sf.group_shift(sf.to_stage(points[:4], fit.matrix), seen)
    assert n == 4 and shift == pytest.approx([1.1, 0.7], abs=0.2)


def test_false_sightings_pull_the_map(rng):
    """Folds taken for holes, always to one side, move the map and leave the residual small."""
    points, start, seen = field(rng)
    false = seen[12:] + [0.9, 0.0]
    fit = sf.fit_map(points, np.vstack([seen[:12], false]), start)
    off = np.linalg.norm(sf.to_stage(points, fit.matrix) - seen, axis=1)
    assert fit.median_um < 0.4 < off[12:].max()


def test_too_few_sightings_are_refused(rng):
    points, start, seen = field(rng)
    with pytest.raises(sf.NotFound, match="4 are needed"):
        sf.fit_map(points, seen[:3], start)


# the command line


def run(capsys, *argv):
    code = cli.main([*map(str, argv), "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_cli_holes_and_follow(tmp_path, capsys, rng):
    new = scenes.turned(OLD, 30, 1, (150, -60))
    for name, holes in (("a", OLD), ("b", new)):
        np.save(tmp_path / f"{name}.npy",
                scenes.film_with_holes(N, [(x, y, 55) for x, y in holes], rng))
    a, b = tmp_path / "a.npy", tmp_path / "b.npy"
    code, out = run(capsys, "holes", a, b, "--at", 260, 210)
    want = scenes.turned(np.array([[260, 210.0]]), 30, 1, (150, -60))[0]
    assert code == 0 and (out["x"], out["y"]) == pytest.approx(want, abs=0.5)
    spots = rng.uniform(20, N - 20, (40, 2))
    np.save(a, scene(spots, rng))
    np.save(b, scene(spots + [12, 7], rng))
    at = ("--at", 250, 240, "--half-px", 60)
    code, out = run(capsys, "follow", a, b, *at)
    assert code == 0 and out["steps"][0]["x"] == pytest.approx(262, abs=1)
    np.save(b, rng.standard_normal((N, N)))
    code, out = run(capsys, "follow", a, b, *at)
    assert code == 2 and not out["found"]
    assert cli.main(["holes", str(a), str(tmp_path / "none.npy"), "--at", "1", "1"]) == 2


def test_cli_lattice_and_beam(tmp_path, capsys, rng):
    f = tmp_path / "f.npy"
    np.save(f, scenes.particle(N, 24.0, (256, 256), 4, WAVES[:1], rng, 0.4))
    code, out = run(capsys, "lattice", f, "--field-nm", 24, "--crop-nm", 9, "--fcc-a-nm", 0.4078)
    assert code == 0 and out["reflections"][0]["nearest"] == "111"
    np.save(f, scenes.beam(N, (210, 285), 264, 5, rng))
    code, out = run(capsys, "beam", f, "--nm-per-px", 10)
    assert code == 0 and out["diameter_um"] == pytest.approx(5.28, abs=0.03)


def test_cli_windows_then_map(tmp_path, capsys, rng):
    f, w, s = (tmp_path / n for n in ("chip.npy", "windows.json", "seen.json"))
    np.save(f, scenes.chip(N, CHIP, rng))
    code, out = run(capsys, "windows", f, "--out", w)
    assert code == 0 and len(out["windows"]) == 5
    holes = np.array([h[:2] for c in CHIP for h in c[4]], float)
    true = sf.start_map((255.5, 255.5), (10.3, -4.8), 119.0, y_up=True)
    s.write_text(json.dumps(sf.to_stage(holes, true).tolist()))
    code, out = run(capsys, "map", w, s, "--nm-per-px", 120, "--centre-px", 255.5, 255.5,
                    "--centre-um", 10, -5, "--stage-y", "up")
    assert code == 0 and out["matched"] == 5
    assert out["nm_per_px"] == pytest.approx(119, abs=0.5)
    assert out["holes_um"]["C1"] == pytest.approx(sf.to_stage(holes[2], true)[0], abs=0.05)
