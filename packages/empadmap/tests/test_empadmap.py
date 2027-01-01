"""empadmap against synthetic scans whose lattice, defocus, thickness and dose are known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from empadmap import dose, fringes, noise, thickness, zone
from empadmap.cli import main
from empadmap.crystals import crystal_map, crystal_regions
from empadmap.data import EMPAD_ROWS, Disc, find_disc, load_empad, smooth
from empadmap.maps import virtual_maps, window_pattern

MRAD_PX, KV = 0.2, 300.0
DISC = Disc(62.0, 66.0, 40.0)
CARBON = {"atoms": {6: 1}, "molar_mass": 12.011, "density_g_cm3": 2.0, "kv": KV}
YY, XX = np.indices((128, 128))
R = np.hypot(YY - DISC.y, XX - DISC.x)


def shadow(shape: tuple[int, int], rng: np.random.Generator, *, electrons: float = 4000.0,
           rows: list[tuple[float, float]] = ((11.0, 150.0),), defocus_nm: float = 300.0,
           step_a: float = 20.0, where: np.ndarray | None = None, kept: np.ndarray | float = 1.0,
           visibility: float = 0.6, rotation_deg: float = 0.0,
           mirrored: bool = True) -> np.ndarray:
    """A defocused probe's scan: the disc holds the specimen's shadow.

    Each of ``rows`` is a lattice row (spacing in A, direction in the scan in deg, from columns
    towards rows). A detector position looks at the specimen defocus x angle away from the probe.
    The fast scan axis lies at ``rotation_deg`` on the detector, from columns towards rows, and the
    slow axis 90 deg before it there when ``mirrored``, 90 deg after it otherwise.
    """
    where = np.ones(shape, bool) if where is None else where
    kept = np.broadcast_to(kept, shape)
    reach = defocus_nm * 10 * MRAD_PX * 1e-3
    out = np.empty((*shape, 128, 128), np.float32)
    flat = (R <= DISC.radius) / (np.pi * DISC.radius**2)
    c, s = np.cos(np.radians(rotation_deg)), np.sin(np.radians(rotation_deg))
    fast = reach * (c * (XX - DISC.x) + s * (YY - DISC.y))
    slow = (-1 if mirrored else 1) * reach * (c * (YY - DISC.y) - s * (XX - DISC.x))
    for i, j in np.ndindex(shape):
        wave = np.ones((128, 128))
        if where[i, j]:
            for d, deg in rows:
                gy, gx = np.sin(np.radians(deg)) / d, np.cos(np.radians(deg)) / d
                wave += visibility / len(rows) * np.cos(2 * np.pi * (
                    gy * (i * step_a + slow) + gx * (j * step_a + fast)))
        out[i, j] = rng.poisson(electrons * kept[i, j] * flat * wave)
    return out


def write_raw(folder: Path, data: np.ndarray, name: str = "scan") -> Path:
    ny, nx = data.shape[:2]
    frames = np.zeros((ny, nx, EMPAD_ROWS, 128), np.float32)
    frames[:, :, :128] = data
    path = folder / f"{name}_scan_x{nx}_y{ny}.raw"
    frames.tofile(path)
    return path


@pytest.fixture(scope="module")
def crystal() -> np.ndarray:
    """20 x 20 positions, a crystal everywhere: 11 A at 150 deg, 300 nm out of focus."""
    return shadow((20, 20), np.random.default_rng(1))


@pytest.fixture(scope="module")
def particle() -> tuple[np.ndarray, np.ndarray]:
    """A two-row crystal in a field of vacuum, keeping 0.85 of the counts."""
    inside = np.zeros((24, 24), bool)
    inside[6:14, 10:18] = True
    data = shadow((24, 24), np.random.default_rng(2), rows=[(12.0, 20.0), (10.0, 95.0)],
                  where=inside, kept=np.where(inside, 0.85, 1.0), visibility=0.9)
    return data, inside


# ---------------------------------------------------------------- reading and virtual maps


def test_the_raw_file_says_its_own_scan_size(tmp_path):
    data = np.arange(6 * 128 * 128, dtype=np.float32).reshape(2, 3, 128, 128)
    path = write_raw(tmp_path, data)
    assert np.array_equal(load_empad(path), data)
    with pytest.raises(ValueError, match="bytes"):
        load_empad(path, (3, 3))


def test_a_scan_with_no_disc_or_a_small_one_is_refused():
    blank = np.zeros((4, 4, 128, 128), np.float32)
    with pytest.raises(ValueError, match="no disc"):
        crystal_map(blank)
    with pytest.raises(ValueError, match="too small"):
        crystal_map(blank + 100.0 * (R < 10))


def test_maps_find_the_crystal_and_count_electrons():
    disc = np.hypot(YY - 60.0, XX - 70.0) <= 2.5
    data = np.zeros((6, 5, 128, 128), np.float32) + 400 * disc / disc.sum()
    crystal = np.zeros((6, 5), bool)
    crystal[2:4, 1:3] = True
    data[crystal] *= 0.7
    data[crystal, 60, 90] += 120  # one Bragg spot carries 30 % of it
    m = virtual_maps(data, bf_radius_px=3.0)
    assert (m.disc.y, m.disc.x) == pytest.approx((60, 70), abs=0.1)
    assert m.total == pytest.approx(np.full((6, 5), 400), rel=1e-4)
    assert (m.dark[crystal] > 100).all() and (m.dark[~crystal] < 1).all()
    assert m.bright[crystal].max() < m.bright[~crystal].min()
    assert window_pattern(data, (2, 4), (1, 3)).sum() == pytest.approx(1600, rel=1e-4)
    with pytest.raises(ValueError, match="no position"):
        window_pattern(data, (8, 9), (0, 5))


def test_a_wide_flat_disc_is_centred_with_or_without_its_radius(crystal):
    for radius in (None, 40.0):
        disc = virtual_maps(crystal, radius).disc
        assert (disc.y, disc.x) == pytest.approx((DISC.y, DISC.x), abs=0.3)


# ---------------------------------------------------------------- crystals


def test_crystals_are_found_where_they_are_with_both_directions(particle):
    data, inside = particle
    found = crystal_map(data)
    hit = found.crystalline(4.0, 0.25)
    core = np.zeros_like(inside)
    core[7:13, 11:17] = True
    halo = np.zeros_like(inside)
    halo[5:15, 9:19] = True  # the 3 x 3 average carries a crystal one position out
    assert hit[core].all() and not hit[~halo].any()
    assert np.median(found.score[~halo]) < 3
    region = crystal_regions(found)[0]
    assert (region["row"], region["col"]) == pytest.approx((9.5, 13.5), abs=0.5)
    assert region["transmission_median"] == pytest.approx(0.87, abs=0.03)  # edges included
    # the detector is mirrored: 20 deg reads 160 and 95 reads 85, to the spectrum's coarse grid
    assert region["two_directions"] >= 36
    assert region["pair_deg"] == pytest.approx((85, 160), abs=10)


def test_the_rim_of_a_thick_crystal_can_pass_for_a_thin_one(particle):
    """The stated failure: the 3 x 3 average mixes the vacuum's counts into the outer positions."""
    data, _ = particle
    thin = crystal_map(data).crystalline(4.0, 0.95)
    assert thin.any() and not thin[7:13, 11:17].any()


def test_a_long_period_leaks_into_a_second_direction():
    """The stated failure: one row with fringes of 30 px reads as two directions, of 12 px as one."""
    counted = []
    for period_px in (12.0, 30.0):
        data = shadow((8, 8), np.random.default_rng(14), defocus_nm=1.1e3 / MRAD_PX / period_px)
        counted.append(crystal_regions(crystal_map(data))[0]["two_directions"])
    assert counted[0] == 0 and counted[1] > 30


def test_a_probe_in_focus_shows_no_crystal():
    """The stated failure: the same crystal 20 nm from focus has no fringe in the disc."""
    near = shadow((10, 10), np.random.default_rng(3), defocus_nm=20.0)
    assert not crystal_map(near).crystalline(4.0, 0.25).any()


def test_a_straight_edge_can_pass_for_a_lattice():
    """The stated failure: a strand's edge across the disc scores like a weak crystal."""
    data = shadow((8, 8), np.random.default_rng(4), visibility=0.0, electrons=20000)
    data[2:6, 2:6, :, :64] *= 0.3
    assert crystal_map(data).score[3, 3] > 4


# ---------------------------------------------------------------- spacing and defocus


def test_the_moving_fringes_give_the_spacing_and_the_defocus(crystal):
    found = crystal_map(crystal)
    t = fringes.track(crystal, found.disc, found.crystalline(4.0, 0.0), step_a=20.0,
                      mrad_per_px=MRAD_PX)
    # two periods across the box: read to 4 %, and the defocus no better
    assert t.peak.period_px == pytest.approx(11.0 / (3000 * MRAD_PX * 1e-3), rel=0.04)
    assert t.coherence > 0.9
    # a mirrored detector with no rotation: the true alias is the one whose mirrored turn is 0
    right = min(t.aliases, key=lambda a: min(a["mirrored_turn_deg"], 180 - a["mirrored_turn_deg"]))
    assert right["d_a"] == pytest.approx(11.0, rel=0.01)
    assert right["angle_deg"] == pytest.approx(150.0, abs=0.5)
    assert right["defocus_nm"] == pytest.approx(300.0, rel=0.04)
    assert len(t.aliases) > 5  # the scan alone cannot choose: 11 A is under two steps of 20 A


@pytest.mark.parametrize("mirrored", [False, True])
def test_the_turn_is_the_fast_axis_on_the_detector(mirrored):
    data = shadow((10, 10), np.random.default_rng(15), rotation_deg=20.0, mirrored=mirrored)
    t = fringes.track(data, find_disc(data.mean((0, 1))), np.ones((10, 10), bool), step_a=20.0,
                      mrad_per_px=MRAD_PX)
    right = min(t.aliases, key=lambda a: abs(a["d_a"] - 11.0) + abs(a["angle_deg"] - 150.0))
    assert right["mirrored_turn_deg" if mirrored else "turn_deg"] == pytest.approx(20, abs=3)


def test_a_rectangular_step_read_as_square_gives_the_wrong_spacing():
    data = shadow((16, 16), np.random.default_rng(5), rows=[(40.0, 90.0)], defocus_nm=800, step_a=15)
    found = crystal_map(data)

    def spacing(ratio: float) -> float:
        t = fringes.track(data, found.disc, found.crystalline(4.0, 0.0), step_a=15 / ratio,
                          mrad_per_px=MRAD_PX, slow_over_fast=ratio, d_range_a=(35, 60))
        return t.aliases[0]["d_a"]

    assert spacing(1.0) == pytest.approx(40, rel=0.01)
    assert spacing(0.8) == pytest.approx(40, rel=0.01)
    t = fringes.track(data, found.disc, found.crystalline(4.0, 0.0), step_a=15 / 0.8,
                      mrad_per_px=MRAD_PX, d_range_a=(35, 60))
    assert t.aliases[0]["d_a"] == pytest.approx(50, rel=0.01)


def test_the_disc_moving_over_the_scan_is_taken_out():
    """A descan error moves the whole disc; the fringes' own motion must not change."""
    data = shadow((12, 12), np.random.default_rng(6))
    for i, j in np.ndindex(12, 12):
        data[i, j] = np.roll(data[i, j], (i // 3, j // 2), (0, 1))
    found = crystal_map(data)
    t = fringes.track(data, find_disc(data.mean((0, 1))), found.crystalline(4.0, 0.0), step_a=20.0,
                      mrad_per_px=MRAD_PX)
    assert min(abs(a["d_a"] - 11.0) for a in t.aliases) < 0.25


def test_the_period_at_three_settings_gives_the_focus():
    rng = np.random.default_rng(7)
    periods = []
    for nominal in (-500, -550, -600):
        data = shadow((6, 6), rng, defocus_nm=2.0 * abs(nominal + 700))
        disc = find_disc(data.mean((0, 1)))
        periods.append(fringes.fringe_period(data, disc, np.ones((6, 6), bool)).period_px)
    at, misfit = fringes.focus_line([-500, -550, -600], periods)
    assert at == pytest.approx(-700, abs=12) and misfit < 0.05


def test_settings_on_both_sides_of_focus_do_not_make_a_line():
    """The stated failure: 1/P folds at focus, and the misfit says so."""
    nominal = [-900, -800, -600, -500]
    _, misfit = fringes.focus_line(nominal, [1e4 / abs(n + 700) for n in nominal])
    assert misfit > 0.3


# ---------------------------------------------------------------- thickness


def _path(edge_mrad: float) -> float:
    return thickness.mean_free_path_nm(edge_mrad=edge_mrad, **CARBON)


def test_thickness_from_the_counts_kept():
    path = _path(61 * MRAD_PX)
    t = np.zeros((16, 16))
    t[4:9, 4:9], t[10:14, 2:8] = 50.0, 200.0
    data = shadow((16, 16), np.random.default_rng(8), electrons=20000, visibility=0.0,
                  kept=np.exp(-t / path))
    found = thickness.thickness_map(data, MRAD_PX, _path, (slice(0, 3), slice(None)))
    assert found.mean_free_path_nm == pytest.approx(path, rel=0.01)
    assert np.median(found.thickness_nm[t == 200]) == pytest.approx(200, abs=8)
    patch = thickness.thin_patches(found, 80.0, 12)[0]
    assert (patch["row"], patch["col"]) == pytest.approx((6, 6), abs=0.5)
    assert patch["thickness_nm"] == pytest.approx(50, abs=8)


def test_vacuum_taken_from_the_scan_reads_as_a_film():
    """The stated failure: the brightest 3 % of a noisy vacuum make the rest of it look thick."""
    data = shadow((24, 24), np.random.default_rng(9), electrons=3600, visibility=0.0)
    blind = thickness.thickness_map(data, MRAD_PX, _path)
    told = thickness.thickness_map(data, MRAD_PX, _path, (slice(0, 12), slice(None)))
    bias = 2.2 / np.sqrt(3600) * blind.mean_free_path_nm
    assert np.median(blind.thickness_nm) == pytest.approx(bias, rel=0.25)
    assert abs(np.median(told.thickness_nm)) < 0.1 * bias


def test_the_factors_screened_or_from_a_table():
    z, g2 = 6, np.array([25.0, 100.0])
    mott = z / (2 * np.pi**2 * thickness.BOHR_A * g2)
    assert thickness.screened_rutherford(z, g2) == pytest.approx(mott, rel=0.05)
    a, b = 2 * np.pi**2 * thickness.BOHR_A, 50.0
    table = thickness.tabulated({6: ([z * b / a], [b])})  # one term with the same tail
    assert table(z, g2) == pytest.approx(mott, rel=0.01)
    with pytest.raises(ValueError, match="no element 8"):
        table(8, g2)


# ---------------------------------------------------------------- the zone map


def test_the_zone_map_prefers_balanced_diffraction():
    shape = (16, 16)
    small = np.hypot(YY - 64, XX - 64) <= 12
    data = np.zeros((*shape, 128, 128), np.float32) + 2000.0 * small / small.sum()
    spots = {"on": [(0, 22), (22, 0), (0, -22), (-22, 0)], "off": [(0, 22), (4, 22), (-4, 22)]}
    for name, rows in (("on", slice(4, 8)), ("off", slice(10, 14))):
        for dy, dx in spots[name]:
            bragg = np.hypot(YY - 64 - dy, XX - 64 - dx) <= 5
            data[rows, 4:8] += 600.0 / len(spots[name]) * bragg / bragg.sum()
    found = zone.zone_map(data)
    best = zone.candidates(found)[0]
    assert 4 <= 16 * best["field_row"] < 8 and 4 <= 16 * best["field_col"] < 8
    assert found.dipole[2, 2] < 0.05 and found.dipole[5, 2] > 0.9
    assert found.fraction[5, 2] == pytest.approx(found.fraction[2, 2], rel=0.05)


# ---------------------------------------------------------------- dose


def _dose_scan(rng: np.random.Generator, left: float) -> np.ndarray:
    """16 x 32 positions of a grainy crystal at 20 mrad: what of its pattern is ``left``."""
    radius, out = 25.0, np.empty((16, 32, 128, 128), np.float32)
    spokes = 1 + 0.4 * left * np.cos(6 * np.arctan2(YY - 64, XX - 64))
    r = np.hypot(YY - 64, XX - 64)
    halo = 0.05 * np.exp(-(r - radius) / 15) * (r > radius) * spokes
    for i in range(2):
        for j in range(2):
            texture = 1 + 0.1 * left * np.cos(2 * np.pi * (XX * (i + 1) + YY * j) / 20)
            mean = 0.5 * ((r <= radius) * texture + halo)
            out[i * 8:(i + 1) * 8, j * 16:(j + 1) * 16] = rng.poisson(mean, (8, 16, 128, 128))
    return out


def test_a_fading_crystal_loses_structure_and_anisotropy():
    rng = np.random.default_rng(10)
    scans = [dose.pattern_summary(_dose_scan(rng, left), 1.0) for left in (1.0, 0.6, 0.0)]
    rows = dose.fading(scans, 5.0)
    assert [r["dose_after"] for r in rows] == [5.0, 10.0, 15.0]
    for name in ("structure", "anisotropy"):
        values = [r[name] for r in rows]
        assert values[1] / values[0] == pytest.approx(0.6, abs=0.08)
        assert values[2] < 0.15 * values[0]
    assert rows[0]["change"] == 0 and rows[2]["change"] > rows[1]["change"] > 0
    # the counts do not show it
    assert rows[0]["electrons_per_pattern"] == pytest.approx(rows[2]["electrons_per_pattern"], 0.01)


def _bragg(spots: int, electrons: float) -> np.ndarray:
    """A disc of 25 px and ``spots`` copies of it moved by wavelength / 5 A, 0.3 of its counts."""
    shift = 0.0196875 / 5.0 / (MRAD_PX * 1e-3)
    r = np.hypot(YY - 64, XX - 64)
    out = (r <= 25) + 0.02 * np.exp(-r / 40)
    for t in 0.3 + np.arange(spots) * 2 * np.pi / spots:
        dy, dx = shift * np.sin(t), shift * np.cos(t)
        out += 0.3 / spots * (np.hypot(YY - 64 - dy, XX - 64 - dx) <= 25)
    out = np.clip(smooth(out, 0.7), 0, None)
    return np.random.default_rng(13).poisson(out / out.sum() * electrons).astype(float)


def test_the_bragg_edge_shows_when_the_directions_are_many():
    edge = dose.ring_edges(_bragg(48, 1e8), Disc(64, 64, 25), [5.0, 4.0, 8.0, 1.0], MRAD_PX, KV)
    assert edge[5.0] > 4 * max(edge[4.0], edge[8.0])
    assert edge[1.0] is None  # off the detector


def test_the_bragg_edge_misses_one_row_and_sees_edges_in_noise():
    """The stated failures: two discs touch the circle at two points, and few counts look sharp."""
    disc = Disc(64, 64, 25)
    row = dose.ring_edges(_bragg(2, 1e8), disc, [5.0, 4.0], MRAD_PX, KV)
    assert row[5.0] < 1.5 * row[4.0]
    poor = dose.ring_edges(_bragg(48, 1e6), disc, [5.0, 2.9], MRAD_PX, KV)
    assert poor[2.9] > poor[5.0]  # there is no lattice at 2.9 A


# ---------------------------------------------------------------- the detector


def test_the_noise_power_gives_the_charge_spread():
    rng = np.random.default_rng(11)
    ideal = rng.poisson(0.5 * (R <= 50), (12, 20, 128, 128)).astype(float)
    k, power, mean = noise.noise_power(ideal * 500, 500.0)
    assert mean == pytest.approx(0.5, rel=0.02) and power == pytest.approx(np.ones(25), abs=0.08)
    k, power, _ = noise.noise_power(smooth(ideal, 0.4), 1.0)
    assert noise.psf_std(k, power) == pytest.approx(0.4, abs=0.03)
    with pytest.raises(ValueError, match="does not fit"):
        noise.noise_power(ideal, 1.0, half_px=45)


def test_a_moving_lattice_adds_noise_at_low_frequency_only(crystal):
    """The stated failure: below k = 0.1 the power is the specimen's, above it the detector's."""
    k, power, _ = noise.noise_power(crystal, 1.0, half_px=28)
    assert power[k < 0.06].max() > 2
    assert power[k > 0.15] == pytest.approx(1, abs=0.1)
    assert noise.psf_std(k, power) < 0.1


def test_rounding_shared_charge_loses_electrons_and_adds_noise():
    """Why counted frames read noisier: a charge split over pixels can round to nothing."""
    rng = np.random.default_rng(12)
    shared = smooth(rng.poisson(0.3 * (R <= 50), (12, 20, 128, 128)).astype(float), 0.4)
    _, analog, kept = noise.noise_power(shared, 1.0)
    _, counted, left = noise.noise_power(np.rint(shared), 1.0)
    assert left < 0.95 * kept
    assert counted[18:].mean() > 1.3 * analog[18:].mean()


# ---------------------------------------------------------------- the command line


def _run(capsys, *args: object) -> tuple[int, dict]:
    code = main([str(a) for a in args] + ["--json"])
    return code, json.loads(capsys.readouterr().out)


def test_the_commands_print_one_json_object(tmp_path, capsys, crystal, particle):
    raw = write_raw(tmp_path, crystal, "crystal")
    code, out = _run(capsys, "track", raw, "--step-a", 20, "--mrad-per-px", MRAD_PX)
    assert code == 0 and min(abs(a["d_a"] - 11) for a in out["aliases"]) < 0.15
    raw = write_raw(tmp_path, particle[0], "particle")
    code, out = _run(capsys, "crystals", raw, "--out", tmp_path / "c.npz")
    assert code == 0 and len(out["regions"]) == 1
    assert np.load(tmp_path / "c.npz")["score"].shape == (24, 24)
    code, out = _run(capsys, "maps", raw, "--window", "6:14,10:18")
    assert code == 0 and out["window_counts"] == pytest.approx(64 * 0.85 * 4000, rel=0.02)
    code, out = _run(capsys, "thickness", raw, "--mrad-per-px", MRAD_PX, "--kv", 300, "--atoms",
                     "6:1", "--molar-mass", 12.011, "--density", 2, "--vacuum", "0:5,0:24")
    want = -np.log(0.85) * out["mean_free_path_nm"]
    assert code == 0 and out["thickness_nm_p5_p50_p95"][2] == pytest.approx(want, rel=0.2)
    code, out = _run(capsys, "focus", raw, raw, "--nominal", 1)
    assert code == 2 and not out["ok"] and "--nominal" in out["error"]
    (tmp_path / "table.json").write_text('{"6": {"x": [1]}}', encoding="utf-8")
    code, out = _run(capsys, "thickness", raw, "--mrad-per-px", MRAD_PX, "--kv", 300, "--atoms",
                     "6:1", "--molar-mass", 12.011, "--density", 2, "--factors",
                     tmp_path / "table.json")
    assert code == 2 and "table" in out["error"]
    assert _run(capsys, "zone", raw, "--scan-bin", 0)[0] == 2
    assert main(["maps", str(tmp_path / "missing_scan_x2_y2.raw")]) == 2
    assert main(["maps", str(raw)]) == 0
