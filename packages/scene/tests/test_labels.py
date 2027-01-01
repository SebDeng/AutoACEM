"""Labels: the instance map, the class maps, the table, and visibility at the view's dose.

The visibility label is checked against what it claims to be: over many noisy
realisations drawn by the detector models, the empirical two-sample matched
filter (the true template, from rendering the same place with and without the
feature, against the background estimated from the noisy ring around it) must
agree with the label's SNR within x/1.3, in STEM (probe blur before the noise,
fast-axis filter, read noise, excess noise) and in TEM (camera PSF after the
noise, 16-count quantisation; and the ideal observer for an object of one pixel,
which a PSF after the noise does not hide).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from _timing import Clock
from _toy_world import ToyWorld
from autoacem_scene import detectors, imaging, labels, raster
from autoacem_scene.types import (
    CameraResponse,
    Grid,
    Instance,
    StemDetector,
    StemOptics,
    StemResponse,
    TemOptics,
)

HAADF = (StemDetector("HAADF", 61e-3, 200e-3),)
THREE = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)


def _inst(i: int, parent: int, cls: str, pix: object, w: object, **attrs: object) -> Instance:
    return Instance(
        i, parent, cls, dict(attrs), np.asarray(pix, np.int64), np.asarray(w, np.float32)
    )


def _disc(grid: Grid, cx_px: float, cy_px: float, r_px: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = grid.pixel_to_world(cx_px, cy_px)
    return raster.disc_coverage(grid, float(x), float(y), r_px * grid.pixel_m)


# ---------------------------------------------------------------------------------------------
# vocabulary, maps, table
# ---------------------------------------------------------------------------------------------


def test_vocabulary_is_the_contract() -> None:
    assert labels.VOCABULARY == (
        "vacuum",
        "grid_bar",
        "square",
        "support_aC",
        "support_SiNx",
        "support_broken",
        "hole",
        "film_1L",
        "film_2L",
        "film_few",
        "flake_multi",
        "fold",
        "scroll",
        "curled_edge",
        "wrinkle",
        "tear",
        "pmma",
        "bubble",
        "particle",
        "contamination",
        "lamella",
        "thin_window",
        "carrier",
        "post",
        "label_mark",
        "pt_cap",
        "weld",
        "redeposition",
        "aggregate",
        "agglomerate",
        "coffee_ring",
        "residue",
        "salt_crystal",
        "dust",
        "island",
        # MEMS-chip world (version 5; its residue is version 4's)
        "chip_frame",
        "membrane",
        "window",
        "heater",
        "electrode",
        "lead",
        "viewing_hole",
        "flake",
        "crack",
        # layered lamellae (version 6)
        "layer",
        "interface",
        "metal_line",
        "via",
        "gate",
        "pore",
        "contact",
        # --- thinned_disc (version 7; its crack is version 5's) ---
        "disc",
        "perforation",
        "thin_area",
        "grain",
        "twin",
        "precipitate",
        "etch_pit",
        # films on chips and TMD morphologies (version 8)
        "domain",
        "heterostack",
        "burn_crater",  # particles_on_film (version 9)
        # microtome_sections (version 10; its domain is version 8's)
        "slot",
        "support_formvar",
        "ribbon",
        "section",
        "chatter",
        "knife_mark",
        "pull_out",
        "debris",
        "roi",
        # grid catalogue (version 11; its slot is version 10's)
        "finder_mark",
        "orientation_mark",
        # support-film products (version 12)
        "support_Au",
        "support_metal",
        "support_oxide",
        "support_graphene",
        "support_GO",
        # lift-out templates (version 13; its electrode and lead are version 5's)
        "post_label",
        "fiducial",
        "index_mark",  # window-layout templates (version 14)
    )
    assert labels.VOCABULARY_VERSION == 14
    assert labels.CLASS_INDEX["vacuum"] == 0
    assert all(labels.VOCABULARY[i] == c for c, i in labels.CLASS_INDEX.items())
    assert len(labels.VOCABULARY) < 256  # fits the uint8 class map


def test_instance_map_deepest_wins_and_half_coverage() -> None:
    grid = Grid(20, 20, 10e-9)
    all_px = np.arange(400)
    sq = _inst(10, 0, "square", all_px, np.ones(400))
    film = _inst(20, 10, "film_1L", all_px[:200], np.ones(200))  # rows 0-9
    part = _inst(30, 20, "particle", *_disc(grid, 5, 5, 3))
    # listed child-first: depth, not list order, decides
    imap = labels.instance_map([part, film, sq], grid)
    assert imap.dtype == np.int32 and imap.shape == grid.shape
    assert imap[5, 5] == 30 and imap[0, 19] == 20 and imap[15, 15] == 10
    cover = dict(zip(part.pixels.tolist(), part.weights.tolist(), strict=True))
    for p, w in cover.items():
        if w >= 0.5:
            assert imap.flat[p] == 30
        else:
            assert imap.flat[p] == 20  # the parent keeps pixels the particle covers < half


def test_instance_map_equal_depth_later_wins() -> None:
    grid = Grid(6, 6, 10e-9)
    a = _inst(1, 0, "particle", [7, 8], [1.0, 1.0])
    b = _inst(2, 0, "particle", [8, 9], [1.0, 1.0])
    imap = labels.instance_map([a, b], grid)
    assert imap.flat[7] == 1 and imap.flat[8] == 2 and imap.flat[9] == 2


def test_lines_claim_the_pixels_they_touch_and_bands_widen() -> None:
    grid = Grid(40, 40, 20e-9)
    pix, mass = raster.line_mass(
        grid, np.array([[-300e-9, 13e-9], [300e-9, 13e-9]]), raster.wrinkle_profile(2e-9)
    )
    line = _inst(5, 0, "wrinkle", pix, mass, line_mass_layer_nm=4.0)
    assert labels.is_line(line)
    assert float(mass.max()) < 0.5  # a mass share, far below "half a pixel"
    imap = labels.instance_map([line], grid)
    assert set(np.flatnonzero(imap == 5).tolist()) == set(pix[mass > 0].tolist())
    wide = labels.instance_map([line], grid, min_line_px=3)
    rows = np.unique(np.flatnonzero(wide == 5) // grid.nx)
    assert rows.size >= 3
    assert np.count_nonzero(wide == 5) > np.count_nonzero(imap == 5)


def test_subpixel_object_still_claims_a_pixel() -> None:
    grid = Grid(10, 10, 10e-9)
    tiny = _inst(3, 0, "particle", *_disc(grid, 4.5, 4.5, 0.3))
    assert tiny.weights.max() < 0.5
    imap = labels.instance_map([tiny], grid)
    assert np.count_nonzero(imap == 3) >= 1


def test_semantic_map() -> None:
    grid = Grid(8, 8, 10e-9)
    sq = _inst(1, 0, "square", np.arange(32), np.ones(32))
    hole = _inst(2, 1, "hole", [0, 1], [1.0, 1.0])
    sem = labels.semantic_map([sq, hole], grid)
    assert sem.dtype == np.uint8
    assert sem.flat[0] == labels.CLASS_INDEX["hole"]
    assert sem.flat[5] == labels.CLASS_INDEX["square"]
    assert sem.flat[40] == labels.CLASS_INDEX["vacuum"]
    with pytest.raises(ValueError, match="VOCABULARY"):
        labels.semantic_map([_inst(9, 0, "unicorn", [0], [1.0])], grid)


def test_instance_table_is_json() -> None:
    grid = Grid(8, 8, 10e-9)
    a = _inst(1, 0, "particle", [0, 1, 2], [1.0, 0.5, 0.0], diameter_nm=np.float32(3.5))
    a.attrs["weird"] = float("nan")
    a.attrs["vec"] = np.array([1, 2])
    labels.instance_visibility(
        [a], np.ones(grid.shape, np.float32), np.ones(grid.shape, np.float32), grid, "HAADF"
    )
    table = labels.instance_table([a])
    text = json.dumps(table, allow_nan=False)
    row = json.loads(text)[0]
    assert row["id"] == 1 and row["parent_id"] == 0 and row["cls"] == "particle"
    assert row["n_pixels"] == 2
    assert row["attrs"]["weird"] is None and row["attrs"]["vec"] == [1, 2]
    assert row["attrs"]["visible_HAADF"] in (0, 1, -1)


def test_bad_ids_are_refused() -> None:
    grid = Grid(4, 4, 10e-9)
    with pytest.raises(ValueError, match="reserved"):
        labels.instance_map([_inst(0, 0, "square", [0], [1.0])], grid)
    with pytest.raises(ValueError, match="duplicate"):
        labels.instance_map([_inst(1, 0, "square", [0], [1.0])] * 2, grid)
    with pytest.raises(ValueError, match="int32"):
        labels.instance_map([_inst(2**40, 0, "square", [0], [1.0])], grid)
    with pytest.raises(ValueError, match="outside"):
        labels.instance_map([_inst(1, 0, "square", [16], [1.0])], grid)


# ---------------------------------------------------------------------------------------------
# visibility: the formula
# ---------------------------------------------------------------------------------------------


def _flat_scene(contrast: float, bg: float = 100.0, var: float = 50.0, r: float = 6.0):
    """A disc instance of uniform ``contrast`` on a uniform parent, no blur."""
    grid = Grid(48, 48, 10e-9)
    parent = _inst(1, 0, "film_1L", np.arange(grid.nx * grid.ny), np.ones(grid.nx * grid.ny))
    pix, cov = _disc(grid, 24, 24, r)
    child = _inst(2, 1, "particle", pix, cov)
    lam = np.full(grid.shape, bg, np.float32)
    raster.accumulate(lam, pix, cov * np.float32(contrast))
    return grid, [parent, child], lam, np.full(grid.shape, var, np.float32)


def _ring(grid: Grid, pixels: np.ndarray, r: int = 3) -> np.ndarray:
    """Flat pixels within ``r`` px (Chebyshev) of ``pixels``, not in them: the label's ring."""
    m = np.zeros(grid.shape, bool)
    m.flat[pixels] = True
    p = np.pad(m, r)
    out = np.zeros_like(m)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            out |= p[r + di : r + di + grid.ny, r + dj : r + dj + grid.nx]
    return np.flatnonzero(out & ~m)


def _two_sample(beta: float, w: np.ndarray, var: float, n_ref: int) -> float:
    """The label's formula for a uniform background: beta^2 S2 / (1 + U^2 V / (N S2))."""
    s2 = float(np.sum(w.astype(np.float64) ** 2)) / var
    u = float(np.sum(w.astype(np.float64))) / var
    return abs(beta) * math.sqrt(s2 / (1.0 + u * u * var / (n_ref * s2)))


def test_snr_is_the_two_sample_matched_filter() -> None:
    grid, (parent, child), lam, var = _flat_scene(contrast=6.0)
    labels.instance_visibility([parent, child], lam, var, grid, "X")
    n_ref = _ring(grid, child.pixels).size
    expect = _two_sample(6.0, child.weights, 50.0, n_ref)
    assert child.attrs["snr_X"] == pytest.approx(expect, rel=1e-4)
    one_sample = 6.0 * math.sqrt(float(np.sum(child.weights.astype(np.float64) ** 2)) / 50.0)
    assert expect < one_sample / 1.2  # the reference's own noise counts
    assert expect > 5.0
    assert child.attrs["visible_X"] == 1
    # the parent fills the view: no reference, no verdict
    assert math.isnan(parent.attrs["snr_X"]) and parent.attrs["visible_X"] == -1


@pytest.mark.parametrize(("snr", "flag"), [(2.0, 0), (4.0, -1), (6.0, 1)])
def test_visible_flag_bands(snr: float, flag: int) -> None:
    grid, insts, lam, var = _flat_scene(contrast=1.0)
    child = insts[1]
    unit = _two_sample(1.0, child.weights, 50.0, _ring(grid, child.pixels).size)
    grid, insts, lam, var = _flat_scene(contrast=snr / unit)
    labels.instance_visibility(insts, lam, var, grid, "X", lo=3.0, hi=5.0)
    assert insts[1].attrs["snr_X"] == pytest.approx(snr, rel=1e-3)
    assert insts[1].attrs["visible_X"] == flag


def test_texture_inside_an_instance_is_not_its_signal() -> None:
    """A region with zero mean contrast but strong texture is not 'visible'.

    The literal sum of squared deviations would call this region visible at SNR
    ~16: the projection on the instance's own footprint does not.
    """
    grid = Grid(64, 64, 10e-9)
    n = grid.nx * grid.ny
    parent = _inst(1, 0, "support_aC", np.arange(n), np.ones(n))
    inside = np.zeros(grid.shape, bool)
    inside[16:48, 16:48] = True
    child = _inst(2, 1, "film_1L", np.flatnonzero(inside), np.ones(int(inside.sum())))
    rng = np.random.default_rng(0)
    lam = np.full(grid.shape, 100.0, np.float32)
    lam[inside] += rng.choice([-5.0, 5.0], size=int(inside.sum())).astype(np.float32)
    lam[inside] -= lam[inside].mean() - 100.0
    var = np.full(grid.shape, 100.0, np.float32)
    labels.instance_visibility([parent, child], lam, var, grid, "X")
    literal = math.sqrt(float(np.sum((lam[inside] - 100.0) ** 2) / 100.0))
    assert literal > 10.0
    assert child.attrs["snr_X"] < 0.5
    assert child.attrs["visible_X"] == 0


def test_children_do_not_make_their_parent_visible() -> None:
    grid = Grid(64, 64, 10e-9)
    n = grid.nx * grid.ny
    support = _inst(1, 0, "support_aC", np.arange(n), np.ones(n))
    region = np.zeros(grid.shape, bool)
    region[:, 32:] = True
    film = _inst(2, 1, "film_1L", np.flatnonzero(region), np.ones(int(region.sum())))
    pix, cov = _disc(grid, 48, 32, 5)
    part = _inst(3, 2, "particle", pix, cov)
    lam = np.full(grid.shape, 100.0, np.float32)
    lam[region] += 0.2  # the film itself: barely there
    raster.accumulate(lam, pix, cov * np.float32(80.0))  # a heavy particle on it
    var = np.full(grid.shape, 100.0, np.float32)
    labels.instance_visibility([support, film, part], lam, var, grid, "X")
    assert part.attrs["visible_X"] == 1
    assert film.attrs["snr_X"] < 2.0  # 0.2 e over 2048 px at var 100: ~0.9


def test_no_reference_in_the_frame_means_ignore() -> None:
    """A region filling the view, or one whose surroundings belong to no relative of it,
    has nothing in the frame to be seen against: NaN, verdict -1, whatever its level."""
    grid = Grid(16, 16, 10e-9)
    n = grid.nx * grid.ny
    everything = _inst(1, 0, "square", np.arange(n), np.ones(n))
    lam = np.full(grid.shape, 50.0, np.float32)
    lam[:, :8] += 30.0  # strong structure inside it changes nothing
    labels.instance_visibility([everything], lam, lam, grid, "X")
    assert math.isnan(everything.attrs["snr_X"]) and everything.attrs["visible_X"] == -1
    row = labels.instance_table([everything])[0]
    assert row["attrs"]["snr_X"] is None
    # a film filling its square, the square's neighbours bars (another root's pixels)
    bar = np.zeros(grid.shape, bool)
    bar[:, 12:] = True
    sq = _inst(10, 0, "square", np.flatnonzero(~bar), np.ones(int((~bar).sum())))
    grid_bar = _inst(11, 0, "grid_bar", np.flatnonzero(bar), np.ones(int(bar.sum())))
    film = _inst(12, 10, "film_1L", np.flatnonzero(~bar), np.ones(int((~bar).sum())))
    lam = np.where(bar, 0.0, 400.0).astype(np.float32)
    labels.instance_visibility([sq, grid_bar, film], lam, lam + 1.0, grid, "X")
    assert film.attrs["visible_X"] == -1
    assert sq.attrs["visible_X"] == 1  # the square IS seen, against its bars


def test_a_symmetric_fold_is_visible_at_high_dose() -> None:
    """A fold doubles one strip and vacates the next: its template is +1 / -1 and its
    contrast pattern does not cancel itself (it did when weights lost their sign)."""
    grid = Grid(64, 64, 10e-9)
    n = grid.nx * grid.ny
    film = _inst(1, 0, "film_1L", np.arange(n), np.ones(n))
    plus = np.zeros(grid.shape, bool)
    minus = np.zeros(grid.shape, bool)
    plus[10:54, 28:32] = True
    minus[10:54, 32:36] = True
    pix = np.concatenate([np.flatnonzero(plus), np.flatnonzero(minus)])
    w = np.concatenate([np.ones(int(plus.sum())), -np.ones(int(minus.sum()))])
    fold = _inst(2, 1, "fold", pix, w)
    lam = np.full(grid.shape, 60.0, np.float32)
    lam[plus] += 2.6
    lam[minus] -= 2.6
    var = lam.copy()
    labels.instance_visibility([film, fold], lam, var, grid, "X")
    oracle = math.sqrt(float(np.sum(2.6**2 / var[plus | minus])))
    assert fold.attrs["visible_X"] == 1
    # the template sums to zero: the reference's noise does not enter
    assert fold.attrs["snr_X"] == pytest.approx(oracle, rel=0.02)
    imap = labels.instance_map([film, fold], grid)
    assert np.all(imap[plus | minus] == 2)  # both strips are the fold's


def test_background_is_matched_by_substrate() -> None:
    """A film over a holey support, torn in the middle: holes under the film are darker
    than the support in HAADF, and the tear's reference holds a different hole fraction.
    Grouped by substrate, the film is judged by its own (zero) contrast, not by holes."""
    grid = Grid(96, 96, 10e-9)
    n = grid.nx * grid.ny
    yy, xx = np.mgrid[0:96, 0:96]
    holes = ((xx % 24 - 12) ** 2 + (yy % 24 - 12) ** 2) < 49  # 7 px radius, 24 px pitch
    tear = (xx >= 40) & (xx < 64)
    sq = _inst(1, 0, "square", np.arange(n), np.ones(n))
    sup = _inst(2, 1, "support_aC", np.flatnonzero(~holes), np.ones(int((~holes).sum())))
    hole_insts = []
    lab = np.zeros(grid.shape, int)
    k = 0
    for cy in range(12, 96, 24):
        for cx in range(12, 96, 24):
            m = ((xx - cx) ** 2 + (yy - cy) ** 2) < 49
            k += 1
            lab[m] = k
            hole_insts.append(_inst(100 + k, 1, "hole", np.flatnonzero(m), np.ones(int(m.sum()))))
    film_px = np.flatnonzero(~tear)
    film = _inst(3, 2, "film_1L", film_px, np.ones(film_px.size))
    tear_i = _inst(4, 3, "tear", np.flatnonzero(tear), np.ones(int(tear.sum())))
    lam = np.where(holes, 5.0, 200.0).astype(np.float32)  # HAADF: holes dark
    insts = [sq, sup, *hole_insts, film, tear_i]
    labels.instance_visibility(insts, lam, lam + 1.0, grid, "X")
    assert film.attrs["snr_X"] < 0.5  # no film contrast at all here
    # the support is seen against its holes (which the film over them claims in the
    # instance map: the substrate's rings are read on the substrate map)
    assert sup.attrs["visible_X"] == 1
    assert all(h.attrs["visible_X"] == 1 for h in hole_insts)
    smap = labels.substrate_map(insts, grid)
    assert np.all(smap[holes] == labels.CLASS_INDEX["hole"])
    assert np.all(smap[~holes] == labels.CLASS_INDEX["support_aC"])
    sem = labels.semantic_map(insts, grid)
    assert np.all(sem[holes & ~tear] == labels.CLASS_INDEX["film_1L"])  # film over holes
    # a film that does carry contrast is seen over both substrates
    lam2 = lam.copy()
    lam2[~tear] += np.where(holes[~tear], 4.0, 6.0).astype(np.float32)
    labels.instance_visibility(insts, lam2, lam2 + 1.0, grid, "X")
    assert film.attrs["visible_X"] == 1


def test_scale_keeps_the_dark_half_out_of_the_score() -> None:
    """TEM: an instance half outside the illuminated disc has no contrast in its dark
    half, and the dark pixels' small variance must not turn that into a signal."""
    grid = Grid(64, 64, 10e-9)
    n = grid.nx * grid.ny
    parent = _inst(1, 0, "support_aC", np.arange(n), np.ones(n))
    region = np.zeros(grid.shape, bool)
    region[16:48, 8:56] = True
    child = _inst(2, 1, "film_1L", np.flatnonzero(region), np.ones(int(region.sum())))
    illum = np.zeros(grid.shape, np.float32)
    illum[:, :40] = 1.0  # two thirds of it lit
    lam = (200.0 * illum).astype(np.float32)
    var = lam + 0.5  # read noise only where it is dark
    labels.instance_visibility([parent, child], lam, var, grid, "BF")
    assert child.attrs["snr_BF"] > 10.0  # without the scale: a "contrast" of -67 e
    labels.instance_visibility([parent, child], lam, var, grid, "BF", scale=illum)
    assert child.attrs["snr_BF"] < 0.5


def test_equal_depth_the_smaller_instance_wins_a_pixel() -> None:
    grid = Grid(20, 20, 10e-9)
    film = _inst(1, 0, "film_1L", np.arange(400), np.ones(400))
    part = _inst(2, 1, "particle", [205, 206], [1.0, 1.0])
    contam = _inst(3, 1, "contamination", np.arange(100, 300), np.ones(200))
    imap = labels.instance_map([film, part, contam], grid)  # contamination listed last
    assert imap.flat[205] == 2 and imap.flat[150] == 3


def test_blur_lowers_the_snr_of_a_thin_line() -> None:
    grid = Grid(64, 64, 20e-9)
    n = grid.nx * grid.ny
    film = _inst(1, 0, "film_1L", np.arange(n), np.ones(n))
    pix, mass = raster.line_mass(
        grid, np.array([[-500e-9, 3e-9], [500e-9, 3e-9]]), raster.scroll_profile(20e-9, 2)
    )
    line = _inst(2, 1, "scroll", pix, mass, line_mass_layer_nm=1.0)
    sharp = np.full(grid.shape, 20.0, np.float32)
    raster.accumulate(sharp, pix, mass * np.float32(30.0))
    var = np.full(grid.shape, 20.0, np.float32)
    snrs = []
    for blur in (0.0, 1.0, 3.0):
        blurred = detectors.gaussian_blur(sharp, blur)
        labels.instance_visibility(
            [film, line], blurred, var, grid, "X", expected_sharp=sharp, blur_px=blur
        )
        snrs.append(line.attrs["snr_X"])
    assert snrs[0] > snrs[1] > snrs[2] > 0.0


# ---------------------------------------------------------------------------------------------
# visibility against the physics and the noise
# ---------------------------------------------------------------------------------------------


def _stem_channel(world: ToyWorld, grid: Grid, optics: StemOptics, name: str, resp: StemResponse):
    sharp = imaging.stem_expected(world.render(grid), optics, phases=world.phases())[name]
    sigma = imaging.probe_sigma_px(optics, grid)
    blurred = detectors.gaussian_blur(sharp, sigma)
    sig_e = math.sqrt(resp.read_noise_e**2 + (resp.quant_step / resp.gain_counts_per_e) ** 2 / 12)
    var = detectors.noise_variance_e(blurred, resp.excess_f, sig_e)
    return sharp, blurred, var, sigma


def test_heavy_feature_visible_monolayer_line_invisible_at_survey_dose() -> None:
    """The column's survey frame: 256 px over 22.4 um, 40 pA, 1 us (250 e/px), HAADF."""
    world = ToyWorld(0, {})
    grid = Grid(256, 256, 22.4e-6 / 256)
    optics = StemOptics(
        300e3, 30e-3, THREE, current_a=40e-12, dwell_s=1e-6, probe_sigma_m=1.5 * grid.pixel_m
    )
    resp = StemResponse(gain_counts_per_e=30.0, read_noise_e=1.0, excess_f=1.2)
    mm = world.render(grid)
    insts = [i for i in mm.instances if i.pixels.size]
    channels = {}
    for d in THREE:
        sharp, blurred, var, sigma = _stem_channel(world, grid, optics, d.name, resp)
        channels[d.name] = labels.Channel(blurred, var, sharp, sigma)
    labels.visibility(insts, grid, channels)
    by = {i.cls: i for i in insts}
    assert by["particle"].attrs["visible_HAADF"] == 1  # 30 nm of Au, 400 nm across
    assert by["wrinkle"].attrs["visible_HAADF"] == 0  # a 2 nm monolayer wrinkle
    assert by["wrinkle"].attrs["snr_HAADF"] < 0.1
    assert by["film_1L"].attrs["visible_DF-S"] == 0  # monolayer graphene on DF-S: blind
    assert by["hole"].attrs["visible_HAADF"] == 1


def _empirical_snr(
    template: np.ndarray, var: np.ndarray, ring: np.ndarray, with_f: list, without: list
) -> float:
    """Two-sample matched filter on noisy frames: the template against the ring's mean."""
    t = template.astype(np.float64) / var
    u = float(t.sum())

    def stat(x: np.ndarray) -> float:
        return float(np.sum(t * x) - u * x.ravel()[ring].mean())

    a = np.array([stat(x) for x in with_f])
    b = np.array([stat(x) for x in without])
    return float((a.mean() - b.mean()) / b.std())


def test_stem_snr_matches_noisy_realisations() -> None:
    """Probe blur before the noise, compound Poisson, fast-axis filter, read noise."""
    spec = {"particle_phase": "a-C", "particle_nm": 25.0, "particle_r_nm": 100.0}
    with_p, without = ToyWorld(0, spec), ToyWorld(0, {**spec, "particle": False})
    grid = Grid(64, 64, 20e-9, center_x_m=3e-6, center_y_m=3e-6)
    optics = StemOptics(
        300e3, 30e-3, HAADF, current_a=250e-12, dwell_s=1e-6, probe_sigma_m=1.2 * grid.pixel_m
    )
    resp = StemResponse(
        gain_counts_per_e=4.0, offset_counts=200.0, read_noise_e=1.0, excess_f=1.3, fir_lag1=0.4
    )
    sharp, blurred, var, sigma = _stem_channel(with_p, grid, optics, "HAADF", resp)
    sharp0, base, _, _ = _stem_channel(without, grid, optics, "HAADF", resp)
    insts = [i for i in with_p.render(grid).instances if i.pixels.size]
    sig_e = math.sqrt(resp.read_noise_e**2 + (resp.quant_step / resp.gain_counts_per_e) ** 2 / 12)
    channel = labels.Channel(blurred, var, sharp, sigma, fast_axis_lag1=resp.fir_lag1,
                             readout_var_e=sig_e**2)  # fmt: skip
    labels.visibility(insts, grid, {"HAADF": channel})
    part = next(i for i in insts if i.cls == "particle")
    label = part.attrs["snr_HAADF"]
    assert 5.0 < label < 20.0  # a test that means something
    rng = np.random.default_rng(11)

    def frames(image: np.ndarray) -> list:
        return [
            (detectors.stem_counts(image, resp, rng, sigma)[0] - resp.offset_counts)
            / resp.gain_counts_per_e
            for _ in range(600)
        ]

    emp = _empirical_snr(blurred - base, var, _ring(grid, part.pixels), frames(sharp), frames(sharp0))
    assert 1 / 1.3 < label / emp < 1.3


def _tem_scene(spec: dict, cam: CameraResponse):
    with_p, without = ToyWorld(0, spec), ToyWorld(0, {**spec, "particle": False})
    grid = Grid(64, 64, 20e-9, center_x_m=3e-6, center_y_m=3e-6)
    optics = TemOptics(300e3, 3e-3, 1e-9, 0.04, 20e-6, (3e-6, 3e-6))
    sharp = imaging.tem_expected(with_p.render(grid), optics, phases=with_p.phases())
    sharp0 = imaging.tem_expected(without.render(grid), optics, phases=with_p.phases())
    sig_e = math.sqrt(
        cam.read_noise_e**2 + (cam.quant_step / cam.gain_counts_per_e) ** 2 / 12
    )
    var = detectors.noise_variance_e(sharp, 1.0, sig_e)
    insts = [i for i in with_p.render(grid).instances if i.pixels.size]
    # as render.render_view: the PSF acts after the noise, so it is not in the template;
    # it acts before the read noise, so the label takes the information it leaves
    channel = labels.Channel(sharp, var, sharp, 0.0, post_blur_px=cam.psf_sigma_px,
                             readout_var_e=sig_e**2)  # fmt: skip
    labels.visibility(insts, grid, {"BF": channel})
    part = next(i for i in insts if i.cls == "particle")
    rng = np.random.default_rng(12)

    def frames(image: np.ndarray) -> list:
        return [
            (detectors.camera_counts(image, cam, rng)[0] - cam.offset_counts)
            / cam.gain_counts_per_e
            for _ in range(800)
        ]

    return grid, part, sharp, sharp0, var, frames(sharp), frames(sharp0)


def test_tem_snr_matches_noisy_realisations() -> None:
    """Camera PSF after the noise, read noise, the FluCam's 16-count steps."""
    cam = CameraResponse(
        gain_counts_per_e=8.0,
        offset_counts=100.0,
        read_noise_e=2.0,
        psf_sigma_px=1.5,
        quant_step=16.0,
        clip_max=65520.0,
    )
    spec = {"particle_phase": "a-C", "particle_nm": 10.0, "particle_r_nm": 160.0}
    grid, part, sharp, sharp0, var, a, b = _tem_scene(spec, cam)
    label = part.attrs["snr_BF"]
    assert 5.0 < label < 20.0
    # a particle 16 px across: the blurred template is close to the ideal filter
    t = detectors.gaussian_blur(sharp, cam.psf_sigma_px) - detectors.gaussian_blur(
        sharp0, cam.psf_sigma_px
    )
    emp = _empirical_snr(t, var, _ring(grid, part.pixels), a, b)
    assert 1 / 1.3 < label / emp < 1.3


def test_tem_label_is_the_ideal_observer_for_a_one_pixel_object() -> None:
    """A PSF after the noise is invertible: undoing it recovers the shot noise exactly,
    so a one-pixel particle is as visible as without it, which the label says. A matched
    filter on the blurred frames sees less (a 1-px case: 0.58 vs 1.34)."""
    cam = CameraResponse(read_noise_e=0.0, psf_sigma_px=1.2, quant_step=0.0, clip_max=1e9)
    spec = {"particle_phase": "Au", "particle_nm": 6.0, "particle_r_nm": 11.3}
    grid, part, sharp, sharp0, var, a, b = _tem_scene(spec, cam)
    label = part.attrs["snr_BF"]
    assert 1.5 < label < 8.0
    bv = labels._blur_matrix(grid.ny, cam.psf_sigma_px)
    bh = labels._blur_matrix(grid.nx, cam.psf_sigma_px)

    def undo(x: np.ndarray) -> np.ndarray:
        return np.linalg.solve(bv, np.linalg.solve(bh, x.astype(np.float64).T).T)

    ring = _ring(grid, part.pixels)
    ideal = _empirical_snr(sharp - sharp0, var, ring, [undo(x) for x in a], [undo(x) for x in b])
    assert 1 / 1.15 < label / ideal < 1.15
    t = detectors.gaussian_blur(sharp, cam.psf_sigma_px) - detectors.gaussian_blur(
        sharp0, cam.psf_sigma_px
    )
    blurred_filter = _empirical_snr(t, var, ring, a, b)
    assert blurred_filter < 0.85 * label


def _ideal_information(t: np.ndarray, d: float, sig2: float, apply) -> float:
    """The ideal observer's information on a template ``t`` recorded as y = H(s + n) + r:
    (H t)^T (H D H^T + sig2 I)^-1 (H t), counting noise of variance ``d`` per pixel, white
    readout noise ``sig2`` after the filter ``apply`` (dense: the small window's every
    pixel)."""
    n = t.size
    h = np.empty((n, n))
    for j in range(n):
        e = np.zeros(t.size, np.float32)
        e[j] = 1.0
        h[:, j] = np.asarray(apply(e.reshape(t.shape)), np.float64).ravel()
    ht = h @ t.ravel().astype(np.float64)
    cov = d * (h @ h.T) + sig2 * np.eye(n)
    return float(ht @ np.linalg.solve(cov, ht))


def _post_scene(size: int | tuple[int, int, int, int], n: int = 24):
    """A size x size particle of 2 e contrast in the middle of a uniform film, or one filling
    the box ``size`` = (r0, r1, c0, c1)."""
    grid = Grid(n, n, 10e-9)
    film = _inst(1, 0, "film_1L", np.arange(n * n), np.ones(n * n))
    m = np.zeros(grid.shape, bool)
    if isinstance(size, tuple):
        m[size[0] : size[1], size[2] : size[3]] = True
    else:
        m[n // 2 - size // 2 : n // 2 - size // 2 + size, n // 2 - 1 : n // 2 - 1 + size] = True
    part = _inst(2, 1, "particle", np.flatnonzero(m), np.ones(int(m.sum())))
    lam = np.full(grid.shape, 40.0, np.float32)
    lam[m] += 2.0
    return grid, [film, part], lam, m.astype(np.float64)


def _post_filter(kind: str):
    """(the recording's filter after the noise, its ``labels.Channel`` keywords): the TEM
    camera's PSF (``psf``) or the STEM fast-axis filter (``fast``)."""
    if kind == "psf":
        sigma = 1.5

        def apply(x: np.ndarray) -> np.ndarray:
            return detectors.gaussian_blur(x, sigma)

        return apply, {"post_blur_px": sigma}
    lag1 = 0.47

    def apply(x: np.ndarray) -> np.ndarray:
        return detectors.fast_axis_filter(x, lag1, axis=1)

    return apply, {"fast_axis_lag1": lag1}


def _post_ratio(insts, grid: Grid, lam: np.ndarray, var: np.ndarray, post: dict,
                sig2: float) -> tuple[float, float]:  # fmt: skip
    """(the particle's SNR with the filter after the noise over its SNR without, that SNR)."""
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var)})
    blind = insts[1].attrs["snr_X"]
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var, **post, readout_var_e=sig2)})
    return insts[1].attrs["snr_X"] / blind, blind


@pytest.mark.parametrize("one_by_one", [False, True], ids=["batched", "one_by_one"])
@pytest.mark.parametrize(
    ("kind", "size", "d", "sig2"),
    [("psf", 1, 30.0, 4.0), ("psf", 1, 1.5, 4.0), ("psf", 3, 30.0, 4.0), ("psf", 8, 30.0, 4.0),
     ("psf", 1, 30.0, 0.05), ("fast", 1, 5.0, 2.25), ("fast", 3, 5.0, 2.25),
     ("fast", 1, 0.5, 9.0)],
)  # fmt: skip
def test_the_label_takes_what_filters_before_the_readout_noise_leave(
    monkeypatch: pytest.MonkeyPatch, one_by_one: bool, kind: str, size: int, d: float,
    sig2: float,
) -> None:  # fmt: skip
    """Read and quantisation noise enter AFTER the TEM
    camera's PSF and the STEM fast-axis filter, so those filters are not invertible on the
    recording: above the frequency where |H|^2 D falls below sigma^2 the template's
    information is lost. Taking them as invertible would over-state sub-PSF
    features' SNR up to ~2.6x on TEM views. The label's own-information term
    matches the ideal observer's (counting noise -> filter -> white readout noise), and
    with no readout noise the filter stays invertible (nothing lost). Batched and one by one
    (the path of instances too large for a window) alike: these particles are uniform and
    fill their box."""
    if one_by_one:
        monkeypatch.setattr(labels, "_BATCH_SIDES", ())
    grid, insts, lam, t = _post_scene(size)
    var = np.full(grid.shape, d + sig2, np.float32)
    apply, post = _post_filter(kind)
    ratio, blind = _post_ratio(insts, grid, lam, var, post, sig2)
    # the reference's noise term is the same in both: the ratio is the own information's
    ideal = math.sqrt(_ideal_information(t, d, sig2, apply) / float(np.sum(t * t) / (d + sig2)))
    assert ratio == pytest.approx(ideal, rel=0.01)
    if kind == "psf" and size == 1 and d > sig2:
        assert ideal < 1 / 1.4  # what the label over-stated before
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var, **post, readout_var_e=0.0)})
    assert insts[1].attrs["snr_X"] == blind  # no readout noise: the filter is invertible


@pytest.mark.parametrize(
    ("kind", "box", "rel"),
    [("psf", (12, 13, 6, 18), 0.01),  # a straight 1 px line along a row
     ("psf", (6, 18, 12, 13), 0.01),  # and along a column
     ("fast", (12, 13, 6, 18), 0.01),
     ("fast", (6, 18, 12, 13), 0.01),  # across the fast axis: every pixel a step
     ("fast", (10, 13, 0, 24), 0.01),  # whole rows: the fast axis leaves them as they are
     ("fast", (10, 13, 12, 24), 0.01),  # cut by the view's last column
     ("psf", (10, 13, 0, 24), 0.03),  # cut by the view's first and last columns
     ("psf", (10, 13, 0, 12), 0.03)],  # cut by the first
)  # fmt: skip
def test_a_filled_rectangle_keeps_the_share_its_edges_leave(
    kind: str, box: tuple[int, int, int, int], rel: float
) -> None:
    """One by one, a uniform template filling its box does not keep all its information
    under the filters after the noise. With no blur before the noise (TEM) the box is any
    filled rectangle's, and for a straight 1 px line longer than a batch window the ideal
    observer has SNR x 0.55. The template keeps all only where the view's edges stop the filter
    (whole rows under the fast axis, which starts each row at steady state; the whole view under
    the PSF), and takes the ideal observer's share elsewhere; where the view's edge cuts a template
    the share is within a few per cent (``labels._post_info``). On this 24 px view each of these
    goes one by one (its box and ring overflow a 16 px window)."""
    d, sig2 = 30.0, 4.0
    grid, insts, lam, t = _post_scene(box)
    var = np.full(grid.shape, d + sig2, np.float32)
    apply, post = _post_filter(kind)
    ratio, _ = _post_ratio(insts, grid, lam, var, post, sig2)
    ideal = math.sqrt(_ideal_information(t, d, sig2, apply) / float(np.sum(t * t) / (d + sig2)))
    assert ratio == pytest.approx(ideal, rel=rel)


@pytest.mark.parametrize(("kind", "vertical"), [("psf", False), ("psf", True), ("fast", True)])
def test_a_long_straight_line_loses_what_a_short_one_does(kind: str, vertical: bool) -> None:
    """A straight 1 px line 150 px long is too
    large for a batch window and goes one by one; it keeps the share of its information a
    60 px one (batched) keeps, as a kinked one does (x 0.55 under the PSF, x 0.865 across the
    fast axis)."""
    n, d, sig2 = 200, 30.0, 4.0
    grid = Grid(n, n, 10e-9)
    var = np.full(grid.shape, d + sig2, np.float32)
    _, post = _post_filter(kind)
    out = []
    for length, kink in ((60, False), (150, False), (150, True)):
        m = np.zeros(grid.shape, bool)
        m[100, 25 : 25 + length] = True
        if kink:  # its last pixel one row down: no longer a filled rectangle
            m[100, 24 + length], m[101, 24 + length] = False, True
        if vertical:
            m = m.T.copy()
        film = _inst(1, 0, "film_1L", np.arange(n * n), np.ones(n * n))
        line = _inst(2, 1, "particle", np.flatnonzero(m), np.ones(int(m.sum())))
        lam = np.full(grid.shape, 40.0, np.float32)
        lam[m] += 2.0
        out.append(_post_ratio([film, line], grid, lam, var, post, sig2)[0])
    short, straight, kinked = out
    assert straight == pytest.approx(short, rel=0.02)
    assert straight == pytest.approx(kinked, rel=0.02)
    assert straight < (0.6 if kind == "psf" else 0.9)


@pytest.mark.parametrize(
    ("bg", "contrast", "verdict"),
    [(300.0, 30.0, 0),  # a brighter particle on a saturated film: both white
     (300.0, 500.0, 0),  # brighter still: white on white all the same
     (100.0, 150.0, 1),  # saturated on a film inside the range: white on grey
     (300.0, -250.0, 1),  # a dark particle on a saturated film: grey on white
     (55.0, -15.0, 0)],  # both below the range's dark end: black on black
)  # fmt: skip
def test_contrast_the_readout_clips_away_is_not_seen(
    bg: float, contrast: float, verdict: int
) -> None:
    """In a frame over-exposed on purpose, an instance whose pixels and surround all read
    full scale has no recorded contrast and is not visible. With the readout range (``clip_e``) the contrast is
    what the recording keeps: the instance's and its background's levels each clipped to
    the range. The noise stays the dose's."""
    grid, insts, lam, var = _flat_scene(contrast, bg=bg, var=50.0)
    clip = (60.0, 200.0)  # electrons: 60 e below the dark end (offset < 0), 200 e full scale
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var)})
    blind = insts[1].attrs["snr_X"]
    assert insts[1].attrs["visible_X"] == 1  # without the range: seen whatever the clip
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var, clip_e=clip)})
    got = insts[1].attrs["snr_X"]
    assert insts[1].attrs["visible_X"] == verdict
    if verdict == 0:
        assert got < 0.5
    else:  # seen, by the part of its contrast the recording keeps
        kept = abs(np.clip(bg + contrast, *clip) - np.clip(bg, *clip)) / abs(contrast)
        assert got == pytest.approx(blind * kept, rel=0.15)
        assert got < blind


def test_the_readout_range_changes_nothing_it_does_not_reach() -> None:
    """A frame whose expectation stays inside the readout's range (after the filters that
    act after the noise, which only average) is scored bit for bit as without the range;
    a saturated pixel elsewhere in the frame leaves an instance away from it as it was."""
    grid, insts, lam, var = _flat_scene(6.0, bg=100.0)
    for post in ({}, {"post_blur_px": 1.2, "readout_var_e": 1.0}):
        labels.visibility(insts, grid, {"X": labels.Channel(lam, var, **post)})
        free = insts[1].attrs["snr_X"]
        labels.visibility(insts, grid, {"X": labels.Channel(lam, var, **post,
                                                           clip_e=(-50.0, 120.0))})  # fmt: skip
        assert insts[1].attrs["snr_X"] == free
        hot = lam.copy()
        hot[:2, :2] = 500.0  # a saturated corner, far from the particle
        labels.visibility(insts, grid, {"X": labels.Channel(hot, var, **post)})
        free = insts[1].attrs["snr_X"]
        labels.visibility(insts, grid, {"X": labels.Channel(hot, var, **post,
                                                           clip_e=(-50.0, 120.0))})  # fmt: skip
        assert insts[1].attrs["snr_X"] == free
    with pytest.raises(ValueError, match="clip_e"):
        labels.visibility(insts, grid, {"X": labels.Channel(lam, var, clip_e=(5.0, 5.0))})
    with pytest.raises(ValueError, match="fast_axis_lag1"):
        labels.visibility(insts, grid, {"X": labels.Channel(lam, var, fast_axis_lag1=1.0)})


@pytest.mark.parametrize(
    "fields",
    [{"post_blur_px": 1.5, "readout_var_e": 4.0},
     {"fast_axis_lag1": 0.47, "readout_var_e": 16.0},
     {"clip_e": (60.0, 120.0)}],
)  # fmt: skip
def test_the_one_channel_api_takes_the_readout_too(fields: dict) -> None:
    """``instance_visibility`` (the module's one-channel API) passes the filters after the
    noise and the readout range on as ``Channel`` would: without them a caller got the
    label that takes the filters as invertible and ignores the clip."""
    grid, insts, lam, var = _flat_scene(30.0, bg=100.0, var=34.0, r=1.0)
    labels.instance_visibility(insts, lam, var, grid, "X")
    blind = insts[1].attrs["snr_X"]
    labels.visibility(insts, grid, {"X": labels.Channel(lam, var, **fields)})
    want = insts[1].attrs["snr_X"]
    labels.instance_visibility(insts, lam, var, grid, "X", **fields)
    assert insts[1].attrs["snr_X"] == want
    assert want < 0.9 * blind


def test_snr_grows_as_the_root_of_the_dose() -> None:
    """Shot-noise-limited (no read noise): four times the dose, twice the SNR."""
    world = ToyWorld(0, {})
    grid = Grid(64, 64, 20e-9, center_x_m=3e-6, center_y_m=3e-6)
    resp = StemResponse()
    out = []
    for current in (20e-12, 80e-12):
        optics = StemOptics(300e3, 30e-3, HAADF, current_a=current, dwell_s=1e-6)
        sharp, blurred, var, sigma = _stem_channel(world, grid, optics, "HAADF", resp)
        insts = [i for i in world.render(grid).instances if i.pixels.size]
        labels.visibility(insts, grid, {"HAADF": labels.Channel(blurred, var, sharp, sigma)})
        out.append(next(i for i in insts if i.cls == "particle").attrs["snr_HAADF"])
    assert out[1] / out[0] == pytest.approx(2.0, rel=0.01)


def test_batched_and_single_paths_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Small instances are evaluated in vectorised batches; the result is the same."""
    rng = np.random.default_rng(3)
    grid = Grid(160, 120, 50e-9, rotation_rad=0.3)
    n = grid.nx * grid.ny
    insts = [_inst(1, 0, "support_aC", np.arange(n), np.ones(n))]
    sharp = {c: rng.uniform(40.0, 60.0, grid.shape).astype(np.float32) for c in ("A", "B")}
    for k in range(60):
        x, y = grid.pixel_to_world(*rng.uniform(0, 120, 2))
        if k % 2:
            pix, w = raster.disc_coverage(grid, float(x), float(y), rng.uniform(0.3, 6) * 50e-9)
            insts.append(_inst(k + 2, 1, "particle", pix, w))
        else:
            end = np.array([[float(x), float(y)], [float(x) + 6e-7, float(y) + 3e-7]])
            pix, w = raster.line_mass(grid, end, raster.scroll_profile(40e-9, 3))
            insts.append(_inst(k + 2, 1, "scroll", pix, w, line=1))
        for image in sharp.values():
            raster.accumulate(image, pix, w * np.float32(rng.uniform(-20, 40)))
    # supports their films fill: the 3 px ring finds nothing, the 12 px one finds the
    # support's far patch (k = 0, 1), or nothing at all, and no reference (k = 2)
    for k in range(3):
        film = np.zeros(grid.shape, bool)
        film[10 + 30 * k : 20 + 30 * k, 130:140] = True
        support = film.copy()
        if k < 2:
            support[10 + 30 * k : 20 + 30 * k, 148:152] = True  # 8 px beyond the film
        sid, fid = 100 + 2 * k, 101 + 2 * k
        insts.append(_inst(sid, 1, "support_aC", np.flatnonzero(support), np.ones(support.sum())))
        insts.append(_inst(fid, sid, "film_1L", np.flatnonzero(film), np.ones(film.sum())))
        for image in sharp.values():
            image[film] += np.float32(15.0 + 5 * k)
    channels = {
        "A": labels.Channel(detectors.gaussian_blur(sharp["A"], 1.3), sharp["A"], sharp["A"], 1.3),
        "B": labels.Channel(sharp["B"], sharp["B"] + 2.0),
    }
    labels.visibility(insts, grid, channels)
    batched = [dict(i.attrs) for i in insts]
    monkeypatch.setattr(labels, "_BATCH_SIDES", ())
    labels.visibility(insts, grid, channels)
    for a, inst in zip(batched, insts, strict=True):
        for key in ("snr_A", "snr_B"):
            assert a[key] == pytest.approx(inst.attrs[key], rel=1e-6, abs=1e-4, nan_ok=True)
    assert sum(a["visible_A"] == 1 for a in batched) > 5


@pytest.mark.slow
@pytest.mark.parametrize(("mode", "bound_ms"), [("STEM", 130.0), ("TEM", 100.0)])
def test_thousands_of_instances_are_cheap(mode: str, bound_ms: float) -> None:
    """A survey view may label thousands of short lines: ~30 us each in three STEM channels
    and ~25 us in one TEM channel, not ~60 us. The channels are built as ``render_view``
    builds them: the filters after the noise with the readout noise behind them (one DFT
    per template: ``labels._post_info``) and a readout range the frame does not reach.
    Measured at rest: 66 ms and 49 ms (58 ms and 34 ms without those filters)."""
    rng = np.random.default_rng(0)
    grid = Grid(512, 512, 1e-6)
    n = grid.nx * grid.ny
    insts = [_inst(1, 0, "square", np.arange(n), np.ones(n))]
    for k in range(2000):
        x0, y0 = rng.uniform(-250e-6, 250e-6, 2)
        ang, length = rng.uniform(0, np.pi), rng.uniform(2e-6, 16e-6)
        line = np.array([[x0, y0], [x0 + length * np.cos(ang), y0 + length * np.sin(ang)]])
        pix, mass = raster.line_mass(grid, line, raster.wrinkle_profile(10e-9))
        insts.append(_inst(k + 2, 1, "wrinkle", pix, mass, line=1))
    lam = {c: rng.uniform(50, 60, grid.shape).astype(np.float32) for c in "ABC"}
    if mode == "STEM":  # the probe's blur before the noise, the fast axis after it
        channels = {c: labels.Channel(lam[c], lam[c] + 9.0, lam[c], 1.5, fast_axis_lag1=0.4,
                                      readout_var_e=9.0, clip_e=(-10.0, 1e6)) for c in "ABC"}
    else:  # the camera's PSF after the noise
        channels = {"BF": labels.Channel(lam["A"], lam["A"] + 1.0, post_blur_px=2.0,
                                         readout_var_e=1.0, clip_e=(-10.0, 1e6))}
    imap = labels.instance_map(insts, grid)
    clock = Clock()
    best = min(clock.time(labels.visibility, insts, grid, channels, imap=imap) for _ in range(3))
    clock.check(1e3 * best, bound_ms, f"{mode} visibility of 2000 lines (best of 3)")


def test_a_film_is_not_judged_against_the_scroll_rolled_from_it() -> None:
    """A torn film whose edge rolled into a scroll: the scroll lies in the tear along the
    film's edge, where the film's ring is. It is the film's descendant, not background;
    the tear (an absence) is."""
    grid = Grid(64, 64, 10e-9)
    n = grid.nx * grid.ny
    cols = np.arange(n) % grid.nx
    sup = _inst(1, 0, "support_aC", np.arange(n), np.ones(n))
    film = _inst(2, 1, "film_1L", np.flatnonzero(cols < 32), np.ones(32 * 64))
    tear = _inst(3, 2, "tear", np.flatnonzero(cols >= 32), np.ones(32 * 64))
    scroll_px = np.flatnonzero((cols >= 32) & (cols < 35))
    scroll = _inst(4, 2, "scroll", scroll_px, np.ones(scroll_px.size), line=1)
    lam = np.full(grid.shape, 100.0, np.float32)
    lam.flat[film.pixels] += 0.2  # a monolayer: nothing to see at this dose
    lam.flat[scroll_px] += 60.0  # a bright scroll
    labels.instance_visibility([sup, film, tear, scroll], lam, lam, grid, "X")
    assert film.attrs["snr_X"] < 2.0  # it was ~100 against the scroll
    assert scroll.attrs["visible_X"] == 1


def test_grid_bars_are_seen_against_the_squares_they_hold() -> None:
    grid = Grid(32, 32, 1e-6)
    n = grid.nx * grid.ny
    cols = np.arange(n) % grid.nx
    bar = _inst(1, 0, "grid_bar", np.flatnonzero(cols < 8), np.ones(8 * 32))
    sq = _inst(2, 1, "square", np.flatnonzero(cols >= 8), np.ones(24 * 32))
    film = _inst(3, 2, "film_1L", np.flatnonzero(cols >= 8), np.ones(24 * 32))
    lam = np.where(cols < 8, 0.0, 300.0).reshape(grid.shape).astype(np.float32)
    labels.instance_visibility([bar, sq, film], lam, lam + 1.0, grid, "BF")
    assert bar.attrs["visible_BF"] == 1 and sq.attrs["visible_BF"] == 1
    assert film.attrs["visible_BF"] == -1  # fills its square: nothing to compare with


def test_a_line_across_a_bar_edge_is_judged_on_its_own_contrast() -> None:
    """A few-pixel line crossing the edge of a grid bar at survey pixels (LM 40x):
    its pixels are partly opaque and its ring is half bar (0) and half film. With
    the open share known (``transmit``) a line with no contrast of its own is not visible
    and one with contrast still is; without it, the bar's edge reads as the line's."""
    grid = Grid(48, 48, 1e-6)
    n = grid.nx * grid.ny
    cols = (np.arange(n) % grid.nx).astype(float)
    rows = np.arange(n) // grid.nx
    opaque = np.clip((cols - 22.0) / 3.0, 0.0, 1.0)  # a 3 px ramp, then the bar
    open_ = 1.0 - opaque
    bar = _inst(1, 0, "grid_bar", np.flatnonzero(opaque > 0), opaque[opaque > 0])
    sq = _inst(2, 1, "square", np.flatnonzero(open_ > 0), open_[open_ > 0])
    film = _inst(3, 2, "film_1L", np.flatnonzero(open_ > 0), open_[open_ > 0])
    line_px = np.flatnonzero((rows == 20) & (cols >= 20) & (cols <= 24) & (open_ > 0))
    line = _inst(4, 3, "wrinkle", line_px, open_[line_px], line=1)
    level = 1000.0
    lam = (level * open_).reshape(grid.shape).astype(np.float32)  # no line contrast at all
    insts = [bar, sq, film, line]
    labels.instance_visibility(insts, lam, lam + 1.0, grid, "BF")
    blind = line.attrs["snr_BF"]
    labels.instance_visibility(
        insts, lam, lam + 1.0, grid, "BF", transmit=open_.reshape(grid.shape)
    )
    assert line.attrs["snr_BF"] < 1.0 and line.attrs["visible_BF"] == 0
    assert blind > 3.0  # the edge read as contrast without the open share
    assert bar.attrs["visible_BF"] == 1  # the bar is still seen against its square
    # a line that does darken its pixels (10 % of the film's level) is seen all the same
    lam2 = lam.copy().ravel()
    lam2[line_px] *= 0.9
    lam2 = lam2.reshape(grid.shape)
    labels.instance_visibility(insts, lam2, lam2 + 1.0, grid, "BF",
                               transmit=open_.reshape(grid.shape))  # fmt: skip
    assert line.attrs["visible_BF"] == 1


@pytest.mark.parametrize(
    ("module", "version"),
    [("worlds/_burns.py", 9), ("worlds/_grids.py", 11), ("worlds/_liftout.py", 13)],
)  # fmt: skip
def test_world_docstrings_cite_the_version_that_appended_their_classes(module: str,
                                                                       version: int) -> None:
    """A world module's docstring names the vocabulary version that appended its classes as
    ``labels``' history has it."""
    import re
    from pathlib import Path

    text = (Path(labels.__file__).parent / module).read_text(encoding="utf-8")
    found = re.findall(r"(?:VOCABULARY``|vocabulary)(?: version)? v?(\d+)", text)
    assert found and {int(v) for v in found} == {version}, (module, found)
    assert version <= labels.VOCABULARY_VERSION
