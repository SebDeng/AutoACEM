"""The Mo-site finder on a synthetic monolayer MoS2 HAADF frame (analysis/lattice_sites.py).

A honeycomb of Gaussian columns — Mo bright, S2 dimmer — turned off the
image axes, with one Mo column removed: the lattice must come back at its
constant and angle with Mo on the bright site, the missing column flagged and
avoided by the array, a check-scan crop scored right from a wrong phase, and a
single set of fringes refused as no lattice.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem.analysis.lattice_sites import (
    MOS2_A_M,
    column_score,
    find_lattice,
    frame_levels,
    mo_sites,
    propose_array,
    site_report,
)

FOV_M = 10e-9
N = 512
PIXEL = FOV_M / N
ANGLE = math.radians(17.0)


def _basis() -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    a1 = MOS2_A_M * np.array([c, s])
    a2 = MOS2_A_M * np.array([math.cos(ANGLE + 2 * math.pi / 3), math.sin(ANGLE + 2 * math.pi / 3)])
    return a1, a2


def _frame(vacancy_ij: tuple[int, int] | None = (2, 1), seed: int = 0) -> np.ndarray:
    """Columns as Gaussians; returns counts. Mo at i*a1 + j*a2 from the centre."""
    a1, a2 = _basis()
    s_off = (1 / 3) * a1 + (2 / 3) * a2
    img = np.full((N, N), 20.0)
    sigma_px = 0.055e-9 / PIXEL
    r = math.ceil(4 * sigma_px)

    def add(p_m: np.ndarray, amplitude: float) -> None:
        cx, cy = p_m / PIXEL + N / 2  # continuous pixel coordinates, centres at k + 0.5
        x0, y0 = int(cx) - r, int(cy) - r
        ya, yb, xa, xb = max(y0, 0), min(y0 + 2 * r + 1, N), max(x0, 0), min(x0 + 2 * r + 1, N)
        if ya >= yb or xa >= xb:
            return
        ys, xs = np.mgrid[ya:yb, xa:xb]
        img[ys, xs] += amplitude * np.exp(
            -((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2) / (2 * sigma_px**2)
        )

    for i in range(-30, 31):
        for j in range(-30, 31):
            p = i * a1 + j * a2
            if abs(p[0]) > FOV_M / 2 + 0.5e-9 or abs(p[1]) > FOV_M / 2 + 0.5e-9:
                continue
            if (i, j) != vacancy_ij:
                add(p, 200.0)
            add(p + s_off, 85.0)
    return np.random.default_rng(seed).poisson(img).astype(float)


def _site_px(i: int, j: int) -> np.ndarray:
    a1, a2 = _basis()
    p = i * a1 + j * a2
    return p / PIXEL + N / 2


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    return _frame()


def test_the_lattice_comes_back_with_mo_on_the_bright_site(frame):
    lat = find_lattice(frame, PIXEL)
    assert lat.constant_m == pytest.approx(MOS2_A_M, rel=0.01)
    assert lat.angle_deg == pytest.approx(120.0, abs=1.5) or lat.angle_deg == pytest.approx(
        60.0, abs=1.5
    )
    assert lat.contrast > 1.8  # Mo over S2, above the hollow
    # The origin is a Mo column: within a fifth of a bond of a true Mo site.
    nearest = min(
        np.hypot(*(lat.origin - _site_px(i, j))) for i in range(-3, 4) for j in range(-3, 4)
    )
    assert nearest * PIXEL < 0.2 * MOS2_A_M / math.sqrt(3)


def test_the_missing_column_is_flagged_and_few_others_are(frame):
    lat = find_lattice(frame, PIXEL)
    sites = mo_sites(frame, lat)
    vac = [s for s in sites if "vacancy" in s.flags]
    hole = _site_px(2, 1)
    assert any(np.hypot(s.x - hole[0], s.y - hole[1]) * PIXEL < 0.05e-9 for s in vac)
    assert len(vac) <= 3  # the planted one, give or take noise


def test_the_array_avoids_the_vacancy_and_its_neighbours(frame):
    lat = find_lattice(frame, PIXEL)
    sites = mo_sites(frame, lat)
    prop = propose_array(sites, lat, n=3, spacing=4, centre_px=tuple(_site_px(2, 1)))
    assert len(prop.targets) == 9
    hole = _site_px(2, 1)
    nn = MOS2_A_M / PIXEL
    for t in prop.targets:
        assert np.hypot(t.x - hole[0], t.y - hole[1]) > 1.5 * nn
    # Targets sit spacing lattice constants apart along the rows.
    gaps = [np.hypot(b.x - a.x, b.y - a.y) for a, b in zip(prop.targets, prop.targets[1:3])]
    assert gaps == pytest.approx([4 * nn, 4 * nn], rel=0.03)


def test_a_check_crop_scores_whole_and_empty_columns_from_a_wrong_phase(frame):
    lat = find_lattice(frame, PIXEL)
    s_shift = lat.s_offset[0] * lat.a1 + lat.s_offset[1] * lat.a2
    for (i, j), expect in (((2, 1), 0.0), ((-3, 2), 1.0)):
        centre = _site_px(i, j)
        x0, y0 = int(centre[0]) - 50, int(centre[1]) - 50
        crop = frame[y0 : y0 + 100, x0 : x0 + 100]  # ~2 nm, like the write step's check
        target = centre - np.array([x0, y0])
        # Start the lattice on the S2 site beside the target: a third of a cell out.
        wrong = lat.shifted(*(target + s_shift - lat.origin))
        report = site_report(crop, wrong, tuple(target + s_shift))
        assert np.hypot(*(report["centre"] - target)) * PIXEL < 0.03e-9
        assert report["score"] == pytest.approx(expect, abs=0.25)
        assert report["near"] == pytest.approx(1.0, abs=0.25)


def test_the_intact_lattice_score_reads_the_hole_as_empty(frame):
    lat = find_lattice(frame, PIXEL)
    hole, whole = _site_px(2, 1), _site_px(-3, 2)
    levels = frame_levels(frame, lat, exclude=[tuple(hole), tuple(whole)])
    assert column_score(frame, lat, tuple(hole), levels) == pytest.approx(0.0, abs=0.2)
    assert column_score(frame, lat, tuple(whole), levels) == pytest.approx(1.0, abs=0.2)


def test_one_set_of_fringes_is_not_a_lattice():
    yy, xx = (np.mgrid[0:N, 0:N] + 0.5) * PIXEL
    period = MOS2_A_M * math.sqrt(3) / 2
    fringes = 100 + 50 * np.cos(2 * np.pi * (xx * math.cos(0.3) + yy * math.sin(0.3)) / period)
    noisy = np.random.default_rng(1).poisson(fringes).astype(float)
    with pytest.raises(ValueError, match="lattice"):
        find_lattice(noisy, PIXEL)
