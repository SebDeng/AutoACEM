"""The trial's lamella with its geometry from the scene's FIB process (DESIGN §3.38): the
trial lamella's contract and the column's levels hold, and the process's own marks are there."""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin_lamella import Lamella
from autoacem.adapters.twin_scene_lamella import SceneLamella
from autoacem.config import LamellaSpec
from test_twin_lamella import ALONG, COLUMN, LAP, OUT, UM


@pytest.fixture(scope="module")
def lamella() -> SceneLamella:
    return SceneLamella(LamellaSpec(), OUT, ALONG, seed=42, inner_m=LAP)


def _middle(lamella, name: str) -> tuple[np.ndarray, np.ndarray]:
    s0, t0, s1, t1 = lamella.window_box
    where = {
        "window": ((s0 + s1) / 2, (t0 + t1) / 2),
        "cap": ((s0 + s1) / 2, (t1 + ALONG) / 2),
        "cap over the rim": ((s1 + OUT) / 2, (t1 + ALONG) / 2),
        "rim": ((s1 + OUT) / 2, (t0 + t1) / 2),
        "weld side": ((LAP + s0) / 2, (t0 + t1) / 2),
        "vacuum": ((s0 + s1) / 2, ALONG + 0.5 * UM),
        "below": ((s0 + s1) / 2, -0.5 * UM),
    }[name]
    return np.array([where[0]]), np.array([where[1]])


def test_the_window_and_the_cap_are_where_the_trial_s_are(lamella) -> None:
    drawn = Lamella(LamellaSpec(), OUT, ALONG, seed=42, inner_m=LAP)
    s0, _, s1, t1 = lamella.window_box
    d0, _, d1, e1 = drawn.window_box
    assert (s0, s1, t1) == pytest.approx((d0, d1, e1))
    assert lamella.interface_t == pytest.approx(drawn.interface_t)
    assert lamella.cap_box[3] == pytest.approx(ALONG)


def test_every_place_is_one_part_and_vacuum_is_none(lamella) -> None:
    places = (
        ("window", "window"), ("cap", "cap"), ("cap over the rim", "rim"), ("rim", "rim"),
        ("weld side", "rim"),
    )  # fmt: skip
    for name, part in places:
        shares = lamella.parts(*_middle(lamella, name))
        assert shares[part][0] == 1.0, name
        assert sum(float(v[0]) for v in shares.values()) == 1.0
    for name in ("vacuum", "below"):
        assert sum(float(v[0]) for v in lamella.parts(*_middle(lamella, name)).values()) == 0.0


def test_the_levels_are_the_column_s_against_the_cap(lamella) -> None:
    # As tests/test_twin_lamella.py reads the drawn lamella, against the column's frames.
    px = 10.7e-9
    s0, t0, s1, t1 = lamella.window_box
    cap = float(lamella.haadf(np.linspace(s0 + 0.5 * UM, s1 - 0.5 * UM, 200)[None, :],
                              np.linspace(t1 + 0.3 * UM, ALONG - 0.3 * UM, 30)[:, None], px).mean())  # fmt: skip
    assert cap == pytest.approx(0.26, rel=0.05)
    mid = (s0 + s1) / 2

    def level(s_m: float, t_m: float) -> float:
        s = np.full(50, s_m) + np.linspace(-0.2, 0.2, 50) * UM
        return float(np.median(lamella.haadf(s, np.full(50, t_m), px))) / cap

    got = {
        "window at the interface": level(mid, t1 - 0.05 * UM),
        "window at the bottom edge": level(mid, t0 + 0.05 * UM),
        "rim at the far end": level((s1 + OUT) / 2, (t0 + t1) / 2),
        "rim beside the weld": level((LAP + s0) / 2, (t0 + t1) / 2),
    }
    s = np.linspace(s0 + 0.3 * UM, s1 - 0.3 * UM, 400)
    band = lamella.haadf(s[None, :], np.linspace(0.0, 1.2, 240)[:, None] * UM, px)
    got["band on the bottom edge"] = float(np.percentile(band[band > 0.0], 90)) / cap
    for name, (lo, hi) in COLUMN.items():
        assert lo * 0.85 <= got[name] <= hi * 1.15, (name, got[name])
    assert float(lamella.haadf(*_middle(lamella, "vacuum"), px)[0]) == 0.0


def test_the_band_on_the_bottom_edge_is_thin_jagged_and_not_the_cap(lamella) -> None:
    # Frame B: 107 nm wide, its edge 25 nm rms off a line (a worn edge slopes: off a line).
    # Across the window's span at its bottom, which the beam's lean has moved.
    s0, t0, s1, _ = lamella.window_box
    across = np.linspace(s0 - 1.0 * UM, s1 + 1.0 * UM, 4000)
    inside = across[lamella.parts(across, np.full(across.size, t0 + 0.1 * UM))["window"] > 0.5]
    s = np.linspace(inside.min() + 0.3 * UM, inside.max() - 0.3 * UM, 600)
    t = np.linspace(0.0, 1.5 * UM, 3000)
    parts = lamella.parts(s[None, :], t[:, None])
    width = (parts["edge"] > 0.5).sum(axis=0) * (t[1] - t[0])
    assert 0.09 * UM < float(np.median(width)) < 0.15 * UM
    outer = t[np.argmax(parts["edge"] > 0.5, axis=0)]
    off_line = outer - np.polyval(np.polyfit(s, outer, 1), s)
    assert 0.015 * UM < float(off_line.std()) < 0.04 * UM
    assert parts["cap"].max() == 0.0


def test_the_thicknesses_and_the_probe_are_the_trial_s(lamella) -> None:
    s0, t0, s1, t1 = lamella.window_box
    mid = np.array([(s0 + s1) / 2])
    near_cap, _ = lamella.thickness_nm(mid, np.array([t1 - 0.1 * UM]))
    near_bottom, _ = lamella.thickness_nm(mid, np.array([t0 + 0.1 * UM]))
    assert 125 < near_cap[0] < 150 and 55 < near_bottom[0] < 80
    crystal, deposit = lamella.thickness_nm(*_middle(lamella, "cap"))
    assert crystal[0] == 0.0 and deposit[0] == pytest.approx(near_cap[0], rel=0.05)
    assert lamella.transmission(*_middle(lamella, "rim"))[0] < 0.05
    assert lamella.transmission(*_middle(lamella, "window"))[0] > 0.7
    assert lamella.transmission(*_middle(lamella, "vacuum"))[0] == 1.0


def test_the_process_leaves_its_marks(lamella) -> None:
    s0, _, s1, t1 = lamella.window_box
    # The window's bottom edge is worn back behind the frame's: 0.2 um up from the bottom edge
    # the window's middle is gone while the far rim and the post's side are still there.
    low = np.array([0.2 * UM])
    assert sum(float(v[0]) for v in lamella.parts(np.array([(s0 + s1) / 2]), low).values()) == 0
    assert lamella.parts(np.array([(s1 + OUT) / 2]), low)["rim"][0] == 1.0
    assert lamella.parts(np.array([(LAP + s0) / 2]), low)["rim"][0] == 1.0
    # Its walls lean with the ion beam: 4 um down from the cap the window has moved across.
    s = np.linspace(s0 - 1.0 * UM, s1 + 1.0 * UM, 4000)

    def span(t_m: float) -> tuple[float, float]:
        inside = s[lamella.parts(s, np.full(s.size, t_m))["window"] > 0.5]
        return float(inside.min()), float(inside.max())

    top, deep = span(t1 - 0.1 * UM), span(t1 - 4.1 * UM)
    assert abs(deep[0] - top[0]) == pytest.approx(4.0 * UM * np.tan(np.radians(4.5)), rel=0.15)


def test_a_thinning_stopped_past_its_aim_breaks_the_window_through() -> None:
    broken = SceneLamella(
        LamellaSpec(),
        OUT,
        ALONG,
        seed=42,
        inner_m=LAP,
        process={"fib_endpoint_error_nm": [-100.0, -100.0]},
    )
    s0, t0, s1, _ = broken.window_box
    crystal, _ = broken.thickness_nm(np.array([(s0 + s1) / 2]), np.array([t0 + 1.0 * UM]))
    assert crystal[0] == 0.0
    assert broken.transmission(np.array([(s0 + s1) / 2]), np.array([t0 + 1.0 * UM]))[0] == 1.0


def test_the_seed_fixes_the_lamella(lamella) -> None:
    s = np.linspace(0.0, OUT, 300)
    t = np.full(300, 0.6 * UM)
    same = SceneLamella(LamellaSpec(), OUT, ALONG, seed=42, inner_m=LAP)
    other = SceneLamella(LamellaSpec(), OUT, ALONG, seed=43, inner_m=LAP)
    assert np.array_equal(lamella.haadf(s, t), same.haadf(s, t))
    assert not np.array_equal(lamella.haadf(s, t), other.haadf(s, t))
