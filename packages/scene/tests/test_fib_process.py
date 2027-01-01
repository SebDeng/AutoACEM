"""The FIB process model of a lamella's thinning (``thinning_model: fib``; DESIGN §3.38):
the window's thickness follows from which way it was thinned and the tilt compensation's error,
it breaks through where that carries it to nothing, the bottom edge is jagged with a lip under a
top-down window, and the end at the post stays unthinned."""

from __future__ import annotations

import math

import numpy as np
import pytest

from autoacem_scene.types import Grid
from autoacem_scene.worlds.fib_half_grid import FibHalfGrid, _region_nm

#: One lamella, its cap along a long edge, one window run out to the bottom edge
#: (2.6 um of cap, a window 4 x 5.4 um).
CASE = {
    "lamella_count": [1, 1],
    "lamella_phase": "SrTiO3",
    "lamella_missing_fraction": 0.0,
    "lamella_cap_far_fraction": 0.0,
    "cap_band_um": [2.6, 2.6],
    "lamella_extent_um": [8.0, 8.0],
    "window_count": [1, 1],
    "window_width_um": [4.0, 4.0],
    "window_length_um": [5.4, 5.4],
    "window_steps": [0, 0],
    "curtain_fraction": 0.0,
    "lamella_frame_nm": [1000.0, 1000.0],
    "needle_stub_fraction": 0.0,
    "lamella_contamination_mean": 0.0,
    "thinning_model": "fib",
    "fib_bottom_open_fraction": 1.0,
    "fib_taper_deg": [1.5, 1.5],
    "fib_edge_jag_um": [0.1, 0.1],
    "fib_lip_um": [0.25, 0.25],
    "fib_lip_nm": [200.0, 200.0],
    "fib_attachment_nm": [4500.0, 4500.0],
    "fib_attachment_gap_um": [0.0, 0.0],
    "window_min_nm": 5.0,
    # square to the beam and not worn back (each has its own test)
    "fib_mount_rotation_deg": [0.0, 0.0],
    "fib_recess_um": [0.0, 0.0],
    "fib_endpoint_error_nm": [0.0, 0.0],
}
#: The thin end (the bottom edge here) aimed at 39 nm; 15 nm/um thicker toward the cap.
TOP = {
    "fib_inverted_fraction": 0.0,
    "fib_tilt_error_deg": [0.43, 0.43],
    "window_nm": [39.0, 39.0],
}
INVERTED = {
    "fib_inverted_fraction": 1.0, "fib_tilt_error_deg": [-0.43, -0.43], "window_nm": [39.0, 39.0],
}  # fmt: skip
#: The same, stopped 60 nm past its aim: broken through about 1.4 um above the bottom edge.
THROUGH = {
    "fib_inverted_fraction": 0.0,
    "fib_tilt_error_deg": [0.43, 0.43],
    "window_nm": [39.0, 39.0],
    "fib_endpoint_error_nm": [-60.0, -60.0],
}
UM = 1e-6


def _lamella(seed: int = 3, **over):
    world = FibHalfGrid(seed, {**CASE, **over})
    (lam,) = world.lamellae
    return world, lam


def _window_points(lam, depths_um, n=64):
    """Slab points across the window's middle half at depths (um) from the cap's edge."""
    win = lam.windows[0]
    s = np.linspace(win["s0"], win["s1"], n + 2)[1:-1]
    q = lam.cap_band + np.asarray(depths_um, dtype=float) * UM
    ss, qq = np.meshgrid(s, q)
    return ss.ravel(), qq.ravel()


def test_a_drawn_world_has_no_process() -> None:
    world = FibHalfGrid(3, {k: v for k, v in CASE.items() if not k.startswith(("fib_", "thin"))})
    (lam,) = world.lamellae
    assert lam.fib is None
    assert "entry" not in lam.windows[0]


def test_over_compensated_top_down_thins_away_from_the_cap() -> None:
    _, lam = _lamella(**TOP)
    win = lam.windows[0]
    rate = 2000.0 * math.tan(math.radians(0.43))  # nm thinner a micrometre in
    assert win["entry"] == "cap" and lam.fib["inverted"] is False
    assert win["t0"] == pytest.approx(39.0 + rate * 5.4)  # the thin end aimed at, + the wedge
    assert win["wedge"] == pytest.approx(-rate)
    assert win["length"] == pytest.approx(5.4 * UM)  # run out to the bottom edge of 8 um
    assert win["through"] is None  # 39 nm is left at the bottom edge


def test_inverted_under_compensated_gives_the_same_window_from_the_other_end() -> None:
    _, top = _lamella(**TOP)
    _, inv = _lamella(**INVERTED)
    a, b = top.windows[0], inv.windows[0]
    assert b["entry"] == "bottom" and inv.fib["inverted"] is True
    assert b["wedge"] == pytest.approx(a["wedge"])
    assert b["t0"] == pytest.approx(a["t0"], abs=0.5)
    # the curtains fade from where the beam entered; an inverted lamella keeps no lip
    assert a["lip"] == pytest.approx(0.25 * UM) and "lip" not in b


@pytest.mark.parametrize(
    ("inverted", "error", "thin_at_cap"),
    [(0.0, 0.43, False), (0.0, -0.3, True), (1.0, 0.43, True), (1.0, -0.3, False)],
)
def test_the_aim_and_the_end_point_are_at_the_thin_end(inverted, error, thin_at_cap) -> None:
    """The faces close in away from where the beam entered (open, for a negative error), and
    the thinning aims at ``window_nm`` where they are closest, stopping off it by the end
    point's error (AutoTEM's offset: the thin end thinnest but not gone)."""
    _, lam = _lamella(
        fib_inverted_fraction=inverted, fib_tilt_error_deg=[error, error],
        window_nm=[50.0, 50.0], fib_endpoint_error_nm=[-12.0, -12.0],
    )  # fmt: skip
    win = lam.windows[0]
    at_cap, at_end = win["t0"], win["t0"] + win["wedge"] * win["length"] / UM
    thin, thick = (at_cap, at_end) if thin_at_cap else (at_end, at_cap)
    assert thin == pytest.approx(38.0) and thick > thin


def test_over_compensated_harder_breaks_through_on_a_jagged_line() -> None:
    world, lam = _lamella(**THROUGH)
    win = lam.windows[0]
    through = win["through"]
    assert through["side"] == "far"
    assert through["depth"] == pytest.approx(win["t0"] / -win["wedge"] * UM)
    least = world.spec.window_min_nm
    ss, qq = _window_points(lam, [through["depth"] / UM - 0.6, through["depth"] / UM + 0.6])
    cut = _region_nm(lam, "window", 0, ss, qq, (0.0, 0.0), least).reshape(2, -1)
    assert np.all(cut[0] > 0.0)  # above the line, material
    assert np.all(cut[1] == 0.0)  # below it, gone (the jags are well under 0.6 um)
    # the line wanders: just at it, some points are gone and some are not
    ss, qq = _window_points(lam, [through["depth"] / UM], n=400)
    at = _region_nm(lam, "window", 0, ss, qq, (0.0, 0.0), least)
    assert 0.05 < np.mean(at == 0.0) < 0.95
    # the plate solve sees the window whole
    kept = _region_nm(lam, "window", 0, ss, qq, (0.0, 0.0), least, cut=False)
    assert np.all(kept >= least)
    assert world.bend_inputs.region_nm.keywords["cut"] is False
    (label,) = [i for i in world.render(_view(lam)).instances if i.cls == "thin_window"]
    assert label.attrs["broken"] == 1 and label.attrs["through_side"] == "far"


def test_the_bottom_edge_is_jagged_and_keeps_a_lip_under_a_top_down_window() -> None:
    world, lam = _lamella(**TOP)
    depth = lam.slab()[4]
    least = world.spec.window_min_nm
    jag = lam.fib["jag"]
    win = lam.windows[0]
    s = np.linspace(win["s0"], win["s1"], 402)[1:-1]
    for q, gone in ((depth - 1e-9, (0.4, 1.0)), (depth - 2.0 * jag, (0.0, 0.5))):
        t = _region_nm(lam, "window", 0, s, np.full(s.size, q), (0.0, 0.0), least)
        assert gone[0] <= np.mean(t == 0.0) <= gone[1]
    # half a lip inside the edge's mean line: mostly the lip, thicker than the window there
    q = depth - jag - 0.5 * win["lip"]
    deep = _region_nm(lam, "window", 0, s, np.full(s.size, q), (0.0, 0.0), least)
    open_window = win["t0"] + win["wedge"] * (q - lam.cap_band) / UM
    lipped = deep[deep > 0.0]
    assert lipped.size and np.median(lipped) > 2.0 * open_window
    # well inside, the window's own thickness
    mid = _region_nm(lam, "window", 0, s, np.full(s.size, lam.cap_band + 2.7 * UM), (0, 0), least)
    assert np.allclose(mid, win["t0"] + win["wedge"] * 2.7)


def test_the_end_at_the_post_stays_unthinned() -> None:
    world, lam = _lamella(**TOP)
    least = world.spec.window_min_nm
    q = np.full(2, lam.cap_band + 1.0 * UM)
    s = np.array(
        [0.2 * lam.fib["attach_u"], lam.windows[0]["s1"] + lam.windows[0]["ramp"] + 0.2 * UM]
    )
    t = _region_nm(lam, "frame", -1, s, q, (0.0, 0.0), least)
    assert t[0] == pytest.approx(4500.0) and t[1] == pytest.approx(1000.0)
    assert 0.0 < lam.fib["attach_u"] < lam.windows[0]["s0"]


def test_what_broke_through_is_no_part_of_the_labels() -> None:
    world, lam = _lamella(**THROUGH)
    view = _view(lam)
    labels = {i.cls: i for i in world.render(view).instances}
    window = labels["thin_window"]
    whole = (lam.windows[0]["s1"] - lam.windows[0]["s0"]) * lam.windows[0]["length"]
    labelled = np.sum(window.weights) * view.pixel_m**2
    assert labelled < 0.9 * whole  # the hole below the line is not window
    assert labels["lamella"].attrs["thinning"] == "top_down"
    assert labels["lamella"].attrs["attachment_nm"] == pytest.approx(4500.0)


def test_the_process_is_seeded() -> None:
    a, b = (
        _lamella(7, fib_tilt_error_deg=[-0.6, 0.6])[1],
        _lamella(7, fib_tilt_error_deg=[-0.6, 0.6])[1],
    )
    assert a.fib["error_deg"] == b.fib["error_deg"] and a.windows[0]["t0"] == b.windows[0]["t0"]
    c = _lamella(8, fib_tilt_error_deg=[-0.6, 0.6])[1]
    assert c.fib["error_deg"] != a.fib["error_deg"]


def test_a_turned_lamella_has_its_window_along_the_beam_and_its_cap_square() -> None:
    world, lam = _lamella(**TOP, fib_mount_rotation_deg=[5.0, 5.0])
    win = lam.windows[0]
    least = world.spec.window_min_nm
    hw = 0.5 * (win["s1"] - win["s0"])
    mid = 0.5 * (win["s0"] + win["s1"])
    # 4 um down the window its walls have moved across by 4 tan(5 deg) = 0.35 um
    q = lam.cap_band + 4.0 * UM
    shift = 4.0 * UM * math.tan(math.radians(5.0))
    inner = np.array([mid - hw - shift + 0.1 * UM, mid + hw - shift - 0.1 * UM])
    outer = np.array([mid + hw - shift + win["ramp"] + 0.1 * UM])
    t_in = _region_nm(lam, "window", 0, inner, np.full(2, q), (0.0, 0.0), least)
    t_out = _region_nm(lam, "window", 0, outer, np.full(1, q), (0.0, 0.0), least)
    assert np.allclose(t_in, win["t0"] + win["wedge"] * 4.0)
    assert t_out[0] == pytest.approx(lam.frame_nm)
    # the cap over the window is thinned square to the slab: the window's top, at the cap
    cap = _region_nm(
        lam, "cap_window", 0, np.array([mid]), np.array([0.5 * lam.cap_band]), (0, 0), least
    )
    assert cap[0] == pytest.approx(win["t0"])
    (label,) = [i for i in world.render(_view(lam)).instances if i.cls == "lamella"]
    assert label.attrs["mount_rotation_deg"] == pytest.approx(5.0)


def test_a_window_run_out_to_the_edge_wore_it_back_behind_the_frame() -> None:
    world, lam = _lamella(**TOP, fib_recess_um=[0.5, 0.5], fib_lip_um=[0.0, 0.0])
    win = lam.windows[0]
    least = world.spec.window_min_nm
    depth = lam.slab()[4]
    jag = lam.fib["jag"]
    q = np.full(1, depth - 3.0 * jag - 0.25 * UM)  # inside the frame's edge, past the worn one
    mid = 0.5 * (win["s0"] + win["s1"])
    in_window = _region_nm(lam, "window", 0, np.array([mid]), q, (0.0, 0.0), least)
    beside = np.array([win["s1"] + win["ramp"] + 0.3 * UM])
    in_frame = _region_nm(lam, "frame", -1, beside, q, (0.0, 0.0), least)
    assert in_window[0] == 0.0 and in_frame[0] == pytest.approx(lam.frame_nm)


def test_a_closed_window_has_its_far_corners_rounded() -> None:
    world, lam = _lamella(**TOP, fib_bottom_open_fraction=0.0, fib_corner_um=[0.4, 0.4])
    win = lam.windows[0]
    least = world.spec.window_min_nm
    bottom = lam.cap_band + win["length"]
    corner = np.array([win["s1"] - 0.03 * UM])
    edge_mid = np.array([0.5 * (win["s0"] + win["s1"])])
    q = np.full(1, bottom - 0.03 * UM)
    at_corner = _region_nm(lam, "window", 0, corner, q, (0.0, 0.0), least)
    at_middle = _region_nm(lam, "window", 0, edge_mid, q, (0.0, 0.0), least)
    open_window = win["t0"] + win["wedge"] * win["length"] / UM
    assert at_middle[0] == pytest.approx(open_window, rel=0.05)
    assert at_corner[0] > open_window + 0.2 * (lam.frame_nm - open_window)


@pytest.mark.parametrize(
    "bad",
    [{"thinning_model": "painted"}, {"fib_tilt_error_deg": [-6.0, 0.0]}, {"fib_taper_deg": [1.0, 12.0]},
     {"fib_inverted_fraction": 1.5}, {"fib_mount_rotation_deg": [-25.0, 0.0]},
     {"fib_recess_um": [-0.1, 0.2]}],
)  # fmt: skip
def test_the_spec_checks_the_process(bad) -> None:
    with pytest.raises(ValueError):
        FibHalfGrid(1, {**CASE, **bad})


def _view(lam) -> Grid:
    """A 20 nm view of the lamella's box."""
    x0, y0, x1, y1 = lam.outline_box()
    return Grid(640, 640, 20e-9, 0.5 * (x0 + x1), 0.5 * (y0 + y1))
