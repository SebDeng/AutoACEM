"""Layered lamellae of the FIB half grid (feature "layered lamellae"): the
spec, the closed forms, the stacks, determinism, agreement between views,
conservation across pixel sizes and against the homogeneous lamella, labels, imaging end
to end, the half grid unchanged with the feature off, and the render cost."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import pytest

from _platforms import recorded_here, structure
from _timing import Clock
from _world_contract import check_map
from autoacem_scene import crystals, imaging, labels, materials, mechanics
from autoacem_scene.render import render_view as _render_view
from autoacem_scene.types import (
    CameraResponse,
    Grid,
    MaterialMap,
    StemDetector,
    StemOptics,
    StemResponse,
    TemOptics,
)
from autoacem_scene.worlds import lamella_layers as ll
from autoacem_scene.worlds import layer_stacks as ls
from autoacem_scene.worlds.fib_half_grid import FibHalfGrid, FibHalfGridSpec, spec_key_problem

#: The classes a layered half grid emits.
CLASSES = {
    "carrier", "post", "label_mark", "lamella", "thin_window", "pt_cap", "weld",
    "redeposition", "contamination", "layer", "interface", "metal_line", "via", "gate",
    "pore", "particle", "contact",
}  # fmt: skip
DETECTORS = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)


def _world(arch: str, seed: int = 7, **kw: object) -> FibHalfGrid:
    """A half grid whose lamellae are all of one archetype."""
    spec = {
        "lamella_count": [2, 2], "lamella_missing_fraction": 0.0, "window_broken_fraction": 0.0,
        "layered.fraction": 1.0,
        **{f"layered.weight_{a}": float(a == arch) for a in ls.ARCHETYPES}, **kw,
    }  # fmt: skip
    return FibHalfGrid(seed, spec)


def _at(L: object, s: float, q: float) -> tuple[float, float]:
    """The world point at slab coordinates (s, q) of a lamella."""
    sv, qv, *_ = L.slab()  # type: ignore[attr-defined]
    ax, ay = L.anchor  # type: ignore[attr-defined]
    sa, qa = L.slab_coords(np.array([ax]), np.array([ay]))  # type: ignore[attr-defined]
    ox, oy = ax - sa[0] * sv[0] - qa[0] * qv[0], ay - sa[0] * sv[1] - qa[0] * qv[1]
    return ox + s * sv[0] + q * qv[0], oy + s * sv[1] + q * qv[1]


def _window_view(w: FibHalfGrid, n: int = 256, fov: float = 5e-6, rot: float = 0.0,
                 mirror: bool = False, depth: float = 0.3, k: int = 0) -> Grid:  # fmt: skip
    """A view on lamella k's first window, ``depth`` of the way down it."""
    L = w.lamellae[k]
    win = L.windows[0]
    x, y = _at(L, 0.5 * (win["s0"] + win["s1"]), L.cap_band + depth * win["length"])
    return Grid(n, n, fov / n, x, y, rot, mirror)


def _disc_total(mm: MaterialMap, key: str, cx: float, cy: float, r: float) -> float:
    g = mm.grid
    cols, rows = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
    x, y = g.pixel_to_world(cols, rows)
    inside = np.hypot(x - cx, y - cy) < r
    a = mm.amounts.get(key, np.zeros(g.shape)).astype(np.float64)
    return float((a * inside).sum() * g.pixel_m**2)


# ---------------------------------------------------------------------------------------------
# the half grid with the feature off: bit for bit what it was
# ---------------------------------------------------------------------------------------------

_RICH = {
    "lamella_count": [4, 4], "lamellae_per_post_max": 1, "lamella_missing_fraction": 0.0,
    "window_broken_fraction": 0.0, "needle_stub_fraction": 1.0, "redeposition_fraction": 1.0,
    "lamella_contamination_mean": 3.0, "debris_per_post": 1.0, "numeral": "4",
    "window_open_fraction": 0.5,
}  # fmt: skip
_FP_CASES = {"default/3": (3, {}), "rich/11": (11, _RICH),
             "sto/5": (5, dict(_RICH, lamella_phase="SrTiO3"))}  # fmt: skip
#: Recorded with the feature off: per case and
#: view, the instance tree (ids, parents, classes and attributes), the instance and footprint
#: counts, a hash of every byte (amounts, opaque, instance pixels and weights, footprints and
#: their crystal patches) and the per-phase sums. Bytes are compared only on the platform
#: they were recorded on (``_platforms.recorded_here``).
_FINGERPRINT = {
    "default/3/0": ("5eedc69eef1c289f4232dfd2", 22, 14, "6fa47e3a202f0e2f9633db8d",
        {"Cu": 363184.724319, "Ga": 33.3931157244, "Pt": 90.6215318069, "Si": 445.463605881, "a-C": 49.0365918465, "hydrocarbon": 0.104072198272, "opaque": 23614.2938149}),
    "default/3/1": ("217cedefc2cbe151359c2dd4", 10, 17, "673da19307aeea47720eb41b",
        {"Cu": 1188024.50188, "Ga": 463379.996567, "Pt": 868184.215002, "Si": 5226063.83313, "a-C": 508413.274827, "hydrocarbon": 2123.92242585, "opaque": 17728.7917515}),
    "default/3/2": ("ade09a22f6294db07b7019ed", 9, 16, "df00a8f2b0ca96b737f150e5",
        {"Cu": 1593.03634135, "Ga": 657406.686724, "Pt": 1246605.70021, "Si": 12521693.0449, "a-C": 775406.907753, "hydrocarbon": 8448.72745693, "opaque": 0.0}),
    "default/3/3": ("4bf1212a39a327c3f72e8249", 2, 1, "f57613e908fe5cf3368ed7e6",
        {"Ga": 2744.32910156, "Si": 2035474.22912, "opaque": 0.0}),
    "default/3/4": ("5de4d0dd0c746474a927280c", 6, 11, "19e6350d0aa7b58db6b1710c",
        {"Cu": 1219059.1187, "Ga": 220324.082579, "Pt": 995674.92795, "Si": 3893244.09227, "a-C": 503615.853112, "opaque": 21751.7233679}),
    "default/3/5": ("5de4d0dd0c746474a927280c", 6, 10, "00a60ff212986577435f9dbb",
        {"Cu": 672996.440869, "Ga": 442336.045305, "Pt": 1850882.98724, "Si": 5441766.74221, "a-C": 637432.598505, "opaque": 1110.0123901}),
    "rich/11/0": ("f968f3a7ac0b5a2f0a6e6351", 35, 29, "0d23fffef78cbd92ed26adb6",
        {"Cu": 382909.692779, "Ga": 165.28348567, "Pt": 349.128333487, "Si": 1726.85186189,
         "a-C": 621.844015345, "hydrocarbon": 1.20728357602, "opaque": 23174.577016}),
    "rich/11/1": ("5a5a1e5c8b26699a4066a18a", 14, 14, "bd52302467f1066378efde7c",
        {"Cu": 1127183.94363, "Ga": 248332.9851, "Pt": 781529.783041, "Si": 8451274.11576, "a-C": 514738.276209, "hydrocarbon": 3135.93395996, "opaque": 19841.0442299}),
    "rich/11/2": ("43bbe2e6e55b498b63b09029", 10, 13, "f887330ee39b0a02720308e3",
        {"Cu": 300705.08091, "Ga": 140173.283331, "Pt": 380868.156388, "Si": 27965152.2791, "a-C": 141731.440966, "hydrocarbon": 2771.68239173, "opaque": 251.156917462}),
    "rich/11/4": ("0ebd3b3ade0908242158e65c", 17, 17, "fafcba081b317f82c75e7d06",
        {"Cu": 1219352.08254, "Ga": 1599666.76222, "Pt": 2885124.20191, "Si": 10802732.3322,
         "a-C": 3622746.77332, "hydrocarbon": 7276.73621804, "opaque": 21474.2342372}),
    "rich/11/6": ("a35e445f5ef1c6b92514691d", 5, 4, "4363fa7df4b5dde8da671774",
        {"Ga": 23319.3144531, "Si": 11298874.3526, "a-C": 1048997.74855, "hydrocarbon": 50929.1938249, "opaque": 0.0}),
    "sto/5/0": ("6c93181ac51ad2f80cdfbddf", 37, 36, "5772e89ab5a40a0396b38faa",
        {"Cu": 381858.437943, "Ga": 110.087433603, "Pt": 255.957264006, "SrTiO3": 2356.95213628,
         "a-C": 364.606635481, "hydrocarbon": 0.246562873479, "opaque": 23174.6474191}),
    "sto/5/1": ("a0d5c74c53f73763b8afb66c", 11, 17, "4f406b79bc375a975f4c1d5e",
        {"Cu": 1219088.67154, "Ga": 596263.663616, "Pt": 1342314.09407, "SrTiO3": 14916909.9399,
         "a-C": 1407540.36139, "hydrocarbon": 440.701932131, "opaque": 19335.6773177}),
    "sto/5/3": ("c4d44df0b4575761c03463e9", 3, 2, "7928753fe5c04e2e6d6bd7ae",
        {"Ga": 25606.4003906, "SrTiO3": 2085077.19238, "a-C": 291884.96987, "opaque": 0.0}),
    "sto/5/5": ("6fab98fdc90acc7fdb390d69", 10, 17, "3d98a996f3193b308e2310aa",
        {"Cu": 630067.424412, "Ga": 1326026.97657, "Pt": 2978130.82782, "SrTiO3": 21953500.011, "a-C": 1184942.15027, "hydrocarbon": 2871.09048739, "opaque": 1253.94187772}),
    "sto/5/6": ("56f06c8e98549166d70fa05a", 4, 3, "40a7979eaa0b80d55dcc5652",
        {"Ga": 13596.4138103, "Pt": 14755.0462553, "SrTiO3": 12322581.0056, "a-C": 5119.35857472, "hydrocarbon": 13238.5651107, "opaque": 0.0}),
}  # fmt: skip
#: The instance trees above without their attributes (``_platforms.structure``: ids,
#: parents, classes), which every platform draws alike (the attributes' floats move by
#: roundings).
_STRUCTURE = {
    "default/3/0": "ef52396d792d0b5c", "default/3/1": "7e8afa8d6a3486d8",
    "default/3/2": "601d3048b4fdb290", "default/3/3": "d01c62813b90b5d9",
    "default/3/4": "babb32a208028d97", "default/3/5": "babb32a208028d97",
    "rich/11/0": "bee7c1fb0a129703", "rich/11/1": "a56058fae17075b7",
    "rich/11/2": "9278a931121bef18", "rich/11/4": "297572bb7bd63571",
    "rich/11/6": "8f452480fdc00556", "sto/5/0": "08234b5e109ee8ff",
    "sto/5/1": "fea06328214438d2", "sto/5/3": "ab4d278d38d89124",
    "sto/5/5": "6e192fa409a5534a", "sto/5/6": "9234198b133e2a4c",
}  # fmt: skip
#: The TEM image of sto/5's first lamella (computed bend contours), hashed.
_FP_TEM = "dd0bf951e8da9e7adab557c6"


def _fp_views(w: FibHalfGrid) -> list[Grid]:
    out = [Grid(256, 256, 3.2e-3 / 256, 0.0, -0.4e-3)]
    for lam in w.lamellae[:2]:
        cx = lam.anchor[0] + 0.4 * lam.reach * lam.u[0]
        cy = lam.anchor[1] + 0.4 * lam.reach * lam.u[1]
        out.append(Grid(256, 256, 22.4e-6 / 256, cx, cy))
        out.append(Grid(200, 160, 8e-6 / 200, cx, cy, 0.7, mirror=True))
        out.append(Grid(128, 128, 2e-6 / 128, cx, cy, 2.1))
    return out


def _fingerprint(mm: MaterialMap) -> tuple[str, int, int, str, dict[str, float]]:
    keys = sorted(mm.amounts)
    exact = hashlib.sha256()
    for k in keys:
        exact.update(k.encode())
        exact.update(np.ascontiguousarray(mm.amounts[k], dtype=np.float32).tobytes())
    exact.update(np.ascontiguousarray(mm.opaque, dtype=np.float32).tobytes())
    tree = hashlib.sha256()
    for inst in mm.instances:
        tree.update(f"{inst.id},{inst.parent_id},{inst.cls};".encode())
        tree.update(json.dumps(inst.attrs, sort_keys=True, default=str).encode())
        exact.update(np.asarray(inst.pixels, dtype=np.int64).tobytes())
        exact.update(np.asarray(inst.weights, dtype=np.float32).tobytes())
    for f in getattr(mm, "footprints", []):
        exact.update(np.asarray(f.pixels, dtype=np.int64).tobytes())
        exact.update(np.asarray(f.coverage, dtype=np.float32).tobytes())
        for k in sorted(f.amounts):
            exact.update(k.encode())
            exact.update(np.asarray(f.amounts[k], dtype=np.float32).tobytes())
        if f.crystal is not None:
            c = f.crystal
            exact.update(f"{c.key},{c.crystal},{c.phase}".encode())
            exact.update(np.asarray(c.thickness_nm, dtype=np.float32).tobytes())
            exact.update(np.asarray(c.orientation, dtype=np.float64).tobytes())
    sums = {k: float(mm.amounts[k].sum(dtype=np.float64)) for k in keys}
    sums["opaque"] = float(mm.opaque.sum(dtype=np.float64))
    return (tree.hexdigest()[:24], len(mm.instances), len(getattr(mm, "footprints", [])),
            exact.hexdigest()[:24], sums)  # fmt: skip


def _same_platform() -> bool:
    return recorded_here()


@pytest.mark.parametrize("case", sorted({k.rsplit("/", 1)[0] for k in _FINGERPRINT}))
def test_the_half_grid_is_unchanged_with_the_feature_off(case: str) -> None:
    seed, spec = _FP_CASES[case]
    w = FibHalfGrid(seed, spec)
    assert all(lam.stack is None for lam in w.lamellae)
    assert w.phases() == FibHalfGrid(seed, dict(spec, **{"layered.fraction": 0.0})).phases()
    for i, g in enumerate(_fp_views(w)):
        key = f"{case}/{i}"
        if key not in _FINGERPRINT:
            continue
        mm = w.render(g)
        tree, n, nfp, exact, sums = _fingerprint(mm)
        want_tree, want_n, want_nfp, want_exact, want_sums = _FINGERPRINT[key]
        assert (n, nfp) == (want_n, want_nfp), key
        assert set(sums) == set(want_sums), key
        for k, v in want_sums.items():
            assert sums[k] == pytest.approx(v, rel=1e-7, abs=1e-6), (key, k)
        if _same_platform():  # the tree with its float attributes, and every byte
            assert (tree, exact) == (want_tree, want_exact), key
        else:  # elsewhere what every platform holds: ids, parents and classes
            assert structure(mm.instances) == _STRUCTURE[key], key


def test_the_half_grid_tem_image_with_contours_is_unchanged() -> None:
    w = FibHalfGrid(5, dict(_RICH, lamella_phase="SrTiO3"))
    lam = w.lamellae[0]
    g = Grid(128, 128, 6e-6 / 128, lam.anchor[0] + 0.5 * lam.reach * lam.u[0],
             lam.anchor[1] + 0.5 * lam.reach * lam.u[1])  # fmt: skip
    o = TemOptics(300e3, 3e-3, 1e-9, 1.0, 1e-5, (g.center_x_m, g.center_y_m))
    img = imaging.tem_expected(w.render(g), o, phases=w.phases())
    if _same_platform():
        got = hashlib.sha256(np.ascontiguousarray(img, dtype=np.float32).tobytes()).hexdigest()
        assert got[:24] == _FP_TEM
    assert np.all(np.isfinite(img))


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_spec_defaults_are_off_and_round_trip() -> None:
    s = ls.LayeredSpec()
    assert s.fraction == 0.0
    d = s.to_dict()
    json.dumps(d)
    assert ls.LayeredSpec.from_dict(d) == s
    full = FibHalfGridSpec()
    assert isinstance(full.layered, ls.LayeredSpec) and full.layered == s
    d = full.to_dict()
    json.dumps(d)
    assert FibHalfGridSpec.from_dict(d) == full


def test_dotted_keys_patch_fields_and_mapping_entries() -> None:
    s = FibHalfGridSpec.from_dict({
        "layered": {"fraction": 0.5, "oxide_film_weights": {"YBCO": 1.0}},
        "layered.fraction": 0.7,
        "layered.oxide_film_nm.YBCO": [40, 80],
        "layered.oxide_cap_weights.Au": 0.3,
        "layered.crystal_axes.Si": [[1, 1, 0], [0, 0, 1]],
    })  # fmt: skip
    L = s.layered
    assert L.fraction == 0.7
    assert L.mapping("oxide_film_weights") == {"YBCO": 1.0}
    assert L.mapping("oxide_film_nm")["YBCO"] == (40, 80)
    assert L.mapping("oxide_film_nm")["LSMO"] == (5.0, 60.0)  # the other entries stay
    assert L.mapping("oxide_cap_weights")["Au"] == 0.3
    assert ls.crystal_axes(L, "Si") == ((1, 1, 0), (0, 0, 1))
    assert ls.crystal_axes(L, "GaN") == ((1, 0, 0), (0, 0, 1))
    assert FibHalfGridSpec.from_dict(s.to_dict()) == s
    # a None entry removes it
    s2 = FibHalfGridSpec.from_dict({"layered.oxide_cap_weights.Au": None})
    assert "Au" not in s2.layered.mapping("oxide_cap_weights")


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"layered.fraction": 1.5}, "fraction"),
        ({"layered.weight_gan_hemt": -1.0}, "weight_gan_hemt"),
        ({"layered.cmos_m1_pitch_nm": [100.0, 50.0]}, "cmos_m1_pitch_nm"),
        ({"layered.cmos_line_phase": "unobtainium"}, "cmos_line_phase"),
        ({"layered.oxide_substrate_weights": {"Kryptonite": 1.0}}, "oxide_substrate_weights"),
        ({"layered.rough_max_fraction": 0.6}, "rough_max_fraction"),
        ({"layered.cmos_levels": [0, 3]}, "cmos_levels"),
        ({"layered.crystal_axes.GaN": [[0, 0, 1], [0, 0, 2]]}, "parallel"),
        ({"layered.crystal_axes.Unobtainium": [[1, 0, 0], [0, 0, 1]]}, "crystal"),
        ({"layered.fraction": 0.5, "layered.oxide_film_weights": {"YBCO": 0.0}}, "all weights"),
        ({"layered.oxide_film_weights": {"CeO2": 1.0}}, "oxide_film_nm"),
        ({"layered.no_such_field": 1.0}, "no_such_field"),
        ({"layered.fraction.x": 1.0}, "entry"),
    ],
)
def test_bad_values_fail_naming_the_field(patch: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FibHalfGridSpec.from_dict(patch)


def test_spec_key_problem_knows_the_layered_keys() -> None:
    assert spec_key_problem("layered") is None
    assert spec_key_problem("layered.fraction") is None
    assert spec_key_problem("layered.oxide_film_nm.YBCO") is None
    assert "unknown" in spec_key_problem("layered.no_such_field")
    assert spec_key_problem("layered.fraction.x") is not None
    assert "unknown" in spec_key_problem("associations.x.rate")


# ---------------------------------------------------------------------------------------------
# closed forms
# ---------------------------------------------------------------------------------------------


def test_periodic_cover_is_the_box_filter_of_the_bars() -> None:
    rng = np.random.default_rng(1)
    for _ in range(40):
        pitch = rng.uniform(20.0, 500.0)
        width = rng.uniform(0.05, 0.95) * pitch
        off = rng.uniform(-1e3, 1e3)
        a = rng.uniform(5.0, 2000.0)
        b = rng.uniform(0.0, 1.0) * a
        s = rng.uniform(-3000.0, 3000.0, 30)
        x = np.linspace(-0.5, 0.5, 401)
        xa, xb = np.meshgrid(x * a, x * b)  # the pixel's projection: U(a) + U(b), sampled
        u = s[:, None] + (xa + xb).ravel()[None, :]
        d = np.abs((u - off) - pitch * np.round((u - off) / pitch))
        want = (d < 0.5 * width).mean(axis=1)
        got = ll.periodic_cover(s, pitch, width, off, a, b)
        np.testing.assert_allclose(got, want, atol=6e-3)
    # its mean over positions is the line fraction, at any pixel
    s = np.linspace(0.0, 1000.0, 100001)
    for a, b in ((37.0, 11.0), (337.0, 211.0), (5.0, 0.0)):
        assert ll.periodic_cover(s, 100.0, 30.0, 7.0, a, b).mean() == pytest.approx(0.3, abs=1e-4)


def test_lines_cut_along_hold_metal_by_the_local_thickness() -> None:
    # a column thinner than the space holds no metal or a whole line's width; a thick one
    # the line fraction
    t = np.array([5.0, 20.0, 1000.0, 1e5])
    share = ll.along_share(t, 100.0, 30.0, 50.0)  # mid-plane between lines
    assert share[0] == 0.0
    assert share[-1] == pytest.approx(0.3, abs=1e-3)
    inside = ll.along_share(np.array([10.0]), 100.0, 30.0, 15.0)  # mid-plane inside a line
    assert inside[0] == pytest.approx(1.0)


def _pixel_axes(rng: np.random.Generator) -> tuple[float, float, float, float]:
    th, ph = rng.uniform(0.0, 2.0 * math.pi, 2)
    sg = -1.0 if rng.random() < 0.5 else 1.0
    ucol, urow = (math.cos(th), math.sin(th)), (-math.sin(th) * sg, math.cos(th) * sg)
    sv, qv = (math.cos(ph), math.sin(ph)), (-math.sin(ph), math.cos(ph))
    return (ucol[0] * sv[0] + ucol[1] * sv[1], ucol[0] * qv[0] + ucol[1] * qv[1],
            urow[0] * sv[0] + urow[1] * sv[1], urow[0] * qv[0] + urow[1] * qv[1])  # fmt: skip


def test_rotated_pixels_are_covered_exactly_by_depth_slices() -> None:
    """Rectangles and a band's lines on a rotated pixel: the depth slices against a
    600 x 600 sampling of the pixel (a product of the two axes' filters was off by up to
    0.1 of the pixel)."""
    rng = np.random.default_rng(3)
    m = 600
    a, b = np.meshgrid((np.arange(m) + 0.5) / m - 0.5, (np.arange(m) + 0.5) / m - 0.5)
    worst_r = worst_l = 0.0
    for _ in range(60):
        axes = _pixel_axes(rng)
        cs, cq, rs, rq = axes
        S, Z = a * cs + b * rs, a * cq + b * rq
        s0, s1 = sorted(rng.uniform(-1.5, 1.5, 2))
        z0, z1 = sorted(rng.uniform(-1.5, 1.5, 2))
        got = float(ll._rect_slices(np.array(s0), np.array(s1), np.array(z0), np.array(z1),
                                    axes, 1.0))  # fmt: skip
        want = float(((S >= s0) & (S < s1) & (Z >= z0) & (Z < z1)).mean())
        worst_r = max(worst_r, abs(got - want))
        pitch = rng.uniform(0.2, 3.0)
        width = rng.uniform(0.05, 0.95) * pitch
        u = rng.uniform(-5.0, 5.0)
        got = float(ll._lines_slices(np.array(u), np.array(z0), np.array(z1), pitch, width,
                                     axes, 1.0))  # fmt: skip
        want = float(((np.mod(u + S, pitch) < width) & (Z >= z0) & (Z < z1)).mean())
        worst_l = max(worst_l, abs(got - want))
    assert worst_r < 0.01 and worst_l < 0.015


# ---------------------------------------------------------------------------------------------
# stacks
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ls.ARCHETYPES)
def test_stacks_are_ordered_and_their_interfaces_never_cross(arch: str) -> None:
    spec = ls.LayeredSpec.from_dict({"fraction": 1.0, **{f"weight_{a}": float(a == arch)
                                                          for a in ls.ARCHETYPES}})  # fmt: skip
    geo = ls.Geometry(-5e-6, 5e-6, 10e-6, 1200.0, [(-2e-6, 2e-6, 6e-6)])
    for i in range(12):
        st = ls.draw_stack(1234, i, spec, geo)
        assert st is not None and st.archetype == arch
        assert math.isinf(st.bands[-1].thick) and st.bands[0].rough is None
        tops = [b.top for b in st.bands]
        assert tops == sorted(tops) and all(b.thick > 0.0 for b in st.bands)
        for b in st.bands:
            assert sum(b.matrix.values()) <= 1.0 + 1e-9
            assert all(k in materials.PHASES for k in b.matrix)
        for j in range(1, len(st.bands) - 1):
            # no layer can close: its interfaces approach by at most rough_max_fraction of
            # it (own waviness, plus the share of the one below it does not follow)
            up, lo = st.bands[j].rough, st.bands[j + 1].rough
            own = float(np.sum(np.abs(up.amp))) if up else 0.0
            rho = up.rho if up else 0.0
            below = lo.bound if lo else 0.0
            assert own + abs(1.0 - rho) * below <= 0.45 * st.bands[j].thick * (1 + 1e-9) + 1e-15
        # nor the top layer, under the flat top surface
        r1 = st.bands[1].rough if len(st.bands) > 1 else None
        if r1 is not None:
            assert r1.bound <= 0.45 * st.bands[0].thick * (1 + 1e-9) + 1e-15
        assert set(st.phases) <= set(ls.possible_phases(spec))
    # the same key and index draw the same stack; another index another
    a, b = ls.draw_stack(1234, 0, spec, geo), ls.draw_stack(1234, 0, spec, geo)
    assert [x.name for x in a.bands] == [x.name for x in b.bands]
    assert [x.thick for x in a.bands] == [x.thick for x in b.bands]


def test_a_custom_stack_is_any_list_of_layers() -> None:
    """``custom_layers`` on ``custom_substrate``: each layer's phase, thickness prior, fill,
    waviness, crystallinity and ROI flag, in order; bad entries fail naming them."""
    layers = [{"phase": "TiN", "nm": [20, 30]},
              {"phase": "SiO2", "nm": [100, 200], "rough_nm": [1, 3], "fill": 0.8},
              {"phase": "Si", "nm": [50, 60], "crystalline": True, "roi": True}]  # fmt: skip
    w = _world("custom", **{"layered.custom_layers": layers, "layered.custom_substrate": "SrTiO3"})
    st = w.lamellae[0].stack
    assert [b.phase for b in st.bands] == ["TiN", "SiO2", "Si", "SrTiO3"]
    assert st.bands[1].matrix == {"SiO2": 0.8} and st.bands[1].rough is not None
    assert st.bands[2].crystal == "Si" and st.bands[2].roi and st.bands[0].crystal is None
    assert 50e-9 <= st.bands[2].thick <= 60e-9
    assert {"TiN", "SiO2", "SrTiO3"} <= set(w.phases())
    spec = w.spec
    assert FibHalfGridSpec.from_dict(spec.to_dict()) == spec
    m = w.render(_window_view(w, n=128, fov=1.0e-6, depth=0.0))
    check_map(m, w.phases(), CLASSES, signed={"interface"})
    with pytest.raises(ValueError, match="custom_layers"):
        FibHalfGridSpec.from_dict({"layered.custom_layers": [{"phase": "TiN"}]})
    with pytest.raises(ValueError, match="unknown keys"):
        FibHalfGridSpec.from_dict({"layered.custom_layers": [{"phase": "TiN", "nm": [1, 2],
                                                              "colour": 3}]})  # fmt: skip


def test_no_lamella_is_layered_at_fraction_0_and_all_at_1() -> None:
    assert all(L.stack is None for L in FibHalfGrid(3, {"lamella_count": [4, 4]}).lamellae)
    w = FibHalfGrid(3, {"lamella_count": [4, 4], "layered.fraction": 1.0})
    assert all(L.stack is not None for L in w.lamellae)
    # the geometry the seed gives is the same with the feature on (its draws are its own)
    w0 = FibHalfGrid(3, {"lamella_count": [4, 4]})
    for a, b in zip(w.lamellae, w0.lamellae, strict=True):
        assert (a.anchor, a.reach, a.extent, a.frame_nm) == (b.anchor, b.reach, b.extent,
                                                            b.frame_nm)  # fmt: skip
        assert [x["t0"] for x in a.windows] == [x["t0"] for x in b.windows]


def test_crystalline_substrates_bend_and_amorphous_ones_do_not() -> None:
    w = _world("oxide_film")
    for L in w.lamellae:
        assert L.crystal is not None and L.plate_phase == L.stack.substrate == "SrTiO3"
    w = _world("perovskite_cell")
    assert all(L.crystal is None for L in w.lamellae)  # glass: no plate, no contours


# ---------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ls.ARCHETYPES)
def test_render_keeps_the_contract_and_is_deterministic(arch: str) -> None:
    w = _world(arch)
    g = _window_view(w, n=160, fov=4e-6, rot=0.4, mirror=True)
    a = w.render(g)
    check_map(a, w.phases(), CLASSES, signed={"interface"})
    b = _world(arch).render(g)
    assert sorted(a.amounts) == sorted(b.amounts)
    for k in a.amounts:
        np.testing.assert_array_equal(a.amounts[k], b.amounts[k])
    assert [(i.id, i.parent_id, i.cls) for i in a.instances] == [
        (i.id, i.parent_id, i.cls) for i in b.instances
    ]
    assert len(a.footprints) == len(b.footprints)
    stack_phases = set(w.lamellae[0].stack.phases)
    assert stack_phases & set(a.amounts), "the view holds the stack"


@pytest.mark.parametrize("arch", ls.ARCHETYPES)
def test_views_agree_where_they_overlap(arch: str) -> None:
    """A rotated, mirrored view and an axis-aligned one of the same place hold the same
    material inside a disc (amounts are area averages anchored in the lamella)."""
    w = _world(arch, seed=11)
    g0 = _window_view(w, n=200, fov=3e-6)
    g1 = Grid(160, 160, 3e-6 / 160, g0.center_x_m + 0.2e-6, g0.center_y_m - 0.1e-6, 1.1, True)
    m0, m1 = w.render(g0), w.render(g1)
    for key in m0.amounts:
        a = _disc_total(m0, key, g0.center_x_m, g0.center_y_m, 1.0e-6)
        b = _disc_total(m1, key, g0.center_x_m, g0.center_y_m, 1.0e-6)
        assert a == pytest.approx(b, rel=0.03, abs=1e-3 * max(a, b) + 1e-22), key


@pytest.mark.parametrize("arch", ls.ARCHETYPES)
def test_level_of_detail_conserves_every_phase(arch: str) -> None:
    """Totals in a 20 nm-pixel view against the 5 x 5 block means of a 4 nm-pixel one."""
    w = _world(arch, seed=11)
    n, k, fov = 100, 5, 2e-6
    g0 = _window_view(w, n=n, fov=fov)
    coarse = Grid(n, n, fov / n, g0.center_x_m, g0.center_y_m, 0.3)
    fine = Grid(n * k, n * k, fov / n / k, g0.center_x_m, g0.center_y_m, 0.3)
    mc, mf = w.render(coarse), w.render(fine)
    for key in set(mc.amounts) | set(mf.amounts):
        a = mc.amounts.get(key, np.zeros(coarse.shape)).astype(np.float64)[1:-1, 1:-1].sum()
        b = mf.amounts.get(key, np.zeros(fine.shape)).astype(np.float64)
        b = b.reshape(n, k, n, k).mean(axis=(1, 3))[1:-1, 1:-1].sum()
        assert a == pytest.approx(b, rel=0.015, abs=1e-6 * max(a, b) + 1e-9), key


@pytest.mark.parametrize("arch", ["oxide_film", "gan_hemt"])
def test_the_stack_fills_the_lamella_the_homogeneous_one_held(arch: str) -> None:
    """With no vacuum in the stack (dense films, alloys as mixtures), its phases add up per
    pixel to the homogeneous lamella's host in the same place (the geometry is the same:
    the stack draws from a stream of its own), and everything else is untouched."""
    kw = {"lamella_phase": "Si", "bend_model": "none", "layered.top_carbon_fraction": 0.0,
          "layered.hemt_gate_fraction": 0.0, "layered.hemt_ohmic_fraction": 0.0}  # fmt: skip
    w = _world(arch, seed=5, **kw)
    w0 = FibHalfGrid(5, {"lamella_count": [2, 2], "lamella_missing_fraction": 0.0,
                         "window_broken_fraction": 0.0, "lamella_phase": "Si",
                         "bend_model": "none"})  # fmt: skip
    g = _window_view(w, n=200, fov=6e-6, rot=0.2)
    m, m0 = w.render(g), w0.render(g)
    stack = set(w.lamellae[0].stack.phases) | set(w.lamellae[1].stack.phases)
    total = sum(m.amounts[p].astype(np.float64) for p in stack if p in m.amounts)
    np.testing.assert_allclose(total, m0.amounts["Si"], rtol=2e-4, atol=1e-3)
    for key in ("Pt", "a-C", "Cu", "hydrocarbon"):
        if key in m0.amounts and key not in stack:
            np.testing.assert_allclose(m.amounts[key], m0.amounts[key], rtol=1e-6, atol=1e-6)


def test_a_layered_window_holds_its_film_at_the_window_thickness() -> None:
    """Deep inside a flat window and a flat film, a pixel holds the film's phase at the
    window's thickness less the damage layers' implanted Ga share."""
    w = _world("oxide_film", seed=2, curtain_fraction=0.0, window_steps=[0, 0],
               window_wedge_nm_per_um=[0.0, 0.0], **{
                   "layered.oxide_film_weights": {"YBCO": 1.0},
                   "layered.oxide_film_nm.YBCO": [200.0, 200.0],
                   "layered.oxide_rough_nm": [1e-6, 1e-6],
                   "layered.oxide_cap_weights": {"none": 1.0},
                   "layered.top_carbon_fraction": 0.0})  # fmt: skip
    L = w.lamellae[0]
    win = L.windows[0]
    x, y = _at(L, 0.5 * (win["s0"] + win["s1"]), L.cap_band + 100e-9)
    g = Grid(40, 40, 2e-9, x, y)  # 80 nm square inside the film
    m = w.render(g)
    want = win["t0"] - 2.0 * min(L.damage_nm, 0.5 * win["t0"]) * L.ga_fraction
    np.testing.assert_allclose(m.amounts["YBCO"], want, rtol=1e-5)
    assert "SrTiO3" not in m.amounts


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ls.ARCHETYPES)
def test_hierarchy_is_lamella_window_layer_feature(arch: str) -> None:
    w = _world(arch)
    m = w.render(_window_view(w, n=256, fov=5e-6))
    by_id = {i.id: i for i in m.instances}
    layers = [i for i in m.instances if i.cls == "layer"]
    assert layers
    for inst in m.instances:
        parent = by_id.get(inst.parent_id)
        if inst.cls in ("layer", "interface"):
            assert parent is not None and parent.cls in ("thin_window", "lamella"), inst.cls
        elif inst.cls in ("metal_line", "via", "gate", "particle", "contact"):
            assert parent is not None and parent.cls == "layer", inst.cls
        elif inst.cls == "pore":
            assert parent is not None and parent.cls in ("layer", "particle")
    for inst in layers:
        a = inst.attrs
        assert {"phase", "index", "thickness_nm", "crystalline"} <= set(a)
        assert a["phase"] in materials.PHASES
    lam = next(i for i in m.instances if i.cls == "lamella")
    assert lam.attrs["layered"] == 1 and lam.attrs["archetype"] == arch


def test_interfaces_are_balanced_lines_and_rois_are_flagged() -> None:
    w = _world("gan_hemt")
    m = w.render(_window_view(w, n=256, fov=2e-6, depth=0.02))
    found = [i for i in m.instances if i.cls == "interface"]
    assert found and any(i.attrs["roi"] == 1 for i in found)
    for i in found:
        assert labels.is_line(i)
        assert abs(float(i.weights.sum())) < 0.05 * float(np.abs(i.weights).sum())


def test_end_to_end_stem_and_tem_views_with_layered_lamellae() -> None:
    for arch in ("cmos_device", "battery_cathode"):
        w = _world(arch)
        g = _window_view(w, n=128, fov=4e-6)
        so = StemOptics(300e3, 30e-3, DETECTORS, current_a=40e-12, dwell_s=2e-6)
        v = _render_view(w, g, "STEM", so, StemResponse(), np.random.default_rng(1))
        to = TemOptics(300e3, 3e-3, 1e-9, 0.5, 20e-6, (g.center_x_m, g.center_y_m))
        vt = _render_view(w, g, "TEM", to, CameraResponse(), np.random.default_rng(2))
        for view in (v, vt):
            assert all(np.all(np.isfinite(c)) for c in view.counts.values())
            ids = {i.id for i in view.instances}
            assert all(i.parent_id == 0 or i.parent_id in ids for i in view.instances)
            sem = labels.semantic_map(view.instances, g)
            assert int(sem.max()) < len(labels.VOCABULARY)
            for i in view.instances:
                for ch in view.counts:
                    assert i.attrs[f"visible_{ch}"] in (-1, 0, 1)
        layer_snr = [i.attrs["snr_HAADF"] for i in v.instances if i.cls == "layer"]
        assert any(np.isfinite(layer_snr))


def test_crystalline_layers_carry_their_own_crystal_patches() -> None:
    """The substrate's and an epitaxial film's band matrices are footprints with patches of
    their own crystals (keys apart); amorphous bands get none."""
    w = _world("oxide_film", seed=4, **{"layered.oxide_film_weights": {"YBCO": 1.0},
                                        "layered.oxide_film_nm.YBCO": [150.0, 300.0]})  # fmt: skip
    g = _window_view(w, n=128, fov=1.5e-6, depth=0.0)
    m = w.render(g)
    patches = [fp.crystal for fp in m.footprints if fp.crystal is not None]
    names = {p.crystal for p in patches}
    assert {"SrTiO3", "YBCO"} <= names
    keys = {p.crystal: p.key for p in patches}
    assert keys["SrTiO3"] != keys["YBCO"]
    for fp in m.footprints:  # each patch samples the tilt at its own pixels' centres
        if fp.crystal is not None:
            col, row = g.world_to_pixel(fp.crystal.x_m, fp.crystal.y_m)
            got = np.floor(row).astype(np.int64) * g.nx + np.floor(col).astype(np.int64)
            np.testing.assert_array_equal(got, fp.pixels)
    w2 = _world("perovskite_cell")
    m2 = w2.render(_window_view(w2, n=128, fov=2e-6))
    assert all(fp.crystal is None for fp in m2.footprints)


# ---------------------------------------------------------------------------------------------
# materials, crystals and plates the feature adds
# ---------------------------------------------------------------------------------------------


def test_new_crystals_match_their_phases_densities() -> None:
    for name, phase, rel in (("GaN", "GaN", 0.01), ("AlN", "AlN", 0.01), ("Al2O3", "Al2O3", 0.01),
                             ("MgO", "MgO", 0.01), ("YBCO", "YBCO", 0.01),
                             ("LaAlO3", "LaAlO3", 0.01), ("SiC", "SiC", 0.02)):  # fmt: skip
        cr = crystals.CRYSTALS[name]
        mass = sum(materials.ATOMIC_WEIGHT[int(z)] for z, *_ in cr.atoms)
        rho = mass / (6.02214076e23 * crystals.cell_volume_a3(cr) * 1e-24)
        density = materials.atoms_per_nm(phase)  # atoms per A^2 per nm
        atoms = len(cr.atoms) / crystals.cell_volume_a3(cr) * 10.0
        assert density == pytest.approx(atoms, rel=rel + 0.01), name
        assert rho > 0.0
    al2o3 = crystals.CRYSTALS["Al2O3"]
    assert len(al2o3.atoms) == 30
    assert math.isinf(crystals.extinction_distance_a(al2o3, (0, 0, 1), 300e3))
    assert math.isfinite(crystals.extinction_distance_a(al2o3, (1, 0, 4), 300e3))


def test_substrates_with_crystals_have_plates() -> None:
    for phase in ("Si", "SrTiO3", "Al2O3", "SiC", "MgO", "LaAlO3", "DyScO3"):
        assert ls.plate_crystal(phase) is not None, phase
        assert mechanics.PLATE_MATERIALS[phase].source
    assert ls.plate_crystal("soda_lime_glass") is None and ls.plate_crystal("Al") is None


# ---------------------------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_render_cost_at_512() -> None:
    """World render of a 512^2 view on a layered lamella, warm, one core: fields of 1, 2, 5,
    10 and 20 um on the window and off it (its wall, its top under the cap), 200 um and
    3 mm. Measured on an Apple M5 Max: at most ~57 ms at 1 um,
    ~54 ms at 2 um, ~47 ms at 5-10 um, ~40 ms at 20 um and 16-19 ms at 200 um-3 mm, against
    18-21 ms and 7-10 ms for the homogeneous lamella; the bound scales with the machine's
    load (``_timing``)."""
    times = {}
    clock = Clock()
    for arch in [a for a in ls.ARCHETYPES if a != "custom"]:
        w = _world(arch, seed=11)
        L = w.lamellae[0]
        win = L.windows[0]
        places = {"window": (0.5 * (win["s0"] + win["s1"]), 0.3 * win["length"]),
                  "wall": (win["s1"], 0.6 * win["length"]),
                  "top": (win["s0"], 0.05 * win["length"])}  # fmt: skip
        for fov in (1e-6, 2e-6, 5e-6, 10e-6, 20e-6, 200e-6, 3e-3):
            for name, (s_, z_) in places.items():
                if fov >= 1e-4 and name != "window":
                    continue
                if fov >= 1e-3:
                    g = Grid(512, 512, fov / 512, 0.0, -0.3e-3)
                else:
                    x, y = _at(L, s_, L.cap_band + z_)
                    g = Grid(512, 512, fov / 512, x, y, 0.3)
                w.render(g)
                times[(arch, fov, name)] = 1e3 * min(clock.time(w.render, g) for _ in range(3))
    print({f"{a} {f * 1e6:g} um {n}": round(t, 1) for (a, f, n), t in times.items()})
    clock.check(max(times.values()), 90.0, "layered lamella, slowest view (best of 3)")


# ---------------------------------------------------------------------------------------------
# amounts against closed forms, objects and their
# hosts, defocus, labels, the stacks' physics and associations
# ---------------------------------------------------------------------------------------------

_FLAT = {"curtain_fraction": 0.0, "window_steps": [0, 0], "window_wedge_nm_per_um": [0.0, 0.0]}


def _slab_view(L: object, s: float, z: float, fov: float, n: int = 256) -> Grid:
    """A view aligned with the slab, centred at s and depth z below the top surface."""
    sv, *_ = L.slab()  # type: ignore[attr-defined]
    x, y = _at(L, s, L.cap_band + z)  # type: ignore[attr-defined]
    return Grid(n, n, fov / n, x, y, math.atan2(sv[1], sv[0]), True)


def _slab_px(L: object, g: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(s, depth below the top surface) of a view's pixel centres."""
    cols, rows = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
    x, y = g.pixel_to_world(cols, rows)
    s_, q_ = L.slab_coords(x.ravel(), y.ravel())  # type: ignore[attr-defined]
    return s_.reshape(g.shape), (q_ - L.cap_band).reshape(g.shape)  # type: ignore[attr-defined]


def _cmos_one_level(along: bool, **kw: object) -> FibHalfGrid:
    spec = {"layered.across_fraction": 0.0 if along else 1.0, "layered.alternate_fraction": 0.0,
            "layered.cmos_levels": [1, 1], "layered.cmos_top_level": [1, 1],
            "layered.cmos_m1_pitch_nm": [60.0, 60.0], "layered.cmos_al_fraction": 0.0,
            "layered.cmos_roi_in_window_fraction": 0.0, "layered.cmos_thick_top_fraction": 0.0,
            "layered.top_carbon_fraction": 0.0, "layered.cmos_rough_nm": [1e-4, 1e-4], **kw}
    return _world("cmos_device", seed=4, **_FLAT, **spec)


@pytest.mark.parametrize("along", [False, True])
def test_metal_lines_hold_their_closed_form_amounts_in_a_flat_window(along: bool) -> None:
    """A level's line metal per pixel in a flat window, over whole periods (cut across) or
    anywhere (cut along: the share inside the lines at the window's thickness),
    is the closed form (guards the along share, the box filter and the depth slices)."""
    w = _cmos_one_level(along)
    L = w.lamellae[0]
    band = next(b for b in L.stack.bands if b.kind == "metal_level")
    ln = band.lines
    win = L.windows[0]
    t0 = win["t0"]
    mid = band.top + 0.5 * band.thick
    g = _slab_view(L, 0.5 * (win["s0"] + win["s1"]), mid, 8 * ln.pitch, 512)
    m = w.render(g)
    _, zz = _slab_px(L, g)
    inside = np.abs(zz - mid) < 0.5 * band.thick - 2.0 * g.pixel_m
    metal = ln.attrs["phase"]
    got = m.amounts.get(metal, np.zeros(g.shape)).astype(np.float64)[inside].mean()
    solid = t0 - 2.0 * min(L.damage_nm, 0.5 * t0) * L.ga_fraction
    if along:  # sampled across the column: lines on [k pitch, k pitch + width)
        yy = ln.y_mid + (np.arange(200001) / 200000 - 0.5) * t0 * 1e-9
        share = float((np.mod(yy, ln.pitch) < ln.width).mean())
    else:
        share = ln.width / ln.pitch
    want = solid * share * ln.fill[metal]
    assert got == pytest.approx(want, rel=2e-3, abs=1e-3 * solid)


def test_damage_layers_implant_ga_by_each_phases_atom_density() -> None:
    w = _world("oxide_film", seed=2, **_FLAT, **{
        "layered.oxide_film_weights": {"YBCO": 1.0}, "layered.oxide_film_nm.YBCO": [200.0, 200.0],
        "layered.oxide_rough_nm": [1e-6, 1e-6], "layered.oxide_cap_weights": {"none": 1.0},
        "layered.top_carbon_fraction": 0.0})  # fmt: skip
    L = w.lamellae[0]
    win = L.windows[0]
    x, y = _at(L, 0.5 * (win["s0"] + win["s1"]), L.cap_band + 100e-9)
    m = w.render(Grid(40, 40, 2e-9, x, y))
    t0 = win["t0"]
    want = (2.0 * min(L.damage_nm, 0.5 * t0) * L.ga_fraction * materials.atoms_per_nm("YBCO")
            / materials.atoms_per_nm("Ga"))  # fmt: skip
    np.testing.assert_allclose(m.amounts["Ga"], want, rtol=1e-5)


def test_a_defocused_layered_lamella_is_blurred_whole() -> None:
    """Off the focal plane, every amount of the lamella that is not in a footprint is in
    its layer (a pixel's whole stack is blurred, not its edges only), and STEM shows no
    dark holes inside it."""
    kw = {"lamella_dz_um": [15.0, 15.0], "layered.battery_collector_fraction": 0.0}
    w = _world("battery_cathode", seed=3, **kw)
    g = _window_view(w, n=160, fov=6e-6)
    m = w.render(g)
    assert m.layers
    lay = m.layers[0]
    stack = set(w.lamellae[0].stack.phases) & set(m.amounts)
    for ph in stack:
        total = float(m.amounts[ph].astype(np.float64)[np.unravel_index(lay.pixels, g.shape)].sum())
        held = float(lay.amounts.get(ph, np.zeros(1)).astype(np.float64).sum())
        held += sum(float(m.footprints[i].amounts.get(ph, np.zeros(1)).astype(np.float64).sum())
                    for i in lay.footprints)  # fmt: skip
        assert held == pytest.approx(total, rel=1e-4), ph
    so = StemOptics(300e3, 30e-3, DETECTORS, current_a=40e-12, dwell_s=2e-6)
    img = imaging.stem_expected(m, so, phases=w.phases())["HAADF"]
    w0 = _world("battery_cathode", seed=3, **dict(kw, lamella_dz_um=[0.0, 0.0]))
    img0 = imaging.stem_expected(w0.render(g), so, phases=w0.phases())["HAADF"]
    lit = img0 > 0.2 * img0.max()
    core = lit & np.roll(lit, 8, 0) & np.roll(lit, -8, 0) & np.roll(lit, 8, 1) & np.roll(lit, -8, 1)
    assert core.any() and img[core].min() > 0.2 * float(np.median(img0[core]))


def test_objects_whose_chord_misses_the_slab_leave_it_as_it_was() -> None:
    """Contacts moved far off the slab along the beam change no amount and leave no label
    (they carved their hosts' gate stripes and were labelled where milled away)."""
    kw = {"layered.cmos_contact_fraction": [0.8, 0.8], "layered.cmos_levels": [2, 2],
          "layered.cmos_top_level": [0, 0]}
    g = None
    out = []
    for mode in ("away", "none"):
        w = _cmos_one_level(True, **kw)
        L = w.lamellae[0]
        for b in L.stack.bands:
            for o in b.objects:
                if o.kind == "contact":
                    o.y[:] = 1e-3  # a millimetre off the mid-plane
            if mode == "none":
                b.objects = [o for o in b.objects if o.kind != "contact"]
        gate = next(b for b in L.stack.bands if b.kind == "gate_level")
        win = L.windows[0]
        g = g or _slab_view(L, 0.5 * (win["s0"] + win["s1"]), gate.top, 1e-6, 200)
        out.append(w.render(g))
    away, none = out
    assert set(away.amounts) == set(none.amounts)
    for k in away.amounts:
        np.testing.assert_allclose(away.amounts[k], none.amounts[k], rtol=1e-6, atol=1e-4)
    assert not [i for i in away.instances if i.cls == "contact"]


def test_hemt_stacks_follow_their_substrate_and_grade_toward_gan() -> None:
    """Transitions (on Si only, by default) step their Al fraction down toward the GaN
    buffer; alloys are crystals that bend with the stack; the T-gate's foot fills the
    passivation and its head stands on it in the level above; ohmics are their metal
    stack's height."""
    seen_si = seen_sic = 0
    for seed in range(12):
        w = _world("gan_hemt", seed=seed, **{"layered.hemt_transition_steps": [3, 3],
                                             "layered.hemt_across_fraction": 1.0,
                                             "layered.hemt_ohmic_fraction": 1.0})  # fmt: skip
        st = w.lamellae[0].stack
        sub = st.substrate
        tr = [b for b in st.bands if b.kind == "transition"]
        if sub == "Si":
            seen_si += 1
            al = [b.attrs["al_fraction"] for b in tr]
            assert len(al) == 3 and al == sorted(al)  # top down: rising toward AlN
        else:
            assert not tr
            seen_sic += sub == "SiC"
        for b in st.bands:
            if b.kind in ("barrier", "transition"):
                assert b.crystal in ("GaN", "AlN") and b.material.startswith("Al")
                assert b.matrix["AlN"] == pytest.approx(b.attrs["al_fraction"])
                assert b.crystal == ("AlN" if b.attrs["al_fraction"] > 0.5 else "GaN")
        pas = next(b for b in st.bands if b.kind == "passivation")
        level = next(b for b in st.bands if b.name == "gate head level")
        stem = next(o for o in pas.objects if o.kind == "gate")
        head = next(o for o in level.objects if o.kind == "gate")
        assert 2.0 * stem.hz[0] / pas.thick == pytest.approx(1.0)
        assert head.hs[0] > stem.hs[0]
        assert (head.z[0] + head.hz[0]) / level.thick == pytest.approx(1.0)
        ohm = sum(2.0 * o.hz[0] for b in st.bands for o in b.objects if o.kind == "ohmic")
        total = sum(v for _, v in ls.LayeredSpec().hemt_ohmic_nm) * 1e-9
        assert ohm / total == pytest.approx(1.0, rel=1e-9)
    assert seen_si and seen_sic


def test_battery_particles_keep_their_size_at_the_foil() -> None:
    """The foil cuts the spheres instead of shrinking them, and a coating is at least a
    good part of a particle thick: sections with and without a collector are alike."""
    med = {}
    cut = 0
    for coll in (0.0, 1.0):
        ds = []
        for seed in range(8):
            w = _world("battery_cathode", seed=seed, **{
                "layered.battery_collector_fraction": coll,
                "layered.battery_particle_um": [6.0, 6.0], "layered.battery_size_cv": [0.2, 0.2],
                "layered.battery_composite_ratio": [0.6, 1.0]})  # fmt: skip
            L = w.lamellae[0]
            comp = L.stack.bands[0]
            parts = next(o for o in comp.objects if o.kind == "particle")
            depth = min(comp.thick, L.slab()[4] - L.cap_band)
            if coll:
                assert comp.thick >= 0.6 * 6e-6 * (1 - 1e-9)
                if comp.thick < L.slab()[4] - L.cap_band:  # in reach: spheres the foil cuts
                    assert np.any(parts.z + parts.hs > comp.thick)
                    cut += 1
            ds.append(2.0 * parts.hs[parts.z - parts.hs < depth])
        med[coll] = float(np.median(np.concatenate(ds)))
    assert cut and med[1.0] / med[0.0] == pytest.approx(1.0, rel=0.15)


def test_cracks_run_along_the_primary_grains_boundaries() -> None:
    w = _world("battery_cathode", seed=5, **{"layered.battery_active_weights": {"NMC811": 1.0},
                                             "layered.battery_crack_per_particle": [2.0, 2.0],
                                             "layered.battery_primary_um": [0.8, 0.8]})  # fmt: skip
    comp = w.lamellae[0].stack.bands[0]
    parts = next(o for o in comp.objects if o.kind == "particle")
    cracks = next(o for o in comp.objects if o.kind == "crack")
    g = parts.grains
    assert g is not None and not g.mono and cracks.shape == "strip"
    assert np.unique(cracks.label_slot).size < len(cracks)  # segments make a crack
    # each segment's midpoint is as far from its two nearest seeds (on their boundary)
    size = g.size
    i0, j0 = np.floor(cracks.s / size).astype(int) - 3, np.floor(cracks.z / size).astype(int) - 3
    di, dj = np.meshgrid(np.arange(7), np.arange(7), indexing="ij")
    ii = i0[:, None] + di.ravel()[None, :]
    jj = j0[:, None] + dj.ravel()[None, :]
    ss, zz = ls.grain_seeds(g.key, ii, jj, size)
    d = np.sort(np.hypot(ss - cracks.s[:, None], zz - cracks.z[:, None]), axis=1)
    assert np.median(d[:, 1] - d[:, 0]) < 0.05 * size
    # TEM grain contrast: the particles are footprints with a share per grain
    m = w.render(_window_view(w, n=128, fov=4e-6))
    braggs = [fp.bragg for fp in m.footprints if fp.bragg is not None]
    assert braggs and all(0.0 <= float(b[0].min()) and float(b[0].max()) <= g.strength + 1e-6
                          for b in braggs)  # fmt: skip
    assert any(np.ptp(b[0]) > 0.0 for b in braggs)  # grains differ


@pytest.mark.parametrize(("px", "rot"), [(23e-9, 1.1), (8e-9, 0.0), (40e-9, 0.3)])
def test_a_crack_is_one_label_on_unique_pixels(px: float, rot: float) -> None:
    """A crack's segments are one label: where two meet in a pixel, the pixel is listed once
    with their weights summed."""
    w = _world("battery_cathode", seed=5, **{"layered.battery_active_weights": {"NMC811": 1.0},
                                             "layered.battery_crack_per_particle": [3.0, 3.0],
                                             "layered.battery_primary_um": [0.8, 0.8]})  # fmt: skip
    cracks = next(o for o in w.lamellae[0].stack.bands[0].objects if o.kind == "crack")
    assert np.unique(cracks.label_slot).size < len(cracks)  # segments make a crack
    m = w.render(_window_view(w, n=128, fov=128 * px, rot=rot, depth=0.5))
    check_map(m, w.phases(), labels.VOCABULARY, signed=("interface",))
    pores = [i for i in m.instances if i.cls == "pore" and i.attrs.get("kind") == "crack"]
    assert pores
    for i in pores:
        assert np.unique(i.pixels).size == i.pixels.size


def test_interfaces_are_labelled_only_where_both_layers_are_resolved() -> None:
    """A 15-25 nm barrier's interfaces are labelled at 4 nm pixels, not at 60 nm ones (its
    ROI flag no longer overrides that); upper and lower name the alloy."""
    w = _world("gan_hemt", seed=2)
    L = w.lamellae[0]
    bar = next(b for b in L.stack.bands if b.kind == "barrier")
    win = L.windows[0]
    s_mid = 0.5 * (win["s0"] + win["s1"])
    fine = w.render(_slab_view(L, s_mid, bar.top, 1e-6, 256))
    coarse = w.render(_slab_view(L, s_mid, bar.top, 15e-6, 256))
    lab = [i for i in fine.instances if i.cls == "interface" and bar.material in
           (i.attrs["upper"], i.attrs["lower"])]  # fmt: skip
    assert lab and any(i.attrs["roi"] == 1 for i in lab)
    assert not [i for i in coarse.instances if i.cls == "interface" and bar.material in
                (i.attrs["upper"], i.attrs["lower"])]  # fmt: skip


def test_an_interface_under_the_cap_is_balanced() -> None:
    """The strip above an interface a pixel or two under the top surface is cut by the cap;
    its weights are still balanced (rebalanced) so its contrast is the step."""
    w = _world("oxide_film", seed=3, **{"layered.oxide_cap_weights": {"Au": 1.0},
                                        "layered.oxide_cap_nm.Au": [9.0, 9.0],
                                        "layered.top_carbon_fraction": 0.0})  # fmt: skip
    L = w.lamellae[0]
    win = L.windows[0]
    m = w.render(_slab_view(L, 0.5 * (win["s0"] + win["s1"]), 20e-9, 0.6e-6, 100))
    found = [i for i in m.instances if i.cls == "interface" and i.attrs["upper"] == "Au"]
    assert found
    for i in found:
        assert (i.weights > 0).any() and (i.weights < 0).any()
        assert abs(float(i.weights.sum())) < 1e-3 * float(np.abs(i.weights).sum())


def test_crystal_axes_follow_the_archetype_and_parallel_defaults_fail() -> None:
    s = ls.LayeredSpec()
    assert ls.crystal_axes(s, "Si", "cmos_device") == ((1, 1, 0), (0, 0, 1))
    assert ls.crystal_axes(s, "Si", "gan_hemt") == ((1, -1, 0), (1, 1, 1))
    assert ls.crystal_axes(s, "Si", "custom") == ((1, 0, 0), (0, 0, 1))
    assert ls.crystal_axes(s, "Al2O3", "gan_hemt") == ((1, 2, 0), (0, 0, 1))
    with pytest.raises(ValueError, match="parallel"):
        FibHalfGridSpec.from_dict({"layered.default_zone_uvw": [0, 0, 1]})
    with pytest.raises(ValueError, match="archetype"):
        FibHalfGridSpec.from_dict({"layered.crystal_axes.nowhere:Si": [[1, 0, 0], [0, 0, 1]]})


def test_waviness_is_broadband_faceted_and_conformal_where_drawn() -> None:
    spec = ls.LayeredSpec.from_dict({"fraction": 1.0, "weight_cmos_device": 0.0,
                                     "weight_oxide_film": 0.0, "weight_gan_hemt": 0.0,
                                     "weight_battery_cathode": 0.0})  # fmt: skip
    geo = ls.Geometry(-5e-6, 5e-6, 10e-6, 1200.0, [(-2e-6, 2e-6, 6e-6)])
    st = ls.draw_stack(77, 0, spec, geo)
    tco = next(b for b in st.bands if b.kind == "tco")
    r = tco.rough
    assert tco.facet and r is not None and r.amp.size == 4 * spec.rough_harmonics
    own_wl = r.wl[:: 4]
    assert own_wl.max() / own_wl.min() > 3.0  # broadband
    compact = next(b for b in st.bands if b.kind == "compact")
    for b in st.bands:  # drawn conformal: it follows at least its ratio of the one below
        if b.conformal > 0.0:
            assert b.rough is not None and b.rough.rho >= b.conformal - 1e-12
    s = np.linspace(-4e-6, 4e-6, 801)
    d_c, _ = ls.displacement(st.bands, st.bands.index(compact), s)
    d_t, _ = ls.displacement(st.bands, st.bands.index(tco), s)
    np.testing.assert_allclose(d_c, compact.rough.rho * d_t, atol=1e-12)
    # a pixel averages its harmonics out (the box transfer)
    d_px, var = ls.displacement(st.bands, st.bands.index(tco), s, (2e-6, 0.0))
    assert np.abs(d_px).max() < 0.2 * np.abs(d_t).max() and var > 0.0


def test_oxide_buffers_follow_their_substrate_and_films_are_not_it() -> None:
    spec = ls.LayeredSpec.from_dict({"fraction": 1.0, "weight_cmos_device": 0.0,
                                     "weight_gan_hemt": 0.0, "weight_battery_cathode": 0.0,
                                     "weight_perovskite_cell": 0.0,
                                     "oxide_substrate_weights": {"Al2O3": 1.0, "LaAlO3": 1.0},
                                     "oxide_film_weights": {"LaAlO3": 1.0, "YBCO": 1.0}})
    geo = ls.Geometry(-5e-6, 5e-6, 10e-6, 1200.0, [(-2e-6, 2e-6, 6e-6)])
    for i in range(30):
        st = ls.draw_stack(5, i, spec, geo)
        film = next(b for b in st.bands if b.kind == "film")
        assert film.phase != st.substrate
        if st.substrate == "Al2O3":
            assert any(b.kind == "buffer" and b.phase == "CeO2" for b in st.bands)


def test_buried_voids_sit_on_the_rough_interface() -> None:
    spec = ls.LayeredSpec.from_dict({"fraction": 1.0, "weight_cmos_device": 0.0,
                                     "weight_oxide_film": 0.0, "weight_gan_hemt": 0.0,
                                     "weight_battery_cathode": 0.0,
                                     "pv_void_per_um": [3.0, 3.0]})  # fmt: skip
    geo = ls.Geometry(-5e-6, 5e-6, 10e-6, 1200.0, [(-2e-6, 2e-6, 6e-6)])
    for i in range(6):
        st = ls.draw_stack(9, i, spec, geo)
        k = next(j for j, b in enumerate(st.bands) if b.kind == "absorber")
        ab = st.bands[k]
        voids = ab.objects[0]
        bottom, _ = ls.displacement(st.bands, k + 1, voids.s)
        top, _ = ls.displacement(st.bands, k, voids.s)
        # each void's bottom on the absorber's actual bottom, inside the absorber
        np.testing.assert_allclose(voids.z + voids.hz, ab.thick + bottom, atol=1e-12)
        assert np.all(voids.z - voids.hz > top)


def test_a_gate_cut_along_its_finger_is_a_labelled_stripe() -> None:
    w = _world("gan_hemt", seed=4, **{"layered.hemt_across_fraction": 0.0,
                                      "layered.hemt_gate_length_um": [1.0, 1.0]})  # fmt: skip
    L = w.lamellae[0]
    pas = next(b for b in L.stack.bands if b.kind == "gate_level")
    assert pas.lines is not None and pas.lines.along and pas.lines.cls == "gate"
    win = L.windows[0]
    m = w.render(_slab_view(L, 0.5 * (win["s0"] + win["s1"]), pas.top, 2e-6, 128))
    gates = [i for i in m.instances if i.cls == "gate"]
    held = sum(float(m.amounts.get(p_, np.zeros(1)).sum()) for p_ in pas.lines.fill)
    assert (len(gates) == 1 and gates[0].attrs["along"] == 1) == (held > 0.0)


def _fake_view(p: float, rot: float, mirror: bool) -> tuple[object, object]:
    """A stand-in renderer and lamella for ``_cover`` (slab axes = world axes)."""
    from types import SimpleNamespace

    flip = -1.0 if mirror else 1.0
    R = SimpleNamespace(p=p, ucol=(math.cos(rot), math.sin(rot)),
                        urow=(-math.sin(rot) * flip, math.cos(rot) * flip))  # fmt: skip
    L = SimpleNamespace(cap_band=0.0, slab=lambda: ((1.0, 0.0), (0.0, 1.0), -1.0, 1.0, 1.0))
    return R, L


@pytest.mark.parametrize("shape", ["ellipse", "strip", "thick"])
def test_thin_long_objects_keep_their_area_at_any_pixel(shape: str) -> None:
    """Cracks and flat voids narrower than a pixel but microns long: their coverage sums
    to their area at pixels from 5 to 400 nm and any rotation (they were squares of
    their area, so a 4 um crack became a 390 nm blob)."""
    from autoacem_scene.worlds.layer_stacks import Objects

    rng = np.random.default_rng(2)
    kind = "ellipse" if shape == "thick" else shape
    for p in (5e-9, 60e-9, 400e-9):
        for _ in range(4):
            hs, hz = rng.uniform(0.5e-6, 2e-6), rng.uniform(5e-9, 40e-9)
            if shape == "thick":
                hz = rng.uniform(0.3, 1.0) * hs
            ang = rng.uniform(0.0, math.pi)
            rot = rng.uniform(0.0, 2.0 * math.pi)
            R, L = _fake_view(p, rot, bool(rng.random() < 0.5))
            obj = Objects("x", "", kind, np.zeros(1), np.zeros(1), np.array([hs]),
                          np.array([hz]), np.full(1, np.inf), np.zeros(1), {}, "x",
                          np.zeros(1, dtype=np.int64), ang=np.array([ang]))  # fmt: skip
            half = 1.2 * hs + 2 * p
            n = int(2 * half / p) + 2
            c = (np.arange(n) - (n - 1) / 2) * p
            cols, rows = np.meshgrid(c, c)
            # pixel centres on the view's lattice, in the slab (= world) frame
            so = cols * R.ucol[0] + rows * R.urow[0] + 0.3 * p
            qo = cols * R.ucol[1] + rows * R.urow[1] - 0.2 * p
            least = min(hs, hz)
            how = 0 if kind != "ellipse" else (1 if least < p else (2 if least < 4 * p else 0))
            assert max(hs, hz) >= 0.5 * p
            cov = ll._cover(obj, np.array([0]), so[None], qo[None], L, R, 0.0,
                            (-1.0, 1.0, -1.0, 1.0), how)[0]  # fmt: skip
            area = (math.pi if kind == "ellipse" else 4.0) * hs * hz
            assert float(cov.sum()) * p * p / area == pytest.approx(1.0, rel=0.02), (p, shape)
            # its extent along its length is its own (a square of its area is not), the
            # pixel's box (p^2 / 12 along any direction) added
            u = so * math.cos(ang) + qo * math.sin(ang)
            want = hs * hs / (4.0 if kind == "ellipse" else 3.0) + p * p / 12.0
            assert float((cov * u * u).sum() / cov.sum()) / want == pytest.approx(1.0, rel=0.1)
            if p == 60e-9:  # each pixel against a 16 x 16 sampling of it
                sub = (np.arange(16) + 0.5) / 16 - 0.5
                da, db = np.meshgrid(sub * p, sub * p)
                ss = so[..., None, None] + da * R.ucol[0] + db * R.urow[0]
                qq = qo[..., None, None] + da * R.ucol[1] + db * R.urow[1]
                uu = ss * math.cos(ang) + qq * math.sin(ang)
                vv = -ss * math.sin(ang) + qq * math.cos(ang)
                if kind == "ellipse":
                    hit = (uu / hs) ** 2 + (vv / hz) ** 2 < 1.0
                else:
                    hit = (np.abs(uu) < hs) & (np.abs(vv) < hz)
                truth = hit.mean(axis=(-1, -2))
                assert np.abs(cov - truth).max() < 0.12, shape


@pytest.mark.parametrize("arch", [a for a in ls.ARCHETYPES if a != "custom"])
def test_whole_lamella_totals_hold_at_coarse_pixels(arch: str) -> None:
    """Every phase's whole-lamella total at 120 and 240 nm pixels against a 30 nm view
    (objects at the lamella's ends and in window walls, overlapping contacts, thin cracks,
    thin bands on rough interfaces all once drifted 2-29%)."""
    w = FibHalfGrid(3, {"lamella_count": [1, 1], "lamella_missing_fraction": 0.0,
                        "window_broken_fraction": 0.0, "layered.fraction": 1.0,
                        "layered.top_carbon_fraction": 0.0,
                        **{f"layered.weight_{a}": float(a == arch) for a in ls.ARCHETYPES}})
    L = w.lamellae[0]
    cx = L.anchor[0] + 0.5 * L.reach * L.u[0]
    cy = L.anchor[1] + 0.5 * L.reach * L.u[1]
    fov = 2.6 * max(L.reach + L.overlap, L.extent)
    tot = {}
    for n, rot, mir in ((1200, 0.0, False), (300, 1.5707963267948966, True), (150, 0.4, False)):
        m = w.render(Grid(n, n, fov / n, cx, cy, rot, mir))
        tot[n] = {k: float(v.astype(np.float64).sum()) * (fov / n) ** 2
                  for k, v in m.amounts.items() if k in L.stack.phases or k == "Ga"}  # fmt: skip
    ref = tot[1200]
    big = max(ref.values())
    for n in (300, 150):
        for k, v in ref.items():
            if v > 1e-3 * big:
                assert tot[n].get(k, 0.0) / v == pytest.approx(1.0, rel=0.02), (arch, n, k)


def test_labels_land_on_their_own_material() -> None:
    """A line's label covers its rectangle (weights summing to its area in pixels), a
    contact's label pixels hold its metal, and lines and dielectric are footprints of
    their own."""
    w = _cmos_one_level(False, **{"layered.cmos_contact_fraction": [0.8, 0.8]})
    L = w.lamellae[0]
    band = next(b for b in L.stack.bands if b.kind == "metal_level")
    win = L.windows[0]
    g = _slab_view(L, 0.5 * (win["s0"] + win["s1"]), band.top + 0.5 * band.thick, 1e-6, 400)
    m = w.render(g)
    lines = [i for i in m.instances if i.cls == "metal_line"]
    assert lines
    area_px = band.lines.width * band.thick / g.pixel_m**2
    s_, _ = _slab_px(L, g)
    for i in lines:
        ss = s_.ravel()[i.pixels]
        if ss.min() > s_.min() + band.lines.pitch and ss.max() < s_.max() - band.lines.pitch:
            assert float(i.weights.sum()) == pytest.approx(area_px, rel=0.03)
    metal = band.lines.attrs["phase"]
    cu = m.amounts[metal].ravel()
    for i in lines:
        assert np.average(cu[i.pixels], weights=i.weights) > 1.5 * cu.mean()
    contacts = [i for i in m.instances if i.cls == "contact"]
    wv = m.amounts.get("W", np.zeros(g.shape)).ravel()
    for i in contacts:
        assert np.average(wv[i.pixels], weights=i.weights) > 0.0
    # pixels holding both the line and its dielectric: a footprint each, never one mixed
    diel = next(iter(band.matrix))
    n_metal = n_both = 0
    for fp in m.footprints:
        a_m = fp.amounts.get(metal, np.zeros(fp.pixels.size)) > 0.0
        a_d = fp.amounts.get(diel, np.zeros(fp.pixels.size)) > 0.0
        n_metal += int(a_m.sum())
        n_both += int((a_m & a_d).sum())
    assert n_metal > 0 and n_both == 0


def test_posts_stand_on_the_lines_they_join() -> None:
    """Vias sit on a line of the level below (its centre along s when cut across) and,
    when the level above is cut along, on one of its lines across the beam."""
    spec = ls.LayeredSpec.from_dict({"fraction": 1.0, "weight_oxide_film": 0.0,
                                     "weight_gan_hemt": 0.0, "weight_battery_cathode": 0.0,
                                     "weight_perovskite_cell": 0.0, "across_fraction": 1.0,
                                     "cmos_levels": [4, 4], "cmos_top_level": [4, 4],
                                     "cmos_via_per_line": [0.5, 0.5],
                                     "cmos_roi_in_window_fraction": 0.0})  # fmt: skip
    geo = ls.Geometry(-5e-6, 5e-6, 10e-6, 1200.0, [(-2e-6, 2e-6, 6e-6)])
    st = ls.draw_stack(11, 0, spec, geo)
    levels = {b.attrs["level"]: b for b in st.bands if b.kind == "metal_level"}
    checked = 0
    for b in st.bands:
        if b.kind != "via_level":
            continue
        v = b.objects[0]
        below, above = levels[b.attrs["level"]].lines, levels[b.attrs["level"] + 1].lines
        for ln, coord in ((below, v.s), (above, v.y)):
            if ln.along and coord is v.y:  # across the beam: a line's centre
                k = (v.y + ln.y_mid - 0.5 * ln.width) / ln.pitch
                np.testing.assert_allclose(k, np.round(k), atol=1e-6)
                checked += 1
            elif not ln.along and coord is v.s:  # along s: a line's centre
                k = (v.s - ln.offset) / ln.pitch
                np.testing.assert_allclose(k, np.round(k), atol=1e-6)
                checked += 1
    assert checked


def test_epitaxy_and_misorientation_are_drawn() -> None:
    w = _world("oxide_film", **{"layered.epitaxial_fraction": 0.0,
                                "layered.oxide_film_weights": {"YBCO": 1.0}})  # fmt: skip
    assert all(b.crystal is None for L in w.lamellae for b in L.stack.bands[:-1])
    w = _world("oxide_film", crystal_misorientation_deg=[2.0, 3.0])
    for L in w.lamellae:
        assert math.radians(2.0) <= L.crystal["misorientation_rad"] <= math.radians(3.0)


def test_coarse_pixels_see_rough_interfaces_as_the_fine_ones_average_them() -> None:
    """Thin bands on a rough (faceted) interface, the whole lamella in slab-aligned views of
    330 nm pixels: per column, coarse pixels hold what the fine ones under them hold (a
    widened pixel box put a ripple of a few per cent into every column; a blur chosen per
    row broke the columns; undamped harmonics broke the pixels)."""
    w = _world("perovskite_cell", seed=8, lamella_count=[1, 1])
    L = w.lamellae[0]
    _, _, s0, s1, depth = L.slab()
    k, n = 16, 64
    fov = 1.05 * max(s1 - s0, depth)
    gc = _slab_view(L, 0.5 * (s0 + s1), 0.5 * depth - L.cap_band, fov, n)
    gf = _slab_view(L, 0.5 * (s0 + s1), 0.5 * depth - L.cap_band, fov, n * k)
    mc, mf = w.render(gc), w.render(gf)
    for ph in ("TiO2", "FTO", "spiro_OMeTAD"):
        a = mc.amounts[ph].astype(np.float64)
        b = mf.amounts[ph].astype(np.float64).reshape(n, k, n, k).mean(axis=(1, 3))
        assert a.sum() == pytest.approx(b.sum(), rel=0.005), ph
        np.testing.assert_allclose(a.sum(axis=0), b.sum(axis=0), rtol=0.02,
                                   atol=0.01 * float(b.sum(axis=0).max()))  # fmt: skip


def test_flat_voids_keep_their_length_at_coarse_pixels() -> None:
    """An ellipse thinner than a pixel but longer than half of one stays as long as it is
    (it became a square of its area)."""
    from types import SimpleNamespace

    from autoacem_scene.worlds.layer_stacks import Objects

    p = 100e-9
    g = Grid(64, 64, p, 0.0, 0.0)
    R = SimpleNamespace(g=g, p=p, ucol=(1.0, 0.0), urow=(0.0, 1.0))
    L = SimpleNamespace(cap_band=0.0, anchor=(0.0, 0.0),
                        slab=lambda: ((1.0, 0.0), (0.0, 1.0), -3e-6, 3e-6, 3e-6),
                        slab_coords=lambda x, y: (np.asarray(x), np.asarray(y)))  # fmt: skip
    cols, rows = np.meshgrid(np.arange(64) + 0.5, np.arange(64) + 0.5)
    x, y = g.pixel_to_world(cols, rows)
    hs, hz = 0.6e-6, 20e-9
    obj = Objects("void", "pore", "ellipse", np.array([0.03e-6]), np.array([0.01e-6]),
                  np.array([hs]), np.array([hz]), np.full(1, np.inf), np.zeros(1), {}, "v",
                  np.zeros(1, dtype=np.int64), ang=np.zeros(1))  # fmt: skip
    _, pos, cov, _ = ll._object_pixels(R, L, 0.0, obj, (0, 0, 64, 64), x.ravel(), y.ravel(),
                                       (p, 0.0), (-3e-6, 3e-6, -3e-6, 3e-6))  # fmt: skip
    xs = x.ravel()[pos] - 0.03e-6
    assert float(cov.sum()) * p * p / (math.pi * hs * hz) == pytest.approx(1.0, rel=0.02)
    spread = float((cov * xs * xs).sum() / cov.sum())
    assert spread / (hs * hs / 4.0 + p * p / 12.0) == pytest.approx(1.0, rel=0.05)


def _contact_view(w: FibHalfGrid, edit: Any) -> tuple[MaterialMap, object, object, Grid, float]:
    """A view on one contact in the gate band of a one-level device whose gates are cut
    along (poly gates), after ``edit`` (contacts batch, window thickness m) changed it."""
    L = w.lamellae[0]
    win = L.windows[0]
    t = win["t0"] * 1e-9
    gate = next(b for b in L.stack.bands if b.kind == "gate_level")
    con = next(o for o in gate.objects if o.kind == "contact")
    s_mid = 0.5 * (win["s0"] + win["s1"])
    k = int(np.argmin(np.abs(con.s - s_mid)))
    edit(L, k, t)
    g = _slab_view(L, float(con.s[k]), gate.top + 0.5 * gate.thick, 6 * con.hs[k], 96)
    return w.render(g), gate, con, g, float(con.s[k])


def test_a_partly_overlapping_contact_keeps_its_hosts_gate_beside_it() -> None:
    """A contact whose chord covers half the slab holds its fill in half the column and
    its host's composition, the gate stripe's metal with the dielectric, in the other."""
    kw = {"layered.cmos_contact_fraction": [0.9, 0.9], "layered.cmos_levels": [2, 2],
          "layered.cmos_top_level": [0, 0], "layered.cmos_metal_gate_below_pitch_nm": 0.0}

    def edit(L: Any, k: int, t: float) -> None:
        for b in L.stack.bands:
            for o in b.objects:
                if o.kind == "contact":
                    o.chord[k], o.y[k] = 0.4 * t, 0.4 * t  # overlap [0, t/2]: half

    w = _cmos_one_level(True, **kw)
    m, gate, con, g, s_c = _contact_view(w, edit)
    L = w.lamellae[0]
    t0 = L.windows[0]["t0"]
    solid = t0 - 2.0 * min(L.damage_nm, 0.5 * t0) * L.ga_fraction
    share = float(ll.along_share(np.array([t0 * 1e-9]), gate.lines.pitch, gate.lines.width,
                                 gate.lines.y_mid)[0])  # fmt: skip
    ss, zz = _slab_px(L, g)
    k = int(np.argmin(np.abs(con.s - s_c)))
    inside = (np.abs(ss - s_c) < con.hs[k] - 2 * g.pixel_m) & (
        np.abs(zz - gate.top - 0.5 * gate.thick) < 0.5 * gate.thick - 2 * g.pixel_m)  # fmt: skip
    poly = next(iter(gate.lines.fill))
    got = m.amounts.get(poly, np.zeros(g.shape)).astype(np.float64)[inside]
    np.testing.assert_allclose(got, 0.5 * solid * share, rtol=1e-3, atol=1e-3 * solid)
    w_amt = m.amounts["W"].astype(np.float64)[inside]
    np.testing.assert_allclose(w_amt, 0.5 * solid * con.fill["W"], rtol=1e-3)


def test_contacts_overlapping_in_projection_stack_along_the_beam() -> None:
    """Two contacts at one place along s but apart along the beam: the column holds both
    fills (their areas shrink, their shares of the column grow), not half of them."""
    kw = {"layered.cmos_contact_fraction": [0.9, 0.9], "layered.cmos_levels": [2, 2],
          "layered.cmos_top_level": [0, 0], "layered.cmos_metal_gate_below_pitch_nm": 0.0}

    def edit(L: Any, k: int, t: float) -> None:
        for b in L.stack.bands:
            for o in b.objects:
                if o.kind == "contact":
                    o.chord[:] = 0.2 * t
                    o.y[k] = -0.25 * t
                    j = (k + 1) % len(o)
                    o.s[j], o.y[j] = o.s[k], 0.25 * t  # a second one behind the first

    w = _cmos_one_level(True, **kw)
    m, gate, con, g, s_c = _contact_view(w, edit)
    L = w.lamellae[0]
    check_map(m, w.phases(), CLASSES, signed={"interface"})
    t0 = L.windows[0]["t0"]
    solid = t0 - 2.0 * min(L.damage_nm, 0.5 * t0) * L.ga_fraction
    ss, zz = _slab_px(L, g)
    k = int(np.argmin(np.abs(con.s - s_c)))
    inside = (np.abs(ss - s_c) < con.hs[k] - 2 * g.pixel_m) & (
        np.abs(zz - gate.top - 0.5 * gate.thick) < 0.5 * gate.thick - 2 * g.pixel_m)  # fmt: skip
    w_amt = m.amounts["W"].astype(np.float64)[inside]
    np.testing.assert_allclose(w_amt, 0.8 * solid * con.fill["W"], rtol=1e-3)


def test_cracks_in_two_particles_of_one_pixel_both_count() -> None:
    """Vacuum cracks and pores take their particle's material at fine and coarse pixels
    alike, where a coarse pixel holds two particles (a pixel kept one parent per row, so
    the other particle's cracks were dropped)."""
    out = {}
    for cracks in (True, False):
        w = FibHalfGrid(4, {"lamella_count": [1, 1], "lamella_missing_fraction": 0.0,
                            "window_broken_fraction": 0.0, "layered.fraction": 1.0,
                            "layered.top_carbon_fraction": 0.0,
                            "layered.battery_epoxy_fraction": 0.0,
                            "layered.battery_crack_per_particle": [3.0 * cracks, 3.0 * cracks],
                            "layered.battery_inner_porosity": [0.04 * cracks, 0.04 * cracks],
                            "layered.battery_crack_nm": [150.0, 150.0],
                            "layered.battery_particle_um": [3.0, 3.0],
                            **{f"layered.weight_{a}": float(a == "battery_cathode")
                               for a in ls.ARCHETYPES}})  # fmt: skip
        L = w.lamellae[0]
        active = L.stack.attrs["active"]
        cx = L.anchor[0] + 0.5 * L.reach * L.u[0]
        cy = L.anchor[1] + 0.5 * L.reach * L.u[1]
        fov = 2.6 * max(L.reach + L.overlap, L.extent)
        for n in (1600, 100):
            m = w.render(Grid(n, n, fov / n, cx, cy))
            out[(cracks, n)] = float(m.amounts[active].astype(np.float64).sum()) * (fov / n) ** 2
    fine = out[(False, 1600)] - out[(True, 1600)]
    coarse = out[(False, 100)] - out[(True, 100)]
    assert fine > 0.01 * out[(False, 1600)]
    assert coarse / fine == pytest.approx(1.0, rel=0.6)


def test_a_blurred_interface_sums_exactly_over_a_column() -> None:
    """The step of a pixel's projection (boxes a and b) blurred by the waviness it averages
    out: summed over pixels a apart it is exactly linear (no ripple), whatever the blur
    (a widened pixel box rippled by a few per cent of a pixel)."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        a = 1.0
        b = rng.uniform(0.0, 0.9)
        var = rng.uniform(0.0, 2.0) ** 2 / 12.0
        k = np.arange(-30, 31)
        xs = np.linspace(0.0, 1.0, 9)
        sums = [float(ll._step(x - k * a, a, b, np.full(k.size, var)).sum()) - x / a for x in xs]
        np.testing.assert_allclose(sums, sums[0], atol=1e-9)
