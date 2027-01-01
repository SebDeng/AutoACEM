"""Lift-out grid templates: the half grid without a template keeps its recorded bytes; every
packaged template renders a valid map with finite counts
and consistent labels in STEM and TEM; views agree; posts, holes, glyphs, the window and the
electrodes are where and as large as the template says; lamellae mount on any layout (a
recess's faces along their fillets); counters, marks both cut and engraved, the outline's
notch and facets, dot labels, light carriers; the spec and the stroke font; render cost, close-ups
of lettering included."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from _platforms import recorded_here
from _timing import Clock
from _world_contract import check_map
from autoacem_scene import labels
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
from autoacem_scene.worlds import _liftout_font as font
from autoacem_scene.worlds._liftout import TemplateFibHalfGrid, _mark_polygon
from autoacem_scene.worlds._liftout_spec import (
    LiftoutSpec,
    LiftoutTemplate,
    Mark,
    key_problem,
    mass_ratio_to_cu,
)
from autoacem_scene.worlds.fib_half_grid import FibHalfGrid, FibHalfGridSpec, spec_key_problem

#: Classes a template world emits (the half grid's, the window's and the templates').
CLASSES = {
    "carrier", "post", "label_mark", "lamella", "thin_window", "pt_cap", "weld",
    "redeposition", "contamination", "post_label", "fiducial", "electrode", "lead", "support_SiNx",
    "layer", "interface", "metal_line", "via", "gate", "pore", "contact", "particle",
}  # fmt: skip
DETECTORS = (
    StemDetector("HAADF", 61e-3, 200e-3),
    StemDetector("DF-S", 10.13e-3, 51.71e-3),
    StemDetector("BF-S", 0.0, 9.81e-3),
)
STEM_RESPONSE = StemResponse(gain_counts_per_e=30.0, offset_counts=100.0, read_noise_e=1.0)
CAMERA = CameraResponse(gain_counts_per_e=100.0, offset_counts=80.0, read_noise_e=1.0,
                        psf_sigma_px=1.0, quant_step=16.0, clip_max=65520.0)  # fmt: skip


def _templates() -> dict[str, dict]:
    """The packaged templates (their whole-template values)."""
    from autoacem_scene.templates import liftout_templates

    return liftout_templates()


TEMPLATES = _templates()
NAMES = sorted(TEMPLATES)


def _spec(name: str, **kw) -> dict:
    return {f"liftout.templates.{name}": TEMPLATES[name], "liftout.template": name,
            "edge_roughness_nm": 50.0, "lamella_count": [2, 2], **kw}  # fmt: skip


def _world(name: str, seed: int = 3, **kw) -> TemplateFibHalfGrid:
    w = FibHalfGrid(seed, _spec(name, **kw))
    assert isinstance(w, TemplateFibHalfGrid)
    return w


def _whole(w: FibHalfGrid, n: int = 320) -> Grid:
    x0, y0, x1, y1 = w.extent_m()
    side = 1.02 * max(x1 - x0, y1 - y0)
    return Grid(n, n, side / n, 0.5 * (x0 + x1), 0.5 * (y0 + y1))


def _fine_box(box: tuple[float, float, float, float], px: float, rot: float = 0.0) -> Grid:
    x0, y0, x1, y1 = box
    n = math.ceil(max(x1 - x0, y1 - y0) / px) + 8
    return Grid(n, n, px, 0.5 * (x0 + x1), 0.5 * (y0 + y1), rot)


def _open_area(mm: MaterialMap) -> float:
    return float((1.0 - mm.opaque.astype(np.float64)).sum()) * mm.grid.pixel_m**2


def _fingerprint(mm: MaterialMap) -> str:
    h = hashlib.sha256()
    for k in sorted(mm.amounts):
        h.update(k.encode())
        h.update(np.ascontiguousarray(mm.amounts[k], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(mm.opaque, dtype=np.float32).tobytes())
    for inst in mm.instances:
        h.update(f"{inst.id},{inst.parent_id},{inst.cls};".encode())
        h.update(json.dumps(inst.attrs, sort_keys=True, default=str).encode())
        h.update(np.asarray(inst.pixels, dtype=np.int64).tobytes())
        h.update(np.asarray(inst.weights, dtype=np.float32).tobytes())
    for f in getattr(mm, "footprints", []):
        h.update(np.asarray(f.pixels, dtype=np.int64).tobytes())
        h.update(np.asarray(f.coverage, dtype=np.float32).tobytes())
        for k in sorted(f.amounts):
            h.update(k.encode())
            h.update(np.asarray(f.amounts[k], dtype=np.float32).tobytes())
    return h.hexdigest()[:24]


# ---------------------------------------------------------------------------------------------
# the half grid without a template: bit for bit
# ---------------------------------------------------------------------------------------------

_FP_RICH = {"lamella_count": [4, 4], "lamellae_per_post_max": 1, "lamella_missing_fraction": 0.0,
            "needle_stub_fraction": 1.0, "redeposition_fraction": 1.0, "debris_per_post": 1.0,
            "numeral": "4", "edge_roughness_nm": 100.0, "leak_fraction": 0.01}  # fmt: skip
_FP_CASES = {
    "default": None, "rich": _FP_RICH,
    "sto": dict(_FP_RICH, lamella_phase="SrTiO3", **{"layered.fraction": 0.5}),
}  # fmt: skip
#: Recorded at seed 5: the material map (amounts, opaque, instances with their attributes,
#: pixels and weights, footprints) of a whole-grid view, an LM 40x post view and two views of
#: the first lamella.
_FP = {
    "default": ["7e78aa6bb729a9fd8b882225", "daa3e1eeccc4f06502edd6b0",
                "33202a028571cc365fe5e1da", "d6499c9f4ee546504c56f018"],
    "rich": ["3571575b5d4372bfc3cdb666", "9d756ac144de9b2c2b2515a4", "172252c4191c2bfe5bde7cf4",
             "bff8ae26aeb1831ba19972c7"],
    "sto": ["f60356c9edece83147e48971", "5daaa5e2a5a913a52443ebba", "38b7d42e6fa1b0ee6b1d492b",
            "e295ae696ce8ccc84679bcb5"],
}  # fmt: skip


def _same_platform() -> bool:
    return recorded_here()


def _fp_grids(w: FibHalfGrid) -> list[Grid]:
    grids = [Grid(256, 192, 3.4e-3 / 256, 0.0, -0.4e-3),
             Grid(128, 128, 1.25e-6, -225e-6, 95e-6, 0.4)]  # fmt: skip
    if w.lamellae:
        L = w.lamellae[0]
        grids.append(Grid(160, 160, 22.4e-6 / 160, *L.anchor, 0.7, True))
        grids.append(Grid(128, 128, 4e-6 / 128, L.anchor[0] + 0.5 * L.reach * L.u[0],
                          L.anchor[1] + 0.5 * L.reach * L.u[1], 2.0))  # fmt: skip
    return grids


@pytest.mark.parametrize("case", sorted(_FP_CASES))
def test_the_half_grid_is_unchanged_without_a_template(case: str) -> None:
    spec = _FP_CASES[case]
    w = FibHalfGrid(5, spec)
    assert type(w) is FibHalfGrid and w.spec.liftout == LiftoutSpec()
    # templates held but none named: the same world, in any process
    held = dict(spec or {}, **{f"liftout.templates.{n}": TEMPLATES[n] for n in NAMES[:3]})
    v = FibHalfGrid(5, dict(held, **{"liftout.template": ""}))
    assert type(v) is FibHalfGrid
    for i, g in enumerate(_fp_grids(w)):
        got = _fingerprint(w.render(g))
        assert _fingerprint(v.render(g)) == got
        if _same_platform():
            assert got == _FP[case][i], (case, i)


# ---------------------------------------------------------------------------------------------
# template worlds: the same bytes from the same seed
# ---------------------------------------------------------------------------------------------

#: Template worlds rendered twice, seed 5 with two lamellae: cut post letters
#: (lettered_4post), a cut F and fiducials (f_mark_8post), the SiN window with its
#: electrodes (sin_window_electrodes), the Be half ring with lamellae on its recess's faces and
#: floor (be_half_ring).
_TWICE_NAMES = ("lettered_4post", "f_mark_8post", "sin_window_electrodes",
                      "be_half_ring")  # fmt: skip


def _template_grids(w: TemplateFibHalfGrid) -> list[Grid]:
    """The whole grid; a close-up of its first cut mark, or of the window's electrode tips, or
    else of its first mount site (a recess's face and fillet); the first lamella, mirrored
    and turned, as _fp_grids."""
    grids = [_whole(w, 256)]
    cut = [g for g in w.groups if g.cut_any]
    if cut:
        x0, y0, x1, y1 = cut[0].box
        grids.append(Grid(192, 192, 1.4 * max(x1 - x0, y1 - y0) / 192, 0.5 * (x0 + x1),
                          0.5 * (y0 + y1), 0.3))  # fmt: skip
    if w.window:
        grids.append(Grid(192, 192, 200e-6 / 192, 0.0, -30e-6, 0.3))
    if not cut and not w.window:
        P = w.posts
        grids.append(Grid(192, 192, 300e-6 / 192, float(P["x"][0]), 0.5 * float(P["h"][0]), 0.3))
    if w.lamellae:
        grids.append(Grid(160, 160, 22.4e-6 / 160, *w.lamellae[0].anchor, 0.7, True))
    return grids


@pytest.mark.parametrize("name", _TWICE_NAMES)
def test_a_template_world_renders_the_same_twice(name: str) -> None:
    w = _world(name, seed=5)
    grids = _template_grids(w)
    assert len(grids) >= 3
    got = [_fingerprint(w.render(g)) for g in grids]
    assert got == [_fingerprint(_world(name, seed=5).render(g)) for g in grids]


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def test_the_spec_round_trips_and_dotted_keys_patch_templates() -> None:
    name = "fiducial_5post"
    s = FibHalfGridSpec.from_dict(_spec(name))
    assert s.liftout.template == name and s.liftout.selected() == LiftoutTemplate.from_dict(
        TEMPLATES[name])
    d = s.to_dict()
    json.dumps(d)
    assert FibHalfGridSpec.from_dict(d) == s
    p = FibHalfGridSpec.from_dict(dict(_spec(name), **{
        f"liftout.templates.{name}.post_height_um": 170.0, "liftout.templates.extra": {},
        f"liftout.templates.{name}.wall_height_um": 400.0,  # one number: both sides
        f"liftout.templates.{name}.wall_x_um.1": 960.0,
        f"liftout.templates.{name}.marks.0.x_um": -690.0}))
    t = p.liftout.selected()
    assert t.post_height_um == 170.0 and t.wall_height_um == (400.0, 400.0)
    assert t.wall_x_um == (TEMPLATES[name]["wall_x_um"][0], 960.0)
    assert t.marks[0].x_um == -690.0 and t.marks[1] == LiftoutTemplate.from_dict(
        TEMPLATES[name]).marks[1]
    # only the template named is built and kept (its spec, view and mechanics key hold one)
    assert [n for n, _ in p.liftout.templates] == [name]
    other = FibHalfGridSpec.from_dict(dict(_spec(name), **{"liftout.templates.extra": {},
                                                            "liftout.template": "extra"}))
    assert other.liftout.templates == (("extra", LiftoutTemplate()),)
    gone = FibHalfGridSpec.from_dict(dict(_spec(name), **{
        "liftout.template": "", f"liftout.templates.{name}": None}))
    assert gone.liftout.templates == ()
    held = FibHalfGridSpec.from_dict(dict(_spec(name), **{"liftout.template": ""}))
    assert held.liftout == LiftoutSpec()
    for key in (f"templates.{name}.post_height_um", f"templates.{name}.wall_x_um.0",
                f"templates.{name}.post_x_um.3", f"templates.{name}.marks.2.size_um",
                f"templates.{name}.facets.0.1"):  # fmt: skip
        assert key_problem(key) is None, key
    for key in (f"templates.{name}.wall_x_um.2", f"templates.{name}.marks.0.nope",
                f"templates.{name}.marks.x.x_um", f"templates.{name}.post_count.0",
                f"templates.{name}.facets.0.2", "templates.bad name"):  # fmt: skip
        assert key_problem(key) is not None, key
    assert spec_key_problem(f"liftout.templates.{name}.wall_x_um") is None
    assert spec_key_problem("liftout.template") is None
    assert spec_key_problem("liftout.templates.x.no_such_field") is not None
    assert spec_key_problem("liftout.nonsense") is not None
    # every key is checked, the unnamed templates' too; patching an entry that is not there
    with pytest.raises(ValueError, match="unknown"):
        FibHalfGridSpec.from_dict(dict(_spec(name), **{"liftout.templates.x.nope": 1.0}))
    with pytest.raises(ValueError, match="entries"):
        FibHalfGridSpec.from_dict(dict(_spec(name), **{
            f"liftout.templates.{name}.marks.9.x_um": 1.0}))


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"liftout.template": "nowhere"}, "none of the templates"),
        ({"liftout.templates.t.carrier_phase": "Au"}, "carrier_phase"),
        ({"liftout.templates.t.post_shape": "hook"}, "post_shape"),
        ({"liftout.templates.t.post_labels": "AB$"}, "glyph"),
        ({"liftout.templates.t.post_labels": "ABCDE"}, "one glyph per post"),
        ({"liftout.templates.t.post_shape": "v"}, "post_notch_um"),
        ({"liftout.templates.t.mount": "window"}, "membrane"),
        ({"liftout.templates.t.marks": [{"kind": "text", "text": "", "y_um": -300}]}, "text"),
        ({"liftout.templates.t.marks": [{"kind": "blob"}]}, "kind"),
        ({"liftout.templates.t.wall_x_um": [100.0]}, "pair"),
        ({"liftout.templates.t.marks": [
            {"kind": "circle", "y_um": -400, "group": "g"},
            {"kind": "text", "text": "A", "y_um": -700, "group": "g", "role": "fiducial"}]},
         "one role"),
        ({"liftout.templates.t.marks": [{"kind": "text", "text": "A", "counters": "bridge"}]},
         "bridge"),
        ({"liftout.templates.t.marks": [{"kind": "text", "text": "A", "counters": "hollow"}]},
         "counters"),
        ({"liftout.templates.t.bottom_notch_width_um": 300.0}, "bottom notch"),
        ({"liftout.templates.t.facets": [[-30.0, -5.0]]}, "facets"),
        ({"liftout.templates.t.mount": "faces", "liftout.templates.t.wall_x_um": 900.0,
          "liftout.templates.t.wall_fillet_um": 300.0}, "fillet"),
        ({"liftout.templates.t.nope": 1.0}, "unknown"),
    ],
)
def test_bad_templates_are_refused(patch: dict, message: str) -> None:
    base = {"liftout.templates.t": {}, "liftout.template": "t"}
    with pytest.raises(ValueError, match=message):
        FibHalfGridSpec.from_dict({**base, **patch})


@pytest.mark.parametrize(
    "template",
    [
        {"post_count": 4, "post_pitch_um": 60.0},  # posts overlap
        {"wall_x_um": [500.0, 500.0], "post_count": 4},  # posts beyond the walls
        {"marks": [{"kind": "circle", "x_um": 0.0, "y_um": -1500.0, "size_um": 100.0}]},
        {"marks": [{"kind": "circle", "x_um": 0.0, "y_um": -400.0, "size_um": 200.0},
                   {"kind": "square", "x_um": 50.0, "y_um": -400.0, "size_um": 100.0}]},
    ],
)
def test_layouts_that_cannot_be_cut_are_refused(template: dict) -> None:
    with pytest.raises(ValueError, match="liftout template 't'"):
        FibHalfGrid(0, {"liftout.templates.t": template, "liftout.template": "t"})


# ---------------------------------------------------------------------------------------------
# every template: contract, STEM and TEM, labels
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_every_template_renders_valid_views_in_stem_and_tem(name: str) -> None:
    w = _world(name, lamella_count=[3, 3])
    t = w.template
    whole = _whole(w, 256)
    mm = w.render(whole)
    check_map(mm, w.phases(), CLASSES)
    cls = [i.cls for i in mm.instances]
    assert cls.count("carrier") == 1
    # posts a lamella may go on; the shoulders by a window are carrier
    assert cls.count("post") == (w.drawn["x"].size if t.mount == "posts" else 0)
    glyphs = [c for c in t.post_labels if c != " "]
    dotted = ["" for lay in t.label_dots if lay]  # a post's dot pattern: one post_label
    assert sorted(i.attrs["glyph"] for i in mm.instances if i.cls == "post_label") == sorted(
        glyphs + [m.text for m in t.marks if m.role == "post_label"] + dotted)
    assert cls.count("label_mark") == (
        sum(len(lay) for lay in t.label_dots)
        + len({m.group or i for i, m in enumerate(t.marks) if m.role in ("logo", "numeral")}))
    assert cls.count("fiducial") == len([m for m in t.marks if m.role == "fiducial"])
    assert cls.count("electrode") == cls.count("lead") == t.electrode_count
    assert cls.count("support_SiNx") == (1 if t.membrane_nm > 0 else 0)
    carrier = next(i for i in mm.instances if i.cls == "carrier")
    assert carrier.attrs["template"] == name and carrier.attrs["phase"] == t.carrier_phase
    # TEM at LM pixels over the whole grid, STEM survey frames on a post and on a lamella
    o = TemOptics(300e3, 5e-3, 5e-9, 0.05, 2.5e-3, (whole.center_x_m, whole.center_y_m),
                  lens_mode="LM")  # fmt: skip
    v = _render_view(w, whole, "TEM", o, CAMERA, np.random.default_rng(0))
    _check_view_labels(v)
    lam = w.lamellae[0]
    for g in (Grid(160, 160, 22.4e-6 / 160, *lam.anchor, 0.3),
              Grid(128, 128, 2.0e-6, *w.lamellae[-1].anchor, 1.2, True)):  # fmt: skip
        check_map(w.render(g), w.phases(), CLASSES)
        so = StemOptics(300e3, 30e-3, DETECTORS, current_a=40e-12, dwell_s=2e-6,
                        probe_sigma_m=1.5 * g.pixel_m)  # fmt: skip
        _check_view_labels(_render_view(w, g, "STEM", so, STEM_RESPONSE,
                                                np.random.default_rng(1)))  # fmt: skip


def _check_view_labels(v) -> None:
    for name, c in v.counts.items():
        assert np.all(np.isfinite(c)) and np.all(np.isfinite(v.expected_e[name])), name
    ids = [i.id for i in v.instances]
    assert len(ids) == len(set(ids))
    seen: set[int] = set()
    for inst in v.instances:
        assert inst.cls in labels.CLASS_INDEX
        assert inst.parent_id == 0 or inst.parent_id in seen
        seen.add(inst.id)
        for ch in v.counts:
            assert inst.attrs[f"visible_{ch}"] in (-1, 0, 1)
    sem = labels.semantic_map(v.instances, v.grid)
    assert sem.max() < len(labels.VOCABULARY)


def test_engraved_marks_are_labelled_but_leave_the_metal_opaque() -> None:
    w = _world("lettered_5post")
    g = _fine_box((-450e-6, -260e-6, 450e-6, -60e-6), 3e-6)
    mm = w.render(g)
    marks = [i for i in mm.instances if i.cls == "post_label"]
    assert len(marks) == 5 and all(i.attrs["through"] == 0 for i in marks)
    for i in marks:  # on bulk metal: opaque under every pixel of the letter
        assert float(mm.opaque.ravel()[i.pixels].min()) > 0.99
    w3 = _world("lettered_3post")
    mm3 = w3.render(g)
    cut = [i for i in mm3.instances if i.cls == "post_label"]
    assert {i.attrs["glyph"] for i in cut} == {"A", "B", "C"}
    for i in cut:  # a through letter is a hole: open where it is labelled fully
        full = i.weights > 0.999
        assert full.sum() > 20 and float(mm3.opaque.ravel()[i.pixels[full]].max()) < 1e-3


@pytest.mark.parametrize("name", ["lettered_5post", "carbon_v_2post"])
def test_an_engraved_glyph_s_label_covers_its_strokes(name: str) -> None:
    """An engraved glyph is labelled by the box filter of its strokes (a band round their
    centre lines): its weights sum to the area of its pieces' union (their octagonal joins
    reach ~1-2 % further), at any pixel size and rotation."""
    w = _world(name, lamella_count=[0, 0])
    groups = [g for g in w.groups if not g.cut_any and g.eng_segs]
    assert groups
    for g in groups:
        x0, y0, x1, y1 = g.box
        box = (x0 - 4e-6, y0 - 4e-6, x1 + 4e-6, y1 + 4e-6)
        want = _union_area(g.eng_shapes, box, 0.25e-6)
        for px, rot in ((0.7e-6, 0.0), (2.5e-6, 0.4), (6e-6, 1.1)):
            mm = w.render(_fine_box(box, px, rot))
            got = [i for i in mm.instances if i.cls == g.cls and i.attrs == g.attrs]
            assert len(got) == 1 and float(got[0].weights.max()) <= 1.0
            assert float(got[0].weights.sum()) * px * px == pytest.approx(want, rel=0.03)


# ---------------------------------------------------------------------------------------------
# views agree
# ---------------------------------------------------------------------------------------------


def test_render_is_deterministic_and_seeded() -> None:
    a, b = _world("v_end_3post", 4), _world("v_end_3post", 4)
    g = _whole(a, 160)
    ma, mb = a.render(g), b.render(g)
    assert _fingerprint(ma) == _fingerprint(mb)
    c = _world("v_end_3post", 5)
    assert [L.anchor for L in c.lamellae] != [L.anchor for L in a.lamellae]


@pytest.mark.parametrize(("name", "rot", "mirror"),
                         [("lettered_3post", 0.0, False), ("f_mark_8post", 0.7, True),
                          ("sin_window_electrodes", 2.1, False), ("carbon_v_2post", 0.4, True),
                          ("lettered_5post", 1.3, False)])  # fmt: skip
def test_aligned_views_agree_exactly(name: str, rot: float, mirror: bool) -> None:
    """A sub-view at the same pixels holds what the big view holds there: the cuts' edges,
    the window, the electrodes and every label, whatever the rotation or mirror."""
    w = _world(name, lamella_count=[2, 2], edge_roughness_nm=80.0, leak_fraction=0.01)
    g0 = [m for m in w.groups if m.units or m.eng_shapes]
    centres = [w.lamellae[0].anchor]
    if g0:
        b = g0[0].box
        centres.append((0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
    if w.window:
        centres.append((0.0, -50e-6))
    if w._outline.size:  # a facet or the bottom's notch
        centres.append(tuple(w._outline[-1].mean(axis=0)))
    for c in centres:
        big = Grid(300, 300, 1.1e-6, *c, rot, mirror)
        for i0, j0 in ((37, 111), (150, 5)):
            cc = big.pixel_to_world(np.array([j0 + 64.0]), np.array([i0 + 64.0]))
            small = Grid(128, 128, big.pixel_m, float(cc[0][0]), float(cc[1][0]), rot, mirror)
            mb, ms = w.render(big), w.render(small)
            sl = (slice(i0, i0 + 128), slice(j0, j0 + 128))
            np.testing.assert_allclose(ms.opaque, mb.opaque[sl], atol=1e-6)
            for key in set(mb.amounts) | set(ms.amounts):
                a = mb.amounts.get(key, np.zeros(big.shape))[sl].astype(np.float64)
                s = ms.amounts.get(key, np.zeros(small.shape)).astype(np.float64)
                np.testing.assert_allclose(s, a, rtol=1e-4, atol=1e-4 * max(float(a.max()), 1e-9))
            big_w = {}
            for inst in mb.instances:
                img = np.zeros(big.nx * big.ny)
                img[inst.pixels] = inst.weights
                big_w[(inst.id, inst.cls)] = img.reshape(big.shape)[sl]
            for inst in ms.instances:
                img = np.zeros(small.nx * small.ny)
                img[inst.pixels] = inst.weights
                assert (inst.id, inst.cls) in big_w, inst.cls
                np.testing.assert_allclose(img.reshape(small.shape), big_w[(inst.id, inst.cls)],
                                           atol=1e-5, err_msg=inst.cls)  # fmt: skip


@pytest.mark.parametrize("rot", [0.0, 0.6])
def test_overlapping_views_agree_after_area_averaging(rot: float) -> None:
    w = _world("lettered_4post")
    centre = (-125e-6, -150e-6)  # a post label, the post above it
    coarse = Grid(100, 100, 4e-6, *centre, rot)
    cx, cy = coarse.pixel_to_world(48.0, 52.0)
    fine = Grid(300, 300, 0.8e-6, float(cx), float(cy), rot)
    mc, mf = w.render(coarse), w.render(fine)
    sl = (slice(22, 82), slice(18, 78))

    def block(a: np.ndarray) -> np.ndarray:
        return a.reshape(60, 5, 60, 5).mean(axis=(1, 3))

    diff = np.abs(mc.opaque[sl].astype(np.float64) - block(mf.opaque.astype(np.float64)))
    # equal but at edge pixels, where a coarse pixel's box filter takes the nearest edge as
    # straight over the pixel: at a glyph's corner (strokes 38 um wide, 4 um pixels) it
    # misses a corner's share
    assert diff.max() < 0.3 and diff.mean() < 3e-3
    assert block(1.0 - mf.opaque.astype(np.float64)).sum() == pytest.approx(
        (1.0 - mc.opaque.astype(np.float64))[sl].sum(), rel=0.01)


@pytest.mark.parametrize(("rot", "mirror"), [(1.0, False), (2.4, True)])
def test_a_rotated_view_sees_the_same_objects(rot: float, mirror: bool) -> None:
    w = _world("dotted_5post")
    c = (float(w.drawn["x"][2]), -150e-6)
    a = Grid(200, 200, 2.0e-6, *c)
    b = Grid(200, 200, 2.0e-6, *c, rotation_rad=rot, mirror=mirror)
    ma, mb = w.render(a), w.render(b)
    # every object whose pixels lie well inside the disc both views share is in both
    r = 0.45 * a.fov_x_m
    j, i = np.meshgrid(np.arange(a.nx) + 0.5, np.arange(a.ny) + 0.5)
    x, y = a.pixel_to_world(j, i)
    far = np.hypot(x - c[0], y - c[1]).ravel() > 0.7 * r
    inner = {(i.id, i.cls) for i in ma.instances if not np.any(far[i.pixels])}
    assert len(inner) >= 2  # the post's dots
    assert inner <= {(i.id, i.cls) for i in mb.instances}
    tot = []
    for g, mm in ((a, ma), (b, mb)):
        j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
        x, y = g.pixel_to_world(j, i)
        tot.append(float(((1 - mm.opaque) * (np.hypot(x - c[0], y - c[1]) < r)).sum()))
    assert tot[1] == pytest.approx(tot[0], rel=0.02)


# ---------------------------------------------------------------------------------------------
# geometry against the template
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_posts_stand_where_the_template_puts_them(name: str) -> None:
    w = _world(name, lamella_count=[0, 0])
    t, D = w.template, w.drawn
    xs = np.array(t.post_centres_um()) * 1e-6
    assert D["x"] == pytest.approx(xs, abs=w.spec.post_x_jitter_um * 1e-6 + 1e-12)
    for k in range(D["x"].size):
        x, h = float(D["x"][k]), float(D["h"][k])
        # just below the tip the post is metal, above it vacuum; beside its root flank vacuum
        assert w.inside(x - 0.25 * D["w"][k], 0.6 * h)[0]
        assert not w.inside(x, h + 3e-6)[0]
        hw = float(D["hw0"][k]) if D["step_h"][k] == 0 else 0.5 * float(D["step_w"][k])
        y_flank = 0.3 * (D["step_h"][k] if D["step_h"][k] > 0 else h)
        assert not w.inside(x + hw + 6e-6, y_flank)[0]
        assert w.inside(x + hw - 6e-6, y_flank)[0]
        # the metal area of the post above the flat edge: width x height less its notch
        box = (x - hw - 20e-6, 1e-6, x + hw + 20e-6, h + 10e-6)
        g = _fine_box(box, 1e-6)
        mm = w.render(g)
        j, i = np.meshgrid(np.arange(g.nx) + 0.5, np.arange(g.ny) + 0.5)
        _, yy = g.pixel_to_world(j, i)
        metal = float(((mm.opaque > 0.5) * (yy > 1e-6)).sum()) * 1e-12
        if D["step_h"][k] > 0:
            want = float(D["step_w"][k] * D["step_h"][k] + D["w"][k] * (h - D["step_h"][k]))
        else:
            want = float(D["w"][k]) * h
        want -= float(D["notch"][k] * D["w"][k]) * 0.5  # the V notch (a triangle)
        want -= 1e-6 * float(D["w"][k])  # the strip below y = 1 um not counted
        assert metal == pytest.approx(want, rel=0.06), k


@pytest.mark.parametrize("name", [n for n in NAMES
                                  if TEMPLATES[n].get("label_dots") or any(
                                      m["kind"] == "circle" and m.get("through", 1)
                                      for m in TEMPLATES[n].get("marks", []))])  # fmt: skip
def test_through_dots_and_circles_are_holes_of_their_area(name: str) -> None:
    """A through dot or circle is a hole of its area: its label (the open share of its
    pixels, the wedge's metal less) sums to pi r^2, and the open area round it is no less."""
    w = _world(name, lamella_count=[0, 0], edge_roughness_nm=0.0)
    d = w.dots
    for k in np.flatnonzero(d["hole"]):
        r = float(d["r"][k])
        g = _fine_box((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r),
                      max(r / 40.0, 0.25e-6), 0.3)  # fmt: skip
        mm = w.render(g)
        hole = [i for i in mm.instances if i.cls in ("label_mark", "fiducial")
                and math.hypot(*(np.array(g.pixel_to_world(
                    float(np.mean(i.pixels % g.nx)) + 0.5,
                    float(np.mean(i.pixels // g.nx)) + 0.5)) - [d["x"][k], d["y"][k]]))
                < 0.5 * r]  # fmt: skip
        area = sum(float(i.weights.sum()) for i in hole) * g.pixel_m**2
        assert area == pytest.approx(math.pi * r * r, rel=0.005), k
        assert _open_area(mm) >= 0.995 * math.pi * r * r


def _union_area(polys: list[np.ndarray], box, step: float) -> float:
    """The area of a union of convex CCW polygons within ``box``, sampled every ``step``
    (each polygon tested on its own part of the sampling only)."""
    nx = math.ceil((box[2] - box[0]) / step)
    ny = math.ceil((box[3] - box[1]) / step)
    inside = np.zeros((ny, nx), dtype=bool)
    for p in polys:
        (x0, y0), (x1, y1) = p.min(axis=0), p.max(axis=0)
        j0, j1 = max(int((x0 - box[0]) / step) - 1, 0), min(int((x1 - box[0]) / step) + 2, nx)
        i0, i1 = max(int((y0 - box[1]) / step) - 1, 0), min(int((y1 - box[1]) / step) + 2, ny)
        if j1 <= j0 or i1 <= i0:
            continue
        X, Y = np.meshgrid(box[0] + (np.arange(j0, j1) + 0.5) * step,
                           box[1] + (np.arange(i0, i1) + 0.5) * step)  # fmt: skip
        ok = np.ones(X.shape, dtype=bool)
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, axis=0), strict=True):
            ok &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0.0
        inside[i0:i1, j0:j1] |= ok
    return float(inside.sum()) * step * step


@pytest.mark.parametrize("name", ["lettered_3post", "two_post", "f_mark_8post",
                                  "v_end_8post", "fiducial_5post"])  # fmt: skip
def test_cut_glyphs_and_polygons_open_their_union_and_no_more(name: str) -> None:
    """A through mark opens the union of its pieces (the edges drawn are the union's
    boundary, so no rim of metal is left inside it), at two pixel sizes."""
    w = _world(name, lamella_count=[0, 0])
    for g in w.groups:
        if not g.units:
            continue
        x0, y0, x1, y1 = g.box
        box = (x0 - 4e-6, y0 - 4e-6, x1 + 4e-6, y1 + 4e-6)
        want = _union_area(g.cut_shapes, box, 0.25e-6) + sum(
            math.pi * float(w.dots["r"][c]) ** 2 for c in g.circles if w.dots["hole"][c])
        for px in (1.0e-6, 2.5e-6):
            mm = w.render(_fine_box(box, px, 0.2))
            j, i = np.meshgrid(np.arange(mm.grid.nx) + 0.5, np.arange(mm.grid.ny) + 0.5)
            x, y = mm.grid.pixel_to_world(j, i)
            inb = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
            got = float(((1.0 - mm.opaque) * inb).sum()) * px * px
            assert got == pytest.approx(want, rel=0.04), (g.attrs, px)
            # its label: its open share (1 - metal) over the pixels it cuts and those its
            # edges own -- all of the open area but the wedge's thin, half-open band
            lab = [i for i in mm.instances if i.cls == g.cls and i.attrs == g.attrs]
            assert len(lab) == 1
            ratio = float(lab[0].weights.sum()) * px * px / got
            assert 0.98 < ratio < 1.001, (g.attrs, px, ratio)


def test_the_window_membrane_and_electrodes_hold_their_material() -> None:
    w = _world("sin_window_electrodes")
    t = w.template
    win = w.window
    assert win and len(win["electrodes"]) == t.electrode_count == 4
    g = _fine_box((-0.5 * t.window_width_um * 1e-6, -t.window_depth_um * 1e-6,
                   0.5 * t.window_width_um * 1e-6, 0.0), 1e-6)  # fmt: skip
    mm = w.render(g)
    check_map(mm, w.phases(), CLASSES)
    area = t.window_width_um * t.window_depth_um * 1e-12
    sinx = float((mm.amounts["SiNx"] * (1 - mm.opaque)).sum()) * 1e-12
    assert sinx / t.membrane_nm == pytest.approx(area, rel=0.03)
    # the leads' parts on the membrane: their polygons clipped to it, at the contacts' nm
    au = float((mm.amounts["Au"] * (1 - mm.opaque)).sum()) * 1e-12 / t.electrode_nm
    rect = win["rect"]
    want = sum(_union_area([e["lead"]], (rect[:, 0].min(), rect[:, 1].min(), rect[:, 0].max(),
                                          rect[:, 1].max()), 0.25e-6)
               for e in win["electrodes"])  # fmt: skip
    assert au == pytest.approx(want, rel=0.05)
    el = [i for i in mm.instances if i.cls == "electrode"]
    assert len(el) == 4 and all(i.own and float(i.own["Au"].sum()) > 0 for i in el)
    # the electrode is the strip's part on the membrane (the leads' part above)
    px2 = g.pixel_m**2
    assert sum(float(i.weights.sum()) for i in el) * px2 == pytest.approx(want, rel=0.05)
    mem = next(i for i in mm.instances if i.cls == "support_SiNx")
    assert mem.attrs["kind"] == "liftout_window" and mem.attrs["free_edge"] == 1


def test_each_strip_is_an_electrode_on_the_membrane_and_a_lead_with_its_pad() -> None:
    """Each strip is split in two: the part on the membrane is the ``electrode`` (with its own
    gold), the run over the frame and the pad its ``lead`` (``of`` "electrode", no own
    material: on the frame a transmitted beam sees none of it). Together they cover the pad
    and the strip exactly."""
    w = _world("sin_window_electrodes")
    win = w.window
    polys = [p for e in win["electrodes"] for p in (e["pad"], e["lead"])]
    lo, hi = np.min([p.min(axis=0) for p in polys], axis=0), np.max([p.max(axis=0)
                                                                     for p in polys], axis=0)
    g = _fine_box((lo[0], lo[1], hi[0], 0.0), 4e-6)
    mm = w.render(g)
    check_map(mm, w.phases(), CLASSES)
    carrier = next(i for i in mm.instances if i.cls == "carrier")
    px2 = g.pixel_m**2
    for e in win["electrodes"]:
        k = e["index"]
        el = [i for i in mm.instances if i.cls == "electrode" and i.attrs["index"] == k]
        ld = [i for i in mm.instances if i.cls == "lead" and i.attrs["index"] == k]
        assert len(el) == len(ld) == 1, k
        el, ld = el[0], ld[0]
        assert el.parent_id == ld.parent_id == carrier.id and el.id != ld.id
        assert ld.attrs["of"] == "electrode" and ld.own is None
        assert el.own and float(el.own["Au"].sum()) > 0
        assert ld.attrs["phase"] == el.attrs["phase"] == w.template.electrode_phase
        both = float(el.weights.sum() + ld.weights.sum()) * px2
        assert both == pytest.approx(_area(e["pad"]) + _area(e["lead"]), rel=1e-4), k
        assert float(ld.weights.sum()) > float(el.weights.sum())  # pad and run: the most


@pytest.mark.parametrize("name", ["lettered_3post_side", "carbon_v_2post", "be_half_ring"])
def test_walls_rise_as_the_template_says(name: str) -> None:
    w = _world(name, lamella_count=[0, 0])
    t = w.template
    px, py = w.profile.polyline(-w.r_disc, w.r_disc, 1e-9)
    for i, sign in ((0, -1.0), (1, 1.0)):
        wx = t.wall_x_um[i] * 1e-6
        ax = wx + 0.5 * (min(w.r_disc * 0.9, wx + 200e-6) - wx)
        want = (t.wall_height_um[i] + (ax - wx) * 1e6 * math.tan(math.radians(t.wall_slope_deg[i])))
        assert float(np.interp(sign * ax, px, py)) * 1e6 == pytest.approx(want, abs=1.0)


# ---------------------------------------------------------------------------------------------
# lamellae on any layout
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_lamellae_mount_on_every_layout(name: str) -> None:
    w = _world(name, lamella_count=[3, 3], lamella_top_fraction=0.3, lamella_missing_fraction=0.0)
    t, P = w.template, w.posts
    assert len(w.lamellae) == min(3, P["x"].size * w.spec.lamellae_per_post_max)
    for L in w.lamellae:
        ax, ay = L.anchor
        nx, ny = L.u
        # metal behind the anchor (the weld overlap), vacuum out along the lamella
        assert w.inside(ax - 3e-6 * nx, ay - 3e-6 * ny)[0] or t.mount == "window", L.side
        assert not w.inside(ax + 0.6 * L.reach * nx, ay + 0.6 * L.reach * ny)[0], L.side
        sides = int(P["sides"][L.post])
        bit = {"left": 1, "right": 2, "top": 4}[L.side]
        assert sides & bit
        if t.mount == "window":
            assert L.side == "top" and abs(ay) < 1e-9 and abs(ax) < 0.5 * t.window_width_um * 1e-6
        mm = w.render(Grid(128, 128, 0.2e-6, ax + 0.4 * L.reach * nx, ay + 0.4 * L.reach * ny))
        check_map(mm, w.phases(), CLASSES)
        assert any(i.cls == "lamella" for i in mm.instances)


def test_a_stepped_post_holds_its_lamellae_on_one_face() -> None:
    t = {"post_count": 3, "post_pitch_um": 400.0, "post_shape": "stepped",
         "post_width_um": 40.0, "post_height_um": 220.0, "post_step_height_um": 90.0,
         "post_step_width_um": 120.0, "wall_x_um": [900.0, 900.0], "post_labels": "123",
         "post_label_y_um": -150.0}  # fmt: skip
    w = FibHalfGrid(2, {"liftout.templates.s": t, "liftout.template": "s",
                        "lamella_count": [6, 6], "lamella_height_frac": [0.1, 0.95]})  # fmt: skip
    D = w.drawn
    assert np.all(D["step_h"] > 0)
    for k in range(3):  # the shoulder: metal under it, vacuum over it, beside the finger
        x = float(D["x"][k]) + 0.5 * (0.5 * D["step_w"][k] + 0.5 * D["w"][k])
        assert w.inside(x, float(D["step_h"][k]) - 3e-6)[0]
        assert not w.inside(x, float(D["step_h"][k]) + 3e-6)[0]
    for L in w.lamellae:
        sh = float(D["step_h"][L.post])
        lo, hi = L.anchor[1] - 0.5 * L.extent, L.anchor[1] + 0.5 * L.extent
        assert hi < sh or lo > sh, "a lamella across the step"
        assert w.inside(L.anchor[0] - 2e-6 * L.u[0], L.anchor[1])[0]
        half = 0.5 * float(D["step_w"][L.post] if L.anchor[1] < sh else D["w"][L.post])
        assert abs(abs(L.anchor[0] - float(D["x"][L.post])) - half) < 3e-6, L.side


def test_layered_lamellae_on_a_template() -> None:
    # device stacks (a battery cathode's pores repeat pixels in a few views: a known limit of
    # the layered feature)
    w = _world("v_end_5post", lamella_count=[3, 3], **{
        "layered.fraction": 1.0, "layered.weight_cmos_device": 1.0,
        "layered.weight_oxide_film": 1.0, "layered.weight_battery_cathode": 0.0})
    assert all(L.stack is not None for L in w.lamellae)
    L = w.lamellae[0]
    mm = w.render(Grid(160, 160, 30e-9, L.anchor[0] + 0.5 * L.reach * L.u[0],
                       L.anchor[1] + 0.5 * L.reach * L.u[1]))  # fmt: skip
    check_map(mm, w.phases(), CLASSES, signed={"interface", "pore"})
    assert any(i.cls == "layer" for i in mm.instances)


# ---------------------------------------------------------------------------------------------
# mount sites: a recess's faces along their fillets and its floor, the window, capacity
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["be_half_ring", "notched_half"])
def test_a_wall_s_fillet_is_its_arc(name: str) -> None:
    """A fillet of any radius (here nearly the wall's height) is drawn as its arc."""
    w = _world(name, lamella_count=[0, 0])
    t = w.template
    rf = t.wall_fillet_um * 1e-6
    assert rf > 0.5 * t.wall_height_um[0] * 1e-6  # more than a corner's half sides allow
    for i, sign in ((0, -1.0), (1, 1.0)):
        cx, cy = sign * (t.wall_x_um[i] * 1e-6 - rf), rf
        for phi in np.linspace(0.05, 0.5 * math.pi - 0.05, 9):
            dx, dy = sign * math.sin(phi), -math.cos(phi)
            assert w.inside(cx + (rf + 1e-6) * dx, cy + (rf + 1e-6) * dy)[0]
            assert not w.inside(cx + (rf - 1e-6) * dx, cy + (rf - 1e-6) * dy)[0]


@pytest.mark.parametrize("name", ["be_half_ring", "notched_half"])
def test_lamellae_mount_on_a_recess_s_faces_and_floor(name: str) -> None:
    """A grid without posts offers each recess side's outline -- up its fillet and face --
    and the floor: lamellae land on all three, welded on the outline along its normal (on
    the fillet, towards its centre)."""
    sides, on_arc = set(), 0
    for seed in range(10):
        w = _world(name, seed, lamella_count=[4, 4], lamellae_per_post_max=2,
                   lamella_angle_spread_deg=0.0, lamella_missing_fraction=0.0)  # fmt: skip
        t, P = w.template, w.posts
        assert sorted(int(v) for v in P["sides"]) == [1, 2, 4]  # LEFT, RIGHT, TOP
        rf = t.wall_fillet_um * 1e-6
        for L in w.lamellae:
            sides.add(L.side)
            ax, ay = L.anchor
            assert w.inside(ax - 2e-6 * L.u[0], ay - 2e-6 * L.u[1])[0]
            assert not w.inside(ax + 3e-6 * L.u[0], ay + 3e-6 * L.u[1])[0]
            if L.side != "top" and ay < rf:  # on the fillet: radius rf from its centre
                i = 0 if L.side == "right" else 1
                cx = (-1.0 if i == 0 else 1.0) * (t.wall_x_um[i] * 1e-6 - rf)
                assert math.hypot(ax - cx, ay - rf) == pytest.approx(rf, abs=1e-9)
                assert L.u[0] * (cx - ax) + L.u[1] * (rf - ay) == pytest.approx(rf, rel=1e-6)
                on_arc += 1
        # the faces' placement boxes hold their outline
        boxes = w.placement_boxes()
        for k in w._faces:
            for sv in np.linspace(0.0, float(P["h"][k]), 5):
                (px, py), _ = w._face_point(k, float(sv))
                assert np.any((boxes[:, 0] <= px) & (px <= boxes[:, 2])
                              & (boxes[:, 1] <= py) & (py <= boxes[:, 3]))  # fmt: skip
    assert sides == {"left", "right", "top"} and on_arc > 0


def test_a_template_s_lamellae_are_bounded_by_its_own_sites() -> None:
    """The spec's own posts neither bound a template's lamellae nor have to fit its disc;
    a template holds at most its sites x lamellae_per_post_max."""
    w = _world("lettered_10post", lamella_count=[8, 8], lamellae_per_post_max=1)
    assert w.lamella_capacity == 10 and len(w.lamellae) == 8
    w1 = _world("single_post", lamella_count=[6, 6], lamellae_per_post_max=2)
    assert w1.lamella_capacity == 2 and len(w1.lamellae) <= 2
    small = {"disc_diameter_um": 1200.0, "post_count": 2, "post_pitch_um": 300.0}
    w2 = FibHalfGrid(1, {"liftout.templates.s": small, "liftout.template": "s"})
    assert w2.drawn["x"].size == 2 and w2.r_disc == pytest.approx(600e-6)
    # the plain half grid keeps its own carrier phases
    with pytest.raises(ValueError, match="carrier_phase"):
        FibHalfGrid(1, {"carrier_phase": "Be"})


def test_a_window_s_grid_has_no_debris_and_its_floor_stays_on_the_chip() -> None:
    w = _world("sin_window_electrodes", debris_per_post=3.0)
    assert w.debris == []  # no site with flanks
    lo, hi = w._floor_span()
    edge = w.placement_boxes()
    flat = edge[(edge[:, 1] > -3e-6) & (edge[:, 3] < 3e-6)]  # the floor's boxes
    assert flat.size and flat[:, 0].min() >= lo - 1e-12 and flat[:, 2].max() <= hi + 1e-12
    for x in (lo + 2e-6, hi - 2e-6):
        assert w.inside(x, -3e-6)[0]
    faces = _world("be_half_ring", debris_per_post=3.0)
    assert faces.debris and all(int(faces.posts["sides"][d["post"]]) & 3 for d in faces.debris)


# ---------------------------------------------------------------------------------------------
# counters, mixed marks, the outline's notch and facets, dots, opacity
# ---------------------------------------------------------------------------------------------


def _area(poly: np.ndarray) -> float:
    return float(font._shoelace(np.asarray(poly)))


@pytest.mark.parametrize("ch", "ABDO04689abegp")
def test_a_cut_glyph_s_counters_are_filled_bridged_or_islands(ch: str) -> None:
    st = font.text_strokes(ch, 0.0, 0.0, 150e-6, 30e-6)[0]
    tol = 3e-9
    _, pieces, none, edges = font.glyph_cut(st, 30e-6, "island")
    holes = [lp for lp in font.boundary_loops(edges, tol) if _area(lp) < 0.0]
    assert holes and none == []
    _, _, fill, e_fill = font.glyph_cut(st, 30e-6, "fill")
    assert all(_area(lp) > 0.0 for lp in font.boundary_loops(e_fill, tol))
    assert all(_area(t) > 0.0 for t in fill)
    assert sum(_area(t) for t in fill) == pytest.approx(-sum(_area(h) for h in holes), rel=1e-9)
    _, p_br, br, e_br = font.glyph_cut(st, 30e-6, "bridge", 12e-6)
    assert br == [] and all(_area(lp) > 0.0 for lp in font.boundary_loops(e_br, tol))
    box = (-200e-6, -200e-6, 200e-6, 200e-6)
    whole, bridged = _union_area(pieces, box, 0.5e-6), _union_area(p_br, box, 0.5e-6)
    assert whole - 3.0 * len(holes) * 12e-6 * 30e-6 < bridged < whole


def test_a_cut_letter_s_counter_is_open_unless_kept() -> None:
    """The 4-post grid's cut A, B and D have their counters cut away (solid
    letters); with ``post_label_counters`` "island" the counters stay metal."""
    t = TEMPLATES["lettered_4post"]
    fill = _world("lettered_4post", lamella_count=[0, 0])
    keep = FibHalfGrid(3, {"liftout.templates.t": dict(t, post_label_counters="island"),
                           "liftout.template": "t", "lamella_count": [0, 0]})  # fmt: skip
    n = 0
    for g in keep.groups:
        if g.cls != "post_label":
            continue
        loops = font.boundary_loops(list(g.edges), 1e-9)
        for lp in (lp for lp in loops if _area(lp) < 0.0):
            c = lp.mean(axis=0)
            assert keep.inside(c[0], c[1])[0] and not fill.inside(c[0], c[1])[0], g.attrs
            n += 1
    assert n >= 4  # A, B (two), D


#: A group mark both cut and engraved: a hole "O" and the engraved letters "pen".
_OPEN_MARKS = [
    {"kind": "circle", "role": "logo", "group": "open", "text": "O", "size_um": 300.0,
     "x_um": -400.0, "y_um": -600.0},
    {"kind": "text", "role": "logo", "group": "open", "text": "pen", "through": 0,
     "size_um": 250.0, "stroke_um": 30.0, "spacing": 0.12, "x_um": 150.0, "y_um": -650.0},
]  # fmt: skip


def _open_mark_world(**kw) -> FibHalfGrid:
    t = dict(TEMPLATES["lettered_5post"], marks=_OPEN_MARKS)
    return FibHalfGrid(3, {"liftout.templates.t": t, "liftout.template": "t", **kw})


def test_a_group_mark_may_be_cut_and_engraved_at_once() -> None:
    """One label instance over the hole's open share and the letters' strokes; the letters
    leave the metal opaque."""
    w = _open_mark_world(lamella_count=[0, 0])
    (g,) = [g for g in w.groups if g.attrs.get("group") == "open"]
    assert g.attrs["glyph"] == "Open" and g.attrs["through"] == 1
    assert g.attrs["engraved"] == 1 and g.circles and g.eng_segs and not g.units
    x0, y0, x1, y1 = g.box
    box = (x0 - 6e-6, y0 - 6e-6, x1 + 6e-6, y1 + 6e-6)
    px = 3e-6
    mm = w.render(_fine_box(box, px, 0.3))
    (lab,) = [i for i in mm.instances if i.attrs.get("group") == "open"]
    r = float(w.dots["r"][g.circles[0]])
    want = math.pi * r * r + _union_area(g.eng_shapes, box, 0.5e-6)
    assert float(lab.weights.sum()) * px * px == pytest.approx(want, rel=0.03)
    # the "O" is a hole of its area; the engraved letters leave the metal opaque
    j, i = np.meshgrid(np.arange(mm.grid.nx) + 0.5, np.arange(mm.grid.ny) + 0.5)
    x, y = mm.grid.pixel_to_world(j, i)
    c = g.circles[0]
    near = np.hypot(x - w.dots["x"][c], y - w.dots["y"][c]) < r + 20e-6
    assert float(((1.0 - mm.opaque) * near).sum()) * px * px == pytest.approx(
        math.pi * r * r, rel=0.01)
    letters = np.zeros(mm.grid.nx * mm.grid.ny, dtype=bool)
    letters[lab.pixels[lab.weights > 0.999]] = True
    letters &= ~near.ravel()
    assert letters.sum() > 1000 and float(mm.opaque.ravel()[letters].min()) > 0.99


def test_a_bottom_notch_is_cut_into_the_bottom() -> None:
    w = _world("carbon_v_2post", lamella_count=[0, 0])
    t = w.template
    cut, d = t.bottom_cut_um * 1e-6, t.bottom_notch_depth_um * 1e-6
    wb, wt = 0.5e-6 * t.bottom_notch_width_um, 0.5e-6 * t.bottom_notch_top_um
    half = math.sqrt(w.r_disc**2 - (cut + w.c_disc) ** 2)
    assert not w.inside(0.0, -cut + 0.5 * d)[0] and w.inside(0.0, -cut + d + 5e-6)[0]
    tab = 0.5 * (wb + half)
    assert w.inside(tab, -cut + 5e-6)[0] and not w.inside(tab, -cut - 5e-6)[0]
    box = (-wb - 20e-6, -cut - 30e-6, wb + 20e-6, -cut + d + 20e-6)
    px = 1.5e-6
    mm = w.render(_fine_box(box, px, 0.25))
    j, i = np.meshgrid(np.arange(mm.grid.nx) + 0.5, np.arange(mm.grid.ny) + 0.5)
    x, y = mm.grid.pixel_to_world(j, i)
    inb = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
    got = float(((1.0 - mm.opaque) * inb).sum()) * px * px
    want = (wb + wt) * d + (box[2] - box[0]) * 30e-6
    assert got == pytest.approx(want, rel=0.01)


def test_facets_cut_the_chip_s_outline() -> None:
    """The SiN chip's facets: metal on one side of every straight part of the outline,
    vacuum on the other, and the floor ends where the top facet meets it."""
    w = _world("sin_window_electrodes", lamella_count=[0, 0])
    assert w._planes.shape == (6, 3) and w._outline.shape[0] >= 7
    for a, b in w._outline:
        m = 0.5 * (a + b)
        n = np.array([b[1] - a[1], a[0] - b[0]]) / math.hypot(*(b - a))
        assert w.inside(*(m + 3e-6 * n))[0] != w.inside(*(m - 3e-6 * n))[0]
        # rendered: a view centred on it is half metal, its edge drawn by the wedge (pixels
        # it crosses partly open)
        mm = w.render(Grid(64, 64, 1e-6, float(m[0]), float(m[1]), 0.2))
        assert float(mm.opaque.mean()) == pytest.approx(0.5, abs=0.06)
        assert np.count_nonzero((mm.opaque > 0.05) & (mm.opaque < 0.95)) >= 40
    _, hi = w._floor_span()
    assert hi < math.sqrt(w.r_disc**2 - w.c_disc**2) - 50e-6
    assert w.inside(hi - 3e-6, -3e-6)[0] and not w.inside(hi + 20e-6, -3e-6)[0]


def test_a_post_s_dot_pattern_is_one_post_label() -> None:
    w = _world("dotted_5post", lamella_count=[0, 0])
    mm = w.render(_whole(w, 400))
    pl = [i for i in mm.instances if i.cls == "post_label"]
    assert sorted(i.attrs["dots"] for i in pl) == sorted(len(lay) for lay in
                                                         w.template.label_dots)  # fmt: skip
    for i in pl:
        kids = [j for j in mm.instances if j.parent_id == i.id]
        assert len(kids) == i.attrs["dots"] and all(j.cls == "label_mark" for j in kids)
        assert set(np.concatenate([j.pixels for j in kids]).tolist()) <= set(i.pixels.tolist())


def test_engraved_dots_are_no_holes() -> None:
    t = dict(TEMPLATES["dotted_5post"], label_dot_through=0)
    w = FibHalfGrid(3, {"liftout.templates.t": t, "liftout.template": "t",
                        "lamella_count": [0, 0]})  # fmt: skip
    d = w.dots
    assert not np.any(d["hole"][d["group"] < 0])
    assert all(w.inside(d["x"][k], d["y"][k])[0] for k in np.flatnonzero(d["group"] < 0))
    mm = w.render(_whole(w, 300))
    assert _open_area(mm) == pytest.approx(_open_area(_world("dotted_5post", lamella_count=[
        0, 0]).render(_whole(w, 300))) - sum(math.pi * r * r for r in d["r"][d["group"] < 0]),
        rel=0.01)  # fmt: skip
    assert all(i.attrs["through"] == 0 for i in mm.instances if i.attrs.get("kind") == "dot")


@pytest.mark.parametrize("phase", ["Be", "Si", "a-C"])
def test_a_light_carrier_turns_opaque_at_copper_s_mass_thickness(phase: str) -> None:
    t = {"carrier_phase": phase, "carrier_thickness_um": 100.0}
    w = FibHalfGrid(1, {"liftout.templates.t": t, "liftout.template": "t", "opaque_um": 3.0})
    assert w.spec.carrier_phase == phase
    assert w.spec.opaque_um == pytest.approx(min(3.0 * mass_ratio_to_cu(phase), 100.0))
    assert mass_ratio_to_cu(phase) > 1.0
    w0 = FibHalfGrid(1, {"liftout.templates.t": dict(t, opaque_by_mass=0.0),
                         "liftout.template": "t", "opaque_um": 3.0})  # fmt: skip
    assert w0.spec.opaque_um == 3.0


def test_post_centres_take_end_pitch_and_offset() -> None:
    t = LiftoutTemplate(post_count=4, post_pitch_um=300.0, end_post_pitch_um=200.0)
    assert t.post_centres_um() == pytest.approx([-350.0, -150.0, 150.0, 350.0])
    t2 = LiftoutTemplate(post_count=3, post_pitch_um=300.0, post_offset_um=40.0)
    assert t2.post_centres_um() == pytest.approx([-260.0, 40.0, 340.0])
    t3 = LiftoutTemplate(post_x_um=(-100.0, 200.0), post_offset_um=10.0)
    assert t3.post_centres_um() == pytest.approx([-90.0, 210.0])


def test_a_polygon_mark_turns_by_its_angle() -> None:
    up = _mark_polygon(Mark(kind="triangle", x_um=0.0, y_um=-500.0, size_um=180.0))
    down = _mark_polygon(Mark(kind="triangle", x_um=0.0, y_um=-500.0, size_um=180.0,
                              angle_deg=180.0))  # fmt: skip
    assert up[:, 1].max() == pytest.approx(-500e-6 + 120e-6)  # the apex 2/3 up
    assert down[:, 1].min() == pytest.approx(-500e-6 - 120e-6)
    w = _world("f_mark_8post", lamella_count=[0, 0])
    (tri,) = [g for g in w.groups if g.attrs.get("shape") == "triangle"]
    poly = tri.units[0].shapes[0]
    lowest = poly[np.argmin(poly[:, 1])]
    assert lowest[0] == pytest.approx(poly[:, 0].mean(), abs=1e-9)  # pointing down
    assert int(np.sum(np.isclose(poly[:, 1], poly[:, 1].max()))) == 2


@pytest.mark.parametrize("name", ["be_half_ring", "lettered_3post", "carbon_v_2post"])
def test_the_template_s_extent_holds_its_walls(name: str) -> None:
    """The extent reaches the walls' tops at the disc's edge (sloped walls rise outward)
    and every lamella."""
    w = _world(name)
    t, r, c = w.template, w.r_disc, w.c_disc
    tops = [0.0, *(float(h) for h in w.drawn["h"])]
    tops += [t.wall_height_um[i] * 1e-6 + max(r - t.wall_x_um[i] * 1e-6, 0.0)
             * math.tan(math.radians(t.wall_slope_deg[i])) for i in (0, 1)]  # fmt: skip
    reach = max([L.reach for L in w.lamellae] + [w.spec.lamella_reach_um[1] * 1e-6])
    x0, y0, x1, y1 = w.extent_m()
    assert (x0, x1) == (-r, r)
    assert y1 == pytest.approx(min(c + r, max(tops) + reach + 20e-6))
    assert y0 == pytest.approx(max(c - r, -w.cut) if w.cut > 0 else c - r)


# ---------------------------------------------------------------------------------------------
# the stroke font
# ---------------------------------------------------------------------------------------------


def test_every_glyph_is_drawn_and_its_union_boundary_is_closed() -> None:
    for ch in font.GLYPHS:
        chars = font.text_strokes(ch, 0.0, 0.0, 100e-6, 18e-6)
        pieces = font.stroke_quads(chars[0], 18e-6)
        segs = font.union_boundary(pieces)
        assert segs, ch
        # a closed boundary: every end point is another segment's start point (to rounding)
        a = np.array([s[0] for s in segs])
        b = np.array([s[1] for s in segs])
        gap = np.hypot(b[:, None, 0] - a[None, :, 0], b[:, None, 1] - a[None, :, 1]).min(axis=1)
        assert gap.max() < 1e-10, ch
    assert font.text_problem("ABC") is None and font.text_problem("Z") is not None


def test_the_union_boundary_is_the_union_s() -> None:
    sq = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    segs = font.union_boundary([sq, sq + 1.0])
    length = sum(float(np.hypot(*(s[1] - s[0]))) for s in segs)
    assert length == pytest.approx(12.0)  # two 2x2 squares overlapping 1x1: perimeter 12
    grown = font.offset_convex(sq, 0.5)
    assert np.abs(grown).max() == pytest.approx(2.5)


# ---------------------------------------------------------------------------------------------
# render cost
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_render_cost_at_512() -> None:
    """Target <= 40 ms of world render per 512^2 view (one core; 6-18 ms measured
    on a laptop, 2-13 ms on close-ups of lettering); reported, and bounded at
    about twice the cost at rest (the best of five), scaled by the machine's load
    (``_timing``): 20 um on a
    lamella, 200 um on the posts, 3 mm on the whole grid, rotated, on the templates with the
    most lettering, posts and electrodes; and 25, 60 and 150 um on cut and engraved
    letters, a numeral and a group mark."""
    report = {}
    clock = Clock()
    for name in ("lettered_10post", "lettered_3post", "v_end_8post", "sin_window_electrodes",
                 "f_mark_8post"):  # fmt: skip
        w = _world(name, lamella_count=[4, 4], edge_roughness_nm=100.0, leak_fraction=0.005)
        lam = w.lamellae[0]
        x0, y0, x1, y1 = w.extent_m()
        for fov, c in ((20e-6, lam.anchor), (200e-6, (float(w.drawn["x"][0] if w.drawn["x"].size
                                                            else 0.0), 0.0)),
                       (3e-3, (0.5 * (x0 + x1), 0.5 * (y0 + y1)))):  # fmt: skip
            g = Grid(512, 512, fov / 512, *c, rotation_rad=0.3)
            w.render(g)
            report[(name, fov)] = 1e3 * min(clock.time(w.render, g) for _ in range(5))
    # close-ups of lettering, cut and engraved, and of a group mark
    for name, glyph in (("v_end_8post", "8"), ("lettered_3post", "B"), ("lettered_5post", "B"),
                        ("group mark", "Open")):  # fmt: skip
        kw = {"lamella_count": [2, 2], "edge_roughness_nm": 100.0}
        w = _open_mark_world(**kw) if name == "group mark" else _world(name, **kw)
        (g,) = [g for g in w.groups if g.attrs.get("glyph") == glyph]
        c = (0.5 * (g.box[0] + g.box[2]), 0.5 * (g.box[1] + g.box[3]))
        for fov in (25e-6, 60e-6, 150e-6):
            grid = Grid(512, 512, fov / 512, *c, rotation_rad=0.3)
            w.render(grid)
            report[(f"{name} {glyph}", fov)] = 1e3 * min(clock.time(w.render, grid)
                                                         for _ in range(5))  # fmt: skip
    print("render ms at 512^2:",
          {f"{n} {f * 1e6:g} um": round(v, 1) for (n, f), v in report.items()})  # fmt: skip
    clock.check(max(report.values()), 37.0, "lift-out grids, slowest (best of 5)")
    # a new world of a template (its lettering cached after the first): a view's overhead
    spec = _spec("lettered_10post")
    FibHalfGrid(0, spec)
    per = 1e3 * float(np.median([clock.time(FibHalfGrid, s, spec) for s in range(5)]))
    clock.check(per, 6.3, "lift-out grid world construction")
