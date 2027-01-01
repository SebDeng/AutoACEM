"""The lift-out grid templates of the half-grid world: what a template is, as data.

``FibHalfGridSpec.liftout`` (a :class:`LiftoutSpec`)
names a template (``template``; "" is the spec's own carrier, the half grid as before, bit
for bit) and holds it. A template (:class:`LiftoutTemplate`) is every number of one carrier
geometry: the disc and its bottom cut (with a notch in it), the end walls (left and right
apart: a side-access grid has one low), the posts (count, pitch or explicit centres, width,
height, shape -- ``flat``, ``round``, ``v`` (a V notch in the tip) or ``stepped`` (a narrow
finger on a wider base) --, and wider or taller end posts), the labels under the posts
(glyphs, or dot patterns), further marks (group marks, numerals, fiducials: text, circles,
ellipses, triangles, squares, diamonds, slots; each cut through or engraved, a cut glyph's
counters filled, bridged or left as islands), a window in the flat edge spanned by a
membrane with a free edge, electrodes on it, and where lamellae go (``mount``). The code
holds no template: its defaults are a generic four-post grid of round placeholder numbers, and
the templates live in ``data/liftout_templates.json``. ``worlds._liftout`` draws a template.

Addressing (a preset's keys, after ``liftout.``): ``template``; ``templates`` (a mapping of
templates by name); ``templates.<name>`` (one, a mapping of its fields; ``null`` removes
it); ``templates.<name>.<field>`` (one field; a (left, right) pair field also takes one
number, for both sides: a symmetric prior); ``templates.<name>.<field>.<i>`` (one entry of
a pair or of ``post_x_um``); ``templates.<name>.marks.<i>.<field>`` (one field of one
mark). Keys apply in sorted order, so a whole template comes before its fields' priors.
Only the template named is built (and checked): the others a preset holds are dropped when
the spec is made, so a spec, a view's world and its mechanics key carry one template.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from ..materials import PHASES
from ._common import _is_real, _plain_number
from ._liftout_font import COUNTERS, text_problem

#: Carrier phases a template may be made of (a Cu/Be alloy is Cu: ~2 % Be changes nothing
#: here; "a-C" stands for glassy carbon).
CARRIER_PHASES = ("Cu", "Mo", "Be", "Si", "a-C")
#: Post shapes: a flat tip, a round tip, a V notch in the tip, a finger on a wider base.
POST_SHAPES = ("flat", "round", "v", "stepped")
#: Where lamellae go: post flanks (and tips), the recess's side faces (along their fillets)
#: and floor (a grid without posts), or the free edge of the window's membrane.
MOUNTS = ("posts", "faces", "window")
MARK_KINDS = ("text", "circle", "ellipse", "triangle", "square", "diamond", "slot")
#: What a mark is: a logo or a grid numeral (label_mark), an orientation mark (fiducial), or
#: the name of one post (post_label).
MARK_ROLES = ("logo", "numeral", "fiducial", "post_label")

Dots = tuple[tuple[tuple[float, float], ...], ...]
Pair = tuple[float, float]


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class Mark:
    """One mark cut into (``through`` 1) or engraved in (0) the carrier, centred at
    (``x_um``, ``y_um``) in the carrier frame (the flat edge is y = 0, the metal below; a
    mark may sit in an end wall above it): ``text`` of cap height ``size_um`` and stroke
    ``stroke_um``; a ``circle`` of diameter ``size_um``; an ``ellipse``, ``square`` (a
    rectangle), ``diamond`` or ``slot`` (a rectangle) ``width_um`` wide (0: as ``size_um``)
    and ``size_um`` tall; a ``triangle`` ``size_um`` tall on a base ``width_um`` wide (0:
    equilateral) pointing up at ``angle_deg`` 0 (polygons turn by ``angle_deg``). A cut
    glyph's counters are ``counters`` (``_liftout_font.COUNTERS``: filled, bridged by a
    stencil bridge ``bridge_um`` wide, or islands). Marks of one non-empty ``group`` are one
    label instance (a logo of a hole and engraved letters: its parts may differ in
    ``through``)."""

    kind: str = "text"
    role: str = "logo"
    x_um: float = 0.0
    y_um: float = -300.0
    size_um: float = 100.0
    width_um: float = 0.0
    stroke_um: float = 20.0
    width_scale: float = 1.0
    spacing: float = 0.3
    text: str = ""
    through: int = 1
    angle_deg: float = 0.0
    post: int = -1
    group: str = ""
    counters: str = "fill"
    bridge_um: float = 0.0

    def __post_init__(self) -> None:
        _need(self.kind in MARK_KINDS, f"mark kind must be one of {MARK_KINDS}")
        _need(self.role in MARK_ROLES, f"mark role must be one of {MARK_ROLES}")
        for name in ("x_um", "y_um", "size_um", "width_um", "stroke_um", "width_scale",
                     "spacing", "angle_deg", "bridge_um"):  # fmt: skip
            _need(_is_real(getattr(self, name)), f"mark {name} must be a finite number")
        _need(self.size_um > 0.0 and self.width_um >= 0.0, "mark sizes must be > 0")
        _need(isinstance(self.through, int) and self.through in (0, 1), "through is 0 or 1")
        _need(isinstance(self.post, int) and not isinstance(self.post, bool), "post: an integer")
        _need(isinstance(self.text, str) and isinstance(self.group, str), "text, group: strings")
        _need(self.counters in COUNTERS, f"mark counters must be one of {COUNTERS}")
        _need(self.counters != "bridge" or self.bridge_um > 0.0, "a bridge needs bridge_um > 0")
        if self.kind == "text":
            _need(bool(self.text.strip()), "a text mark needs text")
            problem = text_problem(self.text)
            _need(problem is None, f"mark text {self.text!r}: {problem}")
            _need(0.0 < self.stroke_um < self.size_um, "a text stroke lies in (0, size_um)")
            _need(self.width_scale > 0.0 and self.spacing >= 0.0, "text width_scale > 0")
        _need(self.role != "post_label" or self.post >= 0, "a post_label mark names its post")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Mark:
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        _need(not unknown, f"unknown mark fields: {unknown}")
        return cls(**{k: _plain_number(v) for k, v in d.items()})

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


_PAIRS = ("wall_x_um", "wall_height_um", "wall_slope_deg", "electrode_pad_um")
_INTS = ("post_count", "post_label_through", "label_dot_through", "electrode_count",
         "facets_mirrored")  # fmt: skip
_STRS = ("carrier_phase", "post_shape", "end_post_shape", "post_labels", "membrane_phase",
         "electrode_phase", "mount", "post_label_counters")  # fmt: skip
_SPECIAL = ("post_x_um", "label_dots", "marks", "facets")
#: Fields addressed entry by entry (``<field>.<i>``).
_INDEXED = (*_PAIRS, "post_x_um")


@dataclass(frozen=True)
class LiftoutTemplate:
    """Every number of one lift-out carrier (module docstring); lengths in um in the carrier
    frame (x along the flat edge, centred on the disc; y up out of the metal, the flat edge
    -- the floor between the walls -- at 0). The defaults are a generic four-post copper
    grid in round placeholder numbers, no vendor's."""

    # --- the carrier ---
    carrier_phase: str = "Cu"
    carrier_thickness_um: float = 30.0
    #: 1: the spec's ``opaque_um`` is copper's, and a lighter carrier turns opaque at the same
    #: mass thickness (Be at ~4.8x it); 0: ``opaque_um`` as given.
    opaque_by_mass: float = 1.0
    disc_diameter_um: float = 3000.0
    #: The disc's centre above the flat edge (negative below it).
    chord_offset_um: float = 0.0
    #: A straight cut this far below the flat edge (0: none) ...
    bottom_cut_um: float = 0.0
    #: ... with a notch in it, centred: its width at the cut line, at its top (0: as at the
    #: cut line) and its depth up from the cut (0: none).
    bottom_notch_width_um: float = 0.0
    bottom_notch_top_um: float = 0.0
    bottom_notch_depth_um: float = 0.0
    #: Straight cuts of the disc's outline below the flat edge (a faceted chip): per
    #: facet (angle_deg, distance_um), its outward normal's angle (0: +x, -90: down) and
    #: the cut line's distance from the disc's centre; ``facets_mirrored`` 1: each also on
    #: the other side (the angle 180 - a).
    facets: tuple[tuple[float, float], ...] = ()
    facets_mirrored: int = 1
    # --- the end walls: (left, right); an inner face at |x| = wall_x_um (0: no wall), its
    # top wall_height_um above the flat edge there (0: a sloped shoulder with no face),
    # rising outward at wall_slope_deg; the face meets the floor in a wall_fillet_um round ---
    wall_x_um: Pair = (0.0, 0.0)
    wall_height_um: Pair = (300.0, 300.0)
    wall_slope_deg: Pair = (0.0, 0.0)
    wall_fillet_um: float = 20.0
    wall_round_um: float = 5.0
    # --- the posts ---
    post_count: int = 4
    #: Centre-to-centre spacing; ``post_x_um`` (explicit centres) replaces count and pitch.
    post_pitch_um: float = 400.0
    post_x_um: tuple[float, ...] = ()
    post_offset_um: float = 0.0
    post_width_um: float = 70.0
    post_height_um: float = 180.0
    post_shape: str = "flat"
    #: Depth of the V notch (``v``; a ``stepped`` finger may carry one too).
    post_notch_um: float = 0.0
    #: A stepped post's base: its height and width (the post's width is the finger's).
    post_step_height_um: float = 0.0
    post_step_width_um: float = 0.0
    #: The two end posts, where they differ (0 or "": as the others), and their spacing to
    #: their neighbours (0: the pitch; vendors shorten it on some grids).
    end_post_width_um: float = 0.0
    end_post_height_um: float = 0.0
    end_post_shape: str = ""
    end_post_notch_um: float = 0.0
    end_post_pitch_um: float = 0.0
    post_draft_deg: float = 0.5
    post_root_fillet_um: float = 5.0
    post_tip_round_um: float = 3.0
    # --- labels under the posts: one glyph per post (a space: none), or dot patterns ---
    post_labels: str = ""
    post_label_y_um: float = -150.0
    post_label_height_um: float = 120.0
    post_label_stroke_um: float = 25.0
    post_label_width_scale: float = 1.0
    post_label_through: int = 1
    #: A cut post label's counters (``Mark.counters``) and their bridges' width.
    post_label_counters: str = "fill"
    post_label_bridge_um: float = 0.0
    #: Per post, its dots as (dx, dy) in units of the pitch below the first row.
    label_dots: Dots = ()
    label_dot_diameter_um: float = 30.0
    label_dot_pitch_um: float = 100.0
    label_dot_first_row_um: float = 90.0
    label_dot_through: int = 1
    # --- logos, numerals, fiducials ---
    marks: tuple[Mark, ...] = ()
    # --- a window in the flat edge, spanned by a membrane whose top edge is free ---
    window_width_um: float = 0.0
    window_depth_um: float = 150.0
    membrane_phase: str = "SiNx"
    membrane_nm: float = 0.0
    # --- electrodes: pads on the frame, leads converging onto the membrane ---
    electrode_count: int = 0
    electrode_phase: str = "Au"
    electrode_nm: float = 100.0
    #: Pad (width, height), the pads' pitch and their top's depth below the flat edge.
    electrode_pad_um: Pair = (300.0, 300.0)
    electrode_pad_pitch_um: float = 600.0
    electrode_pad_top_um: float = 750.0
    #: A lead's width at its pad and at its tip, the tips' pitch, and how far below the
    #: membrane's free edge they end.
    electrode_lead_um: float = 200.0
    electrode_tip_um: float = 10.0
    electrode_tip_pitch_um: float = 40.0
    electrode_tip_depth_um: float = 20.0
    # --- where lamellae go ---
    mount: str = "posts"

    def __post_init__(self) -> None:
        _validate_template(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> LiftoutTemplate:
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        _need(not unknown, f"unknown LiftoutTemplate fields: {unknown}")
        kw: dict[str, Any] = {}
        for k, v in d.items():
            v = _plain_number(v)
            if k == "marks":
                v = tuple(m if isinstance(m, Mark) else Mark.from_dict(m) for m in v or ())
            elif k == "label_dots":
                v = tuple(tuple(tuple(_plain_number(c) for c in xy) for xy in lay) for lay in v)
            elif k == "facets":
                v = tuple(tuple(_plain_number(c) for c in f) for f in v)
            elif k == "post_x_um":
                v = tuple(_plain_number(x) for x in v)
            elif k in _PAIRS and _is_real(v):
                v = (v, v)  # one number: both sides
            elif isinstance(v, list):
                v = tuple(v)
            kw[k] = v
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "marks":
                v = [m.to_dict() for m in v]
            elif f.name == "label_dots":
                v = [[list(xy) for xy in lay] for lay in v]
            elif f.name == "facets":
                v = [list(fc) for fc in v]
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
        return out

    def post_centres_um(self) -> list[float]:
        """The posts' centres (um, left to right): explicit, or ``post_count`` at the pitch
        (the end posts ``end_post_pitch_um`` from their neighbours) about ``post_offset_um``."""
        if self.post_x_um:
            return [float(x) + self.post_offset_um for x in self.post_x_um]
        n = self.post_count
        if n == 0:
            return []
        gaps = [self.post_pitch_um] * (n - 1)
        if n >= 3 and self.end_post_pitch_um > 0.0:
            gaps[0] = gaps[-1] = self.end_post_pitch_um
        elif n == 2 and self.end_post_pitch_um > 0.0:
            gaps[0] = self.end_post_pitch_um
        xs = [0.0]
        for g in gaps:
            xs.append(xs[-1] + g)
        mid = 0.5 * xs[-1]
        return [x - mid + self.post_offset_um for x in xs]


def _validate_template(t: LiftoutTemplate) -> None:
    for name in _STRS:
        _need(isinstance(getattr(t, name), str), f"{name} must be a string")
    for name in _INTS:
        v = getattr(t, name)
        _need(isinstance(v, int) and not isinstance(v, bool) and v >= 0, f"{name}: integer >= 0")
    for name in _PAIRS:
        v = getattr(t, name)
        _need(isinstance(v, tuple) and len(v) == 2 and all(_is_real(x) for x in v),
              f"{name} must be a (left, right) pair of numbers")  # fmt: skip
    for f in fields(t):
        if f.name in _STRS + _INTS + _PAIRS + _SPECIAL:
            continue
        _need(_is_real(getattr(t, f.name)), f"{f.name} must be a finite number")
    _need(t.carrier_phase in CARRIER_PHASES, f"carrier_phase must be one of {CARRIER_PHASES}")
    for name in ("membrane_phase", "electrode_phase"):
        key = getattr(t, name)
        _need(key in PHASES and PHASES[key].unit == "nm", f"{name} must be a thickness phase")
    _need(t.post_shape in POST_SHAPES, f"post_shape must be one of {POST_SHAPES}")
    _need(t.end_post_shape in ("", *POST_SHAPES), f"end_post_shape: '' or one of {POST_SHAPES}")
    _need(t.mount in MOUNTS, f"mount must be one of {MOUNTS}")
    _need(t.post_label_counters in COUNTERS, f"post_label_counters must be one of {COUNTERS}")
    _need(t.post_label_counters != "bridge" or t.post_label_bridge_um > 0.0,
          "a bridge needs post_label_bridge_um > 0")  # fmt: skip
    for name in ("carrier_thickness_um", "disc_diameter_um", "post_pitch_um", "post_width_um",
                 "post_height_um", "post_label_height_um", "post_label_stroke_um",
                 "post_label_width_scale", "label_dot_diameter_um", "label_dot_pitch_um",
                 "window_depth_um", "electrode_pad_pitch_um", "electrode_lead_um",
                 "electrode_tip_um"):  # fmt: skip
        _need(getattr(t, name) > 0.0, f"{name} must be > 0")
    for name in ("bottom_cut_um", "bottom_notch_width_um", "bottom_notch_top_um",
                 "bottom_notch_depth_um", "wall_fillet_um", "wall_round_um", "post_notch_um",
                 "post_step_height_um", "post_step_width_um", "end_post_width_um",
                 "end_post_height_um", "end_post_notch_um", "end_post_pitch_um",
                 "post_draft_deg", "post_root_fillet_um", "post_tip_round_um",
                 "post_label_bridge_um", "label_dot_first_row_um", "window_width_um",
                 "membrane_nm", "electrode_nm", "electrode_pad_top_um",
                 "electrode_tip_pitch_um", "electrode_tip_depth_um"):  # fmt: skip
        _need(getattr(t, name) >= 0.0, f"{name} must be >= 0")
    _need(0.0 <= t.opaque_by_mass <= 1.0, "opaque_by_mass must lie in [0, 1]")
    _need(abs(t.chord_offset_um) < 0.45 * t.disc_diameter_um, "chord_offset_um: inside the disc")
    _need(isinstance(t.facets, tuple) and all(
        isinstance(f, tuple) and len(f) == 2 and all(_is_real(c) for c in f) and f[1] > 0.0
        for f in t.facets), "facets: (angle_deg, distance_um > 0) pairs")  # fmt: skip
    _need(t.facets_mirrored in (0, 1), "facets_mirrored is 0 or 1")
    if t.bottom_notch_width_um > 0.0:
        _need(t.bottom_cut_um > 0.0, "a bottom notch is cut into the bottom cut")
        _need(t.bottom_notch_depth_um > 0.0, "a bottom notch needs bottom_notch_depth_um > 0")
        _need(t.bottom_notch_top_um <= t.bottom_notch_width_um,
              "bottom_notch_top_um: at most bottom_notch_width_um")  # fmt: skip
        _need(t.bottom_notch_depth_um < t.bottom_cut_um, "the bottom notch reaches the flat edge")
    _need(t.post_draft_deg < 30.0, "post_draft_deg must lie in [0, 30)")
    _need(all(x >= 0.0 for x in t.wall_x_um), "wall_x_um must be >= 0 (0: no wall)")
    _need(all(h >= 0.0 for h in t.wall_height_um), "wall_height_um must be >= 0")
    _need(all(0.0 <= a < 75.0 for a in t.wall_slope_deg), "wall_slope_deg must lie in [0, 75)")
    _need(isinstance(t.post_x_um, tuple) and all(_is_real(x) for x in t.post_x_um),
          "post_x_um: numbers")  # fmt: skip
    xs = t.post_centres_um()
    _need(xs == sorted(xs), "posts must be listed left to right")
    _need(len(t.post_labels) <= len(xs), "post_labels: at most one glyph per post")
    problem = text_problem(t.post_labels)
    _need(problem is None, f"post_labels: {problem}")
    if t.post_labels.strip():
        _need(t.post_label_y_um < 0.0, "post_label_y_um: below the flat edge")
        _need(t.post_label_stroke_um < t.post_label_height_um, "post label stroke too wide")
    for name in ("post_label_through", "label_dot_through"):
        _need(getattr(t, name) in (0, 1), f"{name} is 0 or 1")
    _need(isinstance(t.label_dots, tuple) and len(t.label_dots) <= len(xs),
          "label_dots: at most one layout per post")  # fmt: skip
    for k, lay in enumerate(t.label_dots):
        for xy in lay:
            _need(isinstance(xy, tuple) and len(xy) == 2 and all(_is_real(c) for c in xy)
                  and xy[1] >= 0.0, f"label_dots[{k}]: (dx, dy >= 0) pairs")  # fmt: skip
    if any(t.label_dots):
        _need(t.label_dot_diameter_um < t.label_dot_pitch_um, "label dots must not touch")
        _need(t.label_dot_first_row_um > 0.5 * t.label_dot_diameter_um, "dots below the edge")
    end_shape = t.end_post_shape or t.post_shape
    end_notch = t.end_post_notch_um or t.post_notch_um
    for shape, notch in ((t.post_shape, t.post_notch_um), (end_shape, end_notch)):
        _need(shape != "v" or notch > 0.0, "a 'v' post needs post_notch_um > 0")
    if "stepped" in (t.post_shape, t.end_post_shape):
        _need(0.0 < t.post_step_height_um < t.post_height_um, "stepped: 0 < step height < height")
        _need(t.post_step_width_um > max(t.post_width_um, t.end_post_width_um),
              "stepped: the base is wider than the finger")  # fmt: skip
    _need(isinstance(t.marks, tuple) and all(isinstance(m, Mark) for m in t.marks), "marks")
    for m in t.marks:
        _need(m.role != "post_label" or m.post < len(xs), "a post_label mark names a post")
    roles: dict[str, str] = {}
    for m in t.marks:  # one label instance is one class
        if m.group:
            _need(roles.setdefault(m.group, m.role) == m.role,
                  f"the marks of group {m.group!r} share one role")  # fmt: skip
    if t.mount == "faces":
        _need(any(x > 0.0 for x in t.wall_x_um), "mount 'faces' needs walls")
        for i in (0, 1):
            if t.wall_x_um[i] > 0.0 and t.wall_height_um[i] > 0.0:
                _need(t.wall_fillet_um + t.wall_round_um <= t.wall_height_um[i],
                      "mount 'faces': a wall's fillet and top round fit its height")  # fmt: skip
    if t.mount == "window":
        _need(t.window_width_um > 0.0 and t.membrane_nm > 0.0, "mount 'window' needs a membrane")
    if t.electrode_count:
        _need(t.window_width_um > 0.0, "electrodes lead onto a window's membrane")
        _need(all(v > 0.0 for v in t.electrode_pad_um), "electrode_pad_um must be > 0")


#: Template names: letters, digits, underscores and dashes (a name is one dotted key part).
def _name_ok(name: str) -> bool:
    return bool(name) and all(c.isalnum() or c in "_-" for c in name)


_FIELDS = frozenset(f.name for f in fields(LiftoutTemplate))
_MARK_FIELDS = frozenset(f.name for f in fields(Mark))


def _field_problem(fld: str) -> str | None:
    """Why ``fld`` (after ``templates.<name>.``) addresses no field of a template, or None:
    ``<field>``, ``<pair or post_x_um>.<i>``, ``marks.<i>.<field>``."""
    parts = fld.split(".")
    if parts[0] not in _FIELDS:
        return f"unknown LiftoutTemplate field {parts[0]!r}"
    if len(parts) == 1:
        return None
    if not parts[1].isdigit():
        return f"{fld!r}: an entry is addressed by its index"
    if parts[0] in _INDEXED and len(parts) == 2:
        if parts[0] in _PAIRS and int(parts[1]) > 1:
            return f"{fld!r}: a pair has entries 0 (left) and 1 (right)"
        return None
    if parts[0] == "facets" and len(parts) == 3:
        return None if parts[2] in ("0", "1") else f"{fld!r}: a facet is (angle, distance)"
    if parts[0] == "marks" and len(parts) == 3:
        return None if parts[2] in _MARK_FIELDS else f"unknown mark field {parts[2]!r}"
    return f"{fld!r}: <field>, <pair or post_x_um>.<i>, marks.<i>.<field>, facets.<i>.<j>"


def _patch(d: dict[str, Any], fld: str, v: Any) -> None:
    """Apply one dotted field key to a template's dict (``to_dict`` form)."""
    parts = fld.split(".")
    if len(parts) == 1:
        d[fld] = [v, v] if fld in _PAIRS and _is_real(_plain_number(v)) else v
        return
    i = int(parts[1])
    seq = list(d.get(parts[0], []))
    _need(i < len(seq), f"{fld!r}: the template has {len(seq)} entries there")
    if len(parts) == 2:
        seq[i] = v
    else:
        if parts[0] == "facets":
            f = list(seq[i])
            f[int(parts[2])] = v
            seq[i] = f
        else:
            m = seq[i].to_dict() if isinstance(seq[i], Mark) else dict(seq[i])
            m[parts[2]] = v
            seq[i] = m
    d[parts[0]] = seq


@dataclass(frozen=True)
class LiftoutSpec:
    """Which lift-out template the half grid draws ("": its own carrier) and the templates
    by name (sorted (name, template) pairs; ``templates_dict()`` gives a dict; made with
    ``from_dict``, only the named one)."""

    template: str = ""
    templates: tuple[tuple[str, LiftoutTemplate], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _need(isinstance(self.template, str), "liftout.template must be a string")
        names = [n for n, _ in self.templates]
        _need(all(isinstance(n, str) and _name_ok(n) for n in names),
              "liftout template names: letters, digits, '_' and '-'")  # fmt: skip
        _need(len(set(names)) == len(names), "liftout template names repeat")
        _need(all(isinstance(t, LiftoutTemplate) for _, t in self.templates), "templates")
        _need(self.template == "" or self.template in names,
              f"liftout.template {self.template!r} is none of the templates {names}")  # fmt: skip

    def templates_dict(self) -> dict[str, LiftoutTemplate]:
        return dict(self.templates)

    def selected(self) -> LiftoutTemplate | None:
        """The template drawn, or None (the spec's own carrier)."""
        return self.templates_dict()[self.template] if self.template else None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> LiftoutSpec:
        """From ``template``, ``templates`` (a mapping) and dotted keys ``templates.<name>``
        and ``templates.<name>.<field...>`` (module docstring; applied in sorted order, a
        ``None`` template removing it). Every key is checked; only the template named is
        built, once, with all its keys applied."""
        d = dict(d or {})
        template = _plain_number(d.pop("template", "")) or ""
        _need(isinstance(template, str), "liftout.template must be a string")
        whole: dict[str, Any] = {}
        base = d.pop("templates", None)
        if isinstance(base, (tuple, list)):
            base = dict(base)
        for name, t in (base or {}).items():
            whole[str(name)] = t
        patches: dict[str, list[tuple[str, Any]]] = {}
        for k in sorted(d):
            problem = key_problem(k)
            _need(problem is None, f"liftout key {k!r}: {problem}")
            _, _, rest = k.partition(".")
            name, _, fld = rest.partition(".")
            if not fld:
                whole[name] = d[k]  # None removes it
                patches.pop(name, None)  # a whole template replaces earlier patches
            else:
                _need(name in whole and whole[name] is not None,
                      f"liftout key {k!r}: no template {name!r} to patch (set "
                      f"'templates.{name}' first)")  # fmt: skip
                patches.setdefault(name, []).append((fld, d[k]))
        names = sorted(n for n, t in whole.items() if t is not None)
        _need(template == "" or template in names,
              f"liftout.template {template!r} is none of the templates {names}")  # fmt: skip
        if not template:
            return cls()
        t = whole[template]
        if isinstance(t, LiftoutTemplate) and not patches.get(template):
            return cls(template=template, templates=((template, t),))
        td = t.to_dict() if isinstance(t, LiftoutTemplate) else dict(t)
        for fld, v in patches.get(template, []):
            _patch(td, fld, v)
        return cls(template=template, templates=((template, LiftoutTemplate.from_dict(td)),))

    def to_dict(self) -> dict[str, Any]:
        return {"template": self.template,
                "templates": {n: t.to_dict() for n, t in self.templates}}  # fmt: skip


def key_problem(key: str) -> str | None:
    """Why ``key`` (after ``liftout.``) addresses nothing in a LiftoutSpec, or None."""
    key = str(key)
    if key in ("template", "templates"):
        return None
    head, _, rest = key.partition(".")
    if head != "templates" or not rest:
        return (f"unknown LiftoutSpec key {key!r} (template, templates, "
                "templates.<name>[.<field>[.<i>]], templates.<name>.marks.<i>.<field>)")
    name, _, fld = rest.partition(".")
    if not _name_ok(name):
        return f"bad template name {name!r}"
    return _field_problem(fld) if fld else None


def merge_keys(d: Mapping[str, Any] | None) -> dict[str, Any]:
    """A spec mapping whose ``liftout`` part (a mapping or a LiftoutSpec, then the
    ``liftout.<key>`` keys in sorted order) is made one LiftoutSpec."""
    d = dict(d or {})
    dotted = sorted(str(k) for k in d if str(k).startswith("liftout."))
    if "liftout" not in d and not dotted:
        return d
    base = d.pop("liftout", None)
    if isinstance(base, LiftoutSpec):
        base = {"template": base.template, "templates": dict(base.templates)}
    merged: dict[str, Any] = dict(base or {})
    for k in dotted:
        merged[k[len("liftout."):]] = d.pop(k)
    d["liftout"] = LiftoutSpec.from_dict(merged)
    return d


def template_of(spec: Any) -> str:
    """The template a half-grid spec (a FibHalfGridSpec, a mapping or None) names ("")."""
    if spec is None:
        return ""
    lift = getattr(spec, "liftout", None)
    if isinstance(lift, LiftoutSpec):
        return lift.template
    if isinstance(spec, Mapping):
        if "liftout.template" in spec:
            return str(spec["liftout.template"] or "")
        base = spec.get("liftout")
        if isinstance(base, LiftoutSpec):
            return base.template
        if isinstance(base, Mapping):
            return str(base.get("template", "") or "")
    return ""


def mass_ratio_to_cu(phase: str) -> float:
    """Copper's mass per nm of thickness over ``phase``'s (both per unit area): how much
    thicker the phase is at copper's mass thickness."""
    from ..materials import ATOMIC_WEIGHT

    def mass(key: str) -> float:
        return sum(n * ATOMIC_WEIGHT[z] for z, n in PHASES[key].composition)

    return mass("Cu") / mass(phase)


__all__ = [
    "CARRIER_PHASES",
    "MARK_KINDS",
    "MARK_ROLES",
    "MOUNTS",
    "POST_SHAPES",
    "LiftoutSpec",
    "LiftoutTemplate",
    "Mark",
    "key_problem",
    "mass_ratio_to_cu",
    "merge_keys",
    "template_of",
]
