"""The survey map: sparse world tiles, on-demand rendering, SVG export.

The map model keeps every frame as a tile at its stage rect and never
materializes a dense canvas on its own: a run that sweeps ~2 mm along the
carrier would hit a dense canvas's growth cap and silently lose both band
ends from the operator's map.
"""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET

import numpy as np

from autoacem.qtui.map_canvas import MapCanvas

_FOV = 22.4e-6  # the largest STEM field at 300 kV
_PX = 32

_SVG_NS = "{http://www.w3.org/2000/svg}"


def _frame(value: float) -> np.ndarray:
    return np.full((_PX, _PX), value, dtype=np.float64)


def test_first_frame_defines_scale_and_bounds() -> None:
    survey_map = MapCanvas()
    tile = survey_map.place(_frame(7.0), 0.0, 0.0, _FOV)
    assert tile is not None
    assert survey_map.frames == 1
    assert survey_map.scale_m == _FOV / _PX
    x0, y0, x1, y1 = survey_map.bounds_m
    assert np.isclose(x0, -_FOV / 2) and np.isclose(x1, _FOV / 2)
    assert np.isclose(y0, -_FOV / 2) and np.isclose(y1, _FOV / 2)


def test_frames_a_meter_apart_are_both_kept() -> None:
    """No growth cap: distance must never cost a frame."""
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    tile = survey_map.place(_frame(2.0), 1.0, 1.0, _FOV)  # a meter away
    assert tile is not None
    assert survey_map.frames == 2
    x0, y0, x1, y1 = survey_map.bounds_m
    assert x1 - x0 > 0.9 and y1 - y0 > 0.9


def test_the_real_band_sweep_keeps_all_57_frames() -> None:
    """A ±1 mm band in 256 px frames: a dense canvas refuses the frames past its
    growth cap, and the band ends vanish from the operator's map."""
    survey_map = MapCanvas()
    ys = np.linspace(-988e-6, 961e-6, 57)
    for k, y in enumerate(ys):
        frame = np.full((256, 256), float(k), dtype=np.float64)
        survey_map.place(frame, float(y) * 0.16, float(y), _FOV)
    assert survey_map.frames == 57


def test_levels_track_the_global_intensity_range() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(9.0), _FOV, 0.0, _FOV)
    lo, hi = survey_map.levels
    assert lo <= 1.0
    assert hi >= 9.0


def test_render_pastes_adjacent_frames_side_by_side() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(2.0), _FOV, 0.0, _FOV)  # one FOV east
    canvas, x0_m, y0_m, scale = survey_map.render()
    assert canvas.shape == (_PX, 2 * _PX)
    assert scale == _FOV / _PX
    assert np.isclose(x0_m, -_FOV / 2) and np.isclose(y0_m, -_FOV / 2)
    assert float(canvas[:, :_PX].mean()) == 1.0
    assert float(canvas[:, _PX:].mean()) == 2.0


def test_render_overlap_overwrites_with_the_newest_data() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(9.0), _FOV / 2, 0.0, _FOV)
    canvas, *_ = survey_map.render()
    assert float(canvas[0, _PX - 1]) == 9.0
    assert float(canvas[0, 0]) == 1.0


def test_render_resamples_a_smaller_fov_frame_onto_the_map_scale() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    # Same pixel count, half the FOV: covers the central quarter.
    survey_map.place(_frame(5.0), 0.0, 0.0, _FOV / 2)
    canvas, *_ = survey_map.render()
    assert canvas.shape == (_PX, _PX)
    assert float(canvas[_PX // 2, _PX // 2]) == 5.0
    assert float(canvas[0, 0]) == 1.0


def test_render_downsamples_to_the_pixel_budget_instead_of_refusing() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(9.0), 2e-3, 0.0, _FOV)  # 2 mm east
    canvas, _x0, _y0, scale = survey_map.render(max_px=10_000)
    assert canvas.size <= 10_000
    assert scale > _FOV / _PX  # coarser than native, not truncated
    values = set(np.unique(canvas))
    assert 1.0 in values and 9.0 in values  # both frames made it onto the map


def test_render_of_an_empty_map_is_refused_gently() -> None:
    survey_map = MapCanvas()
    assert survey_map.render() is None
    assert survey_map.bounds_m is None
    assert survey_map.scale_m is None
    assert survey_map.levels is None


def test_svg_places_every_tile_at_its_stage_rect_in_order() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(2.0), _FOV, 0.0, _FOV)
    survey_map.place(_frame(3.0), _FOV / 2, 0.0, _FOV)  # overlaps both, on top
    root = ET.fromstring(survey_map.to_svg())
    images = root.findall(f".//{_SVG_NS}image")
    assert len(images) == 3
    # World coordinates in um, one SVG user unit per um.
    first = images[0]
    assert np.isclose(float(first.get("x")), -11.2)
    assert np.isclose(float(first.get("y")), -11.2)
    assert np.isclose(float(first.get("width")), 22.4)
    assert np.isclose(float(first.get("height")), 22.4)
    # Painter's order is acquisition order: the last-placed tile wins overlaps.
    assert np.isclose(float(images[-1].get("x")), 0.0)  # centred at +FOV/2
    # The viewBox covers the world bounds of all three tiles.
    x0, y0, w, h = (float(v) for v in root.get("viewBox").split())
    assert x0 <= -11.2 and y0 <= -11.2
    assert x0 + w >= 22.4 + 11.2 and y0 + h >= 11.2


def test_svg_tiles_embed_png_payloads() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    root = ET.fromstring(survey_map.to_svg())
    (image,) = root.findall(f".//{_SVG_NS}image")
    href = image.get("href")
    assert href.startswith("data:image/png;base64,")
    payload = base64.b64decode(href.split(",", 1)[1])
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")


def test_svg_background_is_a_hue_no_grayscale_data_can_produce() -> None:
    """DF-S metal tiles are nearly black (the escaped BF disc makes vacuum
    bright and metal dark); on a pure black background they vanish. The canvas
    must be tinted so 'dark data' and 'no data' differ."""
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    root = ET.fromstring(survey_map.to_svg())
    background = root.find(f"{_SVG_NS}rect")
    fill = background.get("fill")
    assert fill.startswith("#") and len(fill) == 7
    channels = {fill[1:3], fill[3:5], fill[5:7]}
    assert len(channels) > 1, "background must carry chroma, not a gray"


def test_svg_outlines_every_tile_footprint_above_the_tiles() -> None:
    """A hairline footprint per frame, drawn after all tiles: even a frame
    fully overwritten by a newer one stays visible as 'a frame was here'."""
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 0.0, 0.0, _FOV)
    survey_map.place(_frame(2.0), 0.0, 0.0, _FOV)  # fully covers the first
    root = ET.fromstring(survey_map.to_svg())
    children = list(root)
    outlines = [
        el
        for el in children
        if el.tag == f"{_SVG_NS}rect" and el.get("fill") == "none"
    ]
    assert len(outlines) == 2
    for outline in outlines:
        assert outline.get("vector-effect") == "non-scaling-stroke"
        assert np.isclose(float(outline.get("width")), 22.4)
    last_image_at = max(i for i, el in enumerate(children) if el.tag == f"{_SVG_NS}image")
    first_outline_at = children.index(outlines[0])
    assert first_outline_at > last_image_at


def test_svg_records_the_map_provenance() -> None:
    survey_map = MapCanvas()
    survey_map.place(_frame(1.0), 3e-6, -2e-6, _FOV)
    root = ET.fromstring(survey_map.to_svg())
    assert root.get("data-frames") == "1"
    (image,) = root.findall(f".//{_SVG_NS}image")
    assert np.isclose(float(image.get("data-stage-x-um")), 3.0)
    assert np.isclose(float(image.get("data-stage-y-um")), -2.0)
