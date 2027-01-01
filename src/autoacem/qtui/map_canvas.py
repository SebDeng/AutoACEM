"""A sparse world-anchored survey map: frames kept as tiles at their stage rects.

The survey navigates a millimetre-scale carrier with ~22 µm frames, so the
operator's picture of a run is the composite growing as sparse frames land.
The empty space between sparse frames must never cost pixels. One dense array
over a 2 mm survey takes hundreds of megabytes, and a cap on its growth would
drop frames from the map without saying so. So the model keeps only the tiles:
the console draws them as individually-placed image items (the Search Lab's own
pattern), a dense array exists only on demand through :meth:`MapCanvas.render`
(downsampled to a budget, never refused), and the archived form is an SVG that
embeds each frame as a PNG at its stage rect: world-scaled, browser-viewable,
and a few megabytes.

Pure numpy and Qt-free on purpose: the console owns display; this owns
geometry. Row order follows +y, matching the adapters' frame orientation.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

import numpy as np

from ..png import encode_png_gray8

_UM = 1e-6
# The SVG canvas: a dark blue no grayscale tile can produce, so "dark data"
# and "no data" never merge; footprints are a recessive desaturated slate.
_CANVAS_FILL = "#141d33"
_FOOTPRINT_STROKE = "#7896be"


def _resample_nearest(data: np.ndarray, out_rows: int, out_cols: int) -> np.ndarray:
    rows = (np.arange(out_rows) * data.shape[0] / out_rows).astype(int)
    cols = (np.arange(out_cols) * data.shape[1] / out_cols).astype(int)
    return data[rows][:, cols]


@dataclass(frozen=True)
class MapTile:
    """One frame at its stage rect (``x_m``/``y_m`` is the frame centre)."""

    data: np.ndarray
    x_m: float
    y_m: float
    fov_m: float

    @property
    def height_m(self) -> float:
        """World height; rows follow +y, so a non-square frame is taller."""
        return self.fov_m * self.data.shape[0] / self.data.shape[1]

    @property
    def rect_m(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) world extent of this tile."""
        half_h = self.height_m / 2.0
        return (
            self.x_m - self.fov_m / 2.0,
            self.y_m - half_h,
            self.x_m + self.fov_m / 2.0,
            self.y_m + half_h,
        )


class MapCanvas:
    """Accumulates frames as world-anchored tiles; never allocates the world."""

    def __init__(self) -> None:
        self._tiles: list[MapTile] = []
        self._lo: float | None = None
        self._hi: float | None = None

    @property
    def frames(self) -> int:
        return len(self._tiles)

    @property
    def tiles(self) -> tuple[MapTile, ...]:
        return tuple(self._tiles)

    @property
    def scale_m(self) -> float | None:
        """Meters per pixel of the first frame; None until one lands."""
        if not self._tiles:
            return None
        first = self._tiles[0]
        return first.fov_m / first.data.shape[1]

    @property
    def bounds_m(self) -> tuple[float, float, float, float] | None:
        """(x0, y0, x1, y1) world extent covering every tile; None if empty."""
        if not self._tiles:
            return None
        rects = np.array([tile.rect_m for tile in self._tiles])
        return (
            float(rects[:, 0].min()),
            float(rects[:, 1].min()),
            float(rects[:, 2].max()),
            float(rects[:, 3].max()),
        )

    @property
    def levels(self) -> tuple[float, float] | None:
        """Global display range (running 1st/99th percentiles over all tiles)."""
        if self._lo is None or self._hi is None:
            return None
        return (self._lo, self._hi)

    def place(self, data: np.ndarray, x_m: float, y_m: float, fov_m: float) -> MapTile | None:
        """Keep one frame at its stage rect; returns the tile, or None for
        degenerate input. Never refuses for distance — the map is sparse."""
        data = np.asarray(data)
        if data.ndim != 2 or data.size == 0 or fov_m <= 0:
            return None
        tile = MapTile(data=data.copy(), x_m=float(x_m), y_m=float(y_m), fov_m=float(fov_m))
        self._tiles.append(tile)
        lo, hi = (float(v) for v in np.percentile(data, (1.0, 99.0)))
        self._lo = lo if self._lo is None else min(self._lo, lo)
        self._hi = hi if self._hi is None else max(self._hi, hi)
        return tile

    def render(self, max_px: int = 16_000_000) -> tuple[np.ndarray, float, float, float] | None:
        """Compose a dense image on demand: (canvas, x0_m, y0_m, scale_m).

        Native scale is the first frame's; a map too large for ``max_px``
        renders coarser rather than losing frames. Overlaps overwrite in
        acquisition order: newest data wins. None if no tile has landed.
        """
        bounds = self.bounds_m
        scale = self.scale_m
        if bounds is None or scale is None:
            return None
        x0, y0, x1, y1 = bounds
        span_x, span_y = x1 - x0, y1 - y0
        if span_x * span_y > max_px * scale * scale:
            scale = float(np.sqrt(span_x * span_y / max_px))
        rows = max(1, int(np.ceil(span_y / scale)))
        cols = max(1, int(np.ceil(span_x / scale)))
        while rows * cols > max_px:
            scale *= 1.01
            rows = max(1, int(np.ceil(span_y / scale)))
            cols = max(1, int(np.ceil(span_x / scale)))
        canvas = np.zeros((rows, cols), dtype=np.float64)
        for tile in self._tiles:
            out_rows = max(1, round(tile.height_m / scale))
            out_cols = max(1, round(tile.fov_m / scale))
            data = tile.data.astype(np.float64, copy=False)
            if (out_rows, out_cols) != data.shape:
                data = _resample_nearest(data, out_rows, out_cols)
            tx0, ty0, _tx1, _ty1 = tile.rect_m
            row0 = round((ty0 - y0) / scale)
            col0 = round((tx0 - x0) / scale)
            rs, cs = max(0, row0), max(0, col0)
            re, ce = min(rows, row0 + out_rows), min(cols, col0 + out_cols)
            if re <= rs or ce <= cs:
                continue
            canvas[rs:re, cs:ce] = data[rs - row0 : re - row0, cs - col0 : ce - col0]
        return canvas, x0, y0, scale

    def to_svg(self) -> bytes:
        """Render the map as a world-scaled SVG: one embedded PNG per tile.

        One SVG user unit is one micrometre of stage travel; document order
        is acquisition order, so the SVG painter resolves overlaps exactly
        as the live view does (newest wins). Every tile is normalized
        against the map's global levels — brightness is comparable across
        the whole map — and carries its stage readback as data attributes,
        so the render stays an honest, inspectable record. The archival
        truth remains the frame series; this is the picture.

        Legibility of "no data": a DF-S metal tile is nearly black (vacuum
        is the bright phase on that detector), so the canvas is a dark
        *blue* no grayscale tile can produce, and every
        frame footprint gets a hairline outline drawn above all tiles
        (``non-scaling-stroke`` keeps it one screen pixel at any zoom) —
        dark data, empty world, and overwritten frames all stay tellable.
        """
        bounds = self.bounds_m
        levels = self.levels
        if bounds is None or levels is None:
            raise ValueError("cannot render an empty map")
        x0, y0, x1, y1 = (v / _UM for v in bounds)
        lo, hi = levels
        parts = [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" '
                f'viewBox="{x0:.3f} {y0:.3f} {x1 - x0:.3f} {y1 - y0:.3f}" '
                f'data-frames="{len(self._tiles)}" '
                f'data-levels="{lo:.6g} {hi:.6g}" '
                'data-units="um">'
            ),
            f"<title>survey map — {len(self._tiles)} frames</title>",
            (
                f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{x1 - x0:.3f}" '
                f'height="{y1 - y0:.3f}" fill="{_CANVAS_FILL}"/>'
            ),
        ]
        outlines: list[str] = []
        for tile in self._tiles:
            if hi > lo:
                normalized = np.clip((tile.data.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0)
                gray = (normalized * 255.0 + 0.5).astype(np.uint8)
            else:
                gray = np.full(tile.data.shape, 128, dtype=np.uint8)
            payload = base64.b64encode(encode_png_gray8(gray)).decode("ascii")
            tx0, ty0, _tx1, _ty1 = tile.rect_m
            parts.append(
                f'<image x="{tx0 / _UM:.3f}" y="{ty0 / _UM:.3f}" '
                f'width="{tile.fov_m / _UM:.3f}" height="{tile.height_m / _UM:.3f}" '
                f'data-stage-x-um="{tile.x_m / _UM:.3f}" '
                f'data-stage-y-um="{tile.y_m / _UM:.3f}" '
                'preserveAspectRatio="none" image-rendering="pixelated" '
                f"href={quoteattr('data:image/png;base64,' + payload)}/>"
            )
            outlines.append(
                f'<rect x="{tx0 / _UM:.3f}" y="{ty0 / _UM:.3f}" '
                f'width="{tile.fov_m / _UM:.3f}" height="{tile.height_m / _UM:.3f}" '
                f'fill="none" stroke="{_FOOTPRINT_STROKE}" stroke-opacity="0.5" '
                'vector-effect="non-scaling-stroke"/>'
            )
        parts.extend(outlines)
        parts.append("</svg>")
        return "".join(parts).encode("utf-8")


__all__ = ["MapCanvas", "MapTile"]
