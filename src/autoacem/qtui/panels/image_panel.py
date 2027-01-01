"""Micrograph viewport — pyqtgraph image display with scale bar and selection.

The viewport surround follows the theme: white in light, dark in dark. The
scale bar sits on the micrograph, not on the surround, so it is always
white. Selection is shown as a 2px border in
``palette.active`` — the one teal accent reserved for the selected panel.

Multi-frame keys (focal/tilt series, atlas tiles) are viewed one frame at a
time through a compact navigator row (prev/slider/next, Left/Right arrows);
the scale bar, levels, and caption suffix follow the shown frame's metadata.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QBrush, QKeyEvent, QMouseEvent, QPen
from PySide6.QtWidgets import (
    QGraphicsItem,
    QHBoxLayout,
    QLabel,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...engineering import Shape
from ...instrument.types import Frame, FrameMetadata
from ...plans.patterns import FrameGeometry
from ...terminal.views import Rendered
from ...terminal.views import render as render_view
from ..engineering_geometry import (
    Cancel,
    Click,
    DeleteSelected,
    Drag,
    Finish,
    RotateDrag,
    Undo,
    VertexDrag,
    arrow_markers,
    fraction_to_pixel,
    hit_test,
    outline_pixels,
    pixel_markers,
    pixel_to_fraction,
    rotation_from_handle,
    rotation_handle,
)
from ..forms import format_si
from ..theme import palette

COLORMAPS: tuple[str, ...] = ("gray", "viridis", "magma", "plasma", "cividis")

#: Toolpath stops drawn at once. The walk is subsampled evenly down to
#: this many dots — a hundred thousand markers is a solid block that
#: costs seconds to build and says nothing the ramp does not.
_TOOLPATH_CAP = 5000
#: The ramp the walk is coloured by: dark at the first stop, bright at the
#: last, so the order is readable without playing the animation.
_TOOLPATH_RAMP = "viridis"
_TOOLPATH_ALPHA = 180


def _make_lut(name: str) -> np.ndarray:
    """Lookup table for one of the supported colormap names."""
    try:
        cmap = pg.colormap.get(name)
    except (ImportError, KeyError, ValueError, FileNotFoundError):
        # "gray" has no local pyqtgraph file when matplotlib is absent;
        # a linear ramp is the exact equivalent.
        cmap = pg.ColorMap(pos=(0.0, 1.0), color=((0, 0, 0, 255), (255, 255, 255, 255)))
    return cmap.getLookupTable(nPts=256)


def _nice_125(target: float) -> float:
    """Largest 1-2-5 series value that is <= target (0 if target is unusable)."""
    if target <= 0 or not math.isfinite(target):
        return 0.0
    base = 10.0 ** math.floor(math.log10(target))
    for mult in (5.0, 2.0, 1.0):
        if mult * base <= target:
            return mult * base
    return base


def _format_length(meters: float) -> str:
    """Scale-bar label like ``500 nm`` or ``2 µm``."""
    if meters >= 1e-3:
        return f"{meters * 1e3:g} mm"
    if meters >= 1e-6:
        return f"{meters * 1e6:g} µm"
    if meters >= 1e-9:
        return f"{meters * 1e9:g} nm"
    return f"{meters * 1e12:g} pm"


def _descriptor_mode(frames: Sequence[Frame]) -> str:
    """What varies across the series: ``defocus`` | ``alpha`` | ``index``."""
    if len(frames) < 2 or any(frame.metadata is None for frame in frames):
        return "index"
    if len({frame.metadata.defocus_m for frame in frames}) > 1:
        return "defocus"
    if len({frame.metadata.stage.alpha for frame in frames}) > 1:
        return "alpha"
    return "index"


class ImagePanel(QWidget):
    """One micrograph key: pyqtgraph viewport, caption, frame navigator."""

    selected_clicked = Signal()
    frame_changed = Signal(int, object)  # (index, FrameMetadata | None) of the shown frame
    #: A drawing gesture on the shown frame, in frame fractions (see
    #: engineering_geometry). Emitted only while a tool is armed or an
    #: editable overlay is shown; the controller decides what it means.
    overlay_gesture = Signal(object)

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imagePanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # Left/Right step frames

        self._dark = False
        self._selected = False
        self._frames: list[Frame] = []
        self._index = 0
        self._descriptor = "index"
        self._base_caption = ""
        self._data: np.ndarray | None = None
        self._metadata: FrameMetadata | None = None
        self._colormap = "gray"
        self._autoscale = True
        self._levels: tuple[float, float] | None = None
        self._lut = _make_lut(self._colormap)
        self._scalebar_items: list[pg.GraphicsObject] = []
        self._world_items: list[pg.ImageItem] = []

        self._title_label = QLabel(title)
        self._title_label.setObjectName("dimLabel")
        self._title_label.setVisible(bool(title))

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setMinimumSize(120, 120)
        self._view = self._glw.addViewBox(lockAspect=True, invertY=True)
        self._image_item = pg.ImageItem(axisOrder="row-major")
        self._image_item.setLookupTable(self._lut)
        self._view.addItem(self._image_item)
        # Saved-position marker: a crosshair in image pixel coordinates,
        # placed by mark_stage_point and hidden whenever the frame changes.
        self._stage_marker = pg.ScatterPlotItem(
            symbol="+", size=18, pen=pg.mkPen("#ffd60a", width=2), brush=None
        )
        self._stage_marker.setZValue(10.0)
        self._stage_marker.setVisible(False)
        self._view.addItem(self._stage_marker)
        # Atomic-engineering overlay (DESIGN §3.12): the record's shapes on
        # THIS frame. Ink sits on the micrograph like the scale bar, so it
        # does not follow the theme; a hot colour no detector produces.
        self._tool: str | None = None
        self._overlay: tuple[Shape, ...] = ()
        self._overlay_style = "editable"
        self._overlay_selected: str | None = None
        self._overlay_fov_m: float | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._vertex_drag: tuple[str, int] | None = None
        #: The selected region's rotation grip, as drawn:
        #: ``(shape_id, grip u, grip v, box centre u, box centre v)``.
        self._rotate_handle: tuple[str, float, float, float, float] | None = None
        #: A rotation in flight: the shape, and the centre it turns about.
        self._rotate_drag: tuple[str, float, float] | None = None
        self._overlay_vertices = pg.ScatterPlotItem(symbol="o", size=9)
        self._overlay_vertices.setZValue(11.0)
        self._overlay_vertices.setVisible(False)
        self._view.addItem(self._overlay_vertices, ignoreBounds=True)
        self._overlay_lines: list[pg.PlotDataItem] = []
        #: Everything else an overlay draws — arrowheads, pixel grids, count
        #: labels, the rotation grip — cleared and rebuilt with the outlines.
        self._overlay_extras: list[QGraphicsItem] = []
        # Toolpath layer: the compiled programme's walk, and the
        # marker the preview animation moves along it. Its own layer, drawn
        # from the controller's programme rather than from the shapes, so a
        # thirty-hertz marker never repaints the overlay.
        self._toolpath_source: object = None
        self._toolpath_points: tuple[tuple[float, float], ...] = ()
        self._toolpath_marker_index: int | None = None
        self._toolpath = pg.ScatterPlotItem(symbol="o", size=4, pxMode=True, pen=None)
        self._toolpath.setZValue(10.2)
        self._toolpath.setVisible(False)
        self._view.addItem(self._toolpath, ignoreBounds=True)
        self._toolpath_marker = pg.ScatterPlotItem(
            symbol="o",
            size=12,
            pxMode=True,
            pen=pg.mkPen("#ff3d7f", width=2),
            brush=pg.mkBrush(255, 61, 127, 200),
        )
        self._toolpath_marker.setZValue(12.5)
        self._toolpath_marker.setVisible(False)
        self._view.addItem(self._toolpath_marker, ignoreBounds=True)
        self._glw.viewport().installEventFilter(self)

        self._caption_label = QLabel("")
        self._caption_label.setObjectName("dimLabel")
        self._caption_label.setVisible(False)

        # -- frame navigator (multi-frame keys only) --------------------------
        self._nav = QWidget()
        self._nav.setObjectName("frameNav")
        nav_layout = QHBoxLayout(self._nav)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(4)
        self._prev_button = QToolButton()
        self._prev_button.setText("◀")
        self._prev_button.setAutoRepeat(True)
        self._prev_button.clicked.connect(lambda: self._show_index(self._index - 1))
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # panel owns the arrow keys
        self._slider.valueChanged.connect(self._show_index)
        self._next_button = QToolButton()
        self._next_button.setText("▶")
        self._next_button.setAutoRepeat(True)
        self._next_button.clicked.connect(lambda: self._show_index(self._index + 1))
        self._pos_label = QLabel("")
        self._pos_label.setObjectName("dimLabel")
        nav_layout.addWidget(self._prev_button)
        nav_layout.addWidget(self._slider, 1)
        nav_layout.addWidget(self._next_button)
        nav_layout.addWidget(self._pos_label)
        self._nav.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        layout.addWidget(self._title_label)
        layout.addWidget(self._glw, 1)
        layout.addWidget(self._caption_label)
        layout.addWidget(self._nav)

        self._update_border()
        self._style_nav()

    # ------------------------------------------------------------------ data

    def set_frames(self, frames: Sequence[Frame], index: int = 0) -> None:
        """Display a frame series; the navigator pages through it."""
        if not frames:
            raise ValueError("set_frames needs at least one frame")
        self._frames = list(frames)
        self._descriptor = _descriptor_mode(self._frames)
        self._show_index(index)

    def set_frame(self, data: np.ndarray, metadata: FrameMetadata | None = None) -> None:
        """Display a single frame; keeps the current colormap and level policy."""
        self.set_frames([Frame(data=np.asarray(data), metadata=metadata)])  # type: ignore[arg-type]

    def _show_index(self, index: int) -> None:
        """Show frame ``index``: image, levels, scale bar, caption, navigator."""
        if not self._frames:
            return
        index = max(0, min(int(index), len(self._frames) - 1))
        self._index = index
        frame = self._frames[index]
        data = np.asarray(frame.data)
        shape_changed = self._data is None or self._data.shape != data.shape
        self._data = data
        self._metadata = frame.metadata
        self._stage_marker.setVisible(False)  # the mapping died with the old frame
        self._drop_gesture()  # a press on the old frame can have no release on this one
        # The overlay belongs to the frame it was supplied for: clear it, and
        # let the controller re-supply one for the new frame on frame_changed.
        if self._overlay:
            self._overlay = ()
            self._overlay_selected = None
            self._draw_overlay()
        self.set_toolpath(None)  # the walk was drawn in the old frame's pixels
        self._image_item.setImage(data, autoLevels=False)
        self._apply_levels()
        self._update_scale_bar()
        if shape_changed:
            self._view.autoRange(padding=0.0)
        self._sync_nav()
        self._update_caption()
        self.frame_changed.emit(index, frame.metadata)

    def show_world_tile(
        self,
        data: np.ndarray,
        x_m: float,
        y_m: float,
        fov_m: float,
        levels: tuple[float, float] | None = None,
    ) -> None:
        """World mode: add one frame at its stage rect; tiles accumulate.

        The survey map's display — each completed frame becomes its own
        placed image item in stage coordinates, so the empty world between
        sparse frames never costs pixels (a dense canvas would need a growth
        cap, and a cap drops frames). ``levels`` is the map's global display
        range; it is re-applied to every tile so brightness stays comparable
        across the whole map.
        """
        data = np.asarray(data)
        item = pg.ImageItem(data, axisOrder="row-major")
        item.setLookupTable(self._lut)
        height_m = fov_m * data.shape[0] / data.shape[1]
        item.setRect(x_m - fov_m / 2.0, y_m - height_m / 2.0, fov_m, height_m)
        self._view.addItem(item)
        self._world_items.append(item)
        if levels is not None:
            for tile in self._world_items:
                tile.setLevels(levels)
        self._view.autoRange(padding=0.02)

    @property
    def world_tile_count(self) -> int:
        """How many world tiles are on display (0 outside world mode)."""
        return len(self._world_items)

    def mark_stage_point(self, x_m: float, y_m: float) -> bool:
        """Mark a stage point on the shown frame, if the frame contains it.

        The mapping uses the frame's own metadata (stage centre and field of
        view), so it is honest per frame: a point outside the field is
        reported as not shown, never drawn at a clamped pixel.
        """
        metadata = self._metadata
        data = self._data
        if (
            metadata is None
            or data is None
            or metadata.stage is None
            or metadata.stage.x is None
            or metadata.stage.y is None
            or not metadata.field_of_view_m
        ):
            self._stage_marker.setVisible(False)
            return False
        fov = float(metadata.field_of_view_m)
        dx = x_m - float(metadata.stage.x)
        dy = y_m - float(metadata.stage.y)
        if abs(dx) > fov / 2.0 or abs(dy) > fov / 2.0:
            self._stage_marker.setVisible(False)
            return False
        rows, cols = data.shape[:2]
        column = (dx / fov + 0.5) * max(cols - 1, 1)
        row = (dy / fov + 0.5) * max(rows - 1, 1)
        self._stage_marker.setData([column], [row])
        self._stage_marker.setVisible(True)
        return True

    def show_live(self, data: np.ndarray, info: dict) -> None:
        """Cheap live-scan painter: image data, levels, and a progress caption.

        Called per partial frame while a scan is in flight — it updates the
        ImageItem (reusing the current colormap; autoscale per partial is
        fine) and paints ``scanning… N%`` directly on the caption label,
        touching neither the frames list/navigator nor the metadata. The
        completed run then repaints through the normal set_frames path.
        """
        data = np.asarray(data)
        shape_changed = self._data is None or self._data.shape != data.shape
        self._data = data
        self._image_item.setImage(data, autoLevels=False)
        self._apply_levels()
        if shape_changed:
            self._view.autoRange(padding=0.0)
        fraction = float(info.get("fraction", 0.0))
        self._caption_label.setText(f"scanning… {int(fraction * 100)}%")
        self._caption_label.setVisible(True)

    def _sync_nav(self) -> None:
        count = len(self._frames)
        multi = count > 1
        self._nav.setVisible(multi)
        if not multi:
            return
        self._slider.blockSignals(True)
        self._slider.setRange(0, count - 1)
        self._slider.setValue(self._index)
        self._slider.blockSignals(False)
        self._prev_button.setEnabled(self._index > 0)
        self._next_button.setEnabled(self._index < count - 1)
        self._pos_label.setText(f"{self._index + 1}/{count}")

    # ------------------------------------------------------------ read access

    @property
    def colormap_name(self) -> str:
        """Name of the colormap currently applied (one of ``COLORMAPS``)."""
        return self._colormap

    @property
    def autoscale(self) -> bool:
        """Whether levels follow the 1–99 percentile of the shown frame."""
        return self._autoscale

    @property
    def current_index(self) -> int:
        """Index of the frame currently shown (0 when empty)."""
        return self._index

    @property
    def current_metadata(self) -> FrameMetadata | None:
        """Metadata of the frame currently shown, if any."""
        return self._metadata

    @property
    def current_frame(self) -> Frame | None:
        """The frame currently shown, data and metadata together (None when empty)."""
        return self._frames[self._index] if self._frames else None

    @property
    def frame_count(self) -> int:
        """Number of frames in the shown series (0 when empty)."""
        return len(self._frames)

    def rendered_view(self) -> Rendered | None:
        """The shown image as the operator sees it, at the frame's own pixels.

        The levels on screen (the 1–99 percentile under autoscale, else the
        set ones) and the colormap's table, applied to the data rather than
        grabbed off the widget, so the picture keeps every pixel of the frame
        (binned only past ``views.MAX_PX``). ``None`` when nothing 2-D is shown.
        What "Send to Claude" hands over (DESIGN §3.26).
        """
        if self._data is None or np.asarray(self._data).ndim != 2:
            return None
        levels = None if self._autoscale or self._levels is None else self._levels
        lut = None if self._colormap == "gray" else self._lut
        return render_view(self._data, levels=levels, lut=lut)

    # --------------------------------------------------------------- caption

    def set_caption(self, text: str) -> None:
        self._base_caption = text
        self._update_caption()

    def _frame_suffix(self) -> str:
        """Descriptor of the shown frame: what distinguishes it in the series."""
        count = len(self._frames)
        if count <= 1:
            return ""
        md = self._frames[self._index].metadata
        if self._descriptor == "defocus" and md is not None:
            return f"defocus {format_si('defocus_m', md.defocus_m)}"
        if self._descriptor == "alpha" and md is not None and md.stage.alpha is not None:
            return f"α {math.degrees(md.stage.alpha):.1f}°"
        return f"frame {self._index + 1}/{count}"

    def _update_caption(self) -> None:
        suffix = self._frame_suffix()
        if self._base_caption and suffix:
            text = f"{self._base_caption} — {suffix}"
        else:
            text = self._base_caption or suffix
        self._caption_label.setText(text)
        self._caption_label.setVisible(bool(text))

    # --------------------------------------------------------------- display

    def set_display(
        self,
        *,
        colormap: str | None = None,
        autoscale: bool | None = None,
        levels: tuple[float, float] | None = None,
    ) -> None:
        """Adjust colormap and level policy; ``None`` leaves a setting unchanged.

        Explicit ``levels`` switch autoscale off unless ``autoscale=True`` is
        passed in the same call.
        """
        if colormap is not None:
            if colormap not in COLORMAPS:
                raise ValueError(f"unknown colormap {colormap!r}; expected one of {COLORMAPS}")
            self._colormap = colormap
            self._lut = _make_lut(colormap)
            self._image_item.setLookupTable(self._lut)
        if levels is not None:
            self._levels = (float(levels[0]), float(levels[1]))
            if autoscale is None:
                autoscale = False
        if autoscale is not None:
            self._autoscale = bool(autoscale)
        self._apply_levels()

    def _apply_levels(self) -> None:
        if self._data is None:
            return
        if self._autoscale:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frame
                lo, hi = np.nanpercentile(self._data, (1, 99))
            if not (math.isfinite(lo) and math.isfinite(hi)):
                return
            if hi <= lo:
                hi = lo + 1.0
            self._image_item.setLevels((float(lo), float(hi)))
        elif self._levels is not None:
            self._image_item.setLevels(self._levels)

    # ------------------------------------------------------------- scale bar

    def _update_scale_bar(self) -> None:
        for item in self._scalebar_items:
            self._view.removeItem(item)
        self._scalebar_items.clear()
        md = self._metadata
        if self._data is None or md is None or not md.pixel_size_m or md.pixel_size_m <= 0:
            return
        height_px, width_px = self._data.shape[:2]
        bar_m = _nice_125(width_px * md.pixel_size_m / 4.0)
        if bar_m <= 0:
            return
        bar_px = bar_m / md.pixel_size_m
        x0 = 0.04 * width_px
        y0 = 0.95 * height_px  # visual bottom (invertY: larger y is lower)
        # The bar sits ON the micrograph, not on the surround, so its ink must
        # not follow the theme: white with a dark backing reads on any content.
        shadow = pg.PlotDataItem(
            [x0, x0 + bar_px], [y0, y0], pen=pg.mkPen((0, 0, 0, 180), width=6)
        )
        line = pg.PlotDataItem([x0, x0 + bar_px], [y0, y0], pen=pg.mkPen("#ffffff", width=3))
        text = pg.TextItem(
            text=_format_length(bar_m),
            color="#ffffff",
            anchor=(0, 1),
            fill=pg.mkBrush(0, 0, 0, 140),
        )
        text.setPos(x0, y0)
        for z, item in enumerate((shadow, line, text), start=10):
            item.setZValue(z)
            self._view.addItem(item, ignoreBounds=True)
            self._scalebar_items.append(item)

    # ------------------------------------------------- engineering overlay

    _HIT_TOLERANCE_PX = 8.0
    #: Handle radius when the view geometry is unusable (offscreen, or before
    #: the first layout): 0.02 fractions is ~1.3 px on a 64 px frame.
    _FALLBACK_TOLERANCE = 0.02
    _STYLE: ClassVar[dict[str, tuple[QPen, QBrush]]] = {
        "editable": (pg.mkPen("#ff3d7f", width=2), pg.mkBrush(255, 61, 127, 90)),
        "plain": (pg.mkPen("#ff3d7f", width=1), pg.mkBrush(255, 61, 127, 40)),
        "witness": (
            pg.mkPen("#ffd60a", width=1, style=Qt.PenStyle.DashLine),
            pg.mkBrush(0, 0, 0, 0),
        ),
    }

    @property
    def tool(self) -> str | None:
        return self._tool

    @property
    def overlay_shapes(self) -> tuple[Shape, ...]:
        return self._overlay

    def _drop_gesture(self) -> None:
        """Forget a gesture in flight.

        A press whose release never reaches the viewport — a new frame, a
        re-armed tool, an overlay withdrawn, a lost grab — would otherwise
        keep swallowing moves (so the view cannot pan) and finally report a
        drag against a shape nobody is showing any more.
        """
        self._drag_origin = None
        self._vertex_drag = None
        self._rotate_drag = None

    def set_tool(self, kind: str | None) -> None:
        """Arm (or disarm) a drawing gesture mode; the cursor says which."""
        self._tool = kind
        self._drop_gesture()
        self._glw.viewport().setCursor(
            Qt.CursorShape.CrossCursor if kind is not None else Qt.CursorShape.ArrowCursor
        )

    def _overlay_editable(self) -> bool:
        """Whether the shown overlay takes edits — a witness overlay does not."""
        return bool(self._overlay) and self._overlay_style == "editable"

    def set_overlay(
        self,
        shapes: Sequence[Shape] | None,
        style: str = "editable",
        selected: str | None = None,
        *,
        fov_m: float | None = None,
    ) -> None:
        """Draw a record's shapes over the shown frame (``None`` clears).

        A redraw is not the end of a gesture. The controller repaints the
        overlay on every ``VertexDrag`` or ``RotateDrag`` it receives —
        synchronously, inside the emit — so a drag survives its own shape
        being redrawn; it dies only when the new overlay leaves it nothing
        to drag.

        ``fov_m`` is the field of view the shapes were drawn on: a region's
        pitch is a length, so its pixel grid cannot be placed without one.
        The record carries it; failing that the shown frame's own metadata
        does, which is the same number whenever the record was drawn here.
        """
        self._overlay = tuple(shapes or ())
        self._overlay_style = style if style in self._STYLE else "editable"
        self._overlay_selected = selected
        md = self._metadata
        if not fov_m and md is not None and md.field_of_view_m:
            fov_m = float(md.field_of_view_m)
        self._overlay_fov_m = float(fov_m) if fov_m else None
        in_flight = self._vertex_drag or self._rotate_drag
        dragged = in_flight[0] if in_flight is not None else None
        if dragged is not None and not (
            self._overlay_editable() and any(s.shape_id == dragged for s in self._overlay)
        ):
            # The shape under the finger is gone, or is now a witness nobody
            # edits. (A box drag names no shape: it belongs to the armed tool,
            # and ends with the tool, the frame, or its own release.)
            self._drop_gesture()
        self._draw_overlay()

    def _add_overlay_item(self, item: QGraphicsItem, z: float) -> None:
        item.setZValue(z)
        self._view.addItem(item, ignoreBounds=True)
        self._overlay_extras.append(item)

    def _draw_overlay(self) -> None:
        for item in [*self._overlay_lines, *self._overlay_extras]:
            self._view.removeItem(item)
        self._overlay_lines = []
        self._overlay_extras = []
        self._rotate_handle = None
        data = self._data
        if not self._overlay or data is None:
            self._overlay_vertices.setVisible(False)
            return
        rows, cols = data.shape[:2]
        fov_m = self._overlay_fov_m
        pen, brush = self._STYLE[self._overlay_style]
        editable = self._overlay_editable()
        spots = []
        for shape in self._overlay:
            selected = shape.shape_id == self._overlay_selected
            for u, v in shape.vertices:
                x, y = fraction_to_pixel(u, v, cols, rows)
                spots.append(
                    {"pos": (x, y), "size": 12 if selected else 9, "pen": pen, "brush": brush}
                )
            xs, ys = outline_pixels(shape, cols, rows, fov_m)
            if xs:
                line = pg.PlotDataItem(
                    xs,
                    ys,
                    pen=pg.mkPen(
                        pen.color(),
                        width=pen.width() + (1 if selected else 0),
                        style=pen.style(),
                    ),
                )
                line.setZValue(11.0)
                self._view.addItem(line, ignoreBounds=True)
                self._overlay_lines.append(line)
            if shape.kind == "path":
                self._draw_arrows(shape, cols, rows, pen)
            elif shape.kind == "region" and fov_m is not None:
                self._draw_region_pixels(shape, fov_m, cols, rows, pen, xs, ys)
                if selected and editable:
                    self._draw_rotation_handle(shape, cols, rows, fov_m, pen)
        self._overlay_vertices.setData(spots)
        self._overlay_vertices.setVisible(True)

    def _draw_arrows(self, shape: Shape, cols: int, rows: int, pen: QPen) -> None:
        """One arrowhead per segment, pointing the way the beam walks it."""
        for x, y, angle in arrow_markers(shape, cols, rows):
            arrow = pg.ArrowItem(
                angle=angle,
                headLen=9,
                tipAngle=35,
                tailLen=None,
                pen=pg.mkPen(pen.color()),
                brush=pg.mkBrush(pen.color()),
            )
            arrow.setPos(x, y)
            self._add_overlay_item(arrow, 12.0)

    def _draw_region_pixels(
        self,
        shape: Shape,
        fov_m: float,
        cols: int,
        rows: int,
        pen: QPen,
        outline_x: Sequence[float],
        outline_y: Sequence[float],
    ) -> None:
        """The pixel grid the current pitch produces, and how many there are.

        The count is the point of the label: "66 × 38 = 2508 px · hardware
        scan" is the frame the run will hand back, "2508 px · parks" the
        stops the driver will make. A grid too dense to draw still counts.
        """
        xs, ys, total = pixel_markers(shape, fov_m, cols, rows)
        if not total:
            return
        colour = pen.color()
        if xs:
            grid = pg.ScatterPlotItem(
                xs,
                ys,
                symbol="s",
                size=3,
                pxMode=True,
                pen=None,
                brush=pg.mkBrush(colour.red(), colour.green(), colour.blue(), 110),
            )
            self._add_overlay_item(grid, 10.5)
        if not outline_x:
            return
        label = pg.TextItem(
            text=self._region_label(shape, fov_m, total),
            color=colour,
            anchor=(0, 1),  # bottom-left: the label sits just above the box
            fill=pg.mkBrush(0, 0, 0, 140),
        )
        label.setPos(min(outline_x), min(outline_y))
        self._add_overlay_item(label, 12.0)

    @staticmethod
    def _region_label(shape: Shape, fov_m: float, total: int) -> str:
        """What the region costs, in the mechanism it will actually run in.

        A count taken from the bounding grid rather than row by row (a region
        far too dense to walk, ``RegionGeometry.count_is_bound``) is written
        "≥": it is an over-estimate, and an over-estimate must not be read as
        the number of pixels the operator asked for.
        """
        try:
            geometry = shape.region_geometry(FrameGeometry(field_of_view_m=fov_m))
            at_least = "≥" if geometry.count_is_bound else ""
            if not geometry.is_axis_aligned:
                return f"{at_least}{total} px · parks"
            columns, lines = geometry.scan_shape()
        except ValueError:  # nothing to draw yet, or a box off the frame
            return ""
        return f"{columns} × {lines} = {total} px · hardware scan"

    def _draw_rotation_handle(
        self, shape: Shape, cols: int, rows: int, fov_m: float, pen: QPen
    ) -> None:
        """The grip that turns the selected box about its own centre."""
        box = shape.box
        if box is None:
            return
        x, y = rotation_handle(shape, cols, rows, fov_m)
        grip = pg.ScatterPlotItem(
            [x],
            [y],
            symbol="o",
            size=10,
            pen=pg.mkPen(pen.color(), width=2),
            brush=pg.mkBrush(0, 0, 0, 0),
        )
        self._add_overlay_item(grip, 12.0)
        (cu, cv), _, _ = box
        # Not pixel_to_fraction: that clamps to the frame, and a grip on a box
        # against the top edge floats off it.
        self._rotate_handle = (
            shape.shape_id,
            x / max(cols, 1) - 0.5,
            y / max(rows, 1) - 0.5,
            cu,
            cv,
        )

    # -- toolpath --

    def set_toolpath(
        self,
        points_px: Sequence[tuple[float, float]] | None = None,
        marker_index: int | None = None,
    ) -> None:
        """Draw the compiled programme's walk over the shown frame (``None`` clears).

        ``points_px`` is every stop in execution order, in image pixels; the
        dots are coloured along a ramp so the order reads at a glance, and
        subsampled evenly to ``_TOOLPATH_CAP`` so a million-pixel region is a
        lattice rather than a minute of QBrush construction.

        ``marker_index`` indexes the *full* walk, and the marker is placed
        from the full walk rather than from the subsample: the dot the
        animation moves stands exactly where the beam would be, and the
        stride decides only how much ink the ramp lays down. The walk is
        rebuilt only when a different sequence arrives (identity, not
        content: comparing a million tuples thirty times a second is the
        cost this layer exists to avoid), so playing the animation moves one
        marker and repaints nothing else.
        """
        if points_px is None or len(points_px) == 0:
            self._toolpath_source = None
            self._toolpath_points = ()
            self._toolpath_marker_index = None
            self._toolpath.setVisible(False)
            self._toolpath_marker.setVisible(False)
            return
        if points_px is not self._toolpath_source:
            self._toolpath_source = points_px
            self._toolpath_points = tuple((float(x), float(y)) for x, y in points_px)
            self._draw_toolpath()
        self._place_toolpath_marker(marker_index)

    def _draw_toolpath(self) -> None:
        """Lay the ramp down once, for the walk that is loaded now."""
        points = self._toolpath_points
        step = max(1, math.ceil(len(points) / _TOOLPATH_CAP))
        drawn = points[::step]
        ramp = _make_lut(_TOOLPATH_RAMP)
        last = max(len(drawn) - 1, 1)
        brushes = []
        for order in range(len(drawn)):
            red, green, blue = ramp[round(order / last * (len(ramp) - 1))][:3]
            brushes.append(pg.mkBrush(int(red), int(green), int(blue), _TOOLPATH_ALPHA))
        self._toolpath.setData(
            [x for x, _ in drawn], [y for _, y in drawn], brush=brushes, pen=None, size=4
        )
        self._toolpath.setVisible(True)

    def _place_toolpath_marker(self, marker_index: int | None) -> None:
        points = self._toolpath_points
        if marker_index is None or not points:
            self._toolpath_marker_index = None
            self._toolpath_marker.setVisible(False)
            return
        index = min(max(int(marker_index), 0), len(points) - 1)
        self._toolpath_marker_index = index
        x, y = points[index]
        self._toolpath_marker.setData([x], [y])
        self._toolpath_marker.setVisible(True)

    # -- gestures --

    def _fraction_at(self, event: QMouseEvent) -> tuple[float, float] | None:
        data = self._data
        if data is None or self._metadata is None or not self._metadata.field_of_view_m:
            return None
        rows, cols = data.shape[:2]
        scene_pos = self._glw.mapToScene(event.position().toPoint())
        view_pos = self._view.mapSceneToView(scene_pos)
        return pixel_to_fraction(float(view_pos.x()), float(view_pos.y()), cols, rows)

    def _hit_tolerance(self) -> float:
        """Eight screen pixels, in frame fractions of the shown frame."""
        data = self._data
        if data is None:
            return 0.0
        cols = data.shape[1]
        # view pixels per image pixel along x
        rect = self._view.viewRect()
        width_px = float(rect.width())
        scale = self._glw.viewport().width() / width_px if width_px > 0.0 else 0.0
        if not math.isfinite(scale) or scale <= 0.0:
            return self._FALLBACK_TOLERANCE
        return self._HIT_TOLERANCE_PX / scale / max(cols, 1)

    def _gesture_press(self, event: QMouseEvent) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        editable = self._overlay_editable()
        if self._tool is None and not editable:
            return False
        at = self._fraction_at(event)
        if at is None:
            return False
        u, v = at
        if editable:
            # The grip first: it floats outside its own box, but on a small
            # box it can still land within a corner's reach.
            grip = self._rotate_handle
            if grip is not None and math.hypot(u - grip[1], v - grip[2]) <= self._hit_tolerance():
                self._rotate_drag = (grip[0], grip[3], grip[4])
                return True
            hit = hit_test(self._overlay, u, v, tolerance=self._hit_tolerance())
            if hit is not None:
                self.overlay_gesture.emit(hit)
                if hit.vertex_index is not None:
                    self._vertex_drag = (hit.shape_id, hit.vertex_index)
                return True
        if self._tool == "region":
            self._drag_origin = (u, v)
            return True
        if self._tool in ("points", "path"):
            self.overlay_gesture.emit(Click(u, v))
            return True
        return False

    def _gesture_move(self, event: QMouseEvent) -> bool:
        at = self._fraction_at(event)
        if at is None:
            return False
        u, v = at
        if self._rotate_drag is not None:
            shape_id, cu, cv = self._rotate_drag
            angle = rotation_from_handle(cu, cv, u, v)
            self.overlay_gesture.emit(RotateDrag(shape_id, angle, done=False))
            return True
        if self._vertex_drag is not None:
            shape_id, index = self._vertex_drag
            self.overlay_gesture.emit(VertexDrag(shape_id, index, u, v, done=False))
            return True
        if self._drag_origin is not None:
            u0, v0 = self._drag_origin
            self.overlay_gesture.emit(
                Drag(min(u0, u), min(v0, v), max(u0, u), max(v0, v), done=False)
            )
            return True
        return False

    def _gesture_release(self, event: QMouseEvent) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        at = self._fraction_at(event)
        if self._rotate_drag is not None:
            shape_id, cu, cv = self._rotate_drag
            self._rotate_drag = None
            if at is not None:
                angle = rotation_from_handle(cu, cv, at[0], at[1])
                self.overlay_gesture.emit(RotateDrag(shape_id, angle, done=True))
            return True
        if self._vertex_drag is not None:
            shape_id, index = self._vertex_drag
            self._vertex_drag = None
            if at is not None:
                self.overlay_gesture.emit(VertexDrag(shape_id, index, at[0], at[1], done=True))
            return True
        if self._drag_origin is not None:
            u0, v0 = self._drag_origin
            self._drag_origin = None
            if at is not None:
                u, v = at
                self.overlay_gesture.emit(
                    Drag(min(u0, u), min(v0, v), max(u0, u), max(v0, v), done=True)
                )
            return True
        return False

    # ------------------------------------------------------------- selection

    @property
    def is_selected(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self._update_border()

    def _update_border(self) -> None:
        p = palette(self._dark)
        color = p.active if self._selected else "transparent"
        self.setStyleSheet(f"#imagePanel {{ border: 2px solid {color}; border-radius: 3px; }}")

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if isinstance(event, QMouseEvent):
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress:
                self.selected_clicked.emit()
                if self._gesture_press(event):
                    return True  # the click drew; the view must not also pan on it
            elif kind == QEvent.Type.MouseButtonDblClick:
                if self._tool is not None:
                    self.overlay_gesture.emit(Finish())
                    return True
            elif kind == QEvent.Type.MouseMove:
                if self._gesture_move(event):
                    return True
            elif kind == QEvent.Type.MouseButtonRelease:
                if self._gesture_release(event):
                    return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.selected_clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        armed = self._tool is not None or self._overlay_editable()
        if armed:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.overlay_gesture.emit(Finish())
                event.accept()
                return
            if key == Qt.Key.Key_Escape:
                self.overlay_gesture.emit(Cancel())
                event.accept()
                return
            if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                self.overlay_gesture.emit(DeleteSelected())
                event.accept()
                return
            if key == Qt.Key.Key_Z and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.overlay_gesture.emit(Undo())
                event.accept()
                return
        if len(self._frames) > 1 and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if event.key() == Qt.Key.Key_Left else 1
            self._show_index(self._index + step)
            event.accept()
            return
        super().keyPressEvent(event)

    # ----------------------------------------------------------------- theme

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self._glw.setBackground(palette(dark).viewport)
        self._update_scale_bar()  # overlay ink follows the surround
        self._update_border()
        self._style_nav()

    def _style_nav(self) -> None:
        p = palette(self._dark)
        self._nav.setStyleSheet(
            f"QToolButton {{ border: none; padding: 0px 4px; color: {p.dim}; }}"
            f" QToolButton:hover {{ color: {p.text}; }}"
            f" QToolButton:disabled {{ color: {p.line}; }}"
            f" QLabel {{ color: {p.dim}; }}"
        )


__all__ = ["COLORMAPS", "ImagePanel"]
