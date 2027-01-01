"""Camera frames from Velox's SmartCam panel, cut from a screenshot of its window.

SmartCam must be live, High Contrast, with the beam marker on the
crystal. The panel's scale bar gives mrad per pixel. All of this is specific to one window layout: a site
with a camera it can read directly writes its own ``camera_frame`` and leaves the method alone.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..errors import RunFailed
from ..profile import Velox


def load_grey(path: Path, width_px: int) -> np.ndarray:
    """A screenshot in grey, at the width the layout is set for. Pillow is needed only here.

    One that comes back at another width is resized: the panel's layout and its scale bar hold at this width.
    """
    from PIL import Image

    with Image.open(path) as image:
        grey = image.convert("L")
        if grey.width != width_px:
            height = round(grey.height * width_px / grey.width)
            grey = grey.resize((width_px, height), Image.LANCZOS)
        return np.asarray(grey)


def cut_panel(window: np.ndarray, velox: Velox) -> tuple[np.ndarray, float]:
    """The camera image of panel B, and mrad per pixel from its scale bar.

    The bar is the longest bright run of pixels along a row, in the panel's bottom 6 %, left third. The image
    returned stops above it.
    """
    h, w = window.shape
    x0, x1, y0, y1 = velox.panel
    panel = window[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)].astype(float)
    bottom = panel[int(0.94 * panel.shape[0]) :, : panel.shape[1] // 3]
    bar = 0
    for row in bottom:
        run = 0
        for bright in row > 200:
            run = run + 1 if bright else 0
            bar = max(bar, run)
    if bar <= 20:
        raise RunFailed("no scale bar in the camera panel: is the Velox window laid out as usual?")
    return panel[: int(0.93 * panel.shape[0])], velox.bar_inv_nm * velox.lambda_nm * 1e3 / bar


class VeloxCamera:
    """Takes a screenshot through a callable the site supplies, and cuts the panel from it."""

    def __init__(self, screenshot: Callable[[], Path], velox: Velox) -> None:
        self.screenshot = screenshot
        self.velox = velox

    def frame(self) -> tuple[np.ndarray, float]:
        return cut_panel(load_grey(self.screenshot(), self.velox.width_px), self.velox)


__all__ = ["VeloxCamera", "cut_panel", "load_grey"]
