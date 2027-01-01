"""Pictures between the operator and Claude: render, save, describe (DESIGN §3.26).

Two doors use this, free of Qt:

- ``autoacem look <key>`` renders a stored frame for Claude to Read. A frame in the
  DataStore is an HDF5 array the model cannot see; a PNG it can. The console then
  shows the same PNG in the Claude panel, because Claude read it.
- The console's "Send to Claude" renders what an image window shows (its levels
  and its colormap) and pastes the file into the terminal.

Every picture is written beside a JSON sidecar of the same stem: the key and frame
it came from, the detector, the pixel size, the levels. The panel uses it to offer
"Open in workspace", and Claude can read it for the numbers a PNG does not carry.
Pictures live under the session's hidden tree (``.autoacem/claude/``), like the
context note.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..png import encode_png_gray8, encode_png_rgb8

#: Longest side of a picture made for Claude. Claude Code scales a larger image
#: down before the model sees it anyway; binning here keeps the file small and
#: says so in the sidecar, instead of an invisible resample.
MAX_PX = 2048

CLAUDE_DIR = "claude"


def claude_dir(internal: Path) -> Path:
    """A session's Claude folder, under its hidden tree."""
    return Path(internal) / CLAUDE_DIR


def views_dir(internal: Path) -> Path:
    return claude_dir(internal) / "views"


def looks_dir(internal: Path) -> Path:
    return claude_dir(internal) / "looks"


def sent_dir(internal: Path) -> Path:
    return claude_dir(internal) / "sent"


def pasted_dir(internal: Path) -> Path:
    return claude_dir(internal) / "pasted"


@dataclass(frozen=True)
class Rendered:
    pixels: np.ndarray  # (H, W) or (H, W, 3) uint8
    levels: tuple[float, float]
    binning: int


def auto_levels(data: np.ndarray) -> tuple[float, float]:
    """The console's autoscale: the 1st and 99th percentile of the frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frame
        lo, hi = np.nanpercentile(np.asarray(data, dtype=np.float64), (1, 99))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def bin_down(data: np.ndarray, max_px: int = MAX_PX) -> tuple[np.ndarray, int]:
    """Mean-bin by the smallest integer factor that fits ``max_px``; (data, factor)."""
    height, width = data.shape[:2]
    factor = max(1, math.ceil(max(height, width) / max_px))
    if factor == 1:
        return data, 1
    rows, cols = (height // factor) * factor, (width // factor) * factor
    trimmed = data[:rows, :cols]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        binned = trimmed.reshape(rows // factor, factor, cols // factor, factor).mean(axis=(1, 3))
    return binned, factor


def render(
    data: np.ndarray,
    *,
    levels: tuple[float, float] | None = None,
    lut: np.ndarray | None = None,
    max_px: int = MAX_PX,
) -> Rendered:
    """A 2-D frame as 8-bit pixels: binned to ``max_px``, stretched between
    ``levels`` (default the console's autoscale), through ``lut`` when given
    (a 256-row colour table, as pyqtgraph's)."""
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"not a 2-D frame: shape {values.shape}")
    if values.size == 0:
        raise ValueError("an empty frame")
    lo, hi = levels if levels is not None else auto_levels(values)
    if not hi > lo:
        hi = lo + 1.0
    values, factor = bin_down(values, max_px)
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    indices = np.where(np.isfinite(scaled), scaled * 255.0 + 0.5, 0.0).astype(np.uint8)
    if lut is None:
        return Rendered(indices, (float(lo), float(hi)), factor)
    table = np.asarray(lut)
    if table.ndim != 2 or table.shape[0] != 256 or table.shape[1] < 3:
        raise ValueError(f"a colour table must be 256 x 3 or 256 x 4, got {table.shape}")
    rgb = np.ascontiguousarray(table[indices][..., :3].astype(np.uint8))
    return Rendered(rgb, (float(lo), float(hi)), factor)


def safe_stem(text: str) -> str:
    """A key or label as a file name on every filesystem a session may live on."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return stem[:120] or "image"


def write_picture(folder: Path, stem: str, rendered: Rendered, info: Mapping[str, Any]) -> Path:
    """Write ``<stem>.png`` and its ``<stem>.json`` sidecar; returns the PNG."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / f"{safe_stem(stem)}.png"
    pixels = rendered.pixels
    payload = encode_png_rgb8(pixels) if pixels.ndim == 3 else encode_png_gray8(pixels)
    png.write_bytes(payload)
    sidecar = {
        **info,
        "levels": list(rendered.levels),
        "binning": rendered.binning,
        "shape_px": [int(pixels.shape[0]), int(pixels.shape[1])],
    }
    png.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return png


def frame_info(
    metadata: Any | None,
    *,
    key: str | None,
    frame: int | None,
    count: int | None,
    shape: tuple[int, ...] | None,
    colormap: str = "gray",
) -> dict[str, Any]:
    """What a sidecar says about where a picture came from."""
    info: dict[str, Any] = {
        "key": key,
        "frame": frame,
        "frames": count,
        "frame_shape": None if shape is None else [int(n) for n in shape],
        "colormap": colormap,
    }
    if metadata is not None:
        info.update(
            detector=getattr(metadata, "detector", None),
            pixel_size_m=getattr(metadata, "pixel_size_m", None),
            field_of_view_m=getattr(metadata, "field_of_view_m", None),
            dwell_time_s=getattr(metadata, "dwell_time_s", None),
            defocus_m=getattr(metadata, "defocus_m", None),
            acquired_at=getattr(metadata, "acquired_at", None),
        )
    return info


def _length(metres: float) -> str:
    for unit, scale in (("µm", 1e-6), ("nm", 1e-9), ("pm", 1e-12)):
        if abs(metres) >= scale:
            return f"{metres / scale:.3g} {unit}"
    return f"{metres:.3g} m"


def caption(info: Mapping[str, Any]) -> str:
    """One line a person (and Claude) reads beside the picture."""
    parts: list[str] = []
    if info.get("detector"):
        parts.append(str(info["detector"]))
    shape = info.get("frame_shape")
    if shape and len(shape) >= 2:
        parts.append(f"{shape[1]}×{shape[0]} px")
    pixel = info.get("pixel_size_m")
    if isinstance(pixel, int | float) and pixel > 0:
        parts.append(f"{_length(float(pixel))}/px")
    field = info.get("field_of_view_m")
    if isinstance(field, int | float) and field > 0:
        parts.append(f"field {_length(float(field))}")
    if info.get("binning", 1) and int(info.get("binning", 1)) > 1:
        parts.append(f"binned {info['binning']}×")
    if info.get("key"):
        where = f"key {info['key']}"
        if info.get("frame") is not None and info.get("frames"):
            where += f" frame {int(info['frame']) + 1}/{info['frames']}"
        parts.append(where)
    return " · ".join(parts)


def load_sidecar(image: Path, trusted: Path) -> dict[str, Any] | None:
    """The sidecar of a picture this module wrote; ``None`` for anything else.

    Only under ``trusted`` (the session's Claude folder): a ``.json`` that
    happens to sit beside some other image is not ours to interpret.
    """
    try:
        Path(image).resolve().relative_to(Path(trusted).resolve())
        data = json.loads(Path(image).with_suffix(".json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


__all__ = [
    "MAX_PX",
    "Rendered",
    "auto_levels",
    "bin_down",
    "caption",
    "claude_dir",
    "frame_info",
    "load_sidecar",
    "looks_dir",
    "pasted_dir",
    "render",
    "safe_stem",
    "sent_dir",
    "views_dir",
    "write_picture",
]
