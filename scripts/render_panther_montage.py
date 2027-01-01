"""Render a folder of Panther segment frames as one labelled montage.

One row per detector (BF-S on top, DF-S below), one tile per segment in the
order the server returns them (Inner1-4, Outer1-4). Every tile carries its
``detector/segment`` name and its mean and standard deviation in counts, and
all tiles share one grey stretch so brightness is comparable across the
array. Reads ``<detector>_segments_*.npz`` files, one 2D array per segment and
named after it; makes no connection to the column.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_GAP = 8
LABEL_H = 28


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames-dir", required=True, help="folder holding <det>_segments_*.npz")
    parser.add_argument("--detectors", default="BF-S,DF-S", help="row order, comma-separated")
    parser.add_argument("--out", required=True, help="PNG path")
    parser.add_argument("--title", default="", help="optional caption line at the top")
    args = parser.parse_args(argv)

    frames_dir = Path(args.frames_dir)
    rows: list[list[tuple[str, np.ndarray]]] = []
    for det in [d.strip() for d in args.detectors.split(",")]:
        matches = sorted(frames_dir.glob(f"{det}_segments_*.npz"))
        if not matches:
            print(f"no frames for {det} in {frames_dir}", file=sys.stderr)
            return 1
        z = np.load(matches[-1])
        rows.append([(f"{det}/{k}", z[k].astype(float)) for k in z.files])

    all_values = np.concatenate([a.ravel() for row in rows for _, a in row])
    lo, hi = np.percentile(all_values, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0

    tile = rows[0][0][1].shape[0]
    n_cols = max(len(row) for row in rows)
    title_h = 32 if args.title else 0
    width = n_cols * tile + (n_cols - 1) * TILE_GAP
    height = title_h + len(rows) * (LABEL_H + tile) + (len(rows) - 1) * TILE_GAP
    canvas = Image.new("L", (width, height), 40)
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    if args.title:
        draw.text((4, 6), args.title, fill=255, font=_font(16))

    for r, row in enumerate(rows):
        y0 = title_h + r * (LABEL_H + tile + TILE_GAP)
        for c, (name, a) in enumerate(row):
            x0 = c * (tile + TILE_GAP)
            label = f"{name}  mean {a.mean():.0f}  sd {a.std():.0f}"
            draw.text((x0 + 3, y0 + 6), label, fill=255, font=font)
            img = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(img), (x0, y0 + LABEL_H))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"wrote {args.out}  ({width}x{height}px, stretch {lo:.0f}-{hi:.0f} counts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
