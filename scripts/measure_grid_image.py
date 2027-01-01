"""Measure a FIB lift-out grid from a micrograph: the disc, the chord, the teeth.

The twin's default carrier is a stand-in with evenly spaced posts. A single
calibrated micrograph gives most of a real grid's geometry, and this is the tool
that reads one.

What it extracts, in the order each depends on the last:

1. **The scale bar**, as the longest run of near-white pixels. Everything below
   is in micrometres because of this one number, so it is reported and can be
   overridden.
2. **The disc**, as the boundary where the image leaves the grey band that the
   surround occupies and neither the vacuum (black) nor the metal (bright)
   does. Fitted as a circle, then refitted on the inliers, because the scale
   bar and any engraving sit inside the disc and would drag the fit.
3. **The flat edge**, as the level from which a column stays metal. Teeth stand
   above it, so the fit takes the modal level and the residual says whether the
   edge is really straight - the carrier search rests on it being so.
4. **The teeth**, as runs of columns whose metal starts above that edge. The
   disc's own arc rises above the chord near the ends, so the outermost two
   runs are the shoulders, not teeth; they are reported and flagged by their
   distance from the centre rather than silently dropped.

Reads PNG with scripts/read_png.py, which exists because this repository
writes PNG without an imaging dependency and now reads it the same way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_png import read_png, to_gray

# The surround's grey sits between the vacuum and the metal, so leaving this
# band in either direction is the disc's edge. Typical greys: surround 61-76,
# vacuum 0, metal 100-255. Another micrograph may need other levels.
_SURROUND_LO, _SURROUND_HI = 32.0, 96.0
_METAL = 100.0


def longest_bright_run(gray: np.ndarray, level: float = 235.0,
                       max_fraction: float = 0.6, min_rows: int = 3
                       ) -> tuple[int, int, int]:
    """(length, row, first column) of the scale bar.

    Not simply the longest bright run: an image with a white border has a run
    the full width of the frame, and taking it silently rescales every number
    below by a factor of three. A bar is bounded (``max_fraction`` of the
    width) and is several pixels tall, so the run has to repeat on consecutive
    rows to count - which the border does not do and the bar does.
    """
    h, w = gray.shape
    per_row = []
    for r in range(h):
        mask = gray[r] > level
        run = start = best_run = best_start = 0
        for i, v in enumerate(mask):
            if v:
                if run == 0:
                    start = i
                run += 1
                if run > best_run and run <= max_fraction * w:
                    best_run, best_start = run, start
            else:
                run = 0
        per_row.append((best_run, best_start))

    best = (0, -1, -1)
    r = 0
    while r < h:
        run, start = per_row[r]
        if run < 10:
            r += 1
            continue
        rows = 1
        while (r + rows < h and abs(per_row[r + rows][0] - run) <= 2
               and abs(per_row[r + rows][1] - start) <= 2):
            rows += 1
        if rows >= min_rows and run > best[0]:
            best = (run, r + rows // 2, start)
        r += rows
    return best


def fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle through (x, y): returns centre and radius."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    d, e, f = np.linalg.lstsq(a, -(x**2 + y**2), rcond=None)[0]
    cx, cy = -d / 2.0, -e / 2.0
    return cx, cy, float(np.sqrt(cx * cx + cy * cy - f))


def disc(gray: np.ndarray) -> tuple[float, float, float, float]:
    """Centre, radius and the median fit residual, all in pixels."""
    h, w = gray.shape
    pts = []
    for r in range(4, h - 4):
        idx = np.nonzero((gray[r] < _SURROUND_LO) | (gray[r] > _SURROUND_HI))[0]
        if idx.size < 20:
            continue
        for c in (idx[0], idx[-1]):
            if 2 < c < w - 3:
                pts.append((c, r))
    pts = np.array(pts, float)
    cx, cy, radius = fit_circle(pts)
    resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - radius)
    keep = resid < 3.0 * max(float(np.median(resid)), 1.0)
    cx, cy, radius = fit_circle(pts[keep])
    resid = np.abs(np.hypot(pts[keep, 0] - cx, pts[keep, 1] - cy) - radius)
    return cx, cy, radius, float(np.median(resid))


def metal_tops(gray: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    """Per column, the first row from which it stays metal. -1 where none.

    The vertical window is clamped at zero. Letting it go negative makes numpy
    read the slice from the far end of the array, which silently returns a
    handful of rows near the bottom and reports the middle of the disc as empty
    - a bug this function had, and which produced a confident wrong answer
    rather than an error.
    """
    h, w = gray.shape
    tops = np.full(w, -1)
    for c in range(w):
        dx = c - cx
        if abs(dx) > radius - 8:
            continue
        span = np.sqrt(max(radius * radius - dx * dx, 0.0))
        r0, r1 = max(0, int(cy - span) + 6), min(h, int(cy + span) - 6)
        col = gray[r0:r1, c]
        if col.size < 40:
            continue
        is_metal = col > _METAL
        for i in range(len(is_metal) - 30):
            if is_metal[i:i + 30].mean() > 0.9:
                tops[c] = r0 + i
                break
    return tops


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("image")
    p.add_argument("--bar-um", type=float, default=1000.0,
                   help="what the scale bar says it is")
    p.add_argument("--um-per-px", type=float, default=0.0,
                   help="override the scale bar entirely")
    a = p.parse_args()

    gray = to_gray(read_png(a.image))
    h, w = gray.shape
    bar_px, bar_row, bar_col = longest_bright_run(gray)
    um_px = a.um_per_px or (a.bar_um / bar_px)
    print(f"image      {w} x {h} px")
    print(f"scale bar  {bar_px} px at row {bar_row}, cols {bar_col}..{bar_col + bar_px - 1}"
          f"  ->  {um_px:.4f} um/px" + ("  (overridden)" if a.um_per_px else ""))

    cx, cy, radius, resid = disc(gray)
    print(f"\ndisc       centre ({cx:.1f}, {cy:.1f}) px, radius {radius:.1f} px")
    print(f"           diameter {2 * radius * um_px / 1000:.3f} mm, "
          f"fit residual {resid * um_px:.1f} um")

    tops = metal_tops(gray, cx, cy, radius)
    valid = tops > 0
    mode = int(np.median(tops[valid]))
    near = valid & (np.abs(tops - mode) < 25)
    cols = np.nonzero(near)[0].astype(float)
    slope, intercept = np.polyfit(cols, tops[near].astype(float), 1)
    resid_edge = np.abs(tops[near] - (slope * cols + intercept))
    tilt = np.degrees(np.arctan(slope))
    print(f"\nflat edge  {near.sum()} columns, tilt {tilt:+.3f} deg, "
          f"straightness {np.median(resid_edge) * um_px:.1f} um median residual")
    chord = abs(-slope * cx + cy - intercept) / np.hypot(slope, 1.0)
    side = "metal" if (slope * cx + intercept) < cy else "vacuum"
    print(f"           the chord misses the disc centre by {chord * um_px:.0f} um "
          f"(centre on the {side} side)")

    edge_row = slope * np.arange(w) + intercept
    above = np.where(valid, edge_row - tops, np.nan)
    is_up = valid & (above > 10)
    runs, c = [], 0
    while c < w:
        if is_up[c]:
            s = c
            while c < w and is_up[c]:
                c += 1
            if (c - s) * um_px > 20:
                runs.append((s, c - 1))
        else:
            c += 1
    print(f"\nprotrusions above the chord: {len(runs)}")
    print(f"{'':>3}{'x from centre um':>19}{'width um':>10}{'height um':>11}  what")
    teeth = []
    for i, (s, e) in enumerate(runs):
        ctr = (s + e) / 2.0
        x_um = (ctr - cx) * um_px
        width = (e - s + 1) * um_px
        height = float(np.nanmax(above[s:e + 1])) * um_px
        shoulder = abs(x_um) > 0.75 * radius * um_px
        if not shoulder:
            teeth.append((x_um, width, height))
        print(f"{i + 1:>3}{x_um:19.0f}{width:10.1f}{height:11.1f}  "
              f"{'disc shoulder, not a tooth' if shoulder else 'tooth'}")
    if len(teeth) > 1:
        gaps = np.diff([t[0] for t in teeth])
        print(f"\ntooth centre-to-centre: {', '.join(f'{v:.0f}' for v in gaps)} um")
        print(f"  uniform? spread {gaps.max() - gaps.min():.0f} um across "
              f"{len(gaps)} gaps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
