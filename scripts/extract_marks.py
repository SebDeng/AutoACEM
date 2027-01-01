"""Read hand-drawn colour marks off a greyscale micrograph and fit them.

Automatic contour finding can go wrong on a micrograph, for example by fitting
the vignette instead of the disc, and the answer still looks confident. A person
looking at the picture can say where the disc's edge is in two seconds. This is
the tool that lets them.

**How to mark.** Open the image in any editor, draw on it in saturated colours,
save as PNG. The micrograph is grey, so ANY pixel with saturation is a mark and
the exact shade does not matter - anti-aliasing, opacity, a brush's soft edge,
all fine. Marks are classified by hue alone:

    red      the disc's edge          -> fitted as a circle
    green    the flat edge            -> fitted as a line, giving its tilt
    blue     the scale bar's two ends -> sets micrometres per pixel
    yellow   teeth                    -> grouped into blobs, measured
    magenta  anything else            -> reported as points and a centroid
    cyan     spare                    -> same

Nothing needs to be precise. Three dots on an arc determine a circle; more just
average better. The tool says how many pixels it found of each colour before it
fits anything, so a mark that was missed is visible immediately rather than
silently changing an answer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_png import read_png

# Hue centres, in degrees. A greyscale image has no hue at all, so anything
# saturated is a deliberate mark and only needs to be sorted into a bin.
_HUES = {"red": 0.0, "yellow": 60.0, "green": 120.0,
         "cyan": 180.0, "blue": 240.0, "magenta": 300.0}


def mark_masks(pixels: np.ndarray, min_sat: int = 60) -> dict[str, np.ndarray]:
    """One boolean mask per colour name, plus how saturated the image was."""
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise SystemExit("this needs a colour PNG - the marks are the colour")
    rgb = pixels[:, :, :3].astype(np.int16)
    hi = rgb.max(2)
    lo = rgb.min(2)
    sat = hi - lo
    marked = sat >= min_sat
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    span = np.maximum(hi - lo, 1)
    hue = np.zeros(rgb.shape[:2], float)
    is_r, is_g = (hi == r), (hi == g) & (hi != r)
    is_b = ~is_r & ~is_g
    hue[is_r] = (60.0 * (g - b) / span)[is_r] % 360.0
    hue[is_g] = (60.0 * ((b - r) / span) + 120.0)[is_g]
    hue[is_b] = (60.0 * ((r - g) / span) + 240.0)[is_b]
    out = {}
    for name, centre in _HUES.items():
        delta = np.abs((hue - centre + 180.0) % 360.0 - 180.0)
        out[name] = marked & (delta < 30.0)
    return out


def points(mask: np.ndarray) -> np.ndarray:
    """(N, 2) of (x, y) for the marked pixels."""
    ys, xs = np.nonzero(mask)
    return np.column_stack([xs.astype(float), ys.astype(float)])


def fit_circle(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Centre, radius, and the median residual - all in pixels."""
    if len(pts) < 3:
        raise SystemExit(f"a circle needs at least 3 marked pixels, got {len(pts)}")
    x, y = pts[:, 0], pts[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    d, e, f = np.linalg.lstsq(a, -(x * x + y * y), rcond=None)[0]
    cx, cy = -d / 2.0, -e / 2.0
    radius = float(np.sqrt(cx * cx + cy * cy - f))
    resid = np.abs(np.hypot(x - cx, y - cy) - radius)
    return cx, cy, radius, float(np.median(resid))


def fit_line(pts: np.ndarray) -> tuple[float, float, float]:
    """Slope, intercept and median residual for y = slope*x + intercept."""
    if len(pts) < 2:
        raise SystemExit(f"a line needs at least 2 marked pixels, got {len(pts)}")
    slope, intercept = np.polyfit(pts[:, 0], pts[:, 1], 1)
    resid = np.abs(pts[:, 1] - (slope * pts[:, 0] + intercept))
    return float(slope), float(intercept), float(np.median(resid))


def blobs(mask: np.ndarray, min_px: int = 12) -> list[tuple[float, float, int, int, int]]:
    """Connected marks as (cx, cy, width, height, pixels), left to right."""
    lab = np.zeros(mask.shape, int)
    found = []
    tag = 0
    for r in range(mask.shape[0]):
        for c in range(mask.shape[1]):
            if not mask[r, c] or lab[r, c]:
                continue
            tag += 1
            stack = [(r, c)]
            lab[r, c] = tag
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1),
                               (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    yy, xx = y + dy, x + dx
                    if (0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]
                            and mask[yy, xx] and not lab[yy, xx]):
                        lab[yy, xx] = tag
                        stack.append((yy, xx))
            if len(cells) >= min_px:
                ys = [p[0] for p in cells]
                xs = [p[1] for p in cells]
                found.append((float(np.mean(xs)), float(np.mean(ys)),
                              max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, len(cells)))
    return sorted(found)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("image", help="the micrograph with your marks drawn on it")
    p.add_argument("--scale-um", type=float, default=1000.0,
                   help="what the distance between the two BLUE marks is, in um")
    p.add_argument("--um-per-px", type=float, default=0.0, help="skip the blue marks")
    p.add_argument("--min-sat", type=int, default=60,
                   help="how saturated a pixel must be to count as a mark")
    a = p.parse_args()

    pixels = read_png(a.image)
    masks = mark_masks(pixels, a.min_sat)
    print(f"image {pixels.shape[1]} x {pixels.shape[0]}\n")
    print("marks found:")
    for name, m in masks.items():
        if m.any():
            pts = points(m)
            print(f"  {name:8} {int(m.sum()):7d} px   x {pts[:,0].min():.0f}..{pts[:,0].max():.0f}"
                  f"   y {pts[:,1].min():.0f}..{pts[:,1].max():.0f}")
    if not any(m.any() for m in masks.values()):
        raise SystemExit(
            "no saturated pixels at all - either nothing is marked, or the file "
            "was saved as greyscale. Lower --min-sat, or check the save format."
        )

    um_px = a.um_per_px
    if not um_px:
        if not masks["blue"].any():
            raise SystemExit("no blue marks, so no scale. Mark the two ends of the "
                             "scale bar in blue, or pass --um-per-px.")
        ends = blobs(masks["blue"], min_px=4)
        if len(ends) != 2:
            bp = points(masks["blue"])
            span = float(np.hypot(*(bp.max(0) - bp.min(0))))
            print(f"\n{len(ends)} blue blobs, so the scale is taken as the extent of "
                  f"the blue marks: {span:.1f} px")
            um_px = a.scale_um / span
        else:
            (x0, y0, *_), (x1, y1, *_) = ends
            span = float(np.hypot(x1 - x0, y1 - y0))
            print(f"\nscale: two blue marks {span:.1f} px apart = {a.scale_um:.0f} um")
            um_px = a.scale_um / span
    print(f"       {um_px:.4f} um/px")

    result = {}
    if masks["red"].any():
        cx, cy, radius, resid = fit_circle(points(masks["red"]))
        result["circle"] = (cx, cy, radius)
        print(f"\ndisc (red):  centre ({cx:.1f}, {cy:.1f}) px, radius {radius:.1f} px")
        print(f"             diameter {2 * radius * um_px / 1000:.3f} mm, "
              f"fit residual {resid * um_px:.1f} um")

    if masks["green"].any():
        slope, intercept, resid = fit_line(points(masks["green"]))
        print(f"\nflat edge (green): tilt {np.degrees(np.arctan(slope)):+.3f} deg, "
              f"straightness {resid * um_px:.1f} um")
        if "circle" in result:
            cx, cy, radius = result["circle"]
            off = abs(-slope * cx + cy - intercept) / np.hypot(slope, 1.0)
            side = "metal" if (slope * cx + intercept) < cy else "vacuum"
            print(f"             the disc centre is {off * um_px:.0f} um from it, "
                  f"on the {side} side")
            chord = 2.0 * np.sqrt(max(radius**2 - off**2, 0.0))
            print(f"             chord length {chord * um_px:.0f} um")

    if masks["yellow"].any():
        teeth = blobs(masks["yellow"])
        print(f"\nteeth (yellow): {len(teeth)}")
        cx = result.get("circle", (None,))[0]
        for i, (bx, by, bw, bh, n) in enumerate(teeth):
            where = f"{(bx - cx) * um_px:+8.0f}" if cx is not None else f"{bx:8.0f}"
            print(f"  {i+1:>3}  x {where} um   {bw * um_px:6.1f} x {bh * um_px:6.1f} um"
                  f"   ({n} px)")
        if len(teeth) > 1:
            gaps = np.diff([t[0] for t in teeth]) * um_px
            print(f"  centre-to-centre: {', '.join(f'{v:.0f}' for v in gaps)} um")

    for name in ("magenta", "cyan"):
        if masks[name].any():
            bs = blobs(masks[name])
            print(f"\n{name}: {len(bs)} marks")
            for i, (bx, by, bw, bh, n) in enumerate(bs):
                print(f"  {i+1:>3}  at ({bx:.0f}, {by:.0f}) px, {bw*um_px:.0f} x "
                      f"{bh*um_px:.0f} um")
            if len(bs) == 2:
                d = np.hypot(bs[1][0] - bs[0][0], bs[1][1] - bs[0][1]) * um_px
                print(f"  distance between them: {d:.0f} um")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
