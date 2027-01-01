"""Read selected-area electron diffraction patterns from saved frames (.npy, one 2D array each).

    saedread pattern   FRAME --camera-constant K --kv V         spots, the 2D net, the mistilt
    saedread repeat    FRAME FRAME ... --camera-constant K      reflections that are in every frame
    saedread zones     --d1 D --d2 D --angle A --cell ...       zones of a cell with this net
    saedread pairs     --da D --db D --angle A --cell ...       pairs of its reflections like these
    saedread beam      FRAME ...                                the 000's size and ellipticity
    saedread stig      VALUE:ELLIPTICITY:AXIS ...               the stigmator value of a round 000
    saedread hexagonal FRAME ... --r100 PX                      the {100} and {110} rings of a layer

K is d (A) times the radius (px) on the frame as saved. With --json each prints one JSON object.
Exit status: 0 it did what it set out to, 2 it could not.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import overlay as draw
from .beam import beam_shape, stigmator_zero
from .errors import NoReading
from .hexagonal import read_hexagonal
from .pattern import read_pattern, wavelength_a
from .repeat import repeated_reflections
from .zones import Cell, match_pairs, match_zones


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="saedread", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str, frames: int | str | None = None) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        if frames:
            p.add_argument("frames", type=Path, nargs=frames, metavar="FRAME")
        return p

    def camera(p: argparse.ArgumentParser) -> None:
        p.add_argument("--camera-constant", type=float, required=True, metavar="K",
                       help="d (A) times radius (px), from a standard at this camera length")
        p.add_argument("--png", type=Path, help="draw what was read on the frame")

    def cell(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cell", type=float, nargs=6, required=True,
                       metavar=("A", "B", "C", "ALPHA", "BETA", "GAMMA"))
        p.add_argument("--condition", action="append", default=[], metavar="h0l:h+l=2n",
                       help="a reflection condition; repeat it for more")
        p.add_argument("--angle", type=float, required=True, help="between the two rows, deg")

    p = command("pattern", "one frame of one crystal: spots, 2D net, mistilt", 1)
    camera(p)
    p.add_argument("--kv", type=float, required=True, help="the high tension, for the mistilt")
    p.add_argument("--threshold", type=float, default=5.0, help="spots, in robust sigmas")
    p.add_argument("--r-min-px", type=float, default=6.0, help="ignore spots closer to the 000")
    p.add_argument("--destripe", action="store_true", help="take column and row noise off first")
    p = command("repeat", "reflections that are in every frame of one pattern", "+")
    camera(p)
    p.add_argument("--r-px", type=float, nargs=2, default=(12.0, 450.0), metavar=("MIN", "MAX"))
    p = command("zones", "the zones of a cell whose net has this ratio and angle")
    p.add_argument("--d1", type=float, required=True, help="the net's longest spacing, A")
    p.add_argument("--d2", type=float, required=True, help="its longest one on another row, A")
    cell(p)
    p.add_argument("--max-index", type=int, default=4, choices=range(1, 9))
    p.add_argument("--scale-tol", type=float,
                   help="how far off the camera constant may be, as a share; left out, any scale")
    p = command("pairs", "the pairs of a cell's reflections with these spacings and angle")
    p.add_argument("--da", type=float, required=True)
    p.add_argument("--db", type=float, required=True)
    cell(p)
    p.add_argument("--scale", type=float, nargs=2, default=(0.93, 1.07), metavar=("LOW", "HIGH"),
                   help="measured d over the cell's d")
    p.add_argument("--tol", type=float, default=0.03)
    p.add_argument("--angle-tol", type=float, default=3.0)
    p.add_argument("--check", action="append", default=[], metavar="D:I,J",
                   help="I A + J B is also seen, at this spacing")
    command("beam", "the 000's size and ellipticity in each frame", "+")
    p = command("stig", "the stigmator value where the 000 turns round")
    p.add_argument("points", nargs="+", metavar="VALUE:ELLIPTICITY:AXIS")
    p = command("hexagonal", "the {100} and {110} rings of a hexagonal layer", "+")
    p.add_argument("--r100", type=float, required=True, help="about where {100} is, px")
    p.add_argument("--fixed", action="store_true", help="use --r100 as it is, do not measure it")
    p.add_argument("--least-counts", type=float, default=20.0, help="a spot pixel's least height")
    p.add_argument("--png", type=Path, help="draw what was read on the frame")
    return ap


def _load(path: Path) -> np.ndarray:
    a = np.load(path, allow_pickle=False)
    if a.ndim != 2:
        raise ValueError(f"{path.name} is not one 2D frame but {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{path.name} holds values that are not numbers")
    return a.astype(float)


def _pattern(a: argparse.Namespace) -> tuple[dict, list[str]]:
    image = _load(a.frames[0])
    p = read_pattern(image, threshold=a.threshold, r_min_px=a.r_min_px, stripes=a.destripe)
    d = [a.camera_constant / x for x in p.net.lengths_px]
    on, seen = int(p.net.indexed.sum()), len(p.spots)
    out = {"centre": p.centre, "spots": p.spots.round(2).tolist(),
           "net": {"d_a": d, "angle_deg": p.net.angle_deg, "basis_px": p.net.basis.tolist(),
                   "indexed": on, "spots": seen, "by_chance": p.net.by_chance,
                   "rms_px": p.net.rms_px}}
    lines = [f"000 at row {p.centre[0]:.1f}, column {p.centre[1]:.1f}; {seen} spots",
             (f"net: d {d[0]:.3f} and {d[1]:.3f} A at {p.net.angle_deg:.1f} deg, "
             f"{on} of {seen} spots on it ({p.net.by_chance:.0%} would be by chance), "
             f"rms {p.net.rms_px:.2f} px")]
    warnings = []
    if on < 6 or on < 0.5 * seen:
        warnings.append("few spots are on the net: it may not be the crystal's")
    if p.laue is None:
        warnings.append("too few net points to look for the Laue circle")
    else:
        mrad = 1e3 * wavelength_a(a.kv) / a.camera_constant
        finest = p.laue.finest_px * mrad
        out["laue"] = {**asdict(p.laue), "found": p.laue.found, "finest_mrad": finest,
                       "mistilt_mrad": p.laue.radius_px * mrad if p.laue.found else None}
        scores = f"score {p.laue.score:.1f}, {p.laue.score_shuffled:.1f} by chance"
        if p.laue.found:
            lines.append(f"Laue circle: mistilt {p.laue.radius_px * mrad:.1f} mrad, its centre "
                         f"({p.laue.centre_px[0]:+.0f}, {p.laue.centre_px[1]:+.0f}) px from the "
                         f"000; {scores}")
        else:
            warnings.append(f"no Laue circle stands out ({scores}): no mistilt is given. It may "
                            f"be under about {finest:.0f} mrad, or larger and hidden by the "
                            "reflections' own strengths")
    if a.png:
        rgb = draw.stretched(image)
        for (r, c, *_), good in zip(p.spots, p.net.indexed, strict=True):
            draw.circle(rgb, (r, c), 5, draw.GREEN if good else draw.YELLOW)
        for v in p.net.basis:
            draw.line(rgb, p.centre, tuple(v), draw.CYAN)
        if p.laue and p.laue.found:
            at = (p.centre[0] + p.laue.centre_px[0], p.centre[1] + p.laue.centre_px[1])
            draw.circle(rgb, at, p.laue.radius_px, draw.MAGENTA)
        draw.circle(rgb, p.centre, 7, draw.RED)
        draw.write_png(a.png, rgb)
    return {**out, "warnings": warnings}, lines + [f"WARNING: {w}" for w in warnings]


def _repeat(a: argparse.Namespace) -> tuple[dict, list[str]]:
    frames = [_load(f) for f in a.frames]
    found = repeated_reflections(frames, r_min_px=a.r_px[0], r_max_px=a.r_px[1])
    rows = [{**asdict(s), "d_a": a.camera_constant / s.r_px} for s in found.reflections]
    lines = [(f"{len(rows)} reflections in all {len(frames)} frames; "
             f"by chance {found.by_chance[0]} and {found.by_chance[1]}")]
    lines += [f"  d {s['d_a']:6.2f} A at {s['azimuth_deg']:+6.1f} deg   z {s['z']:5.1f}, "
              f"mate {s['mate_z']:5.1f}" for s in rows]
    if a.png:
        rgb = draw.stretched(np.mean(frames, axis=0))
        for s in found.reflections:
            draw.circle(rgb, (s.row, s.column), 8, draw.GREEN)
        draw.circle(rgb, found.centre, 7, draw.RED)
        draw.write_png(a.png, rgb)
    return {"centre": found.centre, "reflections": rows, "by_chance": found.by_chance}, lines


def _cell(a: argparse.Namespace) -> Cell:
    return Cell(*a.cell, conditions=tuple(a.condition))


def _zones(a: argparse.Namespace) -> tuple[dict, list[str]]:
    ranked = match_zones(_cell(a), a.d1, a.d2, a.angle, max_index=a.max_index,
                         scale_tol=a.scale_tol)
    fits = sum(m.fits for m in ranked)
    lines = [f"{fits} of {len(ranked)} zones fit"]
    lines += [f"  {'fits' if m.fits else '    '} [{m.zone[0]} {m.zone[1]} {m.zone[2]}] from "
              f"{m.hkl[0]} and {m.hkl[1]}: ratio off {m.ratio_error:.1%}, angle off "
              f"{m.angle_error_deg:.1f} deg, scale {m.scale:.3f}" for m in ranked[:10]]
    return {"fit": fits, "zones_tried": len(ranked), "best": [asdict(m) for m in ranked[:10]]}, lines


def _pairs(a: argparse.Namespace) -> tuple[dict, list[str]]:
    checks = []
    for text in a.check:
        d, _, ij = text.partition(":")
        i, j = (int(x) for x in ij.split(","))
        checks.append((float(d), i, j))
    found = match_pairs(_cell(a), a.da, a.db, a.angle, scale=tuple(a.scale), tol=a.tol,
                        angle_tol_deg=a.angle_tol, checks=tuple(checks))
    zones = sorted({m.zone for m in found}, key=lambda z: sum(x * x for x in z))
    lines = [f"{len(found)} pairs, in {len(zones)} zones"]
    lines += [f"  A {m.a}, B {m.b}: zone {m.zone}, scale {m.scale:.3f}, {m.angle_deg:.1f} deg"
              for m in found[:10]]
    return {"pairs": [asdict(m) for m in found], "zones": zones}, lines


def _beam(a: argparse.Namespace) -> tuple[dict, list[str]]:
    shapes = [(f.name, beam_shape(_load(f))) for f in a.frames]
    lines = [f"{name}: {s.major_px:.2f} x {s.minor_px:.2f} px, ellipticity {s.ellipticity:.2f}, "
             f"long axis {s.axis_deg:+.0f} deg{', CLIPPED: too large' * s.clipped}"
             for name, s in shapes]
    return {"frames": [{"frame": n, **asdict(s), "clipped": s.clipped} for n, s in shapes]}, lines


def _stig(a: argparse.Namespace) -> tuple[dict, list[str]]:
    points = [tuple(float(x) for x in text.split(":")) for text in a.points]
    if any(len(p) != 3 for p in points):
        raise ValueError("write each point as value:ellipticity:axis")
    value = stigmator_zero(points)
    return {"value": value}, [f"the 000 is round at {value:+.4f}"]


def _hexagonal(a: argparse.Namespace) -> tuple[dict, list[str]]:
    image = np.mean([_load(f) for f in a.frames], axis=0)
    h = read_hexagonal(image, a.r100, fixed=a.fixed, least_counts=a.least_counts)
    out = {"centre": h.centre, "r100_measured": h.r100_measured, "halo": h.halo,
           "one_grain": h.one_grain}
    lines = [(f"{{100}} at {h.r100.radius_px:.1f} px "
             f"({'measured' if h.r100_measured else 'as given'}), halo {h.halo:.1f} counts")]
    for name, ring in (("100", h.r100), ("110", h.r110)):
        order, turn = ring.six_fold
        out[name] = {**asdict(ring), "counts": ring.counts, "six_fold": order, "turn_deg": turn}
        lines.append(f"{{{name}}}: {len(ring.spots)} spots, {ring.counts:.0f} counts, six-fold "
                     f"{order:.2f} at {turn:.0f} deg: "
                     + " ".join(f"{s.angle_deg:.0f}" for s in ring.spots))
    lines.append("one six-fold set: one grain" if h.one_grain else
                 "not one clean six-fold set: several grains, too weak, or no layer")
    if a.png:
        rgb = draw.stretched(image)
        for ring in (h.r100, h.r110):
            draw.circle(rgb, h.centre, ring.radius_px, draw.YELLOW)
        draw.write_png(a.png, rgb)
    return out, lines


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    run = {"pattern": _pattern, "repeat": _repeat, "zones": _zones, "pairs": _pairs,
           "beam": _beam, "stig": _stig, "hexagonal": _hexagonal}[a.command]
    try:
        result, lines = run(a)
    except (NoReading, ValueError, OSError) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}) if a.json else
              f"saedread: {error}", file=sys.stdout if a.json else sys.stderr)
        return 2
    print(json.dumps({"status": "done", **result}) if a.json else "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
