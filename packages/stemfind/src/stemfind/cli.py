"""Find a place or a feature in saved STEM and TEM frames.

    stemfind holes   OLD.npy NEW.npy --at X Y        the same place after the image turned
    stemfind follow  FRAME.npy FRAME.npy ... --at X Y     one particle through a series
    stemfind lattice FRAME.npy --field-nm F          spacings and angles of one particle
    stemfind beam    FRAME.npy --nm-per-px S         the TEM beam's edge: in view, size, sharpness
    stemfind windows FRAME.npy [FRAME.npy ...]       a chip's thin windows and their holes
    stemfind map     WINDOWS.json SEEN.json ...      where those holes are on the stage

Frames are 2D NumPy files. It reads files and prints; nothing talks to a microscope. With --json
each prints one JSON object. Exit status: 0 it found it, 2 it did not, or not clearly.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .beam import find_beam
from .follow import follow
from .holes import dark_holes, match_holes
from .image import NotFound
from .lattice import fcc_reflections, read_lattice
from .mapfit import fit_map, group_shift, start_map, to_stage
from .windows import find_windows

Answer = tuple[bool, dict, list[str]]  # found clearly, for --json, for people


def _frame(path: Path) -> np.ndarray:
    a = np.load(path, allow_pickle=False)
    if a.ndim != 2:
        raise NotFound(f"{path} holds an array of shape {a.shape}, not one frame")
    return a.astype(float)


def _holes(a: argparse.Namespace) -> Answer:
    old, new = (dark_holes(_frame(p), min_area=a.min_area) for p in (a.old, a.new))
    m = match_holes(old, new, scales=tuple(a.scales))
    x, y = m.carry(*a.at)
    lines = [f"{len(old)} holes in the old frame, {len(new)} in the new, {len(m.pairs)} paired",
             f"turn {m.turn_deg:+.1f} deg (y down), scale {m.scale:.3f}, rms {m.rms_px:.1f} px",
             f"({a.at[0]:.1f}, {a.at[1]:.1f}) is at ({x:.1f}, {y:.1f}) in the new frame"]
    if not m.clear:
        why = ("only two holes" if len(m.pairs) < 3 else
               f"another pairing fits with rms {m.rival_rms_px:.1f} px")
        lines.append(f"NOT CLEAR: {why}")
    if m.mirror_rms_px is not None and m.mirror_rms_px < 3 * max(m.rms_px, 1.0):
        lines.append(f"a mirrored pairing fits too, rms {m.mirror_rms_px:.1f} px: the holes alone "
                     "cannot tell")
    return m.clear, {"x": x, "y": y, "clear": m.clear, **asdict(m),
                     "old_holes": [asdict(c) for c in old],
                     "new_holes": [asdict(c) for c in new]}, lines


def _follow(a: argparse.Namespace) -> Answer:
    if len(a.frames) < 2:
        raise NotFound("two frames or more are needed")
    if a.tilts and len(a.tilts) != len(a.frames):
        raise NotFound(f"{len(a.tilts)} tilts for {len(a.frames)} frames")
    steps = follow(map(_frame, a.frames), tuple(a.at), tilts_deg=a.tilts, half_px=a.half_px,
                   search_px=a.search_px, blob_px=tuple(a.blob_px))
    lines = [f"{p.name}: ({s.x:.1f}, {s.y:.1f}), ncc {s.ncc:.2f}, runner-up {s.rival_ncc:.2f}"
             + ("" if s.sure else f"  STOPPED: {s.by}")
             for p, s in zip(a.frames[1:], steps, strict=False)]
    whole = len(steps) == len(a.frames) - 1 and steps[-1].sure
    return whole, {"whole": whole, "steps": [asdict(s) for s in steps]}, lines


def _lattice(a: argparse.Namespace) -> Answer:
    r = read_lattice(_frame(a.frame), a.field_nm, at=a.at, crop_nm=a.crop_nm, d_nm=tuple(a.d_nm),
                     chance=a.chance)
    lines = [(f"crop of {r.crop_nm:.1f} nm at ({r.x}, {r.y}), {r.nm_per_px * 1000:.1f} pm a pixel; "
             f"noise alone passes {r.limit:.0f}x once in {1 / a.chance:.0f} crops")]
    spots = []
    for s in r.reflections:
        spot = {**asdict(s), "local": s.is_local(r.limit)}
        text = f"  d {s.d_nm:.4f} nm at {s.angle_deg:5.1f} deg, {s.strength:.0f}x its ring"
        if a.fcc_a_nm:
            name, d = min(fcc_reflections(a.fcc_a_nm).items(), key=lambda q: abs(q[1] - s.d_nm))
            spot |= {"nearest": name, "ratio": s.d_nm / d}
            text += f", {s.d_nm / d:.3f} of {name}"
        if not spot["local"]:
            text += f"  ALSO OFF THE PARTICLE, {s.elsewhere:.0f}x: the scan or the film"
        spots.append(spot)
        lines.append(text)
    lines += [f"  {i + 1} to {j + 1}: {t:.1f} deg" for i, j, t in r.angles()]
    good = any(s["local"] for s in spots)
    if not good:
        lines.append("no lattice of the particle's own over the noise")
    return good, {**asdict(r), "reflections": spots, "angles": r.angles()}, lines


def _beam(a: argparse.Namespace) -> Answer:
    b = find_beam(_frame(a.frame))
    out = {**asdict(b), "round_edge": b.round_edge}
    if b.circle is None:
        return False, out, ["the beam fills the field: its edge is not in the frame"]
    c, um = b.circle, a.nm_per_px / 1000
    across = 2 * (b.radius_px or c.r) * um
    out |= {"diameter_um": across,
            "width_nm": None if b.width_px is None else b.width_px * a.nm_per_px}
    lines = [(f"{across:.2f} um across at ({c.x:.0f}, {c.y:.0f}) px; {100 * c.seen:.0f} % of "
             f"its edge in the frame, {100 * b.lit:.0f} % of the frame lit"),
             "the edge's width could not be read" if b.width_px is None else
             f"the edge falls from 90 to 10 % in {b.width_px:.1f} px, {out['width_nm']:.0f} nm"]
    if not b.round_edge:
        lines.append(f"NOT A CIRCLE: its points scatter {c.rms_px:.1f} px. A window's edge?")
    return b.round_edge, out, lines


def _windows(a: argparse.Namespace) -> Answer:
    found = find_windows(np.mean([_frame(p) for p in a.frames], axis=0),
                         min_area_px=a.min_area_px, min_hole_px=a.min_hole_px)
    lines = []
    for w in found:
        lines.append(f"{w.name} at ({w.x:.0f}, {w.y:.0f}), {w.width_px} x {w.height_px} px, film "
                     f"{w.film:.0f} counts" + (", OPEN" if w.is_open else ""))
        lines += [f"   {w.name}{n} at ({h.x:.1f}, {h.y:.1f}), {h.d_px:.1f} px across"
                  + ("" if h.open is None else f", {h.open:.2f} of open")
                  for n, h in enumerate(w.holes, 1)]
    out = {"windows": [asdict(w) for w in found]}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return bool(found), out, lines or ["no window found"]


def _map(a: argparse.Namespace) -> Answer:
    holes = [(f"{w['name']}{n}", w["name"], h["x"], h["y"])
             for w in json.loads(a.windows.read_text(encoding="utf-8"))["windows"]
             for n, h in enumerate(w["holes"], 1)]
    seen = np.array(json.loads(a.seen.read_text(encoding="utf-8")), float).reshape(-1, 2)
    if not holes or not len(seen):
        raise NotFound(f"{len(holes)} holes on the map and {len(seen)} sightings")
    points = np.array([h[2:] for h in holes])
    start = start_map(tuple(a.centre_px), tuple(a.centre_um), a.nm_per_px, y_up=a.stage_y == "up",
                      turn_deg=a.turn_deg)
    fit = fit_map(points, seen, start)
    where = to_stage(points, fit.matrix)
    lines = [(f"{fit.matched} holes matched, residual {fit.median_um:.2f} um median, "
             f"{fit.worst_um:.2f} worst; {fit.nm_per_px:.2f} nm a pixel, +x at "
             f"{fit.turn_deg:+.2f} deg")]
    shifts = {}
    for name in dict.fromkeys(h[1] for h in holes):
        mine = np.array([h[1] == name for h in holes])
        n, t = group_shift(where[mine], seen)
        if n >= max(2, mine.sum() / 2) and np.hypot(*t) > a.min_shift_um:
            shifts[name] = t.tolist()
            where[mine] += t
            lines.append(f"window {name}: {t[0]:+.2f} {t[1]:+.2f} um more, {n} of {mine.sum()} "
                         "holes")
    lines += [f"   {h[0]} at ({x:.2f}, {y:.2f}) um" for h, (x, y) in zip(holes, where, strict=True)]
    return True, {"matrix": fit.matrix.tolist(), "matched": fit.matched, "median_um": fit.median_um,
                  "worst_um": fit.worst_um, "nm_per_px": fit.nm_per_px, "turn_deg": fit.turn_deg,
                  "window_shifts_um": shifts,
                  "holes_um": {h[0]: w.tolist() for h, w in zip(holes, where, strict=True)}}, lines


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stemfind", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        p.set_defaults(run=run)
        return p

    def at(p: argparse.ArgumentParser, *, required: bool, text: str) -> None:
        p.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), required=required, help=text)

    p = command("holes", _holes, "carry a point across a turn of the image by the film's holes")
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    at(p, required=True, text="the point, in the old frame's pixels")
    p.add_argument("--scales", type=float, nargs=2, default=(0.85, 1.15), metavar=("LOW", "HIGH"),
                   help="bounds on new pixels per old pixel")
    p.add_argument("--min-area", type=float, default=0.003,
                   help="the smallest hole, as a share of the frame")

    p = command("follow", _follow, "follow a marked particle from frame to frame")
    p.add_argument("frames", type=Path, nargs="+")
    at(p, required=True, text="the particle, in the first frame's pixels")
    p.add_argument("--tilts", type=float, nargs="+", help="one tilt (deg) a frame: the last step "
                   "then predicts the next")
    p.add_argument("--half-px", type=int, default=90, help="half the side of the square matched")
    p.add_argument("--search-px", type=float, default=400, help="the farthest move in one step")
    p.add_argument("--blob-px", type=float, nargs=2, default=(2.0, 7.0), metavar=("SMALL", "LARGE"),
                   help="the Gaussian widths between which the particles lie")

    p = command("lattice", _lattice, "the lattice spacings and angles of one particle")
    p.add_argument("frame", type=Path)
    p.add_argument("--field-nm", type=float, required=True, help="the width of the frame")
    at(p, required=False, text="the particle; default: the brightest place")
    p.add_argument("--crop-nm", type=float, default=20.0)
    p.add_argument("--d-nm", type=float, nargs=2, default=(0.10, 0.40), metavar=("LOW", "HIGH"))
    p.add_argument("--chance", type=float, default=0.01, help="of a false peak from noise, a crop")
    p.add_argument("--fcc-a-nm", type=float, help="compare with an fcc metal of this cell")

    p = command("beam", _beam, "the edge of the TEM beam on a camera frame")
    p.add_argument("frame", type=Path)
    p.add_argument("--nm-per-px", type=float, required=True)

    p = command("windows", _windows, "the thin windows of a chip and the holes in them")
    p.add_argument("frames", type=Path, nargs="+", help="frames of one view; their mean is used")
    p.add_argument("--min-area-px", type=int, default=400, help="the smallest window")
    p.add_argument("--min-hole-px", type=float, default=6.0, help="the smallest hole's diameter")
    p.add_argument("--out", type=Path, help="write the windows here, for `map`")

    p = command("map", _map, "fit where the windows' holes are on the stage")
    p.add_argument("windows", type=Path, help="what `windows --out` wrote")
    p.add_argument("seen", type=Path, help="JSON: [[x, y], ...], stage um of holes seen close up")
    p.add_argument("--nm-per-px", type=float, required=True, help="the map's nominal scale")
    p.add_argument("--centre-px", type=float, nargs=2, required=True, metavar=("X", "Y"))
    p.add_argument("--centre-um", type=float, nargs=2, required=True, metavar=("X", "Y"),
                   help="the stage position of --centre-px")
    p.add_argument("--stage-y", choices=("up", "down"), required=True,
                   help="which way stage y grows in the frame")
    p.add_argument("--turn-deg", type=float, default=0.0, help="the map's +x on the stage")
    p.add_argument("--min-shift-um", type=float, default=0.3,
                   help="a window's own shift is used from here on")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        found, out, lines = a.run(a)
    except (NotFound, OSError, ValueError, KeyError) as e:
        found, out, lines = False, {"error": str(e)}, [f"stemfind: {e}"]
    if a.json:
        print(json.dumps({"found": found, **out}, default=float))
    else:
        print("\n".join(lines))
    return 0 if found else 2


if __name__ == "__main__":
    sys.exit(main())
