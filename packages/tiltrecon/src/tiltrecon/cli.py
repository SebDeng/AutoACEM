"""A small-particle tilt series to a volume, and what changed between two of its results.

    tiltrecon volume  SERIES.json --out VOL.npy [--axis-deg A]      the volume, and VOL.json beside it
    tiltrecon lattice --a DETAIL SHAPE --b DETAIL SHAPE --pixel-a P two pictures at one tilt
    tiltrecon shape   A.npy B.npy --voxel-a V                       two volumes on one axis
    tiltrecon demo    DIR                                           write a synthetic series to try

Pictures and volumes are .npy files. With --json each command prints one JSON object. Exit status: 0
it did what it set out to, 2 it could not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import change, sim, volumes
from .errors import NoResult
from .tomogram import tomogram


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tiltrecon", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        return p

    p = command("volume", "a tilt series to a volume")
    p.add_argument("series", type=Path, help="JSON: pixel_a and tilts, each deg, shape, detail")
    p.add_argument("--out", type=Path, required=True, help="the volume (.npy); its record goes beside")
    p.add_argument("--axis-deg", type=float,
                   help="the direction in the pictures, from x towards y, about which a positive tilt "
                        "is a right-hand turn; left out, it is scanned for, modulo 180 deg")
    p.add_argument("--channel", choices=("hybrid", "shape", "detail"), default="hybrid",
                   help="shape below and detail above the blur (default), or one alone")
    p.add_argument("--blur-a", type=float, default=8.0, help="sigma that splits the two channels")
    p.add_argument("--scale", type=float, help="detail units per shape unit, instead of a fit")
    p.add_argument("--bin", type=int, default=1, help="average blocks of this many pixels first")
    p.add_argument("--iters", type=int, default=80)
    p.add_argument("--rounds", type=int, default=2, help="times the pictures are moved onto the volume")
    p.add_argument("--no-mass-norm", action="store_true", help="keep each tilt's own intensity")
    p = command("lattice", "what changed between two lattice pictures at one tilt")
    for side in "ab":
        p.add_argument(f"--{side}", type=Path, nargs=2, required=True, metavar=("DETAIL", "SHAPE"))
    p.add_argument("--pixel-a", type=float, required=True)
    p.add_argument("--fast-axis-deg", type=float,
                   help="the fast scan direction, from x towards y; without it no turn is given")
    p.add_argument("--blur-a", type=float, default=4.0, help="sigma of the slow part taken off")
    p.add_argument("--patch-a", type=float, default=16.0)
    p.add_argument("--search-a", type=float, default=1.0,
                   help="a patch's search radius: below half the lattice spacing")
    p = command("shape", "whether the outer shape changed between two volumes")
    p.add_argument("volumes", type=Path, nargs=2, metavar=("A", "B"))
    p.add_argument("--voxel-a", type=float, required=True, help="of both volumes")
    p.add_argument("--lowpass-nm", type=float, default=1.2, help="FWHM of the blur of both")
    p = command("demo", "write a synthetic tilt series with a known answer")
    p.add_argument("out", type=Path)
    return ap


def _picture(path: Path, ndim: int = 2) -> np.ndarray:
    a = np.load(path, allow_pickle=False)
    if a.ndim != ndim:
        raise ValueError(f"{path}: {a.ndim} axes, not {ndim}")
    return a.astype(float)


def _volume(a: argparse.Namespace) -> tuple[dict, list[str]]:
    told = json.loads(a.series.read_text(encoding="utf-8"))
    at, tilts = a.series.parent, told["tilts"]
    vol, rec = tomogram(
        [_picture(at / t["shape"]) for t in tilts],
        [_picture(at / t["detail"]) if t.get("detail") else None for t in tilts],
        [t["deg"] for t in tilts], float(told["pixel_a"]),
        axis_deg=a.axis_deg, channel=a.channel, bin_px=a.bin, blur_a=a.blur_a, iters=a.iters,
        rounds=a.rounds, mass_norm=not a.no_mass_norm, scale=a.scale,
    )
    out = a.out.with_suffix(".npy")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, vol.astype(np.float32))
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    edge = sum(t["touches_edge"] for t in rec["tilts"])
    lines = [
        f"{len(rec['tilts'])} tilts, voxel {rec['voxel_a']:.3f} A",
        f"axis {rec['axis_deg']:.1f} deg ({rec['axis_from']})",
        f"mismatch {rec['mismatch']:.3f}, mass spread {100 * rec['mass_spread']:.1f} %",
        f"across the axis about {rec['resolution_across_a']:.0f} A at best",
        f"missing wedge {rec['missing_wedge_deg']:.0f} deg",
        *(f"left out {t['deg']:+.1f} deg: {t['why']}" for t in rec["left_out"]),
        *([f"{edge} tilts have the particle at the picture's edge"] if edge else []),
        f"wrote {out}",
    ]
    return rec | {"volume": str(out)}, lines


def _lattice(a: argparse.Namespace) -> tuple[dict, list[str]]:
    one, two = ((_picture(d), _picture(s)) for d, s in (a.a, a.b))
    n = change.compare(one, two, a.pixel_a, fast_axis_deg=a.fast_axis_deg, blur_a=a.blur_a,
                       patch_a=a.patch_a, search_a=a.search_a).numbers
    low = 100 * n["low_corr_fraction"]
    lines = [f"correlation in the particle {n['corr_in_particle']:.2f}, below 0.5 on {low:.0f} %"]
    if n["fitted"]:
        turn = "" if n["turn_deg"] is None else f"; in-plane turn {n['turn_deg']:+.2f} deg"
        lines.append(f"patches still off by {n['left_rms_a']:.2f} A rms, {n['left_max_a']:.2f} at "
                     f"most{turn}")
    else:
        lines.append(f"no fit: {n['patches_used']} of {n['patches']} patches match; the correlation "
                     "is after a plain shift")
    return n, lines


def _shape(a: argparse.Namespace) -> tuple[dict, list[str]]:
    one, two = (_picture(p, 3) for p in a.volumes)
    r = volumes.compare(one, two, a.voxel_a / 10, a.lowpass_nm)
    lines = [f"Dice {r['dice']:.3f}, correlation {r['corr']:.3f}",
             f"rms difference {r['rms_diff']:.3f} of the mean density"]
    for side in "ab":
        s = r[side]
        cut = "; the box cuts it" if s["touches_box"] else ""
        lines.append(f"{side}: {s['volume_nm3']:.1f} nm^3, diameter {s['diameter_nm']:.2f} nm, widths "
                     + " x ".join(f"{w:.2f}" for w in s["widths_nm"]) + f" nm{cut}")
    return r, lines


def _demo(a: argparse.Namespace) -> tuple[dict, list[str]]:
    s = sim.series()
    a.out.mkdir(parents=True, exist_ok=True)
    tilts = []
    for k, (shape, detail, deg) in enumerate(zip(s.shapes, s.details, s.tilts_deg, strict=True)):
        tilts.append({"deg": deg, "shape": f"shape_{k:02d}.npy", "detail": f"detail_{k:02d}.npy"})
        np.save(a.out / tilts[-1]["shape"], shape.astype(np.float32))
        np.save(a.out / tilts[-1]["detail"], detail.astype(np.float32))
    path = a.out / "series.json"
    path.write_text(json.dumps({"pixel_a": 1.0, "tilts": tilts}, indent=1), encoding="utf-8")
    np.save(a.out / "truth.npy", s.volume.astype(np.float32))
    made = {"series": str(path), "truth": str(a.out / "truth.npy"), "axis_deg": s.axis_deg}
    return made, [f"wrote {path}; the true axis is at {s.axis_deg:.0f} deg, the true volume truth.npy",
                  f"next: tiltrecon volume {path} --blur-a 4 --out {a.out / 'volume.npy'}"]


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    run = {"volume": _volume, "lattice": _lattice, "shape": _shape, "demo": _demo}[a.command]
    try:
        result, lines = run(a)
    except (NoResult, OSError, ValueError, KeyError) as e:
        why = f"{type(e).__name__}: {e}" if isinstance(e, KeyError) else str(e)
        print(json.dumps({"ok": False, "error": why}) if a.json else why,
              file=sys.stdout if a.json else sys.stderr)
        return 2
    ok = result.get("fitted", True)
    print(json.dumps({"ok": ok, **result}) if a.json else "\n".join(lines))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
