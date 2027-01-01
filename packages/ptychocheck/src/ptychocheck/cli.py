"""Is a ptychographic reconstruction real?

    ptychocheck raster MODEL --dmin D --dmax D [--patterns DATA --flip-ud yes|no]  raster or not
    ptychocheck overlap MODEL DATA --dmin D --dmax D --flip-ud yes|no   true peak or aliased copy
    ptychocheck frc A B                     two scans of one field: the resolution that is real
    ptychocheck halves A B --dmin D --dmax D       two halves of one scan: do their phases close
    ptychocheck scan MODEL                         the raster the position refinement ended with
    ptychocheck probe MODEL --kv KV                the probe's aberrations from its far field
    ptychocheck synth OUT ...                      a synthetic set at a chosen dose

MODEL is a PtyRAD .hdf5, an .npz (phase, dx_a, positions, scan_shape, window_px, probe) or, for frc
and halves, a phase .npy with --dx. Everything is offline. Exit status: 0 it gave an answer, good or
bad; 2 it could not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .frc import frc_pair
from .halves import compare_halves
from .patterns import disc_check, mean_pattern, overlap_test
from .probe import fit_probe
from .raster import harmonics, raster_test, scan_basis, scan_report, verdict
from .recon import load, load_patterns
from .synth import control


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ptychocheck",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        return p

    def band(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dmin", type=float, required=True, help="the finest spacing looked at, A")
        p.add_argument("--dmax", type=float, required=True, help="the coarsest spacing, A")

    def pair(p: argparse.ArgumentParser) -> None:
        p.add_argument("a", type=Path)
        p.add_argument("b", type=Path)
        p.add_argument("--dx", type=float, help="the object pixel in A, for a bare .npy")

    def flip(p: argparse.ArgumentParser, required: bool) -> None:
        p.add_argument(
            "--flip-ud",
            choices=("yes", "no"),
            required=required,
            help="were the patterns' rows reversed for the reconstruction?",
        )

    p = command("raster", "the scan raster's print against the lattice peaks")
    p.add_argument("model", type=Path)
    band(p)
    p.add_argument("--patterns", type=Path, help="look for each lattice peak's disc in these")
    flip(p, False)
    p = command("overlap", "is a lattice peak of the object the one the patterns hold?")
    p.add_argument("model", type=Path)
    p.add_argument("patterns", type=Path)
    band(p)
    flip(p, True)
    p.add_argument("--top", type=int, default=4, help="how many peaks to test")
    p = command("frc", "Fourier ring correlation of two reconstructions")
    pair(p)
    p.add_argument("--fraction", type=float, default=0.6, help="side kept, over the object's")
    p.add_argument("--shift", type=float, nargs=2, metavar=("DY", "DX"), help="known shift, px")
    p.add_argument("--radius", type=float, default=0.0, help="search this far about --shift, px")
    p.add_argument("--mask-raster", action="store_true", help="leave the raster's harmonics out")
    p = command("halves", "Fourier phases of two half-scan reconstructions")
    pair(p)
    band(p)
    p = command("scan", "the raster of the refined positions")
    p.add_argument("model", type=Path)
    p = command("probe", "the aberrations of the strongest probe mode")
    p.add_argument("model", type=Path)
    p.add_argument("--kv", type=float, required=True)
    p.add_argument("--sign", type=int, choices=(-1, 1), help="far field = exp(i SIGN chi)")
    p = command("synth", "write patterns.npy and truth.npz of a synthetic set")
    p.add_argument("out", type=Path)
    p.add_argument("--scan", type=int, nargs=2, metavar=("SLOW", "FAST"), required=True)
    for name, text in (
        ("step-a", "scan step, A"),
        ("kv", "voltage"),
        ("conv-mrad", "probe semi-angle"),
        ("mrad-per-px", "detector scale"),
        ("defocus-a", "under focus is positive"),
        ("electrons", "electrons in each pattern"),
        ("lattice-a", "the test lattice's spacing"),
    ):
        p.add_argument(f"--{name}", type=float, required=True, help=text)
    p.add_argument("--window", type=int, default=128, help="detector px on a side")
    p.add_argument("--seed", type=int, default=0)
    return ap


def _run(a: argparse.Namespace) -> dict[str, Any]:
    if a.command == "raster":
        recon = load(a.model)
        result = raster_test(recon, a.dmin, a.dmax)
        if a.patterns:
            if a.flip_ud is None:
                raise ValueError("--patterns needs --flip-ud yes or no")
            data = load_patterns(a.patterns, recon.scan()[1])
            result = verdict(disc_check(result, data, a.flip_ud == "yes"))
        return result
    if a.command == "overlap":
        recon = load(a.model)
        data = load_patterns(a.patterns, recon.scan()[1])
        found, mean = raster_test(recon, a.dmin, a.dmax), mean_pattern(data)
        return {
            "peaks": [
                {
                    "d_a": p["d_a"],
                    "angle_deg": p["angle_deg"],
                    "amp_rad": p["amp_rad"],
                    **overlap_test(
                        data,
                        recon.scan()[1],
                        np.array(p["g_px"]),
                        np.array(found["basis_px"]),
                        found["window_px"],
                        recon.dx_a,
                        a.flip_ud == "yes",
                        mean,
                    ),
                }
                for p in found["lattice"][: a.top]
            ]
        }
    if a.command in ("frc", "halves"):
        one, two = load(a.a, a.dx), load(a.b, a.dx)
        if not np.isclose(one.dx_a, two.dx_a, rtol=1e-4):
            raise ValueError(f"the pixels differ: {one.dx_a:.5f} and {two.dx_a:.5f} A")
        if a.command == "halves":
            return compare_halves(one.phase, two.phase, one.dx_a, a.dmin, a.dmax)
        mask = None
        if a.mask_raster:
            bases = [scan_basis(*r.scan()[:2])[0] for r in (one, two)]
            mask = np.concatenate([harmonics(b, 0.5)[1] for b in bases])
        guess = None if a.shift is None else tuple(a.shift)
        return frc_pair(one.phase, two.phase, one.dx_a, a.fraction, guess, a.radius, raster=mask)
    if a.command == "scan":
        return scan_report(load(a.model))
    if a.command == "probe":
        recon = load(a.model)
        if recon.probe is None:
            raise ValueError(f"{a.model} holds no probe")
        return fit_probe(recon.probe, recon.dx_a, a.kv, a.sign)
    truth, frames, doses = control(
        tuple(a.scan),
        a.step_a,
        a.kv,
        a.conv_mrad,
        a.mrad_per_px,
        a.defocus_a,
        a.electrons,
        a.lattice_a,
        a.window,
        a.seed,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    data = np.lib.format.open_memmap(
        a.out / "patterns.npy",
        mode="w+",
        dtype=np.float32,
        shape=(*truth.scan_shape, a.window, a.window),
    )
    for k, frame in enumerate(frames):
        data[divmod(k, a.scan[1])] = frame
    data.flush()
    np.savez(
        a.out / "truth.npz",
        phase=truth.phase,
        dx_a=truth.dx_a,
        positions=truth.positions,
        scan_shape=truth.scan_shape,
        window_px=truth.window_px,
        probe=truth.probe,
    )
    return {
        "patterns": str(a.out / "patterns.npy"),
        "truth": str(a.out / "truth.npz"),
        "dx_a": truth.dx_a,
        "flip_ud": "no",
        **doses,
    }


def _text(value: Any, indent: int = 0) -> str:
    """A result for reading: a line a field, a line a row; the long curves are left to --json."""
    pad, lines = " " * indent, []
    for key, v in value.items():
        if isinstance(v, dict):
            lines += [f"{pad}{key}:", _text(v, indent + 2)]
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            lines += [f"{pad}{key}:"]
            lines += [
                f"{pad}  " + "  ".join(f"{k} {_short(x)}" for k, x in row.items()) for row in v
            ]
        elif not (isinstance(v, list) and len(v) > 12):
            lines.append(f"{pad}{key}: {_short(v)}")
    return "\n".join(lines)


def _short(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return "[" + ", ".join(_short(x) for x in v) + "]"
    return str(v)


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        result = _run(a)
    except (ValueError, OSError) as error:
        if a.json:
            print(json.dumps({"error": str(error)}))
        else:
            print(f"ptychocheck: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result) if a.json else _text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
