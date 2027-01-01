"""Maps and checks from one EMPAD 4D-STEM scan. Reads files and writes files.

    empadmap maps      RAW [--bf-radius-px R] [--window R0:R1,C0:C1]    bright, dark and total counts
    empadmap crystals  RAW [--smin S] [--tmin T]                        where lattice fringes show
    empadmap zone      RAW                                              where a bent crystal is on zone
    empadmap track     RAW --step-a S --mrad-per-px M                   lattice spacing and |defocus|
    empadmap focus     RAW RAW ... --nominal N N ...                    focus from the fringe period
    empadmap thickness RAW --mrad-per-px M --kv V --atoms 6:1 ...       thickness from counts kept
    empadmap dose      RAW RAW ... --dose-per-scan D --adu-per-e G      diffraction against dose
    empadmap rings     RAW --mrad-per-px M --kv V --d-a D D ...         Bragg disc edges, row by row
    empadmap noise     RAW --adu-per-e G                                detector noise per electron

With --json each prints one JSON object; --out writes the maps to an .npz file. Exit status: 0 it did
what it set out to, 2 it could not.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path

import numpy as np

from . import dose, fringes, noise, thickness, zone
from .crystals import crystal_map, crystal_regions
from .data import find_disc, load_empad, summed
from .maps import virtual_maps, window_pattern


def _span(text: str) -> tuple[int, int]:
    a, b = text.split(":")
    return int(a), int(b)


def _window(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    rows, cols = text.split(",")
    return _span(rows), _span(cols)


def _atoms(text: str) -> tuple[int, float]:
    z, n = text.split(":")
    return int(z), float(n)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="empadmap", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str, many: bool = False,
                out: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("raw", type=Path, nargs="+" if many else None, help="EMPAD raw file")
        p.add_argument("--shape", type=int, nargs=2, metavar=("SLOW", "FAST"),
                       help="the scan size, when the file name does not say it")
        p.add_argument("--json", action="store_true", help="print one JSON object")
        if out:
            p.add_argument("--out", type=Path, help="write the arrays here (.npz)")
        return p

    def angle(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mrad-per-px", type=float, required=True, help="the detector's angle scale")

    def fringe(p: argparse.ArgumentParser) -> None:
        p.add_argument("--smin", type=float, default=6.0, help="fringe score a position must reach")

    p = command("maps", "bright-field, dark-field and total counts at every scan position")
    p.add_argument("--bf-radius-px", type=float, help="the disc's radius, when it is a few pixels")
    p.add_argument("--window", type=_window, metavar="R0:R1,C0:C1",
                   help="also sum the pattern of this part of the scan")
    p = command("crystals", "where the defocused disc carries lattice fringes")
    p.add_argument("--smin", type=float, default=4.0, help="fringe score of a crystalline position")
    p.add_argument("--tmin", type=float, default=0.25,
                   help="least share of the vacuum's counts; 0.9 keeps thin places only")
    p.add_argument("--period-px", type=float, nargs=2, default=(4.9, 32.0), metavar=("MIN", "MAX"))
    p = command("zone", "where a bent crystal diffracts strongly and evenly")
    p.add_argument("--annulus", type=float, nargs=2, default=(1.15, 2.4), metavar=("IN", "OUT"),
                   help="in disc radii")
    p.add_argument("--scan-bin", type=int, default=2)
    p = command("track", "lattice spacing and |defocus| from how the fringes move", out=False)
    angle(p)
    fringe(p)
    p.add_argument("--step-a", type=float, required=True, help="the fast scan step, angstrom")
    p.add_argument("--ratio", type=float, default=1.0, help="the slow step over the fast step")
    p.add_argument("--d-a", type=float, nargs=2, default=(3.0, 40.0), metavar=("MIN", "MAX"),
                   help="list the spacings in this range")
    p = command("focus", "the objective setting that focuses a crystal, from its fringes' period at "
                "several settings (one field, one scan size)", many=True, out=False)
    fringe(p)
    p.add_argument("--nominal", type=float, nargs="+", required=True,
                   help="the objective setting of each scan, in any unit")
    p = command("thickness", "thickness from the counts kept inside the detector")
    angle(p)
    p.add_argument("--kv", type=float, required=True)
    p.add_argument("--atoms", type=_atoms, nargs="+", required=True, metavar="Z:N",
                   help="the formula unit, as atomic number:count")
    p.add_argument("--molar-mass", type=float, required=True, help="of that unit, g/mol")
    p.add_argument("--density", type=float, required=True, help="g/cm3")
    p.add_argument("--factors", type=Path, help="JSON, element -> {a: [..], b: [..]}, in the form of "
                   "Lobato and Van Dyck 2014; without it, screened Rutherford")
    p.add_argument("--vacuum", type=_window, metavar="R0:R1,C0:C1",
                   help="the part of the scan that sees no specimen")
    p.add_argument("--thin-nm", type=float, default=60.0, help="list patches up to this thickness")
    p = command("dose", "how the diffraction fades over repeated scans of one field", many=True,
                out=False)
    p.add_argument("--dose-per-scan", type=float, required=True, help="e/A2")
    p.add_argument("--adu-per-e", type=float, required=True, help="1 for a counted file")
    p.add_argument("--block", type=int, nargs=2, default=(8, 16), metavar=("ROWS", "COLS"))
    p = command("rings", "how sharp the pattern is where Bragg discs would end, by rows", out=False)
    angle(p)
    p.add_argument("--kv", type=float, required=True)
    p.add_argument("--d-a", type=float, nargs="+", required=True, help="spacings, angstrom")
    p.add_argument("--rows", type=_span, nargs="+", metavar="R0:R1", help="default: the whole scan")
    p = command("noise", "the detector's noise power per electron inside the disc")
    p.add_argument("--adu-per-e", type=float, required=True, help="1 for a counted file")
    p.add_argument("--half-px", type=int, default=30, help="half the box's width")
    return ap


def _open(a: argparse.Namespace, path: Path) -> np.ndarray:
    return load_empad(path, a.shape and tuple(a.shape))


def _save(a: argparse.Namespace, **arrays: np.ndarray) -> None:
    if a.out:
        with a.out.open("wb") as fh:
            np.savez_compressed(fh, **arrays)


def _arrays(found: object) -> dict[str, np.ndarray]:
    return {f.name: v for f in fields(found) if isinstance(v := getattr(found, f.name), np.ndarray)}


def _maps(a: argparse.Namespace) -> dict:
    data = _open(a, a.raw)
    m = virtual_maps(data, a.bf_radius_px)
    arrays = _arrays(m)
    out = {"scan": data.shape[:2], "disc": m.disc, "counts_per_pattern": m.total.mean(),
           "counts_p1_p99": np.percentile(m.total, [1, 99]), "brightest_pixel": m.brightest_pixel,
           "bright_share": m.bright.sum() / m.total.sum(), "dark_share": m.dark.sum() / m.total.sum()}
    if a.window:
        arrays["window"] = window_pattern(data, *a.window)
        out["window_counts"] = arrays["window"].sum()
    _save(a, **arrays)
    return out


def _crystals(a: argparse.Namespace) -> dict:
    found = crystal_map(_open(a, a.raw), tuple(a.period_px))
    _save(a, **_arrays(found))
    seen = found.score[found.transmission >= a.tmin]
    return {"disc": found.disc, "score_median": np.median(seen) if seen.size else None,
            "crystalline": found.crystalline(a.smin, a.tmin).sum(),
            "regions": crystal_regions(found, a.smin, a.tmin)}


def _zone(a: argparse.Namespace) -> dict:
    found = zone.zone_map(_open(a, a.raw), tuple(a.annulus), a.scan_bin)
    _save(a, **_arrays(found))
    return {"disc": found.disc, "fraction_median": np.median(found.fraction),
            "candidates": zone.candidates(found)}


def _track(a: argparse.Namespace) -> dict:
    data = _open(a, a.raw)
    found = crystal_map(data)
    t = fringes.track(data, found.disc, found.crystalline(a.smin, 0.0), step_a=a.step_a,
                      mrad_per_px=a.mrad_per_px, slow_over_fast=a.ratio, d_range_a=tuple(a.d_a))
    return {"positions": t.positions, "period_px": t.peak.period_px, "angle_deg": t.peak.angle_deg,
            "cycles_per_step": t.cycles_per_step, "coherence": t.coherence, "contrast": t.contrast,
            "aliases": t.aliases}


def _focus(a: argparse.Namespace) -> dict:
    if len(a.nominal) != len(a.raw):
        raise ValueError(f"{len(a.raw)} scans need as many --nominal values, not {len(a.nominal)}")
    scans = [_open(a, path) for path in a.raw]
    if len({data.shape for data in scans}) > 1:
        raise ValueError("the scans must have one size and one field")
    found = [crystal_map(data) for data in scans]
    keep = np.logical_and.reduce(
        [f.crystalline(a.smin, 0.0)
         & (np.abs((f.angle_deg - found[0].angle_deg + 90) % 180 - 90) < 10) for f in found])
    peaks = [fringes.fringe_period(d, f.disc, keep) for d, f in zip(scans, found, strict=True)]
    at, misfit = fringes.focus_line(a.nominal, [p.period_px for p in peaks])
    return {"positions": keep.sum(), "focus_nominal": at, "misfit": misfit, "scans": [
        {"nominal": n, "from_focus": n - at, "period_px": p.period_px, "angle_deg": p.angle_deg}
        for n, p in zip(a.nominal, peaks, strict=True)]}


def _thickness(a: argparse.Namespace) -> dict:
    factor = thickness.screened_rutherford
    if a.factors:
        table = json.loads(a.factors.read_text(encoding="utf-8"))
        try:
            table = table.get("elements", table)
            factor = thickness.tabulated({int(z): (e["a"], e["b"]) for z, e in table.items()})
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f"{a.factors} is not a table of element -> a, b") from error
    found = thickness.thickness_map(
        _open(a, a.raw), a.mrad_per_px,
        lambda edge: thickness.mean_free_path_nm(dict(a.atoms), a.molar_mass, a.density, edge, a.kv,
                                                 factor),
        a.vacuum and tuple(slice(*span) for span in a.vacuum))
    _save(a, **_arrays(found))
    return {"disc": found.disc, "edge_mrad": found.edge_mrad,
            "mean_free_path_nm": found.mean_free_path_nm, "vacuum_counts": found.vacuum,
            "black_positions": np.isnan(found.transmission).sum(),
            "thickness_nm_p5_p50_p95": np.nanpercentile(found.thickness_nm, [5, 50, 95]),
            "thin_patches": thickness.thin_patches(found, a.thin_nm)}


def _dose(a: argparse.Namespace) -> dict:
    scans = [dose.pattern_summary(_open(a, p), a.adu_per_e, tuple(a.block)) for p in a.raw]
    return {"scans": dose.fading(scans, a.dose_per_scan)}


def _rings(a: argparse.Namespace) -> dict:
    data = _open(a, a.raw)
    disc = find_disc(summed(data))
    return {"disc": disc, "blocks": [
        {"rows": rows, "edges": dose.ring_edges(
            window_pattern(data, rows, (0, data.shape[1])), disc, a.d_a, a.mrad_per_px, a.kv)}
        for rows in a.rows or [(0, data.shape[0])]]}


def _noise(a: argparse.Namespace) -> dict:
    k, power, mean = noise.noise_power(_open(a, a.raw), a.adu_per_e, a.half_px)
    _save(a, k=k, noise_power=power)
    return {"electrons_per_px": mean, "psf_std_px": noise.psf_std(k, power), "k": k,
            "noise_power": power}


def _plain(value: object) -> object:
    """What JSON can hold: no numpy types, no dataclass, and no NaN."""
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray | list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{value:.6g}") if np.isfinite(value) else None
    return value


def _lines(result: dict) -> list[str]:
    """The result as text: a line a number, and a line a row of each table."""
    out = []
    for name, value in result.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            out.append(f"{name}:")
            out += ["  " + "  ".join(f"{k} {json.dumps(v)}" for k, v in row.items())
                    for row in value]
        else:
            out.append(f"{name}: {json.dumps(value)}")
    return out


_COMMANDS = {"maps": _maps, "crystals": _crystals, "zone": _zone, "track": _track, "focus": _focus,
             "thickness": _thickness, "dose": _dose, "rings": _rings, "noise": _noise}


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        result = _plain(_COMMANDS[a.command](a))
    except (ValueError, OSError) as error:
        if a.json:
            print(json.dumps({"ok": False, "error": str(error)}))
        else:
            print(f"empadmap {a.command}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, **result}) if a.json else "\n".join(_lines(result)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
