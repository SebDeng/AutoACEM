"""What an EMPAD 4D-STEM scan says about its own calibration.

    empadcal moved   RAW                                           did the beam move at all?
    empadcal disc    RAW|PATTERN.npy [--alpha-mrad A]              radius, clipping, angle per pixel
    empadcal bragg   RAW|PATTERN.npy --ht-kv V --mrad-per-px M --d-nm D ...   the same from a crystal
    empadcal lattice FRAME.npy --field-nm F [--d-nm D]             is the STEM frame's scale right?
    empadcal ruler   RAW FRAME.npy --field-nm F --nominal-step-nm S   the scan's steps, from a frame
    empadcal thon    RAW --ht-kv V --mrad-per-px M --focus under   the scan's steps, from a film
    empadcal shadow  RAW --ht-kv V --mrad-per-px M --step-nm S --rotation-deg R   C10 and C12
    empadcal parallax RAW --mrad-per-px M --step-nm S              C10, C12, rotation, near focus

Files only: no command touches a microscope. With --json each prints one JSON object. Exit status:
0 it has an answer, 2 it has none (for `moved`: also "no structure" and "no beam"; for `parallax`:
also an answer that is not trusted).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .bragg import find_reflections, mrad_per_px, nearest_spacing
from .data import DISC_FRAMES, dark_field, find_disc, load_empad, load_image, mean_pattern
from .edge import fit_edge
from .errors import NoAnswer
from .geometry import Defocus, Scan
from .lattice import lattice_peaks, true_field
from .moved import beam_moved
from .parallax import parallax_geometry
from .ruler import register
from .shadow import from_shadow, phase_slope, shadow_shift
from .thon import LEAST_SCORE, LEAST_ZEROS, thon_geometry

Answer = tuple[dict, list[str]]

#: How far a reflection's angle per pixel may lie from the rough one and still be that spacing.
AGREE = 0.1


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="empadcal", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str, source: str = "the EMPAD raw file") -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("source", type=Path, help=source)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        if "raw file" in source:
            p.add_argument("--shape", type=int, nargs=2, metavar=("SLOW", "FAST"),
                           help="the scan size, when the file name does not say it")
        return p

    def need(p: argparse.ArgumentParser, **texts: str) -> None:
        for name, text in texts.items():
            p.add_argument("--" + name.replace("_", "-"), type=float, required=True, help=text)

    either = "the EMPAD raw file, or a 2D pattern as .npy"
    p = command("moved", "did the beam move during the scan?")
    p.add_argument("--min-counts", type=float, default=0.0,
                   help="a frame with no more counts than this had no beam")
    p = command("disc", "the disc's radius, whether it is clipped, the angle per pixel", either)
    p.add_argument("--alpha-mrad", type=float, help="the convergence semi-angle, if it is known")
    p = command("bragg", "the angle per pixel from a known crystal's diffracted discs", either)
    need(p, ht_kv="the high tension", mrad_per_px="a rough value, to tell which reflection is which")
    p.add_argument("--d-nm", type=float, nargs="+", required=True, help="the crystal's spacings")
    p.add_argument("--reach-px", type=float, default=26.0, help="how far out to look")
    p = command("lattice", "lattice peaks in a STEM frame, and its true field", "a square .npy")
    need(p, field_nm="the frame's nominal field of view")
    p.add_argument("--d-nm", type=float, help="the spacing the strongest peak is known to have")
    p = command("ruler", "the scan's real steps, against a STEM frame of the same place")
    p.add_argument("frame", type=Path, help="the STEM frame, a square .npy")
    need(p, field_nm="the frame's field of view", nominal_step_nm="the scan step as it was set")
    p = command("thon", "the scan's real steps and the defocus, from a defocused film scan")
    need(p, ht_kv="the high tension", mrad_per_px="the detector's angle per pixel")
    p.add_argument("--focus", choices=("under", "over"), required=True,
                   help="the side of focus it was taken on; the data cannot say")
    p = command("shadow", "C10 and C12 of a scan whose steps are known")
    need(p, ht_kv="the high tension", mrad_per_px="the detector's angle per pixel",
         step_nm="the real fast step", rotation_deg="the fast step's direction on the detector")
    p.add_argument("--ratio", type=float, default=1.0, help="the slow step over the fast step")
    p.add_argument("--shear-deg", type=float, default=0.0)
    p.add_argument("--mirrored", action="store_true", help="the scan is mirrored on the detector")
    p.add_argument("--patch-px", type=int, default=32, help="the shadow image's patch")
    p.add_argument("--cycles", type=int, default=12,
                   help="the most scan frequencies used, cycles a field")
    p = command("parallax", "C10, C12 and the scan's rotation, near focus")
    need(p, mrad_per_px="the detector's angle per pixel", step_nm="the real fast step")
    p.add_argument("--rotation-deg", type=float, default=0.0,
                   help="the fast step's direction on the detector, to within 90 deg")
    p.add_argument("--ratio", type=float, default=1.0, help="the slow step over the fast step")
    p.add_argument("--shear-deg", type=float, default=0.0)
    p.add_argument("--mirrored", action="store_true", help="the scan is mirrored on the detector")
    return ap


def _scan(a: argparse.Namespace) -> np.ndarray:
    return load_empad(a.source, a.shape and tuple(a.shape))


def _pattern(a: argparse.Namespace) -> np.ndarray:
    return load_image(a.source) if a.source.suffix == ".npy" else mean_pattern(_scan(a))


def _probe(d: Defocus) -> str:
    return f"C10 {d.c10_nm:+.1f} nm, C12 {d.c12_nm:.1f} nm at {d.azimuth_deg:+.0f} deg"


def _steps(s: Scan) -> list[str]:
    flip = "; the scan is mirrored on the detector: flip one scan axis first" if s.mirrored else ""
    return [(f"for empadtune: --step-nm {s.step_nm:.4f} --ratio {s.ratio:.3f} "
             f"--rotation-deg {s.rotation_deg:+.1f}"),
            f"the steps are {s.shear_deg:+.1f} deg from a right angle{flip}"]


def _moved(a: argparse.Namespace) -> Answer:
    m = beam_moved(_scan(a), a.min_counts)
    lines = [f"{m.verdict}: counts {m.counts:.2f}, centre of mass x {m.com_x:.2f}, y {m.com_y:.2f}"]
    if m.verdict == "no structure":
        lines.append("a parked beam, or a field with nothing in it: the scan cannot tell which")
    return {**asdict(m), "ok": m.verdict in ("moved", "undecided")}, lines


def _disc(a: argparse.Namespace) -> Answer:
    e = fit_edge(_pattern(a))
    lines = [(f"radius {e.disc.radius:.2f} px at y {e.disc.y:.2f}, x {e.disc.x:.2f}; "
              f"edge scatter {e.rms_px:.2f} px"),
             "by direction: " + " ".join(f"{k}:{v:.1f}" for k, v in e.radius_by_direction.items())]
    out = {**asdict(e), "shortest_px": e.shortest_px, "clipped": e.clipped}
    if e.clipped:
        lines.append(f"WARNING: one side reads {e.shortest_px:.1f} px short: something clips it")
    if a.alpha_mrad:
        out["mrad_per_px"] = a.alpha_mrad / e.disc.radius
        lines.append(f"for empadtune: --mrad-per-px {out['mrad_per_px']:.4f}")
    return out, lines


def _bragg(a: argparse.Namespace) -> Answer:
    _, found = find_reflections(_pattern(a), reach_px=a.reach_px)
    rows = []
    for r in found:
        d = nearest_spacing(r.g_px, a.d_nm, a.ht_kv, a.mrad_per_px)
        scale = mrad_per_px(r.g_px, d, a.ht_kv)
        if abs(scale / a.mrad_per_px - 1) < AGREE:
            rows.append({"g_px": r.g_px, "direction_deg": r.direction_deg, "strength": r.strength,
                         "d_nm": d, "mrad_per_px": scale})
    if not rows:
        raise NoAnswer(f"no diffracted disc within {AGREE:.0%} of these spacings at "
                       f"{a.mrad_per_px} mrad/px")
    lines = [f"|g| {r['g_px']:6.2f} px at {r['direction_deg']:+7.1f} deg, strength "
             f"{r['strength']:5.1f}: d {r['d_nm']:.4f} nm gives {r['mrad_per_px']:.4f} mrad/px"
             for r in rows]
    return {"reflections": rows}, lines


def _lattice(a: argparse.Namespace) -> Answer:
    peaks = lattice_peaks(load_image(a.source), a.field_nm)
    if not peaks:
        raise NoAnswer("no lattice peak in the frame")
    lines = [f"d {p.d_nm:.4f} nm at {p.direction_deg:+7.1f} deg, {p.over_ring:.1f} x its ring"
             for p in peaks]
    out: dict = {"peaks": [asdict(p) for p in peaks]}
    if a.d_nm:
        out["true_field_nm"] = true_field(a.field_nm, peaks[0], a.d_nm)
        lines.append(f"if the first is {a.d_nm} nm, the true field is {out['true_field_nm']:.3f} nm "
                     f"({out['true_field_nm'] / a.field_nm:.4f} of nominal)")
    return out, lines


def _ruler(a: argparse.Namespace) -> Answer:
    r = register(dark_field(_scan(a)), load_image(a.frame), field_nm=a.field_nm,
                 nominal_step_nm=a.nominal_step_nm)
    mean = float(np.sqrt(r.step_fast_nm * r.step_slow_nm)) / a.nominal_step_nm
    lines = [f"for empadtune: --step-nm {r.step_fast_nm:.4f} --ratio {r.ratio:.3f}",
             f"{mean:.3f} of the nominal step; shear {r.shear_deg:+.1f} deg",
             (f"turned {r.turn_deg:.1f} deg from the frame{', mirrored' * r.mirrored} "
              "(not the detector's rotation: `empadtune look` or `thon` reads that)"),
             f"correlation {r.correlation:.3f}, {r.correlation_at_nominal:.3f} at the nominal step"]
    return {**asdict(r), "ratio": r.ratio, "over_nominal": mean}, lines


def _thon(a: argparse.Namespace) -> Answer:
    t = thon_geometry(_scan(a), mrad_per_px=a.mrad_per_px, ht_kv=a.ht_kv,
                      under_focus=a.focus == "under")
    lines = [*_steps(t.scan), _probe(t.defocus),
             f"rings: score {t.score:.2f}, {t.zeros:.1f} zeros inside the scan's Nyquist"]
    if not t.trusted:
        lines.append(f"WARNING: no calibration under {LEAST_ZEROS} zeros or a score of {LEAST_SCORE}"
                     ": more defocus, or a finer step")
    return {**asdict(t), "trusted": t.trusted}, lines


def _shadow(a: argparse.Namespace) -> Answer:
    data = _scan(a)
    scan = Scan(a.step_nm, a.ratio, a.rotation_deg, a.shear_deg, a.mirrored)
    p = phase_slope(data, scan, mrad_per_px=a.mrad_per_px, ht_kv=a.ht_kv, most_cycles=a.cycles)
    out = {**asdict(p), "trusted": p.trusted, "shadow": None}
    lines = [f"phase slope: {_probe(p.defocus)} (misfit {p.misfit:.2f})"]
    try:
        disc = find_disc(mean_pattern(data, DISC_FRAMES))
        shift, _ = shadow_shift(data, disc, patch_px=a.patch_px)
        other = from_shadow(shift, scan, a.mrad_per_px)
        out["shadow"] = asdict(other)
        lines.append(f"shadow shift: {_probe(other)}")
    except NoAnswer as why:
        lines.append(f"shadow shift: none, {why}")
    lines.append(f"the scan is {p.defocus.turn_deg:+.1f} deg further round than --rotation-deg says")
    if not p.trusted:
        lines.append("WARNING: the phase slope does not hold here, its sign included: near focus "
                     "(try `parallax`), too coarse a step, a mirrored scan, a crystal or few counts")
    return out, lines


def _parallax(a: argparse.Namespace) -> Answer:
    scan = Scan(a.step_nm, a.ratio, a.rotation_deg, a.shear_deg, a.mirrored)
    p = parallax_geometry(_scan(a), scan, mrad_per_px=a.mrad_per_px)
    lines = [(f"blocks of {f.block_px} px: {_probe(f.defocus)}; {f.kept:.0%} of {f.blocks} blocks "
              f"kept, residual {f.residual_steps:.2f} steps") for f in p.fits]
    lines.append(f"for empadtune: --rotation-deg {p.rotation_deg:+.1f}")
    if not p.trusted:
        lines.append("NOT TRUSTED: " + "; ".join(p.doubts))
    return {"defocus": asdict(p.defocus), **asdict(p), "trusted": p.trusted,
            "doubts": p.doubts, "ok": p.trusted}, lines


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    run = {"moved": _moved, "disc": _disc, "bragg": _bragg, "lattice": _lattice, "ruler": _ruler,
           "thon": _thon, "shadow": _shadow, "parallax": _parallax}[a.command]
    try:
        out, lines = run(a)
    except (NoAnswer, ValueError, OSError) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}) if a.json else
              f"empadcal: {error}", file=sys.stdout if a.json else sys.stderr)
        return 2
    ok = out.pop("ok", True)
    print(json.dumps({"status": "done", **out}) if a.json else "\n".join(lines))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
