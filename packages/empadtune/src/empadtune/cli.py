"""Measure a STEM probe's aberrations from one EMPAD scan, and plan the correction.

    empadtune look   RAW --step-nm S --mrad-per-px M               the scan's rotation and |C10|, in seconds
    empadtune fit    RAW --step-nm S --mrad-per-px M --rotation-deg R [--ratio Q] [--out FIT.json]
    empadtune series FIT.json FIT.json ... [--apply FIT.json]      take the detector's distortion out
    empadtune plan   FIT.json [FIT.json ...] --calibration C.toml  values for the corrector; sends nothing
    empadtune response PULSES.toml --calibration C.toml [--out N.toml]  the corrector's gains and turns
    empadtune demo                                                 the whole loop on a synthetic column

No command touches a microscope. With --json each prints one JSON object. Exit status: 0 it did what it
set out to, 2 it could not.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from . import terms
from .data import load_empad
from .errors import NoFit
from .fit import Fit, fit
from .geometry import WORKABLE_PX, read_geometry
from .plan import CEOS, Calibration, plan, to_corrector
from .response import Response, load_shots, respond
from .series import separate


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="empadtune", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--json", action="store_true", help="print one JSON object")
        return p

    def scan(p: argparse.ArgumentParser) -> None:
        p.add_argument("raw", type=Path, help="the EMPAD raw file, scan_x<fast>_y<slow>.raw")
        p.add_argument("--step-nm", type=float, required=True, help="the fast scan step")
        p.add_argument("--mrad-per-px", type=float, required=True, help="the detector's angle scale")
        p.add_argument("--shape", type=int, nargs=2, metavar=("SLOW", "FAST"),
                       help="the scan size, when the file name does not say it")

    scan(command("look", "the scan's rotation, handedness and |C10|, before any fit"))
    p = command("fit", "the aberrations to third order")
    scan(p)
    p.add_argument("--rotation-deg", type=float, required=True,
                   help="the fast step's direction on the detector (`look` reads it)")
    p.add_argument("--ratio", type=float, default=1.0, help="the slow step over the fast step")
    p.add_argument("--order", type=int, default=3, choices=sorted(terms.ORDERS))
    p.add_argument("--patch-px", type=int, default=24)
    p.add_argument("--out", type=Path, help="write the fit here, for `series` and `plan`")
    p = command("series", "two or more fits of one probe at different defocus")
    p.add_argument("fits", type=Path, nargs="+")
    p.add_argument("--apply", type=Path, help="correct this single fit with the series' slopes")
    p = command("plan", "what to send to the corrector; nothing is sent")
    p.add_argument("fits", type=Path, nargs="+", help="fits of one probe; their mean is used")
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=0.75, help="how much of a reading to take out")
    p = command("response", "gains and turns from fits around known pulses; nothing is sent")
    p.add_argument("pulses", type=Path, help="the list of fits and values sent, TOML or JSON")
    p.add_argument("--calibration", type=Path, required=True,
                   help="a file with turn_deg, and mirrored if it is; the rest is not used")
    p.add_argument("--out", type=Path, help="write the calibration lines here")
    p = command("demo", "measure and correct a synthetic probe, round by round")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--size", type=int, default=16, help="scan positions a side")
    return ap


def _show(term: str, value: complex, sigma: float | None = None) -> str:
    """One term in its own unit, as magnitude and direction."""
    n, m = terms.parse_name(CEOS[term][0] if term in CEOS else term)
    name, scale = terms.unit(n)
    spread = "" if sigma is None else f" +- {sigma * scale:.2f}"
    if m == 0:
        return f"{term:4s}{value.real * scale:+9.2f}{spread} {name}"
    turn = -1 if term in CEOS and CEOS[term][2] else 1
    at = turn * math.degrees(cmath.phase(value)) / m
    return f"{term:4s}{abs(value) * scale:9.2f}{spread} {name} at {at:+.0f} deg"


def _load(path: Path) -> Fit:
    return Fit.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _look(a: argparse.Namespace) -> tuple[dict, list[str]]:
    g = read_geometry(load_empad(a.raw, a.shape and tuple(a.shape)),
                      step_m=a.step_nm * 1e-9, rad_per_px=a.mrad_per_px * 1e-3)
    lines = [
        f"the fast step moves the shadow ({g.fast_px[0]:+.2f}, {g.fast_px[1]:+.2f}) px",
        f"the slow step moves it ({g.slow_px[0]:+.2f}, {g.slow_px[1]:+.2f}) px",
        f"--rotation-deg {g.rotation_deg:+.1f}, or 180 deg from it if the probe is over focus",
        f"|C10| about {g.defocus_m * 1e9:.0f} nm; slow/fast {g.slow_over_fast:.3f} if C12 were zero",
    ]
    if g.flipped:
        lines.append("the scan is mirrored against the detector: flip one scan axis before a fit")
    if not g.workable:
        low, high = (a.step_nm / (px * a.mrad_per_px * 1e-3) for px in reversed(WORKABLE_PX))
        lines.append(f"change the defocus before fitting: |C10| of {low:.0f} to {high:.0f} nm "
                     "suits this step")
    return {**asdict(g), "workable": g.workable}, lines


def _fit(a: argparse.Namespace) -> tuple[dict, list[str]]:
    f = fit(load_empad(a.raw, a.shape and tuple(a.shape)), step_m=a.step_nm * 1e-9,
            rad_per_px=a.mrad_per_px * 1e-3, rotation_deg=a.rotation_deg, slow_over_fast=a.ratio,
            order=a.order, patch_px=a.patch_px)
    if a.out:
        a.out.write_text(json.dumps(f.to_dict(), indent=1), encoding="utf-8")
    lines = [f"{f.kept} of {f.patches} patches to {f.max_angle_rad * 1e3:.1f} mrad",
             f"peak {f.peak:.2f}, residual {f.residual_m * 1e12:.0f} pm"]
    lines += [_show(t, v, f.sigma[t]) for t, v in f.values.items()]
    lines.append(f"a 1 % error in --ratio looks like C12 {f.a1_floor_m(0.01) * 1e9:.1f} nm")
    return f.to_dict(), lines + [f"WARNING: {w}" for w in f.warnings]


def _series(a: argparse.Namespace) -> tuple[dict, list[str]]:
    s = separate([_load(p) for p in a.fits])
    shown = s.correct(_load(a.apply)) if a.apply else s.values
    pairs = {k: {t: [v.real, v.imag] for t, v in d.items()}
             for k, d in (("values", shown), ("slopes", s.slopes))}
    return {**pairs, "misfit": s.misfit}, [_show(t, v) for t, v in shown.items()]


def _plan(a: argparse.Namespace) -> tuple[dict, list[str]]:
    fits = [_load(p) for p in a.fits]
    mean = {t: sum(f.values[t] for f in fits) / len(fits) for t in fits[0].values}
    calibration = Calibration.load(a.calibration)
    readings = to_corrector(mean, calibration)
    moves = plan(readings, calibration, fraction=a.fraction)
    lines = ["readings, corrector frame:", *(_show(t, v) for t, v in readings.items()),
             "values to send (nothing was sent):"]
    lines += [f"{m.term:4s}{m.value.real:+.3e} {m.value.imag:+.3e} m{'  capped' * m.capped}"
              for m in moves]
    left_out = [t for t in readings if t != "C1" and t not in {m.term for m in moves}]
    if left_out:
        lines.append(f"not planned (not asked for, or no gain and bound): {', '.join(left_out)}")
    lines += [f"WARNING: {w}" for f in fits for w in f.warnings]
    return {"readings": {t: [v.real, v.imag] for t, v in readings.items()},
            "moves": [{"term": m.term, "value_m": [m.value.real, m.value.imag],
                       "capped": m.capped} for m in moves]}, lines


def _knock_on(r: Response) -> list[str]:
    """Each term's effect on the others, in nm per nm sent, rms over the value's directions."""
    lines = ["change of the other terms, nm per nm sent (* is clear of the noise):"]
    for term, one in r.terms.items():
        lines += [f"  {term} into {t:3s}{m.size:8.3f} +- {m.sigma:.3f}{' *' * m.clear}"
                  for t, m in one.knock_on.items()]
    return lines


def _response(a: argparse.Namespace) -> tuple[dict, list[str]]:
    r = respond(load_shots(a.pulses), Calibration.load(a.calibration))
    refused = [f"{t}: {one.refused}" for t, one in r.terms.items() if one.refused]
    if not r.called():
        raise ValueError("no term can be called. " + ". ".join(refused))
    if a.out:
        a.out.write_text(r.toml(), encoding="utf-8")
    lines = [f"written to {a.out}" if a.out else r.toml(), *_knock_on(r)]
    lines += [f"NOT CALLED: {text}" for text in refused]
    numbers = {t: {"gain": one.gain, "gain_sigma": one.gain_sigma, "turn_deg": one.turn_deg,
                   "turn_sigma_deg": one.turn_sigma_deg, "refused": one.refused,
                   "knock_on": {k: {"size": m.size, "sigma": m.sigma, "clear": m.clear}
                                for k, m in one.knock_on.items()}} for t, one in r.terms.items()}
    return ({"turn_deg": r.turn_deg, "mirrored": r.mirrored, "terms": numbers,
             "warnings": r.warnings}, lines + [f"WARNING: {w}" for w in r.warnings])


def _demo(a: argparse.Namespace) -> tuple[dict, list[str]]:
    from .sim import demo_column

    column = demo_column(a.size)
    lines, rounds = [], []
    for k in range(a.rounds + 1):
        f = fit(column.scan(), step_m=column.step_m, rad_per_px=column.rad_per_px,
                rotation_deg=0.0)
        readings = to_corrector(f.values, column.calibration)
        truth = to_corrector(column.probe, column.calibration)
        rounds.append({"read": {t: abs(v) for t, v in readings.items()},
                       "true": {t: abs(v) for t, v in truth.items()}})
        lines.append(f"round {k}: true, read")
        lines += [f"  {_show(t, truth[t])}   |  {_show(t, readings[t])}" for t in ("A1", "B2", "A2")]
        if k < a.rounds:
            for move in plan(readings, column.calibration):
                column.send(move)
    return {"rounds": rounds}, lines


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    run = {"look": _look, "fit": _fit, "series": _series, "plan": _plan,
           "response": _response, "demo": _demo}[a.command]
    try:
        result, lines = run(a)
    except (NoFit, ValueError, OSError) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}) if a.json else
              f"empadtune: {error}", file=sys.stdout if a.json else sys.stderr)
        return 2
    print(json.dumps({"status": "done", **result}) if a.json else "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
