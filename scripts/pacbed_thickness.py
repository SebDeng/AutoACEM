"""Estimate a crystal's thickness from its PACBED against the twin's, thickness by thickness.

The position-averaged CBED pattern (LeBeau et al., Ultramicroscopy 110, 118
(2010)) is insensitive to defocus and to the probe's aberrations — an
average over a unit cell of probe positions — and its structure inside the
bright-field disc grows with thickness. The twin renders one PACBED per
thickness with the wave kernel at the experiment's voltage, convergence
semi-angle and angular pixel, and the experiment's mean pattern is scored
against each inside the disc; the smallest residual is the estimate, and
the whole residual curve is printed so a flat minimum is seen for what it
is. No thermal diffuse scattering unless the twin's phonons are on, no
support film, no tilt: a thin-crystal estimate, honest to within a cell or
two.

    uv run python scripts/pacbed_thickness.py --pacbed <analysis>/pacbed.npy \\
        --ht-kv 300 --aperture-mrad 21.4 --angular-pixel-mrad 1.1526 \\
        --thicknesses 1 2 3 4 5 6 8 --out <analysis>/pacbed_thickness

The twin's EMPAD row is 108.1 mrad at 270 mm; the camera length that gives
the experiment's angular pixel is solved from it, so the twin's pattern and
the measured one share a grid pixel for pixel.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.ptycho_calibration import fit_disc
from autoacem.config import ACEM_CAMERAS, TwinBackendConfig
from autoacem.events import EventBus
from autoacem.instrument.types import FourDSettings
from autoacem.plans import Acquire4D, PlanDriver
from autoacem.png import to_png_gray8
from autoacem.recipes.engine import RecipeContext
from autoacem.session import Session

_EMPAD = next(camera for camera in ACEM_CAMERAS if camera.name == "EMPAD")


def twin_pacbed(
    *,
    thickness_uc: int,
    ht_v: float,
    aperture_rad: float,
    angular_pixel_rad: float,
    scan_px: int,
    cell_a: float,
    sample: str,
    scratch: Path,
    interpolation: int,
) -> tuple[np.ndarray, float]:
    """The twin's mean pattern over one unit cell, and the seconds it took."""
    reference = _EMPAD.angular_pixel_at(_EMPAD.reference_camera_length_m)[0]
    camera_length_m = _EMPAD.reference_camera_length_m * reference / float(angular_pixel_rad)
    config = TwinBackendConfig(
        physics="wave",
        sample=sample,
        supercell=(2, 2),
        thickness_uc=int(thickness_uc),
        rotation_rad=0.0,
        vacancy_fraction=0.0,
        ht_v=float(ht_v),
        aperture_rad=float(aperture_rad),
        camera_length_m=camera_length_m,
        probe_current_a=1e-9,
        smatrix_interpolation=int(interpolation),
        time_scale=0.0,
    )
    twin = TwinMicroscope(config)
    twin.set_field_of_view(cell_a * 1e-10)
    twin.set_defocus(0.0)
    bus = EventBus()
    session = Session.scratch(scratch / f"t{thickness_uc}", events=bus)
    ctx = RecipeContext(
        microscope=twin, datastore=session.datastore, events=bus, data_keys=[], recipe_name="pacbed"
    )
    settings = FourDSettings(camera="EMPAD", size_px=int(scan_px), dwell_time_s=1e-3)

    def plan():
        return (yield Acquire4D(settings=settings, prefix=f"pacbed_t{thickness_uc}"))

    started = time.perf_counter()
    result = PlanDriver(ctx).drive(plan())
    frames = session.datastore.read_frames(result.key)
    total = np.zeros(np.asarray(frames[0].data).shape, dtype=np.float64)
    for frame in frames:
        total += np.asarray(frame.data, dtype=np.float64)
    return total / len(frames), time.perf_counter() - started


def score(measured: np.ndarray, model: np.ndarray, radius_px: float, *, fraction: float = 0.9) -> float:
    """RMS residual inside the disc after each pattern is normalised to its disc mean."""
    yy, xx = np.indices(measured.shape)
    r = np.hypot(yy - (measured.shape[0] - 1) / 2.0, xx - (measured.shape[1] - 1) / 2.0)
    inside = r < fraction * radius_px
    a = measured[inside] / measured[inside].mean()
    b = model[inside] / model[inside].mean()
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pacbed", required=True, help="the experiment's mean pattern, a (128, 128) .npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ht-kv", type=float, required=True)
    ap.add_argument("--aperture-mrad", type=float, required=True)
    ap.add_argument("--angular-pixel-mrad", type=float, required=True, help="the camera's pixel at the experiment")
    ap.add_argument("--thicknesses", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    ap.add_argument("--sample", default="mapbi3")
    ap.add_argument("--cell-a", type=float, default=8.85, help="the projected cell's edge, Å (MAPbI3 a)")
    ap.add_argument("--scan-px", type=int, default=12, help="probe positions per cell edge")
    ap.add_argument("--interpolation", type=int, default=4)
    ap.add_argument("--mirror", action="store_true", default=True, help="the measured frame is the EMPAD's (mirrored)")
    args = ap.parse_args(argv)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    measured = np.load(args.pacbed).astype(np.float64)
    if args.mirror:
        measured = measured[::-1, :]
    disc = fit_disc(measured)
    print(f"measured disc: {disc.radius_px:.2f} px, centre offset {disc.centre_offset_px(measured.shape)}", flush=True)
    yy, xx = np.indices(measured.shape)
    r = np.hypot(yy - 63.5, xx - 63.5)
    outside_measured = float(measured[r > disc.radius_px * 1.1].sum() / measured.sum())
    results = []
    scratch = out / "twin"
    for t in args.thicknesses:
        model, seconds = twin_pacbed(
            thickness_uc=t,
            ht_v=args.ht_kv * 1e3,
            aperture_rad=args.aperture_mrad * 1e-3,
            angular_pixel_rad=args.angular_pixel_mrad * 1e-3,
            scan_px=args.scan_px,
            cell_a=args.cell_a,
            sample=args.sample,
            scratch=scratch,
            interpolation=args.interpolation,
        )
        np.save(out / f"twin_pacbed_t{t}.npy", model.astype(np.float32))
        fit = fit_disc(model)
        residual = score(measured, model, disc.radius_px)
        outside = float(model[r > fit.radius_px * 1.1].sum() / model.sum())
        centre_edge = float(model[r < 4].mean() / model[(r > 0.75 * fit.radius_px) & (r < 0.9 * fit.radius_px)].mean())
        results.append({"thickness_uc": t, "thickness_a": t * 12.642, "residual": residual, "outside_fraction": outside, "centre_over_edge": centre_edge, "seconds": seconds})
        print(f"t = {t} uc ({t * 12.642 / 10:.1f} nm): residual {residual:.4f}, outside {outside:.3f} (measured {outside_measured:.3f}), centre/edge {centre_edge:.3f}, {seconds:.0f} s", flush=True)
        zoom = np.kron(model[40:88, 40:88], np.ones((6, 6)))
        (out / f"twin_pacbed_t{t}_disc.png").write_bytes(to_png_gray8(zoom, low_percentile=0.5, high_percentile=99.9))
    best = min(results, key=lambda row: row["residual"])
    centre_edge_measured = float(measured[r < 4].mean() / measured[(r > 0.75 * disc.radius_px) & (r < 0.9 * disc.radius_px)].mean())
    summary = {
        "pacbed": args.pacbed,
        "measured": {"disc_radius_px": disc.radius_px, "outside_fraction": outside_measured, "centre_over_edge": centre_edge_measured},
        "conditions": {"ht_v": args.ht_kv * 1e3, "aperture_rad": args.aperture_mrad * 1e-3, "angular_pixel_rad": args.angular_pixel_mrad * 1e-3},
        "results": results,
        "best_thickness_uc": best["thickness_uc"],
        "best_thickness_nm": best["thickness_a"] / 10,
    }
    (out / "pacbed_thickness.json").write_text(json.dumps(summary, indent=2))
    print(f"best match: {best['thickness_uc']} unit cells = {best['thickness_a'] / 10:.1f} nm (residual {best['residual']:.4f}); "
          f"measured centre/edge {centre_edge_measured:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
