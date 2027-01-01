"""Reconstruct one EMPAD 4D scan: SSB on the spot, and the PtyRAD job for a cluster.

A twin export carries its calibration. A raw file from a camera does not, and it
has to be asked for: the angular pixel off the bright-field disc, the camera's
rotation and mirror off the centre-of-mass field, the sign of the displayed
defocus off SSB itself
(``analysis/ptycho_calibration.py``). This script asks, reconstructs by SSB
(``analysis/ssb.py``), writes the images and a report, and builds the PtyRAD
parameter file the way the twin's exports do, with the numbers read here in
place of the twin's known ones. SSB's band power is the arbiter of the
rotation and the defocus sign — the centre-of-mass fit only proposes, since
on a thick specimen its field is not a gradient — and the phase's skewness
settles the conjugate pair (a half turn with the opposite sign) it cannot.

    uv run python scripts/reconstruct_empad.py --raw <folder>/scan_x128_y128.raw \\
        --ht-kv 300 --aperture-mrad 30 --camera-length-mm 270 --step-a 0.35 \\
        --defocus-nm 7 --out outputs/empad/<label>

The EMPAD's response is the nominal one of ``ACEM_CAMERAS`` (155.06 ADU per
electron, no offset; 520 ADU at 300 kV) unless ``--gain-adu-per-e``,
``--offset-adu`` or a blanked-beam ``--dark`` raw says otherwise. Give your own
camera's numbers. The frame is taken as mirrored against the scan (PtyRAD
``meas_flipT = [1, 0, 0]``) unless ``--no-mirror``, and the rotation fit reports
whether that held. Every number read from the data is printed beside the nominal
one, so a disagreement is seen before it is reconstructed through.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from autoacem.analysis.ptycho_calibration import (
    angular_pixel_from_disc,
    band_power,
    com_field,
    counting_advised,
    dose_e_per_a2,
    fit_disc,
    fit_rotation,
    pacbed,
    skewness,
)
from autoacem.analysis.ssb import SSBResult, count_electrons, ssb_reconstruct
from autoacem.config import ACEM_CAMERAS
from autoacem.data.empad_export import (
    EMPAD_NPIX,
    EMPAD_ROWS,
    dump_ptyrad_params,
    ptyrad_params,
    read_empad_raw,
    write_empad_raw,
)
from autoacem.physics.aberrations import Aberrations
from autoacem.physics.wave.units import wavelength_a
from autoacem.png import to_png_gray8

#: The folder on the cluster where PtyRAD reads its raw files: give --cluster-data.
CLUSTER_DATA = "/path/to/ptyrad/data"
#: Beyond this a disc radius read off the data and the nominal angular pixel disagree.
DISC_TOLERANCE = 0.03
#: The centre-of-mass fit is believed only when its curl is this small a fraction of
#: the field and this much below the other mirror state's (a thin specimen).
DECISIVE_CURL = 0.35
DECISIVE_MARGIN = 0.8
#: A phase skewness this small cannot tell the columns' sign; the rotation nearer zero wins.
SKEW_FLOOR = 0.05
#: Nearest-neighbour upsampling of the phase images written as PNG.
PNG_ZOOM = 4

_EMPAD = next(camera for camera in ACEM_CAMERAS if camera.name == "EMPAD")

#: The camera table's EMPAD row is the 80 kV calibration (1.689 mrad/px at 270 mm, 155.06 ADU/e).
#: At 300 kV the angular pixel is 317.4 / CL mrad, CL being the camera-length label in mm, and the
#: signal is about 520 ADU per electron. Both belong to one camera on one column: calibrate your own.
EMPAD_300KV_MRAD_TIMES_MM = 317.4
EMPAD_300KV_ADU_PER_E = 520.0


def nominal_angular_pixel_rad(ht_kv: float, camera_length_mm: float) -> float:
    """The nominal angular pixel for this voltage and camera-length label, in rad."""
    if abs(ht_kv - 300.0) < 1.0:
        return EMPAD_300KV_MRAD_TIMES_MM / camera_length_mm * 1e-3
    return _EMPAD.angular_pixel_at(camera_length_mm * 1e-3)[0]


def nominal_gain_adu_per_e(ht_kv: float) -> float:
    """The nominal EMPAD signal per primary electron at this voltage."""
    if abs(ht_kv - 300.0) < 1.0:
        return EMPAD_300KV_ADU_PER_E
    return float(_EMPAD.gain_counts_per_e or 1.0)


def scan_shape_from_name(path: Path) -> tuple[int, int] | None:
    """``(ny, nx)`` from the EMPAD's ``scan_x{nx}_y{ny}.raw`` naming, or ``None``."""
    match = re.search(r"scan_x(\d+)_y(\d+)", path.name)
    return (int(match.group(2)), int(match.group(1))) if match else None


def _half_turn(degrees: float) -> float:
    """An angle folded into (-180, 180]."""
    folded = (float(degrees) + 180.0) % 360.0 - 180.0
    return 180.0 if folded == -180.0 else folded


def load_patterns(
    raw: Path,
    scan_shape: tuple[int, int],
    *,
    dark: Path | None = None,
    offset_adu: float = 0.0,
    mirror: bool = True,
) -> np.ndarray:
    """The scan as ``(ny, nx, 128, 128)`` float32 counts, pedestal off, in the scan's orientation.

    ``dark`` is a raw of blanked-beam frames, any number of them; its mean
    frame is the pedestal. ``mirror`` flips every frame top to bottom, which
    turns the EMPAD's mirrored camera frame onto the scan frame.
    """
    data = np.array(read_empad_raw(raw, scan_shape)[:, :, :EMPAD_NPIX, :], dtype=np.float32)
    pedestal = np.full((EMPAD_NPIX, EMPAD_NPIX), float(offset_adu), dtype=np.float32)
    if dark is not None:
        frames = Path(dark).stat().st_size // (EMPAD_ROWS * EMPAD_NPIX * 4)
        if frames < 1:
            raise ValueError(f"{dark} holds no whole EMPAD frame")
        dark_frames = read_empad_raw(dark, (1, frames))[0, :, :EMPAD_NPIX, :]
        pedestal += dark_frames.mean(axis=0, dtype=np.float64).astype(np.float32)
    if np.any(pedestal != 0.0):
        data -= pedestal[None, None, :, :]
    if mirror:
        data = np.ascontiguousarray(data[:, :, ::-1, :])
    return data


def _png(path: Path, image: np.ndarray, zoom: int = PNG_ZOOM) -> None:
    path.write_bytes(to_png_gray8(np.kron(np.asarray(image, dtype=np.float64), np.ones((zoom, zoom)))))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="the EMPAD raw (scan_x{nx}_y{ny}.raw)")
    ap.add_argument("--scan", type=int, nargs=2, metavar=("NY", "NX"), help="scan shape if the file name does not say")
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--label", default=None, help="dataset name; default: the raw's folder name")
    ap.add_argument("--ht-kv", type=float, required=True)
    ap.add_argument("--aperture-mrad", type=float, required=True, help="convergence semi-angle")
    ap.add_argument("--camera-length-mm", type=float, default=270.0, help="the camera-length label")
    ap.add_argument("--step-a", type=float, required=True, help="probe step, Å (square raster)")
    ap.add_argument(
        "--defocus-nm",
        type=float,
        default=0.0,
        help="|C1| as the column displays it; the sign is read off the data unless --defocus-sign says",
    )
    ap.add_argument("--defocus-sign", choices=("auto", "+", "-"), default="auto")
    ap.add_argument(
        "--angular-pixel-mrad",
        type=float,
        default=None,
        help="override the camera's angular pixel (default: 317.4 / CL at 300 kV, else the camera table's EMPAD row)",
    )
    ap.add_argument(
        "--calibrate-from-disc",
        action="store_true",
        help="use the angular pixel the bright-field disc implies instead of the nominal one",
    )
    ap.add_argument("--gain-adu-per-e", type=float, default=None, help="default: 520 at 300 kV, else the EMPAD row's 155.06")
    ap.add_argument("--offset-adu", type=float, default=None, help="a flat pedestal; default: the EMPAD row's 0")
    ap.add_argument("--dark", default=None, help="a raw of blanked-beam frames; their mean is the pedestal")
    ap.add_argument("--no-mirror", action="store_true", help="the frames are NOT mirrored against the scan")
    ap.add_argument(
        "--camera-rotation-deg",
        default="auto",
        help="the camera's rotation for SSB in degrees; 'auto' lets SSB's band power choose between zero "
        "(nominal) and what the centre-of-mass field says, when it says it clearly",
    )
    ap.add_argument(
        "--scan-rotation",
        type=float,
        nargs=2,
        metavar=("STEP", "MAX"),
        default=None,
        help="also try camera rotations from -MAX to MAX degrees in STEP, rated by SSB's band power",
    )
    ap.add_argument("--counting", choices=("auto", "on", "off"), default="auto", help="round counts to electrons")
    ap.add_argument("--phase-offset", type=float, default=-0.45, help="Hofer et al.'s offset, rad (ssb.py's sign)")
    ap.add_argument("--no-ptyrad", action="store_true", help="skip the PtyRAD parameter file")
    ap.add_argument(
        "--no-ssb",
        action="store_true",
        help="a defocused-probe set at a step past lambda / (4 alpha) is PtyRAD's to reconstruct, not "
        "SSB's: skip the reconstruction and its arbitration, take the defocus sign from --defocus-sign "
        "('auto' means the displayed sign, overfocus-positive) and the rotation from --camera-rotation-deg",
    )
    ap.add_argument("--cluster-data", default=CLUSTER_DATA, help="the folder on the cluster the raw goes to")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--slice-a", type=float, default=12.642, help="PtyRAD slice thickness, Å (one MAPbI3 cell)")
    ap.add_argument("--niter", type=int, default=600)
    ap.add_argument("--probe-modes", type=int, default=4)
    args = ap.parse_args(argv)

    started = time.perf_counter()
    raw = Path(args.raw).expanduser().resolve()
    scan_shape = tuple(args.scan) if args.scan else scan_shape_from_name(raw)
    if scan_shape is None:
        raise SystemExit(f"{raw.name} does not say its scan shape; give --scan NY NX")
    label = args.label or raw.parent.name
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ht_v = args.ht_kv * 1e3
    aperture_rad = args.aperture_mrad * 1e-3
    mirror = not args.no_mirror
    gain = float(args.gain_adu_per_e if args.gain_adu_per_e is not None else nominal_gain_adu_per_e(args.ht_kv))
    offset = float(args.offset_adu if args.offset_adu is not None else _EMPAD.offset_counts or 0.0)
    report: dict = {
        "label": label,
        "raw": str(raw),
        "scan_shape": list(scan_shape),
        "generated_at": datetime.now(UTC).isoformat(),
        "inputs": {
            "ht_v": ht_v,
            "aperture_rad": aperture_rad,
            "camera_length_m": args.camera_length_mm * 1e-3,
            "step_a": args.step_a,
            "defocus_magnitude_m": abs(args.defocus_nm) * 1e-9,
            "mirror_assumed": mirror,
            "gain_adu_per_e": gain,
            "offset_adu": offset,
            "dark": args.dark,
        },
    }
    print(f"{label}: {scan_shape[0]} x {scan_shape[1]} at {args.step_a} Å, {args.ht_kv:g} kV, "
          f"{args.aperture_mrad:g} mrad, {args.camera_length_mm:g} mm, |C1| {args.defocus_nm:g} nm", flush=True)

    patterns = load_patterns(
        raw, scan_shape, dark=Path(args.dark).expanduser() if args.dark else None, offset_adu=offset, mirror=mirror
    )
    print(f"loaded {patterns.nbytes / 1e9:.2f} GB in {time.perf_counter() - started:.0f} s", flush=True)

    # 1. The bright-field disc: the angular pixel and the optic axis on the camera.
    mean_pattern = pacbed(patterns)
    disc = fit_disc(mean_pattern)
    nominal_pixel = nominal_angular_pixel_rad(args.ht_kv, args.camera_length_mm)
    implied_pixel = angular_pixel_from_disc(disc, aperture_rad)
    if args.angular_pixel_mrad is not None:
        angular_pixel = args.angular_pixel_mrad * 1e-3
    elif args.calibrate_from_disc:
        angular_pixel = implied_pixel
    else:
        angular_pixel = nominal_pixel
    disagreement = implied_pixel / nominal_pixel - 1.0
    offset_px = disc.centre_offset_px(mean_pattern.shape)
    report["disc"] = {
        "radius_px": disc.radius_px,
        "expected_radius_px": aperture_rad / nominal_pixel,
        "centre_px": list(disc.centre_px),
        "centre_offset_px": list(offset_px),
        "implied_angular_pixel_rad": implied_pixel,
        "nominal_angular_pixel_rad": nominal_pixel,
        "used_angular_pixel_rad": angular_pixel,
        "disagreement": disagreement,
        "background_adu": disc.background,
        "plateau_adu": disc.plateau,
    }
    _png(out / "pacbed.png", np.log1p(np.maximum(mean_pattern - disc.background, 0.0)), zoom=2)
    print(f"disc: {disc.radius_px:.2f} px of radius (nominal: {aperture_rad / nominal_pixel:.2f}), "
          f"{implied_pixel * 1e3:.4f} mrad/px implied vs {nominal_pixel * 1e3:.4f} ({disagreement:+.1%}); "
          f"centre off by ({offset_px[0]:+.2f}, {offset_px[1]:+.2f}) px; using {angular_pixel * 1e3:.4f} mrad/px",
          flush=True)
    if abs(disagreement) > DISC_TOLERANCE and args.angular_pixel_mrad is None and not args.calibrate_from_disc:
        print(f"WARNING: the disc disagrees with the nominal angular pixel by {disagreement:+.1%}; "
              "--calibrate-from-disc uses the disc, --angular-pixel-mrad sets it", flush=True)

    # 2. Counts to electrons, and the dose the scan spent.
    electrons = patterns / np.float32(gain)
    per_pattern = float(electrons.sum(axis=(2, 3), dtype=np.float64).mean())
    bright_pixels = int(np.sum(np.hypot(*np.meshgrid(*[
        (np.arange(n) - (n - 1) / 2.0) * angular_pixel for n in mean_pattern.shape], indexing="ij")) <= aperture_rad))
    advised = counting_advised(per_pattern, bright_pixels)
    counted = args.counting == "on" or (args.counting == "auto" and advised)
    if counted:
        electrons = count_electrons(patterns, gain)
    dose = dose_e_per_a2(per_pattern, args.step_a)
    report["counts"] = {
        "electrons_per_pattern": per_pattern,
        "dose_e_per_a2": dose,
        "bright_field_pixels": bright_pixels,
        "electrons_per_bright_field_pixel": per_pattern / bright_pixels,
        "counting_advised": advised,
        "counted": counted,
    }
    print(f"{per_pattern:.4g} electrons per pattern = {dose:.4g} e/Å² at {args.step_a} Å; "
          f"{per_pattern / bright_pixels:.3g} e per bright-field pixel, counting "
          f"{'on' if counted else 'off'}{' (advised)' if advised else ''}", flush=True)

    # 3. The camera frame against the scan frame: the centre-of-mass field as witness.
    com_y, com_x = com_field(electrons, angular_pixel)
    rotation = fit_rotation(com_y, com_x)
    decisive = rotation.curl_ratio <= DECISIVE_CURL and rotation.curl_ratio <= DECISIVE_MARGIN * rotation.other_curl_ratio
    np.save(out / "com_field_rad.npy", np.stack([com_y, com_x]).astype(np.float32))
    verdict = "decisive" if decisive else "NOT decisive (a thick or dynamical specimen; SSB decides below)"
    print(f"centre-of-mass field: {rotation.rotation_deg:.1f}° fitted, curl {rotation.curl_ratio:.3f} of the field "
          f"({rotation.other_curl_ratio:.3f} for the other mirror state), divergence skew "
          f"{rotation.divergence_skew:+.2f}: {verdict}", flush=True)
    if rotation.flipped and decisive:
        print("WARNING: the centre-of-mass field is only curl-free MIRRORED: the frame is "
              + ("not" if mirror else "") + " mirrored against the scan — rerun with "
              + ("--no-mirror" if mirror else "the mirror on"), flush=True)
    if args.camera_rotation_deg != "auto":
        rotations = [float(args.camera_rotation_deg)]
    else:
        rotations = [0.0]
        if decisive and not rotation.flipped:
            rotations.append(_half_turn(rotation.rotation_deg))
        if args.scan_rotation:
            rotations.extend(np.arange(-args.scan_rotation[1], args.scan_rotation[1] + 1e-9, args.scan_rotation[0]))
    rotations = sorted({round(float(r), 3) for r in rotations}, key=abs)

    magnitude = abs(args.defocus_nm) * 1e-9
    ssb_limit_a = wavelength_a(ht_v) / (4.0 * aperture_rad)
    if args.no_ssb:
        chosen = (
            -magnitude if args.defocus_sign == "-" else magnitude
        )
        rotation_deg = 0.0 if args.camera_rotation_deg == "auto" else float(args.camera_rotation_deg)
        report["rotation"] = {
            "com_fitted_deg": rotation.rotation_deg,
            "com_flipped": rotation.flipped,
            "com_curl_ratio": rotation.curl_ratio,
            "com_other_mirror_curl_ratio": rotation.other_curl_ratio,
            "com_divergence_skew": rotation.divergence_skew,
            "com_decisive": decisive,
            "candidates_deg": [rotation_deg],
            "applied_deg": rotation_deg,
        }
        report["ssb"] = None
        print(f"SSB skipped (--no-ssb; the full SSB band needs a step under {ssb_limit_a:.2f} Å, this scan's is "
              f"{args.step_a:g}): C1 taken as {chosen * 1e9:+.1f} nm, rotation {rotation_deg:+.1f}°; "
              "reconstruct the other sign as a second PtyRAD task if in doubt", flush=True)
    else:
        if args.step_a > 4.0 * ssb_limit_a:
            print(f"WARNING: the step ({args.step_a:g} Å) is {args.step_a / ssb_limit_a:.0f}x the full-band SSB "
                  f"limit ({ssb_limit_a:.2f} Å); SSB and its sign/rotation arbitration are weak here — "
                  "consider --no-ssb with an explicit --defocus-sign", flush=True)
        # 4. SSB arbitrates: the rotation and the sign of the defocus with the band power, up to
        # the conjugate pair (a half turn with the opposite sign is exactly the negated phase),
        # which the linear phase's skewness settles — atoms are positive peaks.
        if magnitude == 0.0:
            signs = [0.0]
        elif args.defocus_sign == "auto":
            signs = [+magnitude, -magnitude]
        else:
            signs = [magnitude if args.defocus_sign == "+" else -magnitude]
        t_ssb = time.perf_counter()

        def reconstruct(rotation_deg: float, c1_m: float) -> SSBResult:
            return ssb_reconstruct(
                electrons,
                scan_step_a=args.step_a,
                angular_pixel_rad=angular_pixel,
                aperture_rad=aperture_rad,
                ht_v=ht_v,
                aberrations=Aberrations(c1_m=c1_m) if c1_m else None,
                camera_rotation_rad=math.radians(rotation_deg),
            )

        grid: dict[tuple[float, float], SSBResult] = {
            (rot, c1): reconstruct(rot, c1) for rot in rotations for c1 in signs
        }
        powers = {key: band_power(result) for key, result in grid.items()}
        best = max(powers, key=lambda key: powers[key])
        skew = skewness(grid[best].phase)
        conjugate = (_half_turn(best[0] + 180.0), -best[1])
        ambiguous = abs(skew) < SKEW_FLOOR
        if skew < 0.0 and not ambiguous:
            best, skew = conjugate, -skew
            grid[best] = reconstruct(*best)
            powers[best] = band_power(grid[best])
        if ambiguous:
            print(f"WARNING: the phase's skewness is {skew:+.3f}, too small to tell the columns' sign; "
                  f"keeping the rotation nearer zero ({best[0]:.1f}°) over {conjugate[0]:.1f}° with "
                  f"C1 {conjugate[1] * 1e9:+.1f} nm", flush=True)
        rotation_deg, chosen = best
        ssb = grid[best]
        phase = ssb.phase
        offset_phase = ssb.phase_with_offset(args.phase_offset)
        np.save(out / "ssb_phase.npy", phase.astype(np.float32))
        np.save(out / "ssb_phase_offset.npy", offset_phase.astype(np.float32))
        np.save(out / "ssb_object.npy", ssb.object_fourier.astype(np.complex64))
        _png(out / "ssb_phase.png", phase)
        _png(out / "ssb_phase_offset.png", offset_phase)
        for (rot, c1), other in grid.items():
            if (rot, c1) != best and rot == rotation_deg:
                _png(out / f"ssb_phase_c1_{c1 * 1e9:+.1f}nm_rejected.png", other.phase)
        report["rotation"] = {
            "com_fitted_deg": rotation.rotation_deg,
            "com_flipped": rotation.flipped,
            "com_curl_ratio": rotation.curl_ratio,
            "com_other_mirror_curl_ratio": rotation.other_curl_ratio,
            "com_divergence_skew": rotation.divergence_skew,
            "com_decisive": decisive,
            "candidates_deg": rotations,
            "applied_deg": rotation_deg,
        }
        best_power = powers[best]
        report["ssb"] = {
            "grid": [
                {"rotation_deg": rot, "c1_m": c1, "band_power": power, "relative": power / best_power}
                for (rot, c1), power in sorted(powers.items())
            ],
            "chosen_rotation_deg": rotation_deg,
            "chosen_c1_m": chosen,
            "sign_confidence": (
                best_power / powers[(rotation_deg, -chosen)] if (rotation_deg, -chosen) in powers else None
            ),
            "phase_skewness": skew,
            "skewness_ambiguous": ambiguous,
            "cutoff_inv_a": ssb.cutoff_inv_a,
            "scan_nyquist_inv_a": 0.5 / args.step_a,
            "bright_field_pixels": ssb.bright_field_pixels,
            "mean_bright_field_electrons": ssb.mean_bright_field_counts,
            "phase_offset_rad": args.phase_offset,
            "seconds": time.perf_counter() - t_ssb,
            "phase_std": float(phase.std()),
        }
        line = "; ".join(
            f"{rot:+.1f}° C1 {c1 * 1e9:+.1f} nm: {power / best_power:.3f}" for (rot, c1), power in sorted(powers.items())
        )
        print(f"SSB in {time.perf_counter() - t_ssb:.1f} s over {len(powers)} candidates (band power over the best: "
              f"{line}); chosen rotation {rotation_deg:+.1f}°, C1 {chosen * 1e9:+.1f} nm, phase skewness {skew:+.3f}; "
              f"cutoff {ssb.cutoff_inv_a:.2f} 1/Å ({1 / ssb.cutoff_inv_a:.2f} Å), scan Nyquist "
              f"{0.5 / args.step_a:.2f} 1/Å ({2 * args.step_a:.2f} Å)", flush=True)
    # 5. The PtyRAD job, with the numbers read here.
    if not args.no_ptyrad:
        raw_for_ptyrad = raw
        if counted:
            raw_for_ptyrad = out / f"{raw.stem}_counted.raw"
            native = electrons[:, :, ::-1, :] if mirror else electrons
            write_empad_raw(raw_for_ptyrad, (frame for row in native for frame in row))
        remote = f"{args.cluster_data.rstrip('/')}/{label}"
        params = ptyrad_params(
            raw_path=f"{remote}/{raw_for_ptyrad.name}",
            scan_shape=scan_shape,
            ht_v=ht_v,
            aperture_rad=aperture_rad,
            angular_pixel_rad=angular_pixel,
            c1_m=chosen,
            scan_step_m=args.step_a * 1e-10,
            mirror=mirror,
            output_dir=f"{remote}/output/",
            prefix=label,
            probe_modes=args.probe_modes,
            layers=args.layers,
            slice_thickness_a=args.slice_a,
            niter=args.niter,
        )
        dump_ptyrad_params(
            out / "ptyrad_params.yaml",
            params,
            header="Generated by scripts/reconstruct_empad.py from the calibration read off the data "
            "(report.json beside it).",
        )
        report["ptyrad"] = {
            "params": str(out / "ptyrad_params.yaml"),
            "raw_on_cluster": f"{remote}/{raw_for_ptyrad.name}",
            "raw_local": str(raw_for_ptyrad),
            "rotation_deg_for_pos_scan_affine": rotation_deg,
        }
        print(f"PtyRAD: {out / 'ptyrad_params.yaml'} (RBF {params['init_params']['meas_calibration']['value']} px, "
              f"C10 {params['init_params']['probe_aberrations']['C10']:+.0f} Å, flipT "
              f"{params['init_params']['meas_flipT']}); kind ptyrad-folder uploads this folder as it is; "
              f"for ptyrad-remote, the raw goes to {remote}/", flush=True)
        if rotation_deg:
            print(f"      the chosen {rotation_deg:.1f}° is NOT in the yaml: check PtyRAD's pos_scan_affine "
                  "order against its params template on the cluster before adding it", flush=True)
    report["seconds"] = time.perf_counter() - started
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"done in {report['seconds']:.0f} s; report {out / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
