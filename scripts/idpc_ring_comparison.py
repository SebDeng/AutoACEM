"""Which Panther rings make the best iDPC? The twin, against its own full-pattern COM.

Usage: uv run python scripts/idpc_ring_comparison.py [--camera-length-mm 140]
       [--size 64] [--fov-nm 2.5] [--repeats 4] [--out outputs/idpc-ring-comparison]

DESIGN §3.22. The reference is what an infinitely segmented detector would
read: the twin's own 4D scan of the same raster, each pattern reduced to its
centre of mass and integrated exactly as the segments are. Every ring choice
the ``idpc`` workflow offers — and ``All``, the sixteen segments weighted by
their sectors' centroids — is then scored on

* **fidelity**: the correlation of its iDPC with the reference, noise-free
  and at three doses of shot noise (the twin's Poisson draw, no detector
  noise, so the comparison is between segmentations and nothing else);
* **columns**: the iDPC read at the MoS2 cell's Mo columns, S2 columns and
  empty hexagon centres, as ``S2/Mo`` and ``hollow/Mo`` — the second is where
  a blind spot draws its phantom column (DESIGN §3.15);
* **noise**: the Mo-to-hollow contrast over the shot noise's standard
  deviation, with the orientation held at the noise-free answer so the number
  is noise and nothing else; and
* **orientation**: whether the run's own auto orientation, read off the noisy
  data, lands within 5 degrees of the noise-free angle with the same sense.

Everything rests on the PROVISIONAL detector table (``ACEM_DETECTORS``): the
rings' radii are both what the segments integrate over and, for ``All``,
what they are weighted by. The camera length is the knob that slides the
30 mrad bright-field disc across them.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.dpc import SegmentedDpc, Weighting, dpc_from_segments, idpc, orient_dpc
from autoacem.config import ACEM_DETECTORS, TwinBackendConfig
from autoacem.instrument.types import FourDSettings, ScanSettings

ROOT = Path(__file__).resolve().parents[1]

#: (label, ring spec, weighting): the workflow's choices, plus the weighting
#: the "All" default hides, so each ring set is seen both ways.
CHOICES: tuple[tuple[str, str, Weighting], ...] = (
    ("BF-S", "BF-S", "unit"),
    ("BF-S (com)", "BF-S", "com"),
    ("BF-S/Inner", "BF-S/Inner", "unit"),
    ("BF-S/Outer", "BF-S/Outer", "unit"),
    ("DF-S", "DF-S", "unit"),
    ("All (com)", "All", "com"),
    ("All (unit)", "All", "unit"),
)

#: The MoS2 cell's sites in its unrotated frame, metres: Mo at the origin, S2 a
#: third of the cell's height up, the empty hexagon centre two thirds up.
_A = 3.16e-10
_SITES = {
    "Mo": ((0.0, 0.0), (_A / 2, _A * math.sqrt(3) / 2)),
    "S2": ((0.0, _A / math.sqrt(3)), (_A / 2, _A * math.sqrt(3) / 2 + _A / math.sqrt(3))),
    "hollow": ((0.0, 2 * _A / math.sqrt(3)), (_A / 2, _A * math.sqrt(3) / 2 - _A / math.sqrt(3))),
}

_DOSES_S = (1e-6, 2.5e-7, 6e-8)
_CURRENT_A = 30e-12
_SEGMENTS = [n for g in ACEM_DETECTORS if g.name in ("BF-S", "DF-S") for n in g.segment_names()]


def _twin(camera_length_m: float) -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(
            physics="wave",
            sample="mos2",
            seed=42,
            supercell=(3, 2),
            rotation_rad=0.0,
            vacancy_fraction=0.0,
            ht_v=80e3,
            aperture_rad=30e-3,
            smatrix_interpolation=2,
            smatrix_cache_dir=None,
            probe_current_a=_CURRENT_A,
            camera_length_m=camera_length_m,
        )
    )
    twin.set_defocus(0.0)
    return twin


def _site_mask(size: int, fov_m: float, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Pixel indices (rows, cols) of every site of ``name`` inside the frame's interior."""
    pixel = fov_m / size
    rows, cols = [], []
    cell_y = _A * math.sqrt(3)
    for x0, y0 in _SITES[name]:
        for i in range(-20, 21):
            for j in range(-20, 21):
                x, y = x0 + i * _A, y0 + j * cell_y
                c = (x + fov_m / 2) / pixel - 0.5
                r = (y + fov_m / 2) / pixel - 0.5
                if 3 <= c < size - 3 and 3 <= r < size - 3:
                    rows.append(round(r))
                    cols.append(round(c))
    return np.asarray(rows), np.asarray(cols)


def _sites(image: np.ndarray, masks: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Each site's mean over a 3x3 neighbourhood, against the frame's mean."""
    centred = image - image.mean()
    out = {}
    for name, (rows, cols) in masks.items():
        values = [
            centred[r - 1 : r + 2, c - 1 : c + 2].mean() for r, c in zip(rows, cols, strict=True)
        ]
        out[name] = float(np.mean(values))
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _reference(twin: TwinMicroscope, size: int, fov_m: float, high_pass: float) -> np.ndarray:
    """iDPC from the full pattern's centre of mass: the infinitely segmented detector."""
    twin.set_probe_current(1e-9)  # ~6e6 electrons a pattern: the COM is the expectation's
    series = twin.acquire_4d(FourDSettings(camera="EMPAD", size_px=size, dwell_time_s=1e-3))
    frames = series.collect().frames
    twin.set_probe_current(_CURRENT_A)
    first = frames[0].data
    step_y, step_x = frames[0].metadata.extra["angular_pixel_rad"]
    ty = (np.arange(first.shape[0]) + 0.5 - first.shape[0] / 2) * step_y
    tx = (np.arange(first.shape[1]) + 0.5 - first.shape[1] / 2) * step_x
    cx = np.zeros((size, size))
    cy = np.zeros((size, size))
    for frame in frames:
        row, col = frame.metadata.extra["scan_index"]
        pattern = np.asarray(frame.data, dtype=np.float64)
        total = pattern.sum()
        cx[row, col] = float((pattern.sum(axis=0) * tx).sum() / total)
        cy[row, col] = float((pattern.sum(axis=1) * ty).sum() / total)
    gx, gy, _ = orient_dpc(cx, cy, fov_m / size, high_pass_rad_per_m=high_pass)
    return idpc(gx, gy, fov_m / size, high_pass_rad_per_m=high_pass)


def run(camera_length_mm: float, size: int, fov_nm: float, repeats: int) -> dict:
    fov_m = fov_nm * 1e-9
    pixel = fov_m / size
    high_pass = 2.0 * math.pi / fov_m
    twin = _twin(camera_length_mm * 1e-3)
    twin.set_field_of_view(fov_m)
    masks = {name: _site_mask(size, fov_m, name) for name in _SITES}

    started = time.time()
    reference = _reference(twin, size, fov_m, high_pass)
    ref_sites = _sites(reference, masks)
    print(f"reference (4D COM, {size}^2 patterns): {time.time() - started:.0f} s")

    settings = ScanSettings(size_px=size, dwell_time_s=1e-6)
    ideal_frames = {name: twin.render_ideal(settings, detector=name) for name in _SEGMENTS}
    results: dict[str, dict] = {
        "reference": {
            "S2/Mo": ref_sites["S2"] / ref_sites["Mo"],
            "hollow/Mo": ref_sites["hollow"] / ref_sites["Mo"],
        }
    }
    ideal: dict[str, SegmentedDpc] = {}
    for label, spec, weighting in CHOICES:
        reduced = dpc_from_segments(
            ideal_frames, ACEM_DETECTORS, spec, pixel,
            high_pass_rad_per_m=high_pass, weighting=weighting,
        )
        ideal[label] = reduced
        sites = _sites(reduced.idpc, masks)
        results[label] = {
            "fidelity_noise_free": _corr(reduced.idpc, reference),
            "S2/Mo": sites["S2"] / sites["Mo"],
            "hollow/Mo": sites["hollow"] / sites["Mo"],
            "doses": {},
        }

    for dwell in _DOSES_S:
        electrons = _CURRENT_A / 1.602176634e-19 * dwell
        dose = electrons / (pixel * 1e10) ** 2
        runs = []
        for _ in range(repeats):
            frames = twin.acquire_stem_frames(
                ScanSettings(size_px=size, dwell_time_s=dwell), _SEGMENTS
            )
            runs.append({f.metadata.detector: f.data.astype(np.float64) for f in frames})
        for label, spec, weighting in CHOICES:
            base = ideal[label]
            sites0 = _sites(base.idpc, masks)
            contrast = sites0["Mo"] - sites0["hollow"]
            fidelity, snr, oriented = [], [], []
            for lit in runs:
                held = dpc_from_segments(
                    lit, ACEM_DETECTORS, spec, pixel, high_pass_rad_per_m=high_pass,
                    weighting=weighting,
                    rotation_rad=base.orientation.angle_rad,
                    flip=base.orientation.flip,
                )
                scale = float(np.vdot(held.idpc, base.idpc) / np.vdot(base.idpc, base.idpc))
                noise = held.idpc / scale - base.idpc
                snr.append(contrast / float(noise.std()))
                fidelity.append(_corr(held.idpc, reference))
                auto = dpc_from_segments(
                    lit, ACEM_DETECTORS, spec, pixel, high_pass_rad_per_m=high_pass,
                    weighting=weighting,
                )
                turn = auto.orientation.angle_rad - base.orientation.angle_rad
                error = math.degrees(math.remainder(turn, 2 * math.pi))
                oriented.append(
                    auto.orientation.source == "auto"
                    and auto.orientation.flip == base.orientation.flip
                    and abs(error) < 5.0
                )
            results[label]["doses"][f"{dose:.0f} e/A2"] = {
                "dwell_s": dwell,
                "fidelity": float(np.mean(fidelity)),
                "snr": float(np.mean(snr)),
                "oriented": f"{sum(oriented)}/{len(oriented)}",
            }
    return {
        "camera_length_mm": camera_length_mm,
        "size_px": size,
        "fov_nm": fov_nm,
        "pixel_A": pixel * 1e10,
        "repeats": repeats,
        "results": results,
    }


def _table(report: dict) -> str:
    doses = list(next(v for k, v in report["results"].items() if k != "reference")["doses"])
    head = ["choice", "fidelity (no noise)", "S2/Mo", "hollow/Mo"]
    head += [f"{d}: fidelity / SNR / oriented" for d in doses]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, row in report["results"].items():
        if label == "reference":
            cells = ["4D COM (reference)", "1", f"{row['S2/Mo']:.2f}", f"{row['hollow/Mo']:.2f}"]
            cells += ["" for _ in doses]
        else:
            cells = [label, f"{row['fidelity_noise_free']:.3f}", f"{row['S2/Mo']:.2f}",
                     f"{row['hollow/Mo']:.2f}"]
            cells += [
                f"{row['doses'][d]['fidelity']:.3f} / {row['doses'][d]['snr']:.1f} / "
                f"{row['doses'][d]['oriented']}"
                for d in doses
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--camera-length-mm", type=float, nargs="+", default=[140.0])
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--fov-nm", type=float, default=2.5)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "idpc-ring-comparison")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for cl in args.camera_length_mm:
        report = run(cl, args.size, args.fov_nm, args.repeats)
        name = f"cl{cl:.0f}mm"
        (args.out / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(f"\ncamera length {cl:.0f} mm, {args.size} px over {args.fov_nm} nm "
              f"({report['pixel_A']:.2f} A/px), {args.repeats} noisy repeats per dose\n")
        print(_table(report))


if __name__ == "__main__":
    main()
