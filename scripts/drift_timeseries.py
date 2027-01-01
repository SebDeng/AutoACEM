"""Sample drift over time, one frame every N seconds: a thermal drift test.

Takes a frame at the current stage position every ``--interval-s`` for
``--minutes`` (beam blanked in between), registers each frame against the
previous one (coarse on a lattice-free low-pass, then refined within half a
lattice period at full resolution), accumulates the trajectory and prints one
line per frame: time, cumulative (x, y) and the speed over the last
``--window`` frames. Measure-only: nothing moves the stage or the deflectors.

Events: append a line to ``<out>/events.txt`` while it runs (e.g.
``echo heater on >> .../events.txt``); the script stamps each new line with the
time it first sees it and draws it on the plot.

Stop early: create ``<out>/STOP``. The beam is blanked on every exit path.

Settling: the speed is a least-squares fit over the last ``--window`` frames;
once it stays under ``--settled-nm-min`` for ``--settled-checks`` fits in a row
the line says SETTLED (``--stop-when-settled`` ends the run there), and every
line projects how far the field walks during a ``--write-s`` write.

Output: ``<data root>/site-raw/<UTC date>/drift_<time>/`` (off the repository)
— ``frames/*.npy`` + ``.png``, ``trajectory.json``, ``trajectory.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def _blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(
        np.fft.fft2(a) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (fx**2 + fy**2))
    ).real


def _xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross-correlation map, peak at the shift of ``a``'s content relative to ``b``."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * w)
    fb = np.fft.fft2((b - b.mean()) * w)
    return np.fft.fftshift(np.fft.ifft2(fa * np.conj(fb)).real)


def _peak(r: np.ndarray, centre: tuple[int, int] | None = None, radius: int | None = None):
    n0, n1 = r.shape[0] // 2, r.shape[1] // 2
    if centre is None:
        i, j = np.unravel_index(int(np.argmax(r)), r.shape)
    else:
        ci, cj = centre[0] + n0, centre[1] + n1
        sub = r[ci - radius : ci + radius + 1, cj - radius : cj + radius + 1]
        di, dj = np.unravel_index(int(np.argmax(sub)), sub.shape)
        i, j = ci - radius + di, cj - radius + dj

    def para(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d

    si = para(r[i - 1, j], r[i, j], r[(i + 1) % r.shape[0], j]) if 0 < i < r.shape[0] - 1 else 0.0
    sj = para(r[i, j - 1], r[i, j], r[i, (j + 1) % r.shape[1]]) if 0 < j < r.shape[1] - 1 else 0.0
    return (i - n0 + si, j - n1 + sj)


def register(
    ref: np.ndarray, moved: np.ndarray, pixel_m: float, coarse_m: float
) -> tuple[float, float]:
    """(dx, dy) in metres of ``moved``'s content relative to ``ref`` (x along columns)."""
    sig = coarse_m / pixel_m
    ci, cj = _peak(_xcorr(_blur(moved, sig), _blur(ref, sig)))
    radius = max(2, round(0.4 * coarse_m / pixel_m))
    fi, fj = _peak(_xcorr(_blur(moved, 1.0), _blur(ref, 1.0)), (round(ci), round(cj)), radius)
    return fj * pixel_m, fi * pixel_m


def register_near(
    ref: np.ndarray, moved: np.ndarray, pixel_m: float, prior_m, radius_m: float
) -> tuple[np.ndarray, bool]:
    """Full-resolution match searched only within ``radius_m`` of ``prior_m``.

    On a lattice a window under half the lattice constant cannot alias, which a
    whole-frame match on a low-dose frame does (steps of one and two lattice
    vectors, for instance at 7.6 nm / 512 px / 1 us). Returns the shift in
    metres and whether the peak sat on the window's edge (the prior was off by
    more than the window: do not trust it).
    """
    c = (round(prior_m[1] / pixel_m), round(prior_m[0] / pixel_m))
    r = max(2, round(radius_m / pixel_m))
    fi, fj = _peak(_xcorr(_blur(moved, 1.0), _blur(ref, 1.0)), c, r)
    shift = np.array([fj * pixel_m, fi * pixel_m])
    edge = max(abs(fi - c[0]), abs(fj - c[1])) >= r - 0.5
    return shift, bool(edge)


def _velocity(rows: list[dict]) -> tuple[float, float]:
    """Least-squares slope of x and y against time over ``rows``, nm/min."""
    t = np.array([r["t_min"] for r in rows])
    if t[-1] <= t[0]:
        return 0.0, 0.0
    vx = float(np.polyfit(t, [r["x_nm"] for r in rows], 1)[0])
    vy = float(np.polyfit(t, [r["y_nm"] for r in rows], 1)[0])
    return vx, vy


def _png(path: Path, data: np.ndarray) -> None:
    from PIL import Image

    lo, hi = np.percentile(data, (0.5, 99.5))
    hi = hi if hi > lo else lo + 1
    Image.fromarray((np.clip((data - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(path)


def _plot(out: Path, t_min, xs, ys, events) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a1.plot(t_min, xs, ".-", label="x")
    a1.plot(t_min, ys, ".-", label="y")
    a1.set_ylabel("cumulative drift (nm)")
    a1.legend()
    if len(t_min) > 1:
        dt = np.diff(t_min)
        speed = np.hypot(np.diff(xs), np.diff(ys)) / np.where(dt > 0, dt, np.nan)
        a2.plot(t_min[1:], speed, ".-")
    a2.set_ylabel("speed (nm/min)")
    a2.set_xlabel("time (min)")
    for ax in (a1, a2):
        for te, text in events:
            ax.axvline(te, color="k", ls="--", lw=0.8)
            ax.text(te, ax.get_ylim()[1], f" {text}", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=120)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/local/site.yaml")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--fov-nm", type=float, default=None, help="default: keep the column's")
    p.add_argument("--size-px", type=int, default=512)
    p.add_argument("--dwell-us", type=float, default=1.0)
    p.add_argument("--detector", default="HAADF")
    p.add_argument("--interval-s", type=float, default=20.0)
    p.add_argument("--minutes", type=float, default=20.0)
    p.add_argument(
        "--coarse-nm",
        type=float,
        default=0.6,
        help="low-pass for the coarse match; > the lattice period",
    )
    p.add_argument("--window", type=int, default=4, help="frames in the speed fit")
    p.add_argument(
        "--lattice-nm",
        type=float,
        default=0.316,
        help="track within 0.45 of this of the predicted position (0 = whole-frame only)",
    )
    p.add_argument(
        "--settled-nm-min", type=float, default=0.5, help="speed below this counts as settled"
    )
    p.add_argument(
        "--settled-checks", type=int, default=3, help="consecutive settled fits to call it"
    )
    p.add_argument("--stop-when-settled", action="store_true")
    p.add_argument(
        "--write-s", type=float, default=60.0, help="project the walk over a write this long"
    )
    p.add_argument("--out", default=None, help="default: <data root>/site-raw/<date>/drift_<time>")
    a = p.parse_args()

    from autoacem.config import create_microscope, load_config
    from autoacem.instrument.types import OpticalMode, ScanSettings

    if not a.confirm:
        print(
            f"would scan {a.size_px} px @ {a.dwell_us} us every {a.interval_s} s for "
            f"{a.minutes} min; add --confirm"
        )
        return 2
    config = load_config(a.config)
    now = datetime.now(UTC)
    out = Path(
        a.out or Path(config.data.root) / "site-raw" / f"{now:%Y-%m-%d}" / f"drift_{now:%H%M%S}"
    )
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "events.txt").touch()
    m = create_microscope(config)
    settled_run = 0
    rows: list[dict] = []
    events: list[tuple[float, str]] = []
    seen = 0
    fov0 = None
    try:
        if m.get_optical_mode() is not OpticalMode.STEM:
            raise SystemExit("not in STEM")
        fov0 = m.get_field_of_view()
        if a.fov_nm:
            m.set_field_of_view(a.fov_nm * 1e-9)
        fov = m.get_field_of_view()
        pixel = fov / a.size_px
        settings = ScanSettings(size_px=a.size_px, dwell_time_s=a.dwell_us * 1e-6)
        print(
            f"fov {fov * 1e9:.2f} nm, pixel {pixel * 1e12:.1f} pm, every {a.interval_s} s; "
            f"events: {out / 'events.txt'}, stop: {out / 'STOP'}"
        )
        t_start = time.time()
        prev = None
        ref = None  # the frame positions are tracked against (re-taken past a quarter field)
        ref_pos = np.zeros(2)  # where ref sits, metres from the first frame
        pos = np.zeros(2)
        vel = np.zeros(2)
        t_prev = None
        cx = cy = 0.0
        k = 0
        while time.time() - t_start < a.minutes * 60 and not (out / "STOP").exists():
            t_frame = time.time()
            # Unblank for the scan only. A column may expose during an acquisition
            # whatever the blanker says; a twin needs the blanker open.
            m.unblank_beam()
            try:
                frame = m.acquire_stem_frames(settings, [a.detector])[0]
            finally:
                m.blank_beam()
            data = np.asarray(frame.data, dtype=np.float64)
            t_min = (t_frame - t_start) / 60.0
            np.save(out / "frames" / f"{k:03d}.npy", frame.data)
            _png(out / "frames" / f"{k:03d}.png", data)
            note = ""
            if prev is None:
                ref, t_prev = data, t_frame
            else:
                dt = t_frame - t_prev
                step = np.array(register(prev, data, pixel, a.coarse_nm * 1e-9))
                if a.lattice_nm > 0:
                    # Continuity: search near where the last position and velocity
                    # put the sample, against the reference frame, inside half a
                    # lattice constant — so a lattice-vector slip cannot happen.
                    predicted = pos + vel * dt
                    near, edge = register_near(
                        ref, data, pixel, predicted - ref_pos, 0.45 * a.lattice_nm * 1e-9
                    )
                    new = near + ref_pos
                    if edge:
                        new = pos + step  # the prior was off: fall back, and say so
                        note = "  (moved past the continuity window: whole-frame step used)"
                    elif np.hypot(*(step - (new - pos))) > 0.5 * a.lattice_nm * 1e-9:
                        note = "  (whole-frame step disagrees: a lattice slip, ignored)"
                else:
                    new = pos + step
                vel = (new - pos) / dt if dt > 0 else vel
                pos, t_prev = new, t_frame
                if np.hypot(*(pos - ref_pos)) > fov / 4:
                    ref, ref_pos = data, pos.copy()
                cx, cy = pos[0] * 1e9, pos[1] * 1e9
            prev = data
            lines = (out / "events.txt").read_text(encoding="utf-8").splitlines()
            for text in lines[seen:]:
                if text.strip():
                    events.append((t_min, text.strip()))
                    print(f"  [event @ {t_min:.2f} min] {text.strip()}")
            seen = len(lines)
            rows.append({"k": k, "t_min": t_min, "x_nm": cx, "y_nm": cy})
            speed = ""
            if len(rows) >= a.window:
                vx, vy = _velocity(rows[-a.window :])
                v = float(np.hypot(vx, vy))
                rows[-1]["speed_nm_min"] = v
                walk = v * a.write_s / 60.0
                settled_run = settled_run + 1 if v < a.settled_nm_min else 0
                speed = (
                    f"  speed {v:.3f} nm/min ({vx:+.2f}, {vy:+.2f}); "
                    f"{walk:.2f} nm per {a.write_s:.0f} s"
                )
                if settled_run >= a.settled_checks:
                    speed += f"  SETTLED (< {a.settled_nm_min} nm/min x{settled_run})"
            print(
                f"  {k:3d} t {t_min:6.2f} min  x {cx:+8.3f}  y {cy:+8.3f} nm{speed}{note}",
                flush=True,
            )
            k += 1
            if a.stop_when_settled and settled_run >= a.settled_checks:
                break
            wait = a.interval_s - (time.time() - t_frame)
            while wait > 0 and not (out / "STOP").exists():
                time.sleep(min(wait, 0.5))
                wait = a.interval_s - (time.time() - t_frame)
    finally:
        try:
            m.blank_beam()
        finally:
            if fov0 is not None and a.fov_nm:
                m.set_field_of_view(fov0)
            m.close()
        (out / "trajectory.json").write_text(
            json.dumps({"rows": rows, "events": events, "args": vars(a)}, indent=2)
        )
        if rows:
            _plot(
                out,
                np.array([r["t_min"] for r in rows]),
                np.array([r["x_nm"] for r in rows]),
                np.array([r["y_nm"] for r in rows]),
                events,
            )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
