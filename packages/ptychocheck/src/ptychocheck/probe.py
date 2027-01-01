"""The aberrations of a reconstructed probe, from its far-field phase inside the aperture.

No phase unwrapping: a first fit takes the phase steps between neighbouring pixels (each below pi),
a second takes what is left of the phase itself, which then no longer wraps.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .arrays import Array, electron_wavelength_a, wrap

# name, power n of the angle, azimuthal order m, divisor q:
# chi = 2 pi / lambda * C t^n cos(m (p - p0)) / q
TERMS = (
    ("C1", 2, 0, 2),
    ("A1", 2, 2, 2),
    ("B2", 3, 1, 1),
    ("A2", 3, 3, 3),
    ("C3", 4, 0, 4),
    ("S3", 4, 2, 1),
    ("A3", 4, 4, 4),
)
RESIDUAL_MAX_RAD = 0.5


def chi_basis(ty: Array, tx: Array, wavelength_a: float) -> tuple[list[tuple[str, int]], Array]:
    """The aberration function's terms at the angles (ty, tx) in rad, one column each: a tilt, then
    `TERMS` in A, the cosine part (0) and the sine part (1) apart."""
    t, p = np.hypot(ty, tx), np.arctan2(ty, tx)
    names, columns = [("tilt", 0), ("tilt", 1)], [tx, ty]
    for name, power, order, divisor in TERMS:
        size = 2 * np.pi / wavelength_a * t**power / divisor
        names.append((name, 0))
        columns.append(size * np.cos(order * p))
        if order:
            names.append((name, 1))
            columns.append(size * np.sin(order * p))
    return names, np.stack(columns, axis=-1)


def fit_probe(probe: Array, dx_a: float, kv: float, sign: int | None = None) -> dict[str, Any]:
    """Fit the strongest mode of `probe` (modes, y, x).

    The far field is taken as exp(i s chi). `sign` is s; without it s makes C1 positive, so the
    sign of the defocus is then a convention, not a measurement. A1's azimuth turns by 90 deg with
    it, B2's by 180, A2's by 60, S3's by 90, A3's by 45.
    """
    modes = np.asarray(probe).reshape(-1, *probe.shape[-2:])
    power = (np.abs(modes) ** 2).sum(axis=(1, 2))
    mode = modes[int(np.argmax(power))]
    n = mode.shape[0]
    if mode.shape != (n, n):
        raise ValueError(f"the probe's window is not square: {mode.shape}")
    far = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(mode)))
    amp = np.abs(far)
    wavelength = electron_wavelength_a(kv)
    theta = wavelength / (n * dx_a)
    yy, xx = np.indices((n, n), dtype=float)
    lit = amp > 0.5 * np.percentile(amp, 90)
    cy, cx = float(yy[lit].mean()), float(xx[lit].mean())
    radius = float(np.sqrt(lit.sum() / np.pi))
    inside = np.hypot(yy - cy, xx - cx) < radius - 2.0
    if inside.sum() < 100:
        raise ValueError(f"the aperture is only {radius:.1f} px in radius")
    names, basis = chi_basis((yy - cy) * theta, (xx - cx) * theta, wavelength)

    rows, steps = [], []
    for axis in (0, 1):
        ahead = np.roll(far, -1, axis)
        both = inside & np.roll(inside, -1, axis)
        steps.append(np.angle(ahead * np.conj(far))[both])
        rows.append((np.roll(basis, -1, axis) - basis)[both])
    design, step = np.concatenate(rows), np.concatenate(steps)
    scale = np.abs(design).max(axis=0)
    coef = np.linalg.lstsq(design / scale, step, rcond=None)[0] / scale

    design = np.concatenate([np.ones((inside.sum(), 1)), basis[inside]], axis=1)
    scale = np.abs(design).max(axis=0)
    coef = np.concatenate([[0.0], coef])
    for _ in range(3):
        left = far[inside] * np.exp(-1j * design @ coef)
        piston = np.angle(left.sum())
        rest = piston + wrap(np.angle(left) - piston)
        coef += np.linalg.lstsq(design / scale, rest, rcond=None)[0] / scale
    left = far[inside] * np.exp(-1j * design @ coef)
    residual = float(np.sqrt((np.angle(left) ** 2).mean()))
    largest = float(np.abs(np.concatenate(rows) @ coef[1:]).max())

    value = dict(zip(names, coef[1:], strict=True))
    s = sign if sign is not None else (1 if value["C1", 0] >= 0 else -1)
    aberrations = {}
    for name, power_, order, _ in TERMS:
        a, b = s * value[name, 0], s * value.get((name, 1), 0.0)
        unit, per = ("nm", 10.0) if power_ < 4 else ("um", 1e4)
        aberrations[f"{name}_{unit}"] = float(np.hypot(a, b) if order else a) / per
        if order:
            aberrations[f"{name}_deg"] = float(np.degrees(np.arctan2(b, a)) / order)
    return {
        "aberrations": aberrations,
        "sign": s,
        "sign_measured": False,
        "residual_rms_rad": residual,
        "largest_step_rad": largest,
        "fits": bool(residual < RESIDUAL_MAX_RAD and largest < np.pi),
        "aperture_px": radius,
        "aperture_mrad": radius * theta * 1e3,
        "mode_weights": np.sort(power / power.sum())[::-1].tolist(),
    }
