"""The aberrations, from how Ronchigram patches move between neighbouring scan positions.

At scan position p the Ronchigram shows the specimen point ``p + grad W(theta)`` at angle theta. A
scan step ``dp`` therefore moves the feature seen at theta to ``theta + u`` with

    grad W(theta + u) - grad W(theta) = dp

which is exact and linear in the coefficients. ``u`` is read for many detector patches, for the
fast and the slow step, from the cross-power summed over all neighbouring frame pairs: thousands of
pairs, so a few electrons a pixel are enough. The second patch is taken where the current estimate
predicts it, and the fit is repeated.

The idea is that of US patent 6,552,340 (see README.md, "How it works"); the patent's
first-order form ``H u = dp`` is used only to start, because it biases the second-order terms when a
patch moves several pixels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import terms
from .data import Disc, find_disc, mean_pattern
from .errors import NoFit
from .geometry import WORKABLE_PX, peak_offset


@dataclass(frozen=True)
class Fit:
    """Aberrations in the detector frame and the fit sign (``terms``), metres."""

    values: dict[str, complex]
    sigma: dict[str, float]
    disc: Disc
    patches: int
    kept: int
    #: The correlation peak's height, 1 for identical patches: the median over the patches.
    peak: float
    residual_m: float
    step_m: float
    max_angle_rad: float
    warnings: tuple[str, ...] = field(default=())

    @property
    def defocus_m(self) -> float:
        return self.values["C10"].real

    def a1_floor_m(self, ratio_sigma: float) -> float:
        """The C12 that an error ``ratio_sigma`` in the slow/fast step ratio imitates."""
        return abs(self.defocus_m) * ratio_sigma / 2

    def to_dict(self) -> dict:
        """Plain JSON types; a complex value is [real, imaginary]."""
        out = asdict(self)
        out["values"] = {k: [v.real, v.imag] for k, v in self.values.items()}
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> Fit:
        return cls(**{**raw, "values": {k: complex(*v) for k, v in raw["values"].items()},
                      "disc": Disc(**raw["disc"]), "warnings": tuple(raw["warnings"])})


def scan_vectors(step_m: float, rotation_deg: float, slow_over_fast: float) -> np.ndarray:
    """Columns: the fast and the slow scan step in the detector frame, (y, x), metres."""
    c, s = np.cos(np.radians(rotation_deg)), np.sin(np.radians(rotation_deg))
    return step_m * np.array([[s, -c * slow_over_fast], [c, s * slow_over_fast]])


def _predicted(values: dict[str, complex], at: np.ndarray, dp: np.ndarray) -> np.ndarray:
    """The patch motion u (rad) the coefficients predict at one angle for one scan step."""

    def grad(a: np.ndarray) -> np.ndarray:
        return terms.gradient(a[None, :], values)[0]

    def hessian(a: np.ndarray, h: float = 1e-6) -> np.ndarray:
        e = h * np.eye(2)
        return np.column_stack([(grad(a + e[k]) - grad(a - e[k])) / (2 * h) for k in range(2)])

    start = grad(at)
    u = np.linalg.solve(hessian(at), dp)
    for _ in range(4):
        u = u - np.linalg.solve(hessian(at + 0.5 * u), grad(at + u) - start - dp)
    return u


def _patch_motion(a: np.ndarray, b: np.ndarray, window: np.ndarray) -> tuple[np.ndarray, float]:
    """d with b(x) ~ a(x - d), from the cross-power summed over the stacks, and the peak's height.

    The correlation of two windowed patches is the texture's times the window's own, which pulls
    the peak toward a whole pixel; the window's is divided out, and the peak is then read off the
    band-limited correlation itself instead of its pixels.
    """
    a = (a - a.mean((1, 2), keepdims=True)) * window
    b = (b - b.mean((1, 2), keepdims=True)) * window
    size = window.shape[0]
    power = (np.fft.fft2(b) * np.conj(np.fft.fft2(a))).sum(0)
    own = np.abs(np.fft.fft2(window)) ** 2
    c, w = (np.fft.fftshift(np.fft.ifft2(p).real) for p in (power, own))
    i, j = np.unravel_index(int(np.argmax(np.where(w > 0.3 * w.max(), c / w, -np.inf))), c.shape)
    norm = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    peak = float(c[i, j] / norm) if norm else 0.0
    at = np.array([i, j], dtype=float) - size // 2
    f = np.fft.fftfreq(size)
    for spacing in (0.25, 0.025):
        near = spacing * np.arange(-4, 5)
        rows = np.exp(2j * np.pi * np.outer(at[0] + near, f))
        columns = np.exp(2j * np.pi * np.outer(f, at[1] + near))
        fine = (rows @ power @ columns).real / (rows @ own @ columns).real
        m, n = np.unravel_index(int(np.argmax(fine[1:-1, 1:-1])), (7, 7))
        at += spacing * (np.array([m + 1, n + 1]) - 4 + peak_offset(fine, m + 1, n + 1))
    return at, peak


def fit(
    data: np.ndarray,
    *,
    step_m: float,
    rad_per_px: float,
    rotation_deg: float,
    slow_over_fast: float = 1.0,
    order: int = 3,
    patch_px: int = 24,
    grid_px: int = 6,
    inside: float = 0.95,
) -> Fit:
    """Fit the aberrations of a scan ``data`` (slow, fast, rows, columns).

    ``rotation_deg`` is the fast step's direction on the detector (``geometry.read_geometry``), and
    ``slow_over_fast`` the ratio of the two steps. Patches lie ``inside`` this part of the disc.
    Raises ``NoFit`` when too few patches can be followed.
    """
    half = patch_px // 2
    size_px = data.shape[2]
    mean = mean_pattern(data)
    disc = find_disc(mean)
    flat = np.where(mean > 0.2 * mean.max(), mean, np.inf).astype(np.float32)
    steps = scan_vectors(step_m, rotation_deg, slow_over_fast)
    wanted = terms.unknowns(order)
    window = np.outer(np.hanning(2 * half), np.hanning(2 * half)).astype(np.float32)
    corners = np.arange(half, size_px - half + 1, grid_px)
    centres = [
        (y, x) for y in corners for x in corners
        if np.hypot(y - disc.y, x - disc.x) <= inside * disc.radius - half
    ]

    def cut(frames: np.ndarray, y: int, x: int) -> np.ndarray:
        box = np.s_[y - half : y + half, x - half : x + half]
        stack = np.asarray(frames[:, :, box[0], box[1]], dtype=np.float32)
        return stack.reshape(-1, 2 * half, 2 * half) / flat[box]

    def measure(guess) -> np.ndarray:
        """Rows (y, x, fast u_y, u_x, slow u_y, u_x, peak): angles in rad, one row a patch."""
        rows = []
        for y, x in centres:
            at = rad_per_px * np.array([y - disc.y, x - disc.x])
            row, peaks = [*at], []
            for k, (first, second) in enumerate(
                [(data[:, :-1], data[:, 1:]), (data[:-1], data[1:])]
            ):
                jump = np.round(guess(at, steps[:, k]) / rad_per_px).astype(int)
                to = np.array([y, x]) + jump
                if to.min() < half or to.max() > size_px - half:
                    break
                moved, peak = _patch_motion(cut(first, y, x), cut(second, *to), window)
                if peak <= 0:
                    break
                row += [*((jump + moved) * rad_per_px)]
                peaks.append(peak)
            else:
                rows.append([*row, min(peaks)])
        if len(rows) < max(6, len(wanted)):
            raise NoFit(f"only {len(rows)} of {len(centres)} patches could be followed")
        return np.array(rows)

    # To start: patches compared in place, and the median of their local magnifications.
    rows = measure(lambda at, dp: np.zeros(2))
    motions = rows[:, 2:6].reshape(-1, 2, 2).transpose(0, 2, 1)
    motions = motions[np.abs(np.linalg.det(motions)) > 1e-14]
    if not len(motions):
        raise NoFit("no patch moves between scan positions: too far from focus, or no texture")
    local = steps @ np.linalg.inv(motions)
    start = np.median(0.5 * (local + local.transpose(0, 2, 1)), axis=0)
    guess = lambda at, dp: np.linalg.solve(start, dp)
    for _ in range(2):
        rows = measure(guess)
        values, sigma, kept, residual = _solve(rows, steps, wanted)
        guess = lambda at, dp, v=values: _predicted(v, at, dp)
    reach = float(np.hypot(rows[kept, 0], rows[kept, 1]).max())
    peak = float(np.median(rows[:, 6]))
    moved_px = float(np.median(np.hypot(rows[:, 2], rows[:, 3]))) / rad_per_px
    return Fit(values, sigma, disc, len(rows), int(kept.sum()), peak, residual, step_m, reach,
               _warnings(moved_px, peak, residual / step_m, kept.mean()))


def _solve(rows, steps, wanted):
    """Robust weighted least squares of the exact relation, four equations a patch."""
    at = rows[:, :2]
    blocks, target = [], []
    for k in range(2):
        to = at + rows[:, 2 + 2 * k : 4 + 2 * k]
        change = np.stack([terms.grad_basis(to, *u) - terms.grad_basis(at, *u) for u in wanted], 2)
        for part in range(2):
            blocks.append(change[:, part, :])
            target.append(np.full(len(rows), steps[part, k]))
    a, y = np.vstack(blocks), np.concatenate(target)
    weight = np.clip(rows[:, 6], 0, None)
    kept = weight > 0
    # Columns differ by many powers of ten (metres per radian^n): scale them before solving.
    scale = np.linalg.norm(a, axis=0)
    for _ in range(4):
        w = np.tile(weight * kept, 4)
        x, *_ = np.linalg.lstsq(a / scale * w[:, None], y * w, rcond=None)
        off = np.sqrt(((y - a / scale @ x).reshape(4, -1) ** 2).sum(0))
        kept = (off <= 3 * np.median(off[kept]) + 1e-15) & (weight > 0)
    w = np.tile(weight * kept, 4)
    w = w / w[w > 0].mean()
    used = w > 0
    spread = ((w * (y - a / scale @ x))[used] ** 2).sum() / max(used.sum() - len(wanted), 1)
    weighted = a / scale * w[:, None]
    errors = np.sqrt(np.diag(spread * np.linalg.pinv(weighted.T @ weighted))) / scale
    values: dict[str, complex] = {}
    sigma: dict[str, float] = {}
    for (n, m, part), v, e in zip(wanted, x / scale, errors, strict=True):
        key = terms.name(n, m)
        values[key] = values.get(key, 0) + complex(v) * (1j if part else 1)
        sigma[key] = float(np.hypot(sigma.get(key, 0.0), e) / (np.sqrt(2) if part else 1))
    return values, sigma, kept, float(np.sqrt(spread))


def _warnings(moved_px: float, peak: float, residual: float, kept: float) -> tuple[str, ...]:
    """What in the fit itself says not to trust it."""
    out = []
    if not WORKABLE_PX[0] <= moved_px <= WORKABLE_PX[1]:
        out.append(f"patches move {moved_px:.1f} px a scan step; change the defocus or the step")
    if peak < 0.05:
        out.append(f"weak correlation ({peak:.3f}): too little texture or too few electrons")
    if residual > 0.1:
        out.append(f"residual is {residual:.0%} of the scan step: wrong geometry, or an edge")
    if kept < 0.7:
        out.append(f"only {kept:.0%} of the patches agree with one surface")
    return tuple(out)
