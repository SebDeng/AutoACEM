"""Follow one particle from frame to frame by the pattern of blobs around it.

Whole-frame correlation slides along a long edge such as the rim of a hole. Here both frames are
filtered to the particles' size, a square around the particle is cut from the last frame, and
normalised cross-correlation finds it in the next. The runner-up, the best place well away from the
peak, says whether the answer can be believed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .image import NotFound, gaussian

Point = tuple[float, float]

MIN_NCC = 0.45
MAX_RATIO, MIN_MARGIN = 0.85, 0.08  # a tie: both the ratio and the margin to the runner-up are poor
# a prediction from the last step decides when the peak is this near it and the runner-up this far
NEAR_PX, FAR_PX, MIN_NCC_PREDICTED = 50.0, 150.0, 0.2


@dataclass(frozen=True)
class Found:
    x: float
    y: float
    ncc: float
    rival: Point
    rival_ncc: float
    sure: bool
    by: str  # what made it sure, or what is wrong


def blobs(a: np.ndarray, small_px: float = 2.0, large_px: float = 7.0) -> np.ndarray:
    """What is brighter than its surround and between the two sizes."""
    a = np.asarray(a, float)
    a = (a - a.mean()) / (a.std() + 1e-9)
    return np.clip(gaussian(a, small_px) - gaussian(a, large_px), 0, None)


def _ncc(template: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation for every whole position of the template's corner."""
    m, shape = template.shape[0], frame.shape
    t = (template - template.mean()) / (template.std() + 1e-9)
    frame = frame - frame.mean()
    spectrum = np.fft.rfft2(frame)
    num = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(t, shape)), shape)
    box = np.conj(np.fft.rfft2(np.ones((m, m)), shape))
    s1 = np.fft.irfft2(spectrum * box, shape)
    s2 = np.fft.irfft2(np.fft.rfft2(frame**2) * box, shape)
    sd = np.sqrt(np.maximum(s2 - s1**2 / m**2, 1e-6 * frame.var() * m**2 + 1e-12))
    return (num / sd / m)[: shape[0] - m + 1, : shape[1] - m + 1]


def _vertex(low: float, mid: float, high: float) -> float:
    """Where the parabola through three values peaks, in steps from the middle one."""
    bend = low - 2 * mid + high
    return 0.5 * (low - high) / bend if bend < 0 else 0.0


def locate(last: np.ndarray, new: np.ndarray, at: Point, *, half_px: int = 90,
           search_px: float = 400.0, blob_px: Point = (2.0, 7.0), apart_px: int = 45,
           expect: Point | None = None) -> Found:
    """Where the point `at` of `last` is in `new`.

    `half_px` is half the template's side, `search_px` the farthest move looked for, `blob_px` the
    sizes kept, and the runner-up is sought more than `apart_px` from the peak. `expect` is where
    the last step says it will be: it can confirm the peak, never replace it.
    """
    if last.shape != new.shape:
        raise NotFound(f"frames of {last.shape} and {new.shape} pixels: take them alike")
    x0, y0 = round(at[0]), round(at[1])
    h, w = last.shape
    if not (half_px <= x0 <= w - half_px and half_px <= y0 <= h - half_px):
        raise NotFound(f"the {2 * half_px} px square around ({x0}, {y0}) leaves the frame")
    cut = blobs(last, *blob_px)[y0 - half_px : y0 + half_px, x0 - half_px : x0 + half_px]
    ncc = _ncc(cut, blobs(new, *blob_px))
    cy, cx = np.ogrid[half_px : half_px + ncc.shape[0], half_px : half_px + ncc.shape[1]]
    ncc[np.hypot(cx - at[0], cy - at[1]) > search_px] = -1.0
    j, i = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    peak = float(ncc[j, i])
    dx = _vertex(*ncc[j, i - 1 : i + 2]) if 0 < i < ncc.shape[1] - 1 else 0.0
    dy = _vertex(*ncc[j - 1 : j + 2, i]) if 0 < j < ncc.shape[0] - 1 else 0.0
    x, y = float(i + half_px + at[0] - x0 + dx), float(j + half_px + at[1] - y0 + dy)
    ncc[max(0, j - apart_px) : j + apart_px + 1, max(0, i - apart_px) : i + apart_px + 1] = -1.0
    j, i = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    rival, second = (float(i + half_px), float(j + half_px)), float(ncc[j, i])
    return Found(x, y, peak, rival, second, *_judge((x, y), peak, rival, second, expect))


def _judge(at: Point, peak: float, rival: Point, second: float,
           expect: Point | None) -> tuple[bool, str]:
    if expect and peak >= MIN_NCC_PREDICTED and math.dist(at, expect) <= NEAR_PX \
            and math.dist(rival, expect) >= FAR_PX:
        return True, "the peak is where the last step says, the runner-up is not"
    if peak < MIN_NCC:
        return False, f"the peak is weak: {peak:.2f} under {MIN_NCC}"
    if second > MAX_RATIO * peak and peak - second < MIN_MARGIN:
        return False, f"a tie: {second:.2f} at ({rival[0]:.0f}, {rival[1]:.0f}) against {peak:.2f}"
    return True, "the peak stands over the runner-up"


def follow(frames: Iterable[np.ndarray], at: Point, *, tilts_deg: Sequence[float] | None = None,
           **how) -> list[Found]:
    """Follow the point `at` of the first frame through the others, each against the one before.

    With the frames' tilts, the move per degree of the last step predicts the next. It stops at the
    first frame that is not sure; that one is the last in the list.
    """
    frames = iter(frames)
    last = next(frames)
    out: list[Found] = []
    rate: Point | None = None
    for n, new in enumerate(frames, 1):
        turn = tilts_deg[n] - tilts_deg[n - 1] if tilts_deg else 0.0
        expect = (at[0] + rate[0] * turn, at[1] + rate[1] * turn) if rate and turn else None
        f = locate(last, new, at, expect=expect, **how)
        out.append(f)
        if not f.sure:
            break
        if turn:
            rate = ((f.x - at[0]) / turn, (f.y - at[1]) / turn)
        at, last = (f.x, f.y), new
    return out
