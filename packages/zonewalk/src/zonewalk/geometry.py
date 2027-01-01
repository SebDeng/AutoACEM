"""Where the probe is in the picture, how far a frame moved, and which stage move brings a spot home.

Two conventions meet here, and they are easy to mix:

* a **park** is Velox's probe position, ``(x, y)`` in 0..1 of the field from the top left of its display;
* a **frame** has x along the columns and y along the rows, and its rows run the other way in y. A walk
  across the vacuum edge shows it: the camera sees vacuum from park y 0.375 on, where the frame's vacuum
  ends at row fraction 0.641 = 1 - 0.359. Mixed up, a spot found on the zone by parking is "centred"
  onto its mirror image.

Frames here are in AutoACEM's convention: its adapter flips the vendor's rows
(``scan_flip_y``), so the column backend flips them too.
"""

from __future__ import annotations

import numpy as np

from .kikuchi import blur


def frame_offset_nm(park: np.ndarray | tuple[float, float], field_nm: float) -> np.ndarray:
    """A park as an offset from the field's centre in the frame's axes (x right, y down the rows)."""
    return np.array([park[0] - 0.5, 0.5 - park[1]]) * field_nm


def park_at(offset_nm: np.ndarray | tuple[float, float], field_nm: float) -> np.ndarray:
    """The park of a point at ``offset_nm`` from the field's centre in the frame's axes."""
    return np.array([0.5 + offset_nm[0] / field_nm, 0.5 - offset_nm[1] / field_nm])


def stage_move_um(offset_nm: np.ndarray | tuple[float, float], stage_map: np.ndarray) -> np.ndarray:
    """The stage move (um, stage axes) that brings a spot at ``offset_nm`` to the field's centre.

    ``stage_map`` is image nm per stage nm: columns are stage x and y, rows are frame x and y.
    """
    return -np.linalg.solve(stage_map, np.asarray(offset_nm, dtype=float)) / 1e3


def stage_map_from(moves: list[tuple[str, np.ndarray, np.ndarray]]) -> np.ndarray:
    """The stage map from test moves: ``(axis, stage_um_before_and_after, shift_nm_before_and_after)``.

    Each entry is one test move along stage x or y, with the stage's read-back and the registered shift of
    the frame on each side of it. A test move carries backlash: 1 um moves gave a map
    whose columns are 0.58 and 0.88 where a pure rotation has 1, so the first long move overshoots.
    """
    columns = {}
    for axis, stage, shift in moves:
        moved = (np.asarray(shift[1], float) - np.asarray(shift[0], float)) / (
            (float(stage[1][0 if axis == "x" else 1]) - float(stage[0][0 if axis == "x" else 1])) * 1e3
        )
        columns[axis] = moved
    return np.column_stack([columns["x"], columns["y"]])


def _flat_top(n: int, flat: float = 0.8) -> np.ndarray:
    """1 over the middle ``flat`` of the frame, then a cosine to 0 at its ends."""
    x = np.abs(np.linspace(-1.0, 1.0, n))
    w = np.ones(n)
    edge = x > flat
    w[edge] = 0.5 * (1.0 + np.cos(np.pi * (x[edge] - flat) / (1.0 - flat)))
    return w


def _edge_map(image: np.ndarray, *, flat: bool = False) -> np.ndarray:
    gy, gx = np.gradient(blur(np.asarray(image, dtype=float), 2.0))
    edges = np.hypot(gx, gy)
    edges = edges - blur(edges, 16.0)
    h, w = edges.shape
    window = np.outer(_flat_top(h), _flat_top(w)) if flat else np.outer(np.hanning(h), np.hanning(w))
    return (edges - (edges * window).sum() / window.sum()) * window


def _peaks(surface: np.ndarray, count: int, apart: int = 16) -> list[tuple[int, int]]:
    """The ``count`` highest places on a correlation surface, each at least ``apart`` px from the others, wrapping."""
    s = surface.copy()
    h, w = s.shape
    found = []
    for _ in range(count):
        i, j = np.unravel_index(np.argmax(s), s.shape)
        found.append((int(i), int(j)))
        rows = np.arange(i - apart, i + apart + 1) % h
        cols = np.arange(j - apart, j + apart + 1) % w
        s[np.ix_(rows, cols)] = -np.inf
    return found


def _overlap_match(reference: np.ndarray, image: np.ndarray, dx: int, dy: int, min_area: float = 0.25) -> float:
    """How well two frames agree where they overlap, if ``image``'s features moved by (dx, dy): Pearson's r, or -1 if
    they overlap in less than ``min_area`` of a frame."""
    h, w = reference.shape
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(w, w + dx), min(h, h + dy)
    if (x1 - x0) * (y1 - y0) < min_area * h * w:
        return -1.0
    a = reference[y0 - dy : y1 - dy, x0 - dx : x1 - dx].ravel()
    b = image[y0:y1, x0:x1].ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / max(float(np.sqrt((a @ a) * (b @ b))), 1e-12))


def _vertex(minus: float, centre: float, plus: float) -> float:
    d = minus - 2.0 * centre + plus
    return 0.0 if d == 0.0 else 0.5 * (minus - plus) / d


def register(reference: np.ndarray, image: np.ndarray) -> tuple[float, float, float]:
    """How far ``image``'s features moved from ``reference``'s, px, x and y; and how sharply.

    Phase correlation of the edge maps, sub-pixel by a parabola. The third number is the peak's height
    over the surface's spread. On the window's edges it reads 40 to 160; below 8 a frame does
    not register. Bend contours move with tilt and the edges do not, so a field of contours alone will not
    register across a tilt.

    The surface's highest peak is not to be trusted across a tilt. On real frames a Hanning taper read 0.5 and 0.7 um, at
    quality 19 and 18, for a field that had moved 1.8 um, which leaves the probe far from where a run believes it
    is. A flat-top taper got those right and another frame wrong. So the high peaks of both
    surfaces are candidates, and the one kept is where the two frames, smoothed, agree best where they overlap.
    """
    reference, image = np.asarray(reference, dtype=float), np.asarray(image, dtype=float)
    h, w = reference.shape
    smooth_reference, smooth_image = blur(reference, 3.0), blur(image, 3.0)
    best: tuple[float, float, float] | None = None
    best_match = -2.0
    for flat in (False, True):
        cross = np.fft.fft2(_edge_map(image, flat=flat)) * np.conj(np.fft.fft2(_edge_map(reference, flat=flat)))
        surface = np.fft.ifft2(cross / (np.abs(cross) + 1e-3 * np.abs(cross).max())).real
        spread = float(surface.std())
        for i, j in _peaks(surface, 6):
            ci = i if i <= h // 2 else i - h
            cj = j if j <= w // 2 else j - w
            match = _overlap_match(smooth_reference, smooth_image, cj, ci)
            if match > best_match:
                best_match = match
                dy = ci + _vertex(surface[(i - 1) % h, j], surface[i, j], surface[(i + 1) % h, j])
                dx = cj + _vertex(surface[i, (j - 1) % w], surface[i, j], surface[i, (j + 1) % w])
                best = (float(dx), float(dy), float(surface[i, j] / spread))
    assert best is not None
    return best


def sharpness(image: np.ndarray) -> float:
    """How sharp a frame is: the mean squared gradient of the frame binned by 2, over its 99th percentile
    squared, so that brightness does not count.

    It can be fooled by content moving into or out of the field (a Z move also shifts y), so a Z scan keeps its
    frames, and its peak must stand clear of the rest.
    """
    a = np.asarray(image, dtype=float)
    h, w = a.shape
    a = a[: h - h % 2, : w - w % 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    gy, gx = np.gradient(a)
    level = max(float(np.percentile(a, 99)) ** 2, 1e-12)
    return float((gx * gx + gy * gy).mean() / level * 1e4)


def shared_sharpness(frames: list[np.ndarray], shifts: list[tuple[float, float]]) -> list[float]:
    """Each frame's sharpness on the same part of the specimen.

    ``shifts`` is how far each frame's features moved from the first frame's, px, x and y (``register``). The
    window is the first frame's field less the largest shift on each side, and a guard of a twentieth of the
    field for the blur an out-of-focus frame spreads an edge over; each frame is scored where its shift puts that
    window. A Z scan's field moves with Z (y with Z; the tilt's own share), so a whole frame's score
    counts content entering and leaving: on the twin a bright edge leaving the field moved a scan's peak by
    1.2 um (AutoACEM DESIGN §3.35). When the field moved more than a quarter of itself during the scan, no part
    of the specimen is in every frame, and whole frames are scored, as before.
    """
    h, w = frames[0].shape
    mx = int(np.ceil(max(abs(dx) for dx, _ in shifts))) + w // 20
    my = int(np.ceil(max(abs(dy) for _, dy in shifts))) + h // 20
    if len(frames) == 1 or mx > w // 4 or my > h // 4:
        return [sharpness(frame) for frame in frames]
    out = []
    for frame, (dx, dy) in zip(frames, shifts, strict=True):
        x0, y0 = mx + round(dx), my + round(dy)
        out.append(sharpness(frame[y0 : y0 + h - 2 * my, x0 : x0 + w - 2 * mx]))
    return out


def shares_a_window(shape: tuple[int, int], shifts: list[tuple[float, float]]) -> bool:
    """Whether ``shared_sharpness`` found a part of the specimen in every frame (else it scored whole frames)."""
    h, w = shape
    mx = int(np.ceil(max(abs(dx) for dx, _ in shifts))) + w // 20
    my = int(np.ceil(max(abs(dy) for _, dy in shifts))) + h // 20
    return len(shifts) > 1 and mx <= w // 4 and my <= h // 4


def has_structure(image: np.ndarray, min_ratio: float = 0.3) -> bool:
    """A frame with the beam on the specimen: its large-scale contrast is most of its spread.

    A frame without beam (the column valves closed) is pixel noise:
    0.06 against 0.97.
    """
    a = np.asarray(image, dtype=float)
    return float(blur(a, 8.0).std() / max(float(a.std()), 1e-9)) >= min_ratio


__all__ = [
    "frame_offset_nm",
    "has_structure",
    "park_at",
    "register",
    "shared_sharpness",
    "shares_a_window",
    "sharpness",
    "stage_map_from",
    "stage_move_um",
]
