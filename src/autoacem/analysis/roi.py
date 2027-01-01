"""Find a region of interest on a survey frame, and find a view again on it.

The pure half of the low-dose ROI approach (``recipes.approach_roi``,
DESIGN §3.21): the protocol of Supplementary Fig. 11 of the MAPbI3 edge paper
(Nature, doi:10.1038/s41586-025-09693-6) scans a low-magnification survey,
picks a region, zooms in and walks the region under a mark. Two questions of
an image come out of that, and both are answered here without touching a
column:

* :func:`find_rois` — which blobs on the survey are candidates. A threshold
  (Otsu by default) on a lightly smoothed frame, connected components, an area
  window, and a margin that drops anything cut by the frame edge. It is a
  first criterion, deliberately simple: the operator can always name the
  point instead.
* :func:`locate_view` — where a higher-magnification view sits on the
  survey: normalized cross-correlation of the view, area-averaged down to the
  survey's pixel, so a change of detector gain or brightness between the two
  frames does not matter.

Coordinates follow ``plans.patterns``: ``x`` along columns (stage +x), ``y``
along rows (stage +y), metres from the frame centre, pixel ``i`` spanning
``[i, i + 1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

Polarity = Literal["bright", "dark"]


@dataclass(frozen=True)
class RoiCandidate:
    """One connected blob on a frame, in the frame's own geometry."""

    x_m: float
    y_m: float
    area_m2: float
    #: Radius of the disc with the same area.
    radius_m: float
    #: Mean of the blob minus the mean of the background, in units of the
    #: frame's robust range — how clearly it stands out.
    contrast: float

    def fractions_of(self, fov_m: float) -> tuple[float, float]:
        return self.x_m / fov_m, self.y_m / fov_m


@dataclass(frozen=True)
class ViewMatch:
    """Where a template's centre sits on an image, in metres from its centre."""

    x_m: float
    y_m: float
    #: Peak normalized cross-correlation, -1..1.
    score: float


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image
    out = image
    for axis in (0, 1):
        padded = np.pad(
            out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="edge"
        )
        csum = np.cumsum(padded, axis=axis, dtype=np.float64)
        csum = np.concatenate([np.zeros_like(np.take(csum, [0], axis=axis)), csum], axis=axis)
        width = 2 * radius + 1
        hi = np.take(csum, np.arange(width, csum.shape[axis]), axis=axis)
        lo = np.take(csum, np.arange(0, csum.shape[axis] - width), axis=axis)
        out = (hi - lo) / width
    return out


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """The threshold that maximizes the between-class variance."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    lo, hi = float(flat.min()), float(flat.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(flat, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight = np.cumsum(hist).astype(np.float64)
    total = weight[-1]
    mean_cum = np.cumsum(hist * centres)
    w0 = weight[:-1]
    w1 = total - w0
    valid = (w0 > 0) & (w1 > 0)
    m0 = np.where(valid, mean_cum[:-1] / np.where(w0 > 0, w0, 1), 0.0)
    m1 = np.where(valid, (mean_cum[-1] - mean_cum[:-1]) / np.where(w1 > 0, w1, 1), 0.0)
    between = np.where(valid, w0 * w1 * (m0 - m1) ** 2, -1.0)
    return float(edges[1:][int(np.argmax(between))])


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components of a boolean mask: ``(labels, count)``, background -1.

    Labels row runs and unions the runs that overlap between neighbouring
    rows, so the cost follows the number of runs rather than of pixels.
    """
    mask = np.asarray(mask, dtype=bool)
    rows = mask.shape[0]
    labels = np.full(mask.shape, -1, dtype=np.int64)
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous: list[tuple[int, int, int]] = []  # (start, stop, run id) of the row above
    runs: list[tuple[int, int, int, int]] = []  # (row, start, stop, run id)
    for r in range(rows):
        line = mask[r]
        if not line.any():
            previous = []
            continue
        padded = np.concatenate(([False], line, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        current: list[tuple[int, int, int]] = []
        j = 0
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            run_id = len(parent)
            parent.append(run_id)
            while j < len(previous) and previous[j][1] <= start:
                j += 1
            k = j
            while k < len(previous) and previous[k][0] < stop:
                a, b = find(previous[k][2]), find(run_id)
                if a != b:
                    parent[max(a, b)] = min(a, b)
                k += 1
            current.append((int(start), int(stop), run_id))
            runs.append((r, int(start), int(stop), run_id))
        previous = current
    roots: dict[int, int] = {}
    for r, start, stop, run_id in runs:
        root = find(run_id)
        label = roots.setdefault(root, len(roots))
        labels[r, start:stop] = label
    return labels, len(roots)


def _pixel_to_metres(row: float, col: float, n_rows: int, n_cols: int, fov_m: float):
    """Continuous pixel coordinates (pixel i spans [i, i+1)) to metres from centre."""
    pitch_x = fov_m / n_cols
    pitch_y = fov_m / n_rows
    return (col - n_cols / 2.0) * pitch_x, (row - n_rows / 2.0) * pitch_y


def find_rois(
    image: np.ndarray,
    fov_m: float,
    *,
    polarity: Polarity = "bright",
    threshold: float | None = None,
    min_area_m2: float = 0.0,
    max_area_m2: float = math.inf,
    edge_margin: float = 0.05,
    smooth_px: int = 2,
) -> list[RoiCandidate]:
    """Blobs on a frame, largest first.

    ``threshold`` is a fraction of the frame's robust range (1st to 99th
    percentile), ``None`` for Otsu. ``polarity`` says whether the region of
    interest is brighter (a flake on thin carbon in HAADF) or darker (a hole)
    than its surroundings. A blob that touches the frame edge is dropped —
    its extent, and therefore its centre, is unknown — and so is one whose
    centre lies within ``edge_margin`` (a frame fraction) of the edge.

    The reported position is the blob's centroid, moved to the nearest pixel
    of the blob when the centroid falls outside it (a crescent), so the
    point handed to the column is always ON the region.
    """
    data = np.asarray(image, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"a frame is a 2-D array; got {data.ndim} dimensions")
    fov_m = float(fov_m)
    if fov_m <= 0.0:
        raise ValueError(f"field of view must be positive, got {fov_m}")
    lo, hi = np.percentile(data, [1.0, 99.0])
    span = float(hi - lo)
    if span <= 0.0:
        return []
    norm = np.clip((data - lo) / span, 0.0, 1.0)
    if polarity == "dark":
        norm = 1.0 - norm
    smooth = _box_blur(norm, int(smooth_px))
    level = otsu_threshold(smooth) if threshold is None else float(threshold)
    mask = smooth > level
    labels, count = label_components(mask)
    if count == 0:
        return []
    n_rows, n_cols = data.shape
    pixel_area = (fov_m / n_cols) * (fov_m / n_rows)
    background = float(norm[~mask].mean()) if (~mask).any() else 0.0
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    flat = labels.ravel()
    sizes = np.bincount(flat[flat >= 0], minlength=count)
    rr, cc = np.indices(labels.shape)
    sum_r = np.bincount(flat[flat >= 0], weights=rr.ravel()[flat >= 0], minlength=count)
    sum_c = np.bincount(flat[flat >= 0], weights=cc.ravel()[flat >= 0], minlength=count)
    sum_v = np.bincount(flat[flat >= 0], weights=norm.ravel()[flat >= 0], minlength=count)
    out: list[RoiCandidate] = []
    for label in range(count):
        if label in border:
            continue
        area = float(sizes[label]) * pixel_area
        if not (min_area_m2 <= area <= max_area_m2):
            continue
        row = sum_r[label] / sizes[label]
        col = sum_c[label] / sizes[label]
        ri, ci = round(row), round(col)
        if not (0 <= ri < n_rows and 0 <= ci < n_cols) or labels[ri, ci] != label:
            members_r, members_c = np.nonzero(labels == label)
            nearest = int(np.argmin((members_r - row) ** 2 + (members_c - col) ** 2))
            row, col = float(members_r[nearest]), float(members_c[nearest])
        x_m, y_m = _pixel_to_metres(row + 0.5, col + 0.5, n_rows, n_cols, fov_m)
        if max(abs(x_m), abs(y_m)) > fov_m * (0.5 - float(edge_margin)):
            continue
        out.append(
            RoiCandidate(
                x_m=float(x_m),
                y_m=float(y_m),
                area_m2=area,
                radius_m=math.sqrt(area / math.pi),
                contrast=float(sum_v[label] / sizes[label] - background),
            )
        )
    out.sort(key=lambda c: c.area_m2, reverse=True)
    return out


def _resample_matrix(n_in: int, step: float, n_out: int, offset: float) -> np.ndarray:
    """Area-averaging weights: output bin j covers input [offset + j*step, +step)."""
    weights = np.zeros((n_out, n_in), dtype=np.float64)
    for j in range(n_out):
        a = offset + j * step
        b = a + step
        first, last = math.floor(a), math.ceil(b)
        for i in range(max(first, 0), min(last, n_in)):
            overlap = min(b, i + 1) - max(a, i)
            if overlap > 0:
                weights[j, i] = overlap
        total = weights[j].sum()
        if total > 0:
            weights[j] /= total
    return weights


def resample_view(view: np.ndarray, view_fov_m: float, pixel_m: float) -> np.ndarray:
    """Area-average a view down to ``pixel_m`` pixels, centred on the view's centre.

    The output is as many whole pixels as fit; the part of the view it drops
    is split evenly between the two sides, so the output's centre is the
    view's centre.
    """
    data = np.asarray(view, dtype=np.float64)
    n_rows, n_cols = data.shape
    step_r = pixel_m / (view_fov_m / n_rows)
    step_c = pixel_m / (view_fov_m / n_cols)
    m_r, m_c = int(n_rows // step_r), int(n_cols // step_c)
    if m_r < 4 or m_c < 4:
        raise ValueError(
            f"the view spans only {m_r} x {m_c} pixels of the image it is matched on; "
            "it needs at least 4 x 4 — survey at a smaller field of view"
        )
    a_r = _resample_matrix(n_rows, step_r, m_r, (n_rows - m_r * step_r) / 2.0)
    a_c = _resample_matrix(n_cols, step_c, m_c, (n_cols - m_c * step_c) / 2.0)
    return a_r @ data @ a_c.T


def _ncc_map(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation for every placement of ``template`` inside ``image``."""
    img = np.asarray(image, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    h, w = tpl.shape
    H, W = img.shape
    if h > H or w > W:
        raise ValueError(f"template {tpl.shape} is larger than the image {img.shape}")
    t0 = tpl - tpl.mean()
    t_norm = float(np.sqrt((t0**2).sum()))
    shape = (H + h, W + w)
    corr = np.fft.irfft2(np.fft.rfft2(img, shape) * np.conj(np.fft.rfft2(t0, shape)), shape)[
        : H - h + 1, : W - w + 1
    ]
    integral = np.pad(img.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    integral2 = np.pad((img**2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def window(s: np.ndarray) -> np.ndarray:
        return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]

    n = h * w
    local_sum = window(integral)
    local_var = window(integral2) - local_sum**2 / n
    denom = np.sqrt(np.clip(local_var, 0.0, None)) * t_norm
    with np.errstate(divide="ignore", invalid="ignore"):
        ncc = np.where(denom > 1e-12 * max(t_norm, 1.0), corr / denom, 0.0)
    return ncc


def _subpixel(values: np.ndarray, index: int) -> float:
    if 0 < index < len(values) - 1:
        a, b, c = values[index - 1], values[index], values[index + 1]
        denom = a - 2.0 * b + c
        if denom < 0.0:
            return index + float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
    return float(index)


def match_template(image: np.ndarray, template: np.ndarray) -> tuple[float, float, float]:
    """Best placement of ``template`` in ``image``: ``(row, col, score)`` of its top-left."""
    ncc = _ncc_map(image, template)
    r, c = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    return _subpixel(ncc[:, c], int(r)), _subpixel(ncc[r, :], int(c)), float(ncc[r, c])


def locate_view(
    survey: np.ndarray, survey_fov_m: float, view: np.ndarray, view_fov_m: float
) -> ViewMatch:
    """Where the centre of a higher-magnification ``view`` sits on ``survey``.

    The view is area-averaged down to the survey's pixel and matched by
    normalized cross-correlation, so the answer is good to a fraction of a
    SURVEY pixel. Both frames must share the scan rotation.
    """
    survey = np.asarray(survey, dtype=np.float64)
    n_rows, n_cols = survey.shape
    pixel_m = survey_fov_m / n_cols
    template = resample_view(view, view_fov_m, pixel_m)
    row, col, score = match_template(survey, template)
    h, w = template.shape
    x_m, y_m = _pixel_to_metres(row + h / 2.0, col + w / 2.0, n_rows, n_cols, survey_fov_m)
    return ViewMatch(x_m=float(x_m), y_m=float(y_m), score=score)


__all__ = [
    "Polarity",
    "RoiCandidate",
    "ViewMatch",
    "find_rois",
    "label_components",
    "locate_view",
    "match_template",
    "otsu_threshold",
    "resample_view",
]
