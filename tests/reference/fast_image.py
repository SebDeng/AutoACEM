"""The focus search's rules, with no crystal known: the reference ``autoacem.trial.image.search`` is
checked against.

1. The lattice: small frames outward from where the objective is, in 30 nm steps. A real peak scores
   over 10,000; its tail, out to about 60 nm, scores in the hundreds and is not monotonic. So a first
   hit only says where to look: scan around it in 15 nm steps, and go on past an end while the score
   holds up.
2. The high orders: 2 nm steps, extended until their peak has frames on both sides. A focus is
   believed only if the high orders stand well over the pass's floor. If they do not, that was a
   tail: search on.
3. The columns: among the frames with at least ``keep`` of the peak's high orders, take the roundest.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def search_offsets(step_nm: float, reach_nm: float) -> list[float]:
    """0, +step, -step, +2 step, ...: outward from where the objective is."""
    out = [0.0]
    k = 1
    while k * step_nm <= reach_nm + 1e-6:
        out += [k * step_nm, -k * step_nm]
        k += 1
    return out


def found_lattice(scores: list[float], *, ratio: float = 8.0, floor: float = 40.0) -> bool:
    """Does the newest score stand out? Over the absolute floor, and over the earlier frames' median if there are any.
    Noise frames score 14 to 21 at 512 px."""
    if len(scores) < 1 or scores[-1] < floor:
        return False
    earlier = scores[:-1]
    return not earlier or scores[-1] >= ratio * float(np.median(earlier))


class LatticeSearch:
    """Finds the places the low orders peak, one at a time, so that a place the high orders reject can be searched past."""

    def __init__(self, score_at: Callable[[float], float], start_nm: float, *, step_nm: float = 30.0, local_nm: float = 15.0,
                 local_reach_nm: float = 75.0, limit_nm: float = 500.0) -> None:
        self.score_at = score_at
        self.start = start_nm
        self.local = local_nm
        self.reach = local_reach_nm
        self.limit = limit_nm
        self.scores: dict[float, float] = {}
        self.outward: list[float] = []
        self.searched: list[tuple[float, float]] = []
        self._offsets = iter(search_offsets(step_nm, 2 * limit_nm))

    def _score(self, f: float) -> float:
        f = round(f, 1)
        for known, s in self.scores.items():
            if abs(known - f) < 5.0:
                return s
        s = self.score_at(f)
        self.scores[f] = s
        return s

    def _inside_searched(self, f: float) -> bool:
        return any(lo <= f <= hi for lo, hi in self.searched)

    def _around(self, hit: float) -> float:
        points = [round(hit + k * self.local, 1) for k in range(-int(self.reach / self.local), int(self.reach / self.local) + 1)]
        points = [p for p in points if abs(p) <= self.limit]
        got = {p: self._score(p) for p in sorted(points, key=lambda p: abs(p - hit))}
        lo, hi = min(got), max(got)
        best = max(got, key=got.get)
        # past an end, while the score holds up
        while True:
            if best >= hi - 1e-6 and hi + self.local <= self.limit:
                hi = round(hi + self.local, 1)
                got[hi] = self._score(hi)
            elif best <= lo + 1e-6 and lo - self.local >= -self.limit:
                lo = round(lo - self.local, 1)
                got[lo] = self._score(lo)
            else:
                break
            new_best = max(got, key=got.get)
            if new_best == best:
                break
            best = new_best
        self.searched.append((lo, hi))
        return best

    def next_peak(self) -> float | None:
        """The next place the low orders peak, or None when the range is used up."""
        for off in self._offsets:
            f = round(self.start + off, 1)
            if abs(f) > self.limit or self._inside_searched(f):
                continue
            self.outward.append(self._score(f))
            if found_lattice(self.outward):
                return self._around(f)
        return None


def needs_more(rows: list[dict]) -> int:
    """+1 or -1 if the high-order peak is the last frame on that side, else 0. Rows sorted by focus."""
    peak = int(np.argmax([r["hi"] for r in rows]))
    if peak == len(rows) - 1:
        return 1
    return -1 if peak == 0 else 0


def high_orders_stand_out(rows: list[dict], ratio: float = 5.0, enough: float = 500.0) -> bool:
    """Is this focus, or a tail? Against the pass's floor, not its median: a broad peak raises the median. Noise reads about
    20, and a peak over ``enough`` is believed whatever the floor, for a pass that lies wholly inside a broad peak."""
    his = [r["hi"] for r in rows]
    return max(his) >= enough or max(his) >= ratio * min(his)


def pick_focus(rows: list[dict], keep: float) -> dict:
    """Among frames with at least ``keep`` of the peak's high orders and a measured stretch, the roundest."""
    top = max(r["hi"] for r in rows)
    usable = [r for r in rows if r["hi"] >= keep * top and r.get("stretch") is not None]
    if not usable:
        return max(rows, key=lambda r: r["hi"])
    return min(usable, key=lambda r: r["stretch"])
