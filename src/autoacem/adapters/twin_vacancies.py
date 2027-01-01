"""Where the beam's sulfur vacancies land in a MoS2 monolayer: by their result (DESIGN §3.38).

``twin_damage`` says how many bottom sulfur the electrons knock out (Speckmann et al.'s
cross-section). Drawn site by site on their own, the vacancies would appear uniformly at random,
which is right only for the first few. Later ones are not so uniform. What is seen at room
temperature:
- the vacancies mostly appear next to each other (Speckmann et al., arXiv:2411.03200: "the
  defects observed ... mostly appear next to each other", and practically all of them are seen
  where they were made);
- they agglomerate into lines along the zigzag directions, rather than staying single or
  double (Komsa et al., PRB 88, 035301 (2013); Lin et al., ACS Nano 9, 5189 (2015));
- they start from what is already there.

So the beam still takes the measured number in total, and this says where:
- a site whose sulfur lines up with vacancies along a zigzag row is likelier to lose its own,
  by ``LINE_GAIN`` for each vacancy it lines up with, up to ``LINE_CAP``;
- a site at a line's end therefore goes before one beside it;
- the grown-in vacancies count, so damage starts at them.

The gain and the cap are this model's own, set so that the vacancies cluster and grow lines as
seen. They are not measured.

Lines and pores. The lines move during imaging, a row
sideways at a time, through a state spread over two sulfur rows (Speckmann et al., 2024; Chen et
al., Nanoscale 11, 1901 (2019)). Pores form at their ends, with bright molybdenum clusters at
their edges, and the lines are channels that carry atoms to the growing pore (Chen et al., ACS
Nano 12, 7721 (2018)). By result:
- after each frame's knock-outs, a line of two or more shifts one row sideways with the chance
  ``1 - exp(-LINE_MOVE sigma D)`` for the frame's dose ``D``, onto intact, irradiated sulfur;
- a line ``PORE_LINE`` long nucleates a pore at one of its ends;
- a pore takes in the vacancies that touch it, whole cell (Mo and both S), up to
  ``PORE_REACH`` rings a frame, so it runs along the lines that feed it over frames;
- the molybdenum of each cell it takes gathers on its edge (``edge_mo``), where it reads
  brighter.

The rates and the threshold are the model's own, as the gain is.

What it is not: no pinning by contamination, no healing, no thermal migration.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

#: The sulfur sublattice's three zigzag directions, as steps of the cell index (the basis
#: a1 = a (1, 0), a2 = a (-1/2, sqrt(3)/2): its nearest neighbours are +-a1, +-a2, +-(a1 + a2)).
DIRECTIONS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1))
#: How much likelier a site is to lose its bottom sulfur for each vacancy it lines up with along
#: one zigzag row, and the most of them counted.
LINE_GAIN = 4.0
LINE_CAP = 4
#: A line's chance to shift a row sideways in a frame, as a multiple of ``sigma D`` (the share of
#: sites the frame's dose knocks out); the line length that nucleates a pore at its end.
LINE_MOVE = 1.0
PORE_LINE = 6
#: How many rings of touching vacancies a pore takes in a frame: it expands along its lines over
#: frames rather than all at once.
PORE_REACH = 3
#: The most probability one step may give a site; a larger dose is walked in finer steps, up to
#: ``_MOST_STEPS`` of them. Past ``_SURE`` expected knock-outs for the least favoured site, every
#: site has lost its sulfur.
_STEP_P = 0.1
_MOST_STEPS = 4000
_SURE = 40.0

Site = tuple[int, int]


class SulfurVacancies:
    """The bottom sulfur the beam has knocked out of one MoS2 grain, site by site. ``grown`` says
    whether a site's S2 column is missing from the start (a grown-in vacancy)."""

    def __init__(self, seed: float, grown: Callable[[Site], bool] | None = None) -> None:
        self._rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x5FAC])
        self._grown = grown
        #: The sites whose bottom sulfur the beam has knocked out.
        self.vacant: set[Site] = set()
        #: The dose each site has been brought up to, e/A^2.
        self._dose: dict[Site, float] = {}
        #: The cells a pore has taken (their Mo and both S gone), and the extra Mo atoms the
        #: pore has piled on the cells at its edge.
        self.pores: set[Site] = set()
        self.edge_mo: dict[Site, int] = {}
        #: This grain's line chance and pore threshold (the module's, unless set otherwise), and
        #: how many times a line has shifted.
        self.line_move = LINE_MOVE
        self.pore_line = PORE_LINE
        self.pore_reach = PORE_REACH
        self.moves = 0

    def missing(self, site: Site) -> bool:
        """Whether a site's bottom sulfur is gone, knocked out, taken by a pore or never there."""
        return (
            site in self.vacant
            or site in self.pores
            or (self._grown is not None and self._grown(site))
        )

    def gain(self, site: Site) -> float:
        """How much likelier than a lone site this one is to lose its bottom sulfur: the most
        vacancies it lines up with along one zigzag row, each ``LINE_GAIN``."""
        best = 0
        for di, dj in DIRECTIONS:
            run = 0
            for sign in (1, -1):
                k = 1
                while run < LINE_CAP and self.missing((site[0] + sign * k * di, site[1] + sign * k * dj)):
                    run += 1
                    k += 1
            best = max(best, run)
        return 1.0 + LINE_GAIN * best

    def advance(self, sites: Sequence[Site], dose_e_a2: Iterable[float], sigma_a2: float) -> None:
        """Bring each site up to its dose (e/A^2). The new electrons knock out bottom sulfur at
        ``sigma_a2`` (A^2) per site on average over the sites still holding theirs, each site's
        share weighted by its ``gain``."""
        sites = list(sites)
        dose = np.asarray(list(dose_e_a2), dtype=np.float64)
        delta = np.array([max(d - self._dose.get(s, 0.0), 0.0) for s, d in zip(sites, dose, strict=True)])
        for s, d in zip(sites, dose, strict=True):
            self._dose[s] = max(self._dose.get(s, 0.0), float(d))
        live = [k for k in range(len(sites)) if delta[k] > 0.0 and not self.missing(sites[k])]
        if not np.any(delta > 0.0) or sigma_a2 <= 0.0:
            return
        self._knock_out(sites, delta, live, sigma_a2)
        self._evolve(sigma_a2 * float(delta[delta > 0.0].mean()))

    def _knock_out(self, sites: list[Site], delta: np.ndarray, live: list[int], sigma_a2: float) -> None:
        """The frame's new vacancies, at the measured rate in total, landing by their gains."""
        if not live:
            return
        top = 1.0 + LINE_GAIN * LINE_CAP
        if sigma_a2 * float(delta[live].min()) / top > _SURE:
            # even the least favoured site has certainly lost its sulfur: all of them have
            self.vacant.update(sites[k] for k in live)
            return
        steps = min(_MOST_STEPS, max(1, math.ceil(sigma_a2 * top * float(delta.max()) / _STEP_P)))
        for _ in range(steps):
            present = [k for k in live if sites[k] not in self.vacant]
            if not present:
                return
            gains = np.array([self.gain(sites[k]) for k in present])
            norm = len(present) / float(gains.sum())
            chance = 1.0 - np.exp(-sigma_a2 * gains * norm * delta[present] / steps)
            hit = self._rng.random(len(present)) < chance
            for k, h in zip(present, hit, strict=True):
                if h:
                    self.vacant.add(sites[k])

    def _lines(self) -> list[list[Site]]:
        """The beam's vacancy lines: maximal zigzag runs of two or more, in a fixed order."""
        out = []
        for di, dj in DIRECTIONS:
            for s in sorted(self.vacant):
                if (s[0] - di, s[1] - dj) in self.vacant or (s[0] + di, s[1] + dj) not in self.vacant:
                    continue
                run = [s]
                while (run[-1][0] + di, run[-1][1] + dj) in self.vacant:
                    run.append((run[-1][0] + di, run[-1][1] + dj))
                out.append(run)
        return out

    def _irradiated(self, site: Site) -> bool:
        return self._dose.get(site, 0.0) > 0.0

    def _evolve(self, knocked: float) -> None:
        """After a frame that knocked out ``knocked`` of the sites (sigma D): lines shift a row
        sideways, long lines open pores at their ends, pores take in the vacancies touching
        them and pile their molybdenum on their edges."""
        steps = [(di * sg, dj * sg) for di, dj in DIRECTIONS for sg in (1, -1)]
        move = 1.0 - math.exp(-self.line_move * knocked)
        for line in self._lines():
            if not all(s in self.vacant for s in line) or self._rng.random() >= move:
                continue
            d = (line[1][0] - line[0][0], line[1][1] - line[0][1])
            sideways = [e for e in steps if e not in (d, (-d[0], -d[1]))]
            e = sideways[int(self._rng.integers(len(sideways)))]
            dest = [(s[0] + e[0], s[1] + e[1]) for s in line]
            if all((not self.missing(t)) and self._irradiated(t) for t in dest if t not in line):
                self.vacant.difference_update(line)
                self.vacant.update(dest)
                self.moves += 1
        for line in self._lines():
            touches = any((s[0] + a, s[1] + b) in self.pores for s in line for a, b in steps)
            if len(line) >= self.pore_line and not touches:
                end = line[0] if self._rng.random() < 0.5 else line[-1]
                self._take(end, steps)
        for _ in range(self.pore_reach):  # a pore runs along the vacancies that feed it
            touching = [v for v in sorted(self.vacant) if any((v[0] + a, v[1] + b) in self.pores for a, b in steps)]
            if not touching:
                break
            for v in touching:
                self._take(v, steps)

    def _take(self, cell: Site, steps: list[tuple[int, int]]) -> None:
        """A pore takes ``cell`` (its Mo and both S); its Mo goes to a cell on the pore's edge."""
        self.vacant.discard(cell)
        self.pores.add(cell)
        self.edge_mo.pop(cell, None)
        edge = [(cell[0] + a, cell[1] + b) for a, b in steps]
        edge = [c for c in edge if c not in self.pores]
        if edge:
            c = edge[int(self._rng.integers(len(edge)))]
            self.edge_mo[c] = self.edge_mo.get(c, 0) + 1


def line_lengths(vacant: Iterable[Site]) -> list[int]:
    """The lengths of the zigzag runs of vacancies (a lone vacancy is a run of 1), longest along
    any direction for each, counted once per run."""
    vacant = set(vacant)
    runs: list[int] = []
    for di, dj in DIRECTIONS:
        for s in vacant:
            if (s[0] - di, s[1] - dj) in vacant:
                continue  # not a run's start
            k = 1
            while (s[0] + k * di, s[1] + k * dj) in vacant:
                k += 1
            if k > 1:
                runs.append(k)
    return runs


def neighboured_share(vacant: Iterable[Site]) -> float:
    """The share of vacancies with at least one vacancy among their six neighbours."""
    vacant = set(vacant)
    if not vacant:
        return 0.0
    steps = [(di * sg, dj * sg) for di, dj in DIRECTIONS for sg in (1, -1)]
    touching = sum(any((s[0] + a, s[1] + b) in vacant for a, b in steps) for s in vacant)
    return touching / len(vacant)


__all__ = [
    "DIRECTIONS",
    "LINE_CAP",
    "LINE_GAIN",
    "LINE_MOVE",
    "PORE_LINE",
    "PORE_REACH",
    "SulfurVacancies",
    "line_lengths",
    "neighboured_share",
]
