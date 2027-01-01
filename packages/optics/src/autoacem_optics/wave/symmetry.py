"""Which of a square grid's symmetries a zone has: what a table about the zone may copy.

A table about a zone (``kikuchi``, ``rocking``, ``columns``) is laid on a square grid of
directions or tilts, ``x`` and ``y`` in the slab's frame. Of the eight operations that map that
grid onto itself (the square's: turns by quarters, and mirrors through the axes and the
diagonals), a crystal down a zone keeps some: SrTiO3 down ``[001]`` all eight, silicon down
``[110]`` four, a hexagonal crystal down ``[0001]`` with ``a*`` along ``x`` the four its six-fold
star shares with the square. A table computes one point of each set the kept operations relate
and copies the rest.

**Found on the physics, not assumed.** What an operation keeps is tested on what the table
holds: the Bloch waves along random directions and along their images, solved and compared
(:func:`zone_symmetry`). An operation that the crystal only nearly has (a tetragonal cell close
to cubic) fails, and the table computes both sides. The atomic columns' object
(``columns``) carries phases as well, so its test is stricter: the zero-order Laue zone's
potential itself must be unchanged, with no shift of the origin (:func:`plane_symmetry`).

Only operations that keep the beam entering from the same side are tried: a symmetry that
turns the slab over relates a pattern to the other face's, which no table here holds.
"""

from __future__ import annotations

import numpy as np

from . import bloch

#: The square grid's eight operations on ``(x, y)``, by name: the identity, the turns by a
#: quarter, a half and three quarters (anticlockwise), and the mirrors that flip ``x``, flip
#: ``y``, swap the two, and swap them with a sign.
SQUARE_OPS: dict[str, np.ndarray] = {
    "1": np.array([[1, 0], [0, 1]]),
    "4+": np.array([[0, -1], [1, 0]]),
    "2": np.array([[-1, 0], [0, -1]]),
    "4-": np.array([[0, 1], [-1, 0]]),
    "mx": np.array([[-1, 0], [0, 1]]),
    "my": np.array([[1, 0], [0, -1]]),
    "md": np.array([[0, 1], [1, 0]]),
    "md'": np.array([[0, -1], [-1, 0]]),
}
#: What an old table, from before symmetry was found, took for granted: a cubic ``<001>``.
CUBIC_001 = tuple(SQUARE_OPS)


def _closed(names: tuple[str, ...]) -> bool:
    mats = [SQUARE_OPS[n] for n in names]
    known = {m.tobytes() for m in mats}
    return all((a @ b).tobytes() in known for a in mats for b in mats)


def _observed(pot: bloch.Potential, xy: np.ndarray, thickness_a: np.ndarray, n_beams: int) -> np.ndarray:
    d = np.column_stack([xy, np.ones(len(xy))])
    waves = bloch.solve(pot, d, n_beams)
    density = bloch.channelling(pot, waves, thickness_a)
    direct = np.stack([np.abs(bloch.beams(waves, float(t))[:, 0]) ** 2 for t in thickness_a], axis=1)
    return np.concatenate([density, direct], axis=1)


def zone_symmetry(
    cell: bloch.Cell,
    ht_v: float,
    *,
    g_max: float = 1.3,
    n_beams: int = 48,
    probes: int = 10,
    spread: float = 0.3,
    thickness_a: tuple[float, ...] = (300.0, 1200.0),
    tol: float = 1e-6,
    seed: int = 0,
) -> tuple[str, ...]:
    """The names of the operations in :data:`SQUARE_OPS` that leave the Bloch waves of
    ``cell`` (already in its zone's frame) unchanged: the density on the atoms and the direct
    beam, at ``probes`` random directions within ``spread`` of the zone and their images."""
    pot = bloch.potential(cell, ht_v, g_max)
    xy = np.random.default_rng(seed).uniform(-spread, spread, (probes, 2))
    t = np.asarray(thickness_a, dtype=float)
    here = _observed(pot, xy, t, n_beams)
    kept = ["1"]
    for name, op in SQUARE_OPS.items():
        if name == "1":
            continue
        if np.allclose(_observed(pot, xy @ op.T, t, n_beams), here, rtol=0.0, atol=tol):
            kept.append(name)
    found = tuple(kept)
    return found if _closed(found) else ("1",)


def plane_basis(cell: bloch.Cell) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The zero-order Laue zone's basis: ``b1``, ``b2`` (``hkl``, :func:`bloch.zolz_basis`)
    and ``G``, their ``g`` in the slab's ``xy`` plane as rows (1/Å)."""
    b1, b2 = bloch.zolz_basis(cell)
    g = cell.g(np.stack([b1, b2]))
    if np.abs(g[:, 2]).max() > 1e-9 * np.abs(g).max():
        raise ValueError("the cell is not in its zone's frame (bloch.zone_frame)")
    return b1, b2, g[:, :2]


def in_plane_basis(op: np.ndarray, g: np.ndarray) -> np.ndarray | None:
    """An operation on ``(x, y)`` written on the plane's basis ``G`` (rows): the integer
    matrix ``N`` with ``(h', k') = N (h, k)``; ``None`` if it does not map the lattice onto
    itself."""
    columns = g.T  # G1, G2 as columns
    n = np.linalg.solve(columns, op @ columns)
    whole = np.round(n)
    if np.abs(n - whole).max() > 1e-6:
        return None
    return whole.astype(np.int64)


def _plane_tables(pot: bloch.Potential) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The zero-order Laue zone's reflections as ``(m, n)`` and ``hkl``, and the potential,
    absorption and atom kernel at each: ``(P, 2)``, ``(P, 3)``, ``(3, P)``."""
    b1, b2, _ = plane_basis(pot.cell)
    r = pot.reach
    span = r // 2
    axis = np.arange(-span, span + 1)
    mn = np.stack([v.ravel() for v in np.meshgrid(axis, axis, indexing="ij")], axis=1)
    hkl = mn[:, :1] * b1 + mn[:, 1:] * b2
    keep = (np.abs(hkl) <= r).all(axis=1)
    mn, hkl = mn[keep], hkl[keep]
    i = hkl + r
    values = np.stack([t[i[:, 0], i[:, 1], i[:, 2]] for t in (pot.u, pot.u_abs, pot.site)])
    return mn, hkl, values, np.asarray(pot.cell.g(hkl))[:, :2]


def _kept_by(
    mn: np.ndarray, values: np.ndarray, g: np.ndarray, names: tuple[str, ...], tol: float
) -> tuple[str, ...]:
    where = {tuple(v): k for k, v in enumerate(mn)}
    scale = np.abs(values).max(axis=1, keepdims=True)
    kept = []
    for name in names:
        n = in_plane_basis(SQUARE_OPS[name], g)
        if n is None:
            continue
        moved = mn @ n.T
        pairs = [(k, where[tuple(v)]) for k, v in enumerate(moved) if tuple(v) in where]
        a, b = np.array(pairs).T
        if np.all(np.abs(values[:, a] - values[:, b]) <= tol * scale):
            kept.append(name)
    found = tuple(kept)
    return found if "1" in found and _closed(found) else ("1",)


def plane_symmetry(
    pot: bloch.Potential, names: tuple[str, ...] = CUBIC_001, *, tol: float = 1e-9
) -> tuple[str, ...]:
    """Those of ``names`` under which the zero-order Laue zone's potential, absorption and
    atom kernel are unchanged, coefficient for coefficient: what the atomic columns' object
    keeps, origin and all."""
    _, _, g = plane_basis(pot.cell)
    mn, _, values, _ = _plane_tables(pot)
    return _kept_by(mn, values, g, names, tol)


def plane_origin(
    pot: bloch.Potential, names: tuple[str, ...] = CUBIC_001, *, tol: float = 1e-9
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Where to put the origin so the columns' object keeps the most of ``names``: a shift
    ``t`` in fractions of the cell (the atoms move by ``-t``), and what it then keeps.

    A projection's turns and mirrors meet at an atom or halfway between two, so the shifts
    tried are the atoms and the midpoints of every pair, a cell either way. Moving the origin
    moves the whole pattern, which a lamella draws at no particular place anyway. Among
    equals the shortest shift wins, so a cell already centred stays as it is."""
    _, _, g = plane_basis(pot.cell)
    mn, hkl, values, _ = _plane_tables(pot)
    sites = np.array([s.xyz for s in pot.cell.sites])
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    tried = [np.zeros(3)]
    for a in range(len(sites)):
        for b in range(a, len(sites)):
            for c in corners:
                tried.append(((sites[a] + sites[b] + c) / 2.0) % 1.0)
    shifts = np.unique(np.round(np.array(tried), 6) % 1.0, axis=0)
    folded = np.where(shifts > 0.5 + 1e-9, shifts - 1.0, shifts)
    lengths = np.linalg.norm(folded @ pot.cell.lattice, axis=1)
    best_t, best = np.zeros(3), _kept_by(mn, values, g, names, tol)
    for k in np.argsort(lengths, kind="stable"):
        if len(best) == len(names):
            break
        phase = np.exp(2j * np.pi * (hkl @ folded[k]))
        moved = values * np.stack([phase, phase, np.conj(phase)])
        kept = _kept_by(mn, moved, g, names, tol)
        if len(kept) > len(best):
            best_t, best = folded[k], kept
    return best_t, best


def representatives(half: int, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """On the grid of offsets ``-half..half`` squared: one point of each set the operations
    relate, ``(K, 2)`` as ``(i, j)``, and for every point the index of its set's, ``(2 half + 1,
    2 half + 1)`` indexed ``[j + half, i + half]`` (rows ``y``, as an image)."""
    side = 2 * half + 1
    j, i = np.mgrid[-half : half + 1, -half : half + 1]
    keys = []
    for name in names:
        op = SQUARE_OPS[name]
        i2 = op[0, 0] * i + op[0, 1] * j
        j2 = op[1, 0] * i + op[1, 1] * j
        keys.append((i2 + half) * side + (j2 + half))
    least = np.min(np.stack(keys), axis=0)
    unique, inverse = np.unique(least, return_inverse=True)
    points = np.column_stack([unique // side - half, unique % side - half])
    return points, inverse.reshape(side, side)


__all__ = [
    "CUBIC_001",
    "SQUARE_OPS",
    "in_plane_basis",
    "plane_basis",
    "plane_origin",
    "plane_symmetry",
    "representatives",
    "zone_symmetry",
]
