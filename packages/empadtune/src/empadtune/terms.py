"""The aberration function, its terms and its gradient.

    W(theta) = sum over (n, m) of  Re[ conj(C_nm) a^(n+1) e^(i m phi) ] / (n + 1)

``a`` is the angle and ``phi`` its azimuth in the detector frame (x right, y down, from +x toward
+y). ``C_nm`` is one complex number in metres, ``|C_nm| e^(i m phi_nm)``; for m = 0 it is real.

The sign is the *fit sign*: a virtual bright-field image shifts by ``+grad W``, so C10 > 0 is an
under focus. Krivanek's and CEOS's signs are the opposite; ``plan.to_corrector`` converts.
"""

from __future__ import annotations

import numpy as np

#: The terms (n, m) each order adds.
ORDERS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((1, 0), (1, 2)),
    2: ((2, 1), (2, 3)),
    3: ((3, 0), (3, 2), (3, 4)),
    4: ((4, 1), (4, 3), (4, 5)),
    5: ((5, 0), (5, 2), (5, 4), (5, 6)),
}


def name(n: int, m: int) -> str:
    return f"C{n}{m}"


def parse_name(term: str) -> tuple[int, int]:
    """``"C21"`` -> ``(2, 1)``; raises on anything this package does not model."""
    if len(term) == 3 and term[0] == "C" and term[1:].isdigit():
        n, m = int(term[1]), int(term[2])
        if (n, m) in ORDERS.get(n, ()):
            return n, m
    raise ValueError(f"unknown aberration term {term!r}")


def unit(n: int) -> tuple[str, float]:
    """The unit a term is read in, and how many of it make a metre."""
    return {1: ("nm", 1e9), 2: ("um", 1e6), 3: ("um", 1e6)}.get(n, ("mm", 1e3))


def unknowns(order: int) -> list[tuple[int, int, int]]:
    """The real unknowns up to ``order``: (n, m, 0) for Re C_nm, (n, m, 1) for Im C_nm."""
    if order not in ORDERS:
        raise ValueError(f"order must be 1 to 5, got {order}")
    return [
        (n, m, part)
        for o in range(1, order + 1)
        for n, m in ORDERS[o]
        for part in ((0,) if m == 0 else (0, 1))
    ]


def grad_basis(angles: np.ndarray, n: int, m: int, part: int) -> np.ndarray:
    """Gradient (d/dy, d/dx) of one unknown's surface at ``angles`` (N, 2) = (y, x), rad.

    With w = x + i y the surface is Re or Im of w^p conj(w)^q / (n + 1), p + q = n + 1, p - q = m.
    """
    w = angles[:, 1] + 1j * angles[:, 0]
    c = np.conj(w)
    p, q = (n + 1 + m) // 2, (n + 1 - m) // 2
    dw = p * w ** (p - 1) * c**q
    dc = q * w**p * c ** (q - 1) if q else np.zeros_like(w)
    dx, dy = (dw + dc) / (n + 1), 1j * (dw - dc) / (n + 1)
    pick = np.real if part == 0 else np.imag
    return np.column_stack([pick(dy), pick(dx)])


def gradient(angles: np.ndarray, values: dict[str, complex]) -> np.ndarray:
    """grad W (d/dy, d/dx) in metres at ``angles`` (N, 2) = (y, x), rad."""
    out = np.zeros((len(angles), 2))
    for term, value in values.items():
        n, m = parse_name(term)
        out += complex(value).real * grad_basis(angles, n, m, 0)
        if m:
            out += complex(value).imag * grad_basis(angles, n, m, 1)
    return out


def surface(angles: np.ndarray, values: dict[str, complex]) -> np.ndarray:
    """W in metres at ``angles`` (N, 2) = (y, x), rad."""
    w = angles[:, 1] + 1j * angles[:, 0]
    out = np.zeros(len(angles))
    for term, value in values.items():
        n, m = parse_name(term)
        p, q = (n + 1 + m) // 2, (n + 1 - m) // 2
        out += np.real(np.conj(complex(value)) * w**p * np.conj(w) ** q) / (n + 1)
    return out


def wavelength_m(ht_v: float) -> float:
    """The relativistic electron wavelength."""
    return 12.2643e-10 / np.sqrt(ht_v * (1 + 0.97847e-6 * ht_v))
