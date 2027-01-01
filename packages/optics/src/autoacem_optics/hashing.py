"""The deterministic lattice hash shared across the twin and the wave kernel."""

from __future__ import annotations

import numpy as np


def lattice_hash(ix: np.ndarray, iy: np.ndarray, octave: int, seed: float) -> np.ndarray:
    """Deterministic pseudo-random lattice values in [0, 1): sin-based hash.

    This is the one lattice hash the whole package shares: the analytic
    sample worlds of ``adapters.twin_samples`` draw their value noise and
    their vacant sulphur columns from it, and the wave kernel's vacancy draw
    in ``physics.wave.structure`` draws from it too. It is cheap, stateless
    and a fixed function of its arguments, so a site's identity is decided
    the same way from every frame, every seed-equal run and every process
    that ever asks. It lives here, below both callers, because the kernel
    must not import the twin nor the twin the kernel.
    """
    phase = ix * 12.9898 + iy * 78.233 + octave * 37.719 + seed * 0.1
    return np.mod(np.sin(phase) * 43758.5453, 1.0)
