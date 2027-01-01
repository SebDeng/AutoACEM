"""The column's weather: what moves on its own with time (DESIGN §3.36).

The probe does not hold: with nothing written it drifts over tens of minutes. Each drifting term
here is an integrated Ornstein-Uhlenbeck velocity: a direction that holds for about ``turn_s``
and then turns. Its size is the config's.

Everything is a function of the twin's clock and the seed alone. The noise of steps
``[c * CHUNK + 1, (c + 1) * CHUNK]`` comes from its own generator, keyed by ``c``, so the
drift at a time is the same whatever was asked before and in what order, and the twin's own
random stream (shot noise, scan noise) is not touched: a world without weather draws exactly
what it drew before.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from ..config import SiteConfig, TwinBackendConfig, TwinWeatherConfig

#: Steps per generator: the drift's noise is drawn in blocks of this many steps.
CHUNK = 256
#: Keeps the weather's generators apart from every other stream seeded from the same seed.
_TAG = 0x57454154  # "WEAT"
#: The round terms: only their first component moves.
_ROUND = frozenset({"C1", "C3"})


class ProbeDrift:
    """Each term's drift, in metres as ``x + iy``, at any time on the twin's clock."""

    def __init__(self, config: TwinWeatherConfig, seed: int) -> None:
        self._step_s = float(config.step_s)
        self._terms = tuple(sorted(config.probe_drift))
        self._seed = int(seed)
        specs = [config.probe_drift[t] for t in self._terms]
        n = len(self._terms)
        self._decay = np.array([math.exp(-self._step_s / s.turn_s) for s in specs])
        self._speed = np.array([s.speed_m_per_s for s in specs])
        self._kick = self._speed * np.sqrt(1.0 - self._decay**2)
        self._round = np.array([t in _ROUND for t in self._terms])
        # Positions at steps 0..k (k = len - 1), and the velocity at the last step.
        self._x = np.zeros((1, n, 2))
        start = np.random.default_rng([self._seed, _TAG, 0]).standard_normal((n, 2))
        self._v = self._speed[:, None] * start  # the settled velocity: a direction from t = 0
        self._v[self._round, 1] = 0.0

    @property
    def terms(self) -> tuple[str, ...]:
        return self._terms

    def at(self, t_s: float) -> dict[str, complex]:
        """The drift at twin time ``t_s``: held from one step to the next."""
        if not self._terms:
            return {}
        k = max(0, math.floor(float(t_s) / self._step_s))
        self._extend(k)
        row = self._x[k]
        return {term: complex(row[i, 0], row[i, 1]) for i, term in enumerate(self._terms)}

    def _extend(self, k: int) -> None:
        while self._x.shape[0] <= k:
            chunk = (self._x.shape[0] - 1) // CHUNK
            noise = np.random.default_rng([self._seed, _TAG, chunk + 1]).standard_normal(
                (CHUNK, len(self._terms), 2)
            )
            noise[:, self._round, 1] = 0.0
            out = np.empty((CHUNK, len(self._terms), 2))
            x, v = self._x[-1], self._v
            for i in range(CHUNK):
                nv = self._decay[:, None] * v + self._kick[:, None] * noise[i]
                x = x + 0.5 * self._step_s * (v + nv)
                v = nv
                out[i] = x
            self._x = np.concatenate([self._x, out])
            self._v = v


def focus_settle_m(
    config: TwinWeatherConfig, t_s: float, last_move: tuple[float, float, float] | None
) -> float:
    """The focus's creep after the last stage move: over at arrival, relaxing back to nothing.

    ``last_move`` is the twin's ``(arrival, x, y)``: its direction, scaled by the share of the
    settle a move that short rings, which scales the creep too.
    """
    if config.focus_settle_m == 0.0 or last_move is None:
        return 0.0
    elapsed = max(0.0, float(t_s) - float(last_move[0]))
    share = math.hypot(float(last_move[1]), float(last_move[2]))
    return share * config.focus_settle_m * math.exp(-elapsed / config.focus_settle_time_s)


def with_weather(config: SiteConfig, path: str | Path) -> SiteConfig:
    """``config`` with the weather of the overlay file ``path`` on its twin (DESIGN §3.36).

    The overlay's keys replace the backend's, except ``noise``, which is merged into the
    world's noise block. Validated whole, so a field the twin does not know is refused.
    """
    backend = config.backend
    if not isinstance(backend, TwinBackendConfig):
        raise TypeError(f"the weather is the twin's; this site's backend is {backend.kind}")
    overlay = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(overlay, dict):
        raise TypeError(f"{path}: a weather overlay is a mapping of backend fields")
    merged = backend.model_dump()
    for key, value in overlay.items():
        if key == "noise":
            merged["noise"] = {**merged["noise"], **value}
        else:
            merged[key] = value
    return config.model_copy(update={"backend": TwinBackendConfig.model_validate(merged)})


#: The fields of a twin's noise block that make the specimen drift (DESIGN §3.36): what
#: ``still`` puts back to the block's defaults.
SPECIMEN_DRIFT_FIELDS = (
    "drift_velocity_m_per_s",
    "drift_settle_amplitude_m",
    "drift_settle_time_s",
    "drift_settle_reach_m",
)


def still(config: SiteConfig) -> SiteConfig:
    """``config`` with its twin held still: no weather, the specimen's drift at the noise
    block's defaults (none), and a gun that does not fall after its flash (the model
    ``cold_feg`` off, DESIGN §3.46: the probe current's fall is part of the weather).

    The trial's world carries the weather by default (DESIGN §3.36). A test that pins one
    picture, or a rehearsal of a case the weather is known to break,
    holds it still with this, as a golden test pins a model off.
    """
    backend = config.backend
    if not isinstance(backend, TwinBackendConfig):
        raise TypeError(f"the weather is the twin's; this site's backend is {backend.kind}")
    defaults = type(backend.noise)()
    noise = backend.noise.model_copy(
        update={name: getattr(defaults, name) for name in SPECIMEN_DRIFT_FIELDS}
    )
    models = {**backend.models, "cold_feg": False}
    held = backend.model_copy(update={"weather": None, "noise": noise, "models": models})
    return config.model_copy(update={"backend": TwinBackendConfig.model_validate(held.model_dump())})
