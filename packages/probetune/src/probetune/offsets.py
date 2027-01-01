"""Fast's offset from Standard: what a Fast tableau reads wrong, and the book of past measurements.

A Fast tableau fits only up to B2, so the unfitted high orders alias into its low terms. Fast minus
Standard on the same state is that offset. It holds while only the low orders change, and a reload
sets the high orders back to the same values each time, so a kept offset can stand in for a
fresh measurement. **That is an assumption about the column's state.** After anything other than a
reload, measure it instead (``measure_offset``): a stale offset makes the tool chase a false reading
while it reports convergence.

The book is one JSON file: the latest pair and every sample before it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .clock import now
from .files import read_text, replace_file

Offset = dict[str, np.ndarray]


class OffsetBook:
    """The kept offsets at one path. With no path it holds nothing and keeps nothing."""

    def __init__(self, path: Path | None) -> None:
        self.path = None if path is None else Path(path)

    def _read(self) -> dict[str, Any]:
        if self.path is None or not self.path.exists():
            return {}
        return json.loads(read_text(self.path))

    def stored(self, exposure_s: float | None, *, mean: bool = False) -> Offset | None:
        """The kept offset at this exposure: the latest pair, or with ``mean`` the mean of all.

        One pair scatters (0.22, 0.33) nm in A1, and 1 nm of A1 is about 10 pm of D50, so the mean
        is the better default.
        """
        d = self._read()
        if not d:
            return None
        if mean:
            samples = [x["offset"] for x in d.get("samples", []) if x.get("exposure_s") == exposure_s]
            if samples:
                return {
                    k: np.mean([np.array(s[k]) for s in samples], axis=0) for k in samples[0]
                }
        if d.get("exposure_s") != exposure_s:
            return None
        return {k: np.array(v) for k, v in d["offset"].items()}

    def for_s3(self, exposure_s: float | None, s3: Any) -> Offset | None:
        """The offset predicted for this S3, a straight line per component over the kept pairs.

        S3 aliases into Fast's A1 by about 9.5 nm per um. Usable only with a Standard read after
        the low orders are corrected: the first Standard after a reload reads a different S3.
        """
        samples = [
            x
            for x in self._read().get("samples", [])
            if x.get("exposure_s") == exposure_s and "s3" in x
        ]
        if len(samples) < 6:
            return None
        x = np.array([[1.0, *s["s3"]] for s in samples])
        q = np.array([1.0, *np.asarray(s3, dtype=float)])
        out: Offset = {}
        for k in samples[0]["offset"]:
            y = np.array([s["offset"][k] for s in samples])
            co, *_ = np.linalg.lstsq(x, y, rcond=None)
            out[k] = q @ co
        return out

    def keep(
        self,
        offset: Mapping[str, Any],
        exposure_s: float | None,
        source: str,
        s3: Any = None,
    ) -> None:
        """Book one same-state pair: the latest offset, and one more sample."""
        if self.path is None:
            return
        d = self._read()
        values = {k: np.asarray(v, dtype=float).tolist() for k, v in offset.items()}
        stamp = now().isoformat(timespec="seconds")
        d.update(exposure_s=exposure_s, measured=stamp, offset=values, source=source)
        sample: dict[str, Any] = {
            "exposure_s": exposure_s,
            "measured": stamp,
            "source": source,
            "offset": values,
        }
        if s3 is not None:
            sample["s3"] = np.asarray(s3, dtype=float).tolist()
        d.setdefault("samples", []).append(sample)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        replace_file(tmp, self.path)


__all__ = ["Offset", "OffsetBook"]
