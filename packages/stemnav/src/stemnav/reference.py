"""A reference frame: the picture a point is picked on, and everything needed to know whether it still holds.

A reference is three files with one stem: the frame as ``.npy`` (as the column gave it, in this package's
convention), a ``.json`` that says where and how it was taken, and a ``.png`` to look at, pixel for pixel. Pixel
(u, v) of the PNG is pixel (u, v) of the frame: u to the right along the columns, v down along the rows.

A reference stops pointing at what it marked when the stage tilts, the scan rotates or the field changes: then
its pixels are not where they were, and it is refused. A stage that moved since is not a reason: a goto
registers against the reference and finds where it is, as long as the reference is still in view.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backends import ColumnState
from .errors import Refused
from .geometry import CONVENTION, CONVENTION_TEXT, offset_to_pixel, pixel_to_offset_nm
from .png import to_grey, write_png

SCHEMA = 1


def stem_of(path: Path) -> Path:
    """A reference named by any of its three files, or by its stem."""
    path = Path(path)
    return path.with_suffix("") if path.suffix.lower() in (".npy", ".json", ".png") else path


@dataclass(frozen=True)
class Reference:
    """One reference, read back."""

    stem: Path
    data: np.ndarray
    meta: dict[str, Any]

    @property
    def field_nm(self) -> float:
        return float(self.meta["field_nm"])

    @property
    def nm_per_px(self) -> float:
        return self.field_nm / self.data.shape[1]

    @property
    def scan_rotation_rad(self) -> float:
        return float(self.meta["scan_rotation_rad"])

    @property
    def stage_um(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.meta["stage_um"].items()}

    @property
    def tilt_deg(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.meta["tilt_deg"].items()}

    @classmethod
    def load(cls, path: Path) -> Reference:
        stem = stem_of(path)
        npy, sidecar = stem.with_suffix(".npy"), stem.with_suffix(".json")
        if not npy.exists():
            raise Refused(f"no reference frame at {npy}")
        if not sidecar.exists():
            raise Refused(
                f"{npy} has no {sidecar.name} beside it: a reference is made by `stemnav frame`, which "
                "writes where and how it was taken"
            )
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            data = np.load(npy)
        except (OSError, ValueError) as exc:
            raise Refused(f"cannot read the reference {stem}: {exc}") from exc
        if meta.get("stemnav_reference") != SCHEMA:
            raise Refused(f"{sidecar} is not a stemnav reference (schema {SCHEMA})")
        if meta.get("convention") != CONVENTION:
            raise Refused(
                f"{sidecar} was taken in {meta.get('convention')!r} frames; this package reads "
                f"{CONVENTION!r} only"
            )
        if data.ndim != 2 or list(data.shape[::-1]) != list(meta.get("px", [])):
            raise Refused(f"{npy} is {data.shape}, not the {meta.get('px')} px its sidecar says")
        for key in ("field_nm", "scan_rotation_rad", "stage_um", "tilt_deg"):
            if meta.get(key) is None:
                raise Refused(f"{sidecar} does not say its {key}")
        return cls(stem, data, meta)

    @staticmethod
    def save(stem: Path, data: np.ndarray, meta: dict[str, Any]) -> dict[str, str]:
        """Write a reference's three files; returns their paths."""
        stem = stem_of(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        frame = np.asarray(data)
        h, w = frame.shape
        full = {
            "stemnav_reference": SCHEMA,
            "convention": CONVENTION,
            "convention_text": CONVENTION_TEXT,
            "px": [w, h],
            "nm_per_px": float(meta["field_nm"]) / w,
            "centre_px": [(w - 1) / 2.0, (h - 1) / 2.0],
            "scan_rotation_deg": math.degrees(float(meta["scan_rotation_rad"])),
            **meta,
            "npy": stem.with_suffix(".npy").name,
            "png": stem.with_suffix(".png").name,
        }
        np.save(stem.with_suffix(".npy"), frame)
        stem.with_suffix(".json").write_text(json.dumps(full, indent=1), encoding="utf-8")
        write_png(stem.with_suffix(".png"), to_grey(frame))
        return {k: str(stem.with_suffix(f".{k}")) for k in ("npy", "json", "png")}

    # -- what it points at ----------------------------------------------------------------------

    def target_nm(
        self, *, px: tuple[float, float] | None = None, nm: tuple[float, float] | None = None,
        edge_margin: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The target as nm from the reference's centre, and as its pixel. Refused off the usable part."""
        if (px is None) == (nm is None):
            raise Refused("a target is a pixel (--px U V) or an offset (--nm DX DY), and only one")
        shape = self.data.shape
        if px is not None:
            u, v = float(px[0]), float(px[1])
            h, w = shape
            if not (0.0 <= u <= w - 1 and 0.0 <= v <= h - 1):
                raise Refused(f"({u:g}, {v:g}) is outside the {w} x {h} px reference")
            offset = pixel_to_offset_nm(u, v, shape, self.nm_per_px)
        else:
            offset = np.array([float(nm[0]), float(nm[1])])
        pixel = offset_to_pixel(offset, shape, self.nm_per_px)
        half = (0.5 - edge_margin) * self.field_nm
        if max(abs(offset[0]), abs(offset[1])) > half:
            raise Refused(
                f"the target is ({offset[0]:+.0f}, {offset[1]:+.0f}) nm from the reference's centre; a goto "
                f"verifies only within +-{half:.0f} nm of it ({edge_margin:g} of the field from its edge): "
                "take a reference at a larger field, or one centred nearer"
            )
        return offset, pixel

    def stale(
        self, state: ColumnState, *, tilt_deg: float, rotation_deg: float, field: float,
    ) -> list[str]:
        """Why this reference no longer points at what it marked, now. Empty: it still does."""
        out = []
        if state.tilt_deg is None:
            out.append("the tilt cannot be read, so the reference cannot be checked against it")
        else:
            for axis in ("alpha", "beta"):
                then, now = self.tilt_deg[axis], state.tilt_deg[axis]
                if abs(now - then) > tilt_deg:
                    out.append(
                        f"{axis} moved from {then:+.2f} to {now:+.2f} deg since the reference was taken"
                    )
        if state.scan_rotation_rad is None:
            out.append("the scan rotation cannot be read")
        else:
            then, now = math.degrees(self.scan_rotation_rad), math.degrees(state.scan_rotation_rad)
            if abs(now - then) > rotation_deg:
                out.append(
                    f"the scan rotation moved from {then:+.2f} to {now:+.2f} deg since the reference was "
                    "taken: its pixels point elsewhere now"
                )
        if state.field_nm is None:
            out.append("the field cannot be read")
        elif abs(state.field_nm / self.field_nm - 1.0) > field:
            out.append(
                f"the field is {state.field_nm:.0f} nm and the reference's {self.field_nm:.0f} nm: set it "
                "back, or take a new reference"
            )
        return out


__all__ = ["SCHEMA", "Reference", "stem_of"]
