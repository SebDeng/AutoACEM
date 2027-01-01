"""Acquire a small seed-diversity acceptance gallery on the twin.

    uv run python scripts/demo_gold_film_seeds.py --seeds 41 42 43 44

This checks the simulator's geometry/seed contract. It is not a training set.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
from demo_gold_film import _panel, _png
from pydantic import BaseModel, Field

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import load_config
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode
from autoacem.plans import Axis, Bound, Plan, ScanParams, Set, acquire_and_stash
from autoacem.recipes.engine import Engine, Recipe
from autoacem.session import Session
from autoacem_optics.gold_film import GoldFilm

ROOT = Path(__file__).resolve().parents[1]


class SeedView(Recipe):
    name: ClassVar[str] = "gold_film_seed_view"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        scan: ScanParams = Field(
            default_factory=lambda: ScanParams(
                size_px=512,
                dwell_time_s=2e-6,
                detector="HAADF",
            )
        )

    def plan(self, params: SeedView.Params) -> Plan[dict]:
        yield Set(axis=Axis.fov(), value=600e-9, bound=Bound(lo=10e-9, hi=1e-6))
        yield Set(axis=Axis.defocus(), value=0, bound=Bound(lo=-2e-6, hi=2e-6))
        for name in ("A1.x", "A1.y", "B2.x", "B2.y", "A2.x", "A2.y"):
            yield Set(axis=Axis.control(name), value=0, bound=Bound(lo=-500e-9, hi=500e-9))
        _, key = yield from acquire_and_stash(
            settings=params.scan.scan_settings(),
            detector=params.scan.detector,
            prefix="gold-seed-view",
        )
        return {"key": key}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43, 44])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/twin-au-film-random.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= len(args.seeds) <= 16 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("choose 1--16 distinct specimen seeds for this acceptance gallery")
    config = load_config(args.config)
    if config.backend.kind != "twin" or config.backend.sample != "au_film":
        raise ValueError("the gallery requires a local Au-film twin")
    if config.backend.gold_film.morphology != "synthesized":
        raise ValueError("choose morphology: synthesized; reference_a/b/c have fixed geometry")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import autoacem.qtui  # noqa: F401, I001
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    output = args.output or ROOT / "outputs/gold-film-demo" / datetime.now(UTC).strftime(
        "seeds-%Y%m%d-%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    events = EventBus()
    session = Session.create(
        output / "session",
        name="Au morphology seed preview",
        operator="simulation",
        sample="Reference-conditioned synthetic Au",
        site=config.name,
        events=events,
    )
    panels, records, masks = [], [], []
    x = (np.arange(512) + 0.5 - 256) * 600e-9 / 512
    try:
        for seed in args.seeds:
            backend = config.backend.model_copy(update={"seed": seed, "time_scale": 0.0})
            twin = TwinMicroscope(backend, events=events)
            try:
                before = twin.snapshot()
                result = Engine(
                    twin, session.datastore, events, session=session.observation_ref()
                ).run(SeedView())
                after = twin.snapshot()
                restored = (
                    before.field_of_view_m == after.field_of_view_m
                    and before.defocus_m == after.defocus_m
                    and before.extra["aberrations"] == after.extra["aberrations"]
                )
                if not result.succeeded or not restored:
                    raise RuntimeError("seed acquisition or state restoration failed")
                frame = session.datastore.get_frames(result.summary["key"])[0]
                image_path = output / f"seed-{seed}.png"
                _png(frame.data, image_path, 4400)
                sample = GoldFilm(seed=seed, **backend.gold_film.model_dump())
                mask = sample.coverage(x, x) < 0.5
                masks.append(mask)
                panels.append((image_path, f"Seed {seed} / dark area {100 * mask.mean():.1f}%"))
                records.append(
                    {
                        "seed": seed,
                        "config": backend.model_dump(mode="json"),
                        "result": result.model_dump(mode="json"),
                        "state_restored": restored,
                        "dark_fraction": float(mask.mean()),
                        "geometry": sample.morphology_provenance(),
                    }
                )
                print(f"seed {seed}: acquired and restored", flush=True)
            finally:
                twin.close()
        differences = [
            {
                "seeds": [args.seeds[i], args.seeds[j]],
                "fraction_changed_geometry_pixels": float((masks[i] != masks[j]).mean()),
            }
            for i in range(len(masks))
            for j in range(i + 1, len(masks))
        ]
        _panel(
            panels,
            output / "gold-film-seeds.png",
            columns=2,
            title="Different seeds, different Au channel layouts",
            footer="600 nm FOV; same optics and scan settings. New layouts reuse local "
            "reference-A contour motifs. Grain contrast and noise are synthetic; "
            "seed variation is not independent experimental validation.",
        )
        (output / "manifest.json").write_text(
            json.dumps({"records": records, "geometry_differences": differences}, indent=2) + "\n"
        )
        print(f"Gallery: {output.resolve()}")
    finally:
        session.close()
    app.quit()


if __name__ == "__main__":
    main()
