"""Acquire a reproducible gold-film gallery, or open the twin for manual tuning.

    uv run python scripts/demo_gold_film.py
    uv run python scripts/demo_gold_film.py --tune
    uv run python scripts/demo_gold_film.py --show

The gallery is an acquisition/renderer acceptance demo. Its 'corrected' images
reset injected ground truth; they are not evidence of an estimator recovering
unknown aberrations. --tune additionally exercises the EXISTING stigmation
recipe as a smoke test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import load_config
from autoacem.events import EventBus
from autoacem.instrument.types import OpticalMode
from autoacem.plans import Axis, Bound, Plan, ScanParams, Set, acquire_and_stash
from autoacem.recipes.engine import Engine, Recipe
from autoacem.recipes.stigmate import StigmateHillClimb
from autoacem.session import Session

ROOT = Path(__file__).resolve().parents[1]


class GoldFilmGallery(Recipe):
    """Bounded known-state acquisitions at the reference and fringe scales."""

    name: ClassVar[str] = "gold_film_gallery"
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM

    class Params(BaseModel):
        scan: ScanParams = Field(
            default_factory=lambda: ScanParams(size_px=512, dwell_time_s=2e-6, detector="HAADF")
        )
        tuning: StigmateHillClimb.Params | None = None

    def plan(self, params: GoldFilmGallery.Params) -> Plan[dict[str, Any]]:
        settings = params.scan.scan_settings()
        scenes = []
        # Same world and same stage position throughout. The three reference
        # images themselves are NOT assumed to depict these nested views.
        for fov_nm in (600.0, 444.1, 314.0, 20.0):
            yield Set(axis=Axis.fov(), value=fov_nm * 1e-9, bound=Bound(lo=10e-9, hi=1e-6))
            if fov_nm > 100:
                states = (
                    ("focused", 0.0, 0j, 0j, 0j),
                    ("under", -573e-9, 0j, 0j, 0j),
                    ("over", 573e-9, 0j, 0j, 0j),
                    ("over_aberrated", 574e-9, 17e-9 + 0j, 36e-9 + 10e-9j, 113e-9 - 30e-9j),
                )
            else:
                states = (
                    ("fine_astigmatic", 0.0, 5e-9 - 3e-9j, 0j, 0j),
                    ("fine_corrected", 0.0, 0j, 0j, 0j),
                    ("fine_defocused", 5e-9, 0j, 0j, 0j),
                )
            for label, c1, a1, b2, a2 in states:
                yield Set(axis=Axis.defocus(), value=c1, bound=Bound(lo=-2e-6, hi=2e-6))
                for name, value in (("A1", a1), ("B2", b2), ("A2", a2)):
                    for part, component in (("x", value.real), ("y", value.imag)):
                        yield Set(
                            axis=Axis.control(f"{name}.{part}"),
                            value=component,
                            bound=Bound(lo=-500e-9, hi=500e-9),
                        )
                _frames, key = yield from acquire_and_stash(
                    settings=settings,
                    detector=params.scan.detector,
                    prefix=f"gold-{fov_nm:g}nm-{label}",
                )
                scenes.append({"label": label, "fov_nm": fov_nm, "key": key})
        tuned = None
        if params.tuning is not None:
            yield Set(axis=Axis.fov(), value=10e-9, bound=Bound(lo=10e-9, hi=1e-6))
            yield Set(axis=Axis.defocus(), value=0, bound=Bound(lo=-2e-6, hi=2e-6))
            for part, value in (("x", 5e-9), ("y", -3e-9)):
                yield Set(
                    axis=Axis.control(f"A1.{part}"), value=value, bound=Bound(lo=-10e-9, hi=10e-9)
                )
            _frames, key = yield from acquire_and_stash(
                settings=params.tuning.scan_settings(),
                detector=params.tuning.detector,
                prefix="gold-tuning-before",
            )
            scenes.append({"label": "tuning_before", "fov_nm": 10.0, "key": key})
            tuned = yield from StigmateHillClimb().plan(params.tuning)
            scenes.append({"label": "tuning_after", "fov_nm": 10.0, "key": tuned["key"]})
        return {
            "scenes": scenes,
            "tuning": tuned,
            "interpretation": "gallery resets known truth; optional tuning runs existing recipe",
        }


def _png(array: np.ndarray, path: Path, maximum: float) -> None:
    from PySide6.QtGui import QImage

    data = np.ascontiguousarray(np.uint8(np.clip(array / maximum, 0, 1) * 255))
    image = QImage(
        data.data, data.shape[1], data.shape[0], data.strides[0], QImage.Format.Format_Grayscale8
    ).copy()
    if not image.save(str(path)):
        raise RuntimeError(f"could not write {path}")


def _panel(
    panels: list[tuple[Path, str]],
    path: Path,
    *,
    columns: int,
    title: str,
    footer: str,
) -> None:
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter

    width, tile, gap = 390, 366, 20
    rows = (len(panels) + columns - 1) // columns
    image = QImage(columns * width + gap, rows * (tile + 48) + 120, QImage.Format.Format_RGB32)
    image.fill(QColor("#f7f7f5"))
    painter = QPainter(image)
    painter.setPen(QColor("#171b23"))
    painter.setFont(QFont("Arial", 19, QFont.Weight.Bold))
    painter.drawText(QRect(gap, 12, image.width() - 2 * gap, 34), title)
    for i, (source, label) in enumerate(panels):
        x, y = gap + (i % columns) * width, 64 + (i // columns) * (tile + 48)
        painter.setFont(QFont("Arial", 12))
        painter.drawText(QRect(x, y, tile, 30), label)
        source_image = QImage(str(source))
        painter.drawImage(QRect(x, y + 30, tile, tile), source_image)
    painter.setFont(QFont("Arial", 10))
    painter.drawText(
        QRect(gap, image.height() - 39, image.width() - 2 * gap, 34),
        Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        footer,
    )
    painter.end()
    if not image.save(str(path)):
        raise RuntimeError(f"could not write {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/twin-au-film.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--references", type=Path, help="optional folder with reference_a.png, _b.png and _c.png")
    parser.add_argument("--show", action="store_true", help="open the console instead of a gallery")
    parser.add_argument("--tune", action="store_true", help="also test the existing A1 recipe")
    args = parser.parse_args()
    if not args.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # The Windows ICU preload must happen before importing Qt.
    import autoacem.qtui  # noqa: F401, I001
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    config = load_config(args.config)
    if config.backend.kind != "twin" or config.backend.sample != "au_film":
        raise ValueError("this demo requires a twin configured with sample: au_film")
    if args.show:
        from autoacem.qtui import theme
        from autoacem.qtui.console import ConsoleWindow

        theme.apply_theme(app, theme.load_theme_preference())
        window = ConsoleWindow(config)
        window.setWindowTitle("AutoACEM - connected Au film, survey to fringes")
        window._microscope.set_defocus(0)
        window._microscope.set_field_of_view(600e-9)
        window.showMaximized()
        window._start_run("single_haadf", {"size_px": 512, "dwell_time_s": 2e-6})
        return app.exec()

    output = args.output or ROOT / "outputs/gold-film-demo" / datetime.now(UTC).strftime(
        "%Y%m%d-%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    events = EventBus()
    backend = config.backend.model_copy(update={"time_scale": 0.0})
    twin = TwinMicroscope(backend, events=events)
    session = Session.create(
        output / "session",
        name="Gold film model acceptance",
        operator="simulation",
        sample="Nominal 10 nm Au on carbon, projected model",
        site=config.name,
        events=events,
    )
    before = twin.snapshot()
    try:
        engine = Engine(twin, session.datastore, events, session=session.observation_ref())
        params = GoldFilmGallery.Params(
            tuning=StigmateHillClimb.Params(
                size_px=256,
                dwell_time_s=8e-6,
                initial_step_m=2e-9,
                min_step_m=0.25e-9,
                max_iterations=30,
            )
            if args.tune
            else None
        )
        result = engine.run(GoldFilmGallery(), params, progress=lambda p: print(p, flush=True))
        after = twin.snapshot()
        restored = (
            before.field_of_view_m == after.field_of_view_m
            and before.defocus_m == after.defocus_m
            and before.extra["aberrations"] == after.extra["aberrations"]
        )
        if not result.succeeded or not restored:
            raise RuntimeError("gallery acquisition or state restoration failed")
        rows = result.summary["scenes"]
        by_scene = {}
        for row in rows:
            frame = session.datastore.get_frames(row["key"])[0]
            path = output / f"{row['fov_nm']:g}nm-{row['label']}.png"
            # One fixed intensity scale per dwell group, never per-frame autocontrast.
            _png(frame.data, path, maximum=4400 * frame.metadata.dwell_time_s / 2e-6)
            by_scene[(row["fov_nm"], row["label"])] = path
            row["image"] = path.name
        footer = (
            f"{backend.ht_v / 1e3:g} kV / {backend.aperture_rad * 1e3:g} mrad; "
            "512 x 512; 2 us/pixel. Same specimen coordinates at every zoom. "
            f"Geometry: {backend.gold_film.morphology}. Grain fringes are hypothetical."
        )
        _panel(
            [
                (by_scene[(fov, "focused")], f"{mag} kx reference scale / {fov:g} nm FOV")
                for fov, mag in ((600.0, 115), (444.1, 160), (314.0, 225))
            ]
            + [(by_scene[(20.0, "fine_corrected")], "Fringe view / 20 nm FOV")],
            output / "gold-film-scales.png",
            columns=2,
            title="Connected gold film: survey to fringes",
            footer=footer,
        )
        _panel(
            [
                (by_scene[(fov, label)], f"{fov:g} nm / {text}")
                for fov in (600.0, 444.1, 314.0)
                for label, text in (
                    ("focused", "in focus"),
                    ("under", "-573 nm defocus"),
                    ("over", "+573 nm defocus"),
                )
            ],
            output / "gold-film-focus-series.png",
            columns=3,
            title="Survey-scale in-focus / under-focus / over-focus",
            footer=footer,
        )
        _panel(
            [
                (by_scene[(20.0, label)], text)
                for label, text in (
                    ("fine_astigmatic", "A1 = (5, -3) nm"),
                    ("fine_corrected", "Injected A1 reset to zero"),
                    ("fine_defocused", "C1 = +5 nm"),
                )
            ],
            output / "gold-film-fringes.png",
            columns=3,
            title="Fine-scale aberration response / 20 nm FOV",
            footer=footer + " These are known-state resets, not estimated corrections.",
        )
        if args.tune:
            tuned = result.summary["tuning"]
            x_nm, y_nm = tuned["best_a1_x_m"] * 1e9, tuned["best_a1_y_m"] * 1e9
            _panel(
                [
                    (by_scene[(10.0, "tuning_before")], "Injected A1 = (5, -3) nm"),
                    (
                        by_scene[(10.0, "tuning_after")],
                        f"Recipe result: ({x_nm:.2f}, {y_nm:.2f}) nm",
                    ),
                ],
                output / "gold-film-tuning.png",
                columns=2,
                title="Existing A1 recipe on the new film / 10 nm FOV",
                footer="256 x 256; 8 us/pixel; 0.25 nm minimum step. One seed and field, "
                "known C1 = B2 = A2 = 0. Ground-truth A1 = (0, 0) nm. "
                "A product smoke test, not a calibrated accuracy claim.",
            )
        references = []
        if args.references:
            reference_names = (
                (600.0, "reference_a.png"),
                (444.1, "reference_b.png"),
                (314.0, "reference_c.png"),
            )
            panels = []
            for fov, name in reference_names:
                source = args.references / name
                if not source.is_file():
                    raise FileNotFoundError(source)
                references.append(
                    {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
                )
                panels.extend(
                    [
                        (source, f"Screen reference / {fov:g} nm"),
                        (
                            by_scene[(fov, "focused")],
                            f"Model ({backend.gold_film.morphology}) / {fov:g} nm",
                        ),
                    ]
                )
            _panel(
                panels,
                output / "gold-film-reference-comparison.png",
                columns=2,
                title="Morphology comparison at matching fields of view",
                footer="Default model derives geometry from A; B/C are independent observations. "
                "The model zooms into A. Reference contrast/blur are unknown; agreement with A "
                "is by construction, not independent validation.",
            )
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "config": config.model_dump(mode="json"),
                    "result": result.model_dump(mode="json"),
                    "state_restored": restored,
                    "reference_files": references,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Gallery and session saved to {output.resolve()}", flush=True)
    finally:
        session.close()
        twin.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
