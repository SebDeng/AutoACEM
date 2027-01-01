"""Watchable demo: fine stigmation on Au-on-holey-carbon, in a live console.

Run from the repo root:

    uv run --no-sync python scripts/demo_au_stigmation.py

Opens the operator console on the au_holey twin at real pacing and drives the
classic final-touch-up scenario while you watch — wide survey, 40 nm close-up
with seeded astigmatism (fringes washed), stigmate hill-climb, and the
after image (fringes restored). The window stays open afterwards so you can
keep exploring. Instrument state is seeded through the API for
reproducibility; the Instrument dock shows the same values live, and after
the run you can detune/retune A1 by hand from there.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# The ICU preload in autoacem.qtui MUST run before the first PySide6 import,
# or conda-based interpreters die with WinError 127.
# The import sorter would put PySide6 first; the directives pin this order.
# isort: off
import autoacem.qtui  # noqa: F401
from PySide6.QtWidgets import QApplication

# isort: on

from autoacem.config import load_config
from autoacem.qtui import theme
from autoacem.qtui.console import ConsoleWindow

SMOKE = os.environ.get("AUTOACEM_DEMO_SMOKE") == "1"  # CI/self-test: one scene, no exec()


def pump_until_idle(app: QApplication, window: ConsoleWindow, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if getattr(window, "_active_run_id", None) is None:
            return
        time.sleep(0.01)


def main() -> int:
    app = QApplication(sys.argv)
    config = load_config(REPO / "configs" / "twin-au.yaml")
    theme.apply_theme(app, theme.load_theme_preference())
    window = ConsoleWindow(config)
    window.setWindowTitle("AutoACEM — Au stigmation demo")
    window.showMaximized()
    app.processEvents()

    mic = window._microscope

    # Scene 1: wide survey of the holey grid (watch the scan reveal).
    mic.set_defocus(0.0)
    window._start_run("single_haadf", {"size_px": 512, "dwell_time_s": 1e-6})
    pump_until_idle(app, window)

    if SMOKE:
        window.close()
        app.processEvents()
        print("demo smoke OK")
        return 0

    # Scene 2: 40 nm close-up with seeded residual astigmatism — fringes washed.
    mic.set_field_of_view(40e-9)
    mic.set_control_value("A1.x", 4e-9)
    mic.set_control_value("A1.y", -3e-9)
    window._start_run("single_haadf", {"size_px": 512, "dwell_time_s": 4e-6})
    pump_until_idle(app, window)

    # Scene 3: stigmate — every probe frame appears live — then look again.
    window._start_run(
        "stigmate_hill_climb",
        {
            "size_px": 256,
            "dwell_time_s": 4e-6,
            "initial_step_m": 4e-9,
            "min_step_m": 0.25e-9,
            "max_iterations": 60,
        },
    )
    pump_until_idle(app, window)
    window._start_run("single_haadf", {"size_px": 512, "dwell_time_s": 4e-6})
    pump_until_idle(app, window)

    # Yours now: split panels, page frames, run more recipes.
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
