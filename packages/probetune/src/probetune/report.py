"""What a record says, as text and as a figure.

``run_report`` is one run: its rounds, its writes, its checks. ``compare`` is many runs side by side.
``landing`` asks how well writes landed: the next reading against the reading less gain x sent, first
steps apart from later ones. That is how a repeatable first-step residual shows.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .record import LookView, RoundView, RunModel
from .terms import DISPLAY_ORDER, unit_of


def _size(state: dict[str, list[float]], term: str) -> str:
    v = state.get(term)
    if v is None:
        return "-"
    factor, _ = unit_of(term)
    if term in ("C1", "C3"):
        return f"{v[0] * factor:+.2f}"
    return f"{float(np.hypot(*v[:2])) * factor:.2f}"


def _dose(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def run_report(model: RunModel) -> str:
    """One run, as a person or an agent would read it."""
    lines = []
    config = model.config
    meta = model.meta
    lines.append(
        f"{meta.get('run', '?')}: {config.get('mode', '?')} on {config.get('backend', '?')}, "
        f"writes {meta.get('writes', '?')}, started by {meta.get('started_by', '?')}, "
        f"probetune {meta.get('version', '?')}"
    )
    lines.append(f"profile: {model.profile.get('name', '?')}")
    lines.append(f"status: {model.status}" + (f" ({model.end.get('reason')})" if model.end else ""))
    terms = ("A1", "A2", "B2", "WD", "C1", "C3")
    units = {t: unit_of(t)[1] for t in terms}
    head = f"{'round':8s} {'min':>5s} {'D50 pm':>8s} {'dose':>7s} " + " ".join(
        f"{t + ' ' + units[t]:>10s}" for t in terms
    )
    lines.extend(["", head])
    for r in model.rounds:
        lines.append(
            f"{r.label:8s} {r.t_min:5.1f} {r.d50_pm:8.1f} {_dose(r.dose_total):>7s} "
            + " ".join(f"{_size(r.state, t):>10s}" for t in terms)
        )
        for w in r.writes:
            lines.append(f"    {w.status:7s} {w.why}")
    if model.checks:
        d50s = ", ".join(f"{d:.1f}" for d in model.checks.get("d50s_pm", []))
        mean_d50 = model.checks.get("mean_d50_pm", 0)
        lines.extend(["", f"checks: {d50s} pm; their mean state reads {mean_d50:.1f} pm"])
        mean = model.checks.get("mean_state", {})
        targets = model.profile.get("targets_m", {})
        for term in DISPLAY_ORDER:
            if term not in mean or term not in targets:
                continue
            factor, unit = unit_of(term)
            size = float(np.hypot(*mean[term][:2]))
            mark = "ok " if size <= targets[term] else "OUT"
            lines.append(
                f"  {mark} {term} {size * factor:8.2f} {unit}, target {targets[term] * factor:g}"
            )
    if model.is_fine:
        lines.extend(_fine_lines(model))
    if model.end:
        e = model.end
        lines.append("")
        lines.append(
            f"the tune: {e.get('minutes', 0):.1f} min, {e.get('standard', 0)} Standard + "
            f"{e.get('fast', 0)} Fast, {e.get('writes', 0)} writes, beam open "
            f"{e.get('beam_open_s', 0):.0f} s, dose {_dose(e.get('dose_e_per_a2'))} e/A^2"
        )
    return "\n".join(lines)


def _fine_lines(model: RunModel) -> list[str]:
    """A fine tune: each look's shape, each fit, each scan, and what it decided."""
    lines = [""]
    for lattice in model.lattices:
        spacing = ", ".join(f"{d:.4f}" for d in lattice.get("spacing_nm", []))
        field = float(lattice.get("field_m", 0.0)) * 1e9
        lines.append(f"lattice: {spacing} nm, taken as {lattice.get('fold')}-fold, on {field:.0f} nm")
    lines.append(
        f"{'look':26s} {'min':>5s} {'m3 A2':>11s} {'m2 A1':>11s} {'m1 B2':>11s} {'score':>6s} "
        f"{'limit':>6s} {'dose':>10s}"
    )

    def cell(look: LookView, m: int) -> str:
        shape = look.shapes[str(m)]
        return f"{shape['size']:.3f} R{shape['coherence']:.2f}"

    for look in model.looks:
        limit = "-" if look.limit_pm is None else f"{look.limit_pm:.0f}"
        lines.append(
            f"{look.label:26s} {look.t_min:5.1f} {cell(look, 3):>11s} {cell(look, 2):>11s} "
            f"{cell(look, 1):>11s} {look.score:6.2f} {limit:>6s} {_dose(look.dose_total):>10s}"
        )
    for fit in model.fits:
        best = ", ".join(f"{v * 1e9:+.1f}" for v in fit["best"])
        effect = ", ".join(f"{v:.4f}" for v in fit["effect"])
        verdict = "clear" if fit["clear"] else "within the drift"
        lines.append(
            f"fit {fit['round']}: best ({best}) nm, effect ({effect}), drift {fit['drift']:.4f}: "
            f"{verdict}"
        )
    for kick in model.kicks:
        mark = " (partly: it may or may not all have been applied)" if kick.get("partial") else ""
        lines.append(f"  moved: {kick.get('why')}{mark}")
    for scan in model.scans:
        unit = 1e9 if scan["knob"] == "focus" else 1.0
        shown = ", ".join(f"{v * unit:+.5g}" for v in scan["offsets"])
        scores = ", ".join(f"{v:.2f}" for v in scan["scores"])
        lines.append(
            f"scan {scan['round']} {scan['axis']}: {shown} -> {scores}; best "
            f"{scan['best'] * unit:+.5g} ({scan['how']})"
        )
    for note in model.notes:
        lines.append(f"note: {note}")
    if model.end.get("left"):
        lines.append(f"still standing from this run: {model.end['left']}")
    return lines


def compare(models: Sequence[tuple[str, RunModel]]) -> str:
    """Many runs, one line each."""
    head = (
        f"{'run':30s} {'mode':6s} {'status':8s} {'min':>5s} {'S+F':>5s} {'writes':>6s} "
        f"{'dose':>7s} {'last D50':>8s} {'checks':>7s}"
    )
    lines = [head]
    for name, m in models:
        e = m.end
        last = f"{m.rounds[-1].d50_pm:.1f}" if m.rounds else "-"
        checks = f"{m.checks['mean_d50_pm']:.1f}" if m.checks else "-"
        tuned = [r for r in m.rounds if not r.is_check]
        last = f"{tuned[-1].d50_pm:.1f}" if tuned else last
        lines.append(
            f"{name[:30]:30s} {m.config.get('mode', '?'):6s} {m.status:8s} "
            f"{e.get('minutes', 0):5.1f} {e.get('standard', 0)}+{e.get('fast', 0):<3d} "
            f"{e.get('writes', 0):6d} {_dose(e.get('dose_e_per_a2')):>7s} {last:>8s} {checks:>7s}"
        )
    return "\n".join(lines)


def _landings(model: RunModel) -> Iterable[tuple[bool, str, complex, float]]:
    """(first step?, term, next - (reading - gain x sent), size moved), in reading units."""
    gain = model.profile.get("gain", {})
    tuned = [r for r in model.rounds if not r.is_check]
    for i in range(len(tuned) - 1):
        now, then = tuned[i], tuned[i + 1]
        for w in now.writes:
            if w.status != "sent" or w.term not in now.state or w.term not in then.state:
                continue
            sent = complex(w.each[0], w.each[1]) * w.pieces
            a = complex(*now.state[w.term][:2])
            b = complex(*then.state[w.term][:2])
            g = float(gain.get(w.term, 1.0))
            yield i == 0, w.term, b - (a - g * sent), abs(g * sent)


def landing(models: Iterable[RunModel]) -> str:
    """How well the writes landed, per term, first steps apart from later ones."""
    rows: dict[tuple[bool, str], list[tuple[complex, float]]] = {}
    for m in models:
        for first, term, error, moved in _landings(m):
            rows.setdefault((first, term), []).append((error, moved))
    if not rows:
        return "no write has a later reading to judge it"
    lines = [f"{'step':6s} {'term':4s} {'n':>3s} {'moved':>9s} {'error, mean':>22s} {'sd':>18s}"]
    for first in (True, False):
        for term in DISPLAY_ORDER:
            got = rows.get((first, term))
            if not got:
                continue
            factor, unit = unit_of(term)
            e = np.array([x for x, _ in got]) * factor
            moved = float(np.mean([y for _, y in got])) * factor
            sd = (e.real.std(ddof=1), e.imag.std(ddof=1)) if len(e) > 1 else (0.0, 0.0)
            lines.append(
                f"{'first' if first else 'later':6s} {term:4s} {len(e):3d} {moved:7.2f} "
                f"{unit:4s} ({e.real.mean():+7.2f}, {e.imag.mean():+7.2f}) "
                f"({sd[0]:6.2f}, {sd[1]:6.2f})"
            )
    return "\n".join(lines)


def _xy(rounds: Sequence[RoundView]) -> tuple[list[float], list[float]]:
    return [r.t_min for r in rounds], [r.d50_pm for r in rounds]


def figure(models: Sequence[tuple[str, RunModel]], path: Path, *, goal_pm: float = 54.9) -> None:
    """D50 against time, one line per run; checks are open circles. Needs matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    ink = "#3d3d3a"
    for name, m in models:
        tuned = [r for r in m.rounds if not r.is_check]
        checks = [r for r in m.rounds if r.is_check]
        line = ax.plot(*_xy(tuned), marker="o", markersize=4, linewidth=1.5, label=name)[0]
        if checks:
            ax.plot(
                *_xy(checks), linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                markeredgecolor=line.get_color(),
            )
    ax.set_yscale("log")
    ax.axhline(goal_pm, color=ink, linewidth=0.8, linestyle="--")
    ax.annotate(
        f"goal {goal_pm:g} pm", xy=(1, goal_pm), xycoords=("axes fraction", "data"),
        xytext=(-4, 4), textcoords="offset points", ha="right", color=ink, fontsize=8,
    )
    ax.set_xlabel("Minutes since the tune began")
    ax.set_ylabel("Probe D50, pm (log)")
    ax.grid(True, which="major", color="#e4e4e0", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary_json(result: dict[str, Any]) -> dict[str, Any]:
    """A run's result for a script or an agent: everything but the rounds, which the record holds."""
    return {k: v for k, v in result.items() if k != "rounds"}


__all__ = ["compare", "figure", "landing", "run_report", "summary_json"]
