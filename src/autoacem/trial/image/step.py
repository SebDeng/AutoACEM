"""``image-field``: the image chain on the column, then the judge.

The plan (``search``) runs through the driver; its frames, ``summary.json`` and ``stack.npy`` go
in a folder beside the trial's record, ``trial_N_image_HHMMSS/``. The judge (``judge``) then
aligns the stack and gives the verdict, offline. The time to the stack is in the record's row.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ...errors import AutoAcemError
from ...tem.journal import parse_src, src_pairs
from ..context import StepFailed, TrialContext
from ..record import hms, now
from ..results import ImageResult
from .judge import judge
from .search import ImageRun, NoFocus, image_plan, write_summary

#: The run's events the step prints.
SHOWN = ("lattice_at_nm", "not_focus", "chosen")


def _out_folder(ctx: TrialContext) -> Path:
    stamp = time.strftime("%H%M%S")
    if ctx.record is not None:
        return ctx.record.path.parent / f"{ctx.record.path.stem}_image_{stamp}"
    return Path(ctx.journal.run_dir()) / f"image_{stamp}"


def image_field(ctx: TrialContext) -> ImageResult:
    """The lattice, the 2 nm pass, the stack, then the judge. The clock stops at the stack."""
    cfg = ctx.trial.image
    t = now()
    out = _out_folder(ctx)
    run, plan = image_plan(cfg, out, src_pairs(parse_src(ctx.src)))
    error: BaseException | None = None
    try:
        ctx.drive(
            "image-field: the lattice, the high orders, the columns, the stack",
            "an on-zone field to a fine-focused stack",
            plan,
            out=str(out),
        )
    except NoFocus as exc:
        error = exc
    except Exception as exc:
        # A stop, a refusal, a bound, or a break: the row says no stack,
        # and the step says why.
        ctx.log("image", t, {"failed": True, "stack_done": hms(now()), "error": str(exc)})
        if isinstance(exc, AutoAcemError):
            raise
        raise StepFailed(f"{type(exc).__name__}: {exc}", "maybe") from exc
    finally:
        write_summary(run, cfg)
    stack_done = hms(now())
    lines = [json.dumps(e) for e in run.events if any(k in e for k in SHOWN)]
    if error is not None or not run.found:
        reason = str(error) if error is not None else "no stack"
        lines += [reason, "NO STACK"]
        ctx.log("image", t, {"failed": True, "stack_done": stack_done})
        return ImageResult(
            step="image-field",
            status="stop",
            reason=reason,
            column_changed="maybe" if ctx.changed else "no",
            lines=lines,
            out=str(out),
            found=False,
            stack_done=stack_done,
        )
    lines.append(json.dumps({"out": str(out), "seconds": run.seconds, "stack_done": stack_done}))
    return _judged(ctx, t, run, out, lines, stack_done)


def _judged(
    ctx: TrialContext, t, run: ImageRun, out: Path, lines: list[str], stack_done: str
) -> ImageResult:
    cfg = ctx.trial.image
    try:
        v = judge(out, stretch_max=cfg.stretch_max, snr=cfg.snr, kv=cfg.kv, alpha_mrad=cfg.alpha_mrad)
    except ValueError as exc:
        # The judge breaks on a stack with no lattice; the row goes on with nulls.
        reason = f"the judge found no lattice in the mean: {exc}"
        lines.append(f"judge: {reason}")
        ctx.log("image", t, {"out": str(out), "pass": None, "stack_done": stack_done,
                             "seconds": run.seconds, "judge_error": str(exc)})
        return ImageResult(
            step="image-field",
            status="stop",
            reason=reason,
            column_changed="maybe",
            lines=lines,
            out=str(out),
            found=True,
            believed=run.believed,
            defocus_nm=None if run.chosen is None else run.chosen["defocus_nm"],
            seconds=run.seconds,
            stack_done=stack_done,
        )
    pairs = "/".join(str(p) for p in v["pairs"]) if v["pairs"] else ""
    stretch = ", ".join(str(s) for s in v["stretch"])
    orders = json.dumps(v["orders_pct_at_snr5"], separators=(",", ":"))
    png = str(out / "mean.png")
    lines += [
        (
            f"judge: pass {v['pass']} stretch {stretch} consistent {v['consistent_pm']} pm "
            f"finest {v['finest_pm']} pm (single pair {v['finest_single_pm']}, cutoff "
            f"{v['cutoff_pm']} pm) pairs {pairs} orders {orders}"
        ),
        f"image: {png}",
    ]
    ctx.log(
        "image",
        t,
        {
            "out": str(out),
            "pass": v["pass"],
            "stretch": v["stretch"],
            "consistent_pm": v["consistent_pm"],
            "finest_pm": v["finest_pm"],
            "finest_single_pm": v["finest_single_pm"],
            "cutoff_pm": v["cutoff_pm"],
            "pairs": v["pairs"],
            "orders": v["orders_pct_at_snr5"],
            "lattice_nm": v["lattice_nm"],
            "drift_nm": v["drift_nm"],
            "defocus_nm": v["defocus_nm"],
            "stack_done": stack_done,
            "seconds": run.seconds,
        },
    )
    passed = bool(v["pass"])
    return ImageResult(
        step="image-field",
        status="ok" if passed else "stop",
        reason="" if passed else "the stack did not pass the judge",
        column_changed=None if passed else "maybe",
        lines=lines,
        out=str(out),
        png=png,
        found=True,
        believed=run.believed,
        defocus_nm=None if run.chosen is None else run.chosen["defocus_nm"],
        passed=passed,
        judge=v,
        seconds=run.seconds,
        stack_done=stack_done,
    )


__all__ = ["image_field"]
