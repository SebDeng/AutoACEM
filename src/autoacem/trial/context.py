"""What one step runs with: one door, one journal, one authority, the trial's record.

Every column action goes through ``autoacem tem``'s ``run_action`` in this process, so it gets
the door, the bounds, the read-backs and the step log. Every GUI action goes through
``adapters.gui`` with the same door's check before each call, and is written to the same step log
with its calls. Each call of a standalone tool (stemnav, stemfocus, zonewalk, probetune) goes
through ``tools``: the door's check first, then the tool's own ``main`` in this process, then one
step-log entry with the tool's run record. The authority (``--src``) is the one the step was given,
for every action it makes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from ..errors import AutoAcemError
from ..tem.door import EStopEngaged
from ..tem.runner import ActionOutcome, TemSession, read_state, run_action
from . import tools
from .record import TrialRecord, now
from .tools import ToolReply

if TYPE_CHECKING:
    from ..adapters.gui import Gui
    from ..config import SiteConfig
    from ..instrument.types import TemState

T = TypeVar("T")

TOOL = "autoacem trial"


class StepFailed(AutoAcemError):
    """A step's action failed; ``column_changed`` says whether the column may have changed."""

    def __init__(self, message: str, column_changed: str | None = None) -> None:
        super().__init__(message)
        self.column_changed = column_changed


class TrialContext:
    """The pieces one ``autoacem trial`` step needs."""

    def __init__(
        self,
        config: SiteConfig,
        *,
        src: list[str],
        record: TrialRecord | None = None,
        session: TemSession | None = None,
        gui: Gui | None = None,
        sleep: Callable[[float], None] = time.sleep,
        call_tool: Callable[[str, list[str]], ToolReply] | None = None,
    ) -> None:
        self.config = config
        self.trial = config.trial
        self.src = list(src)
        self.record = record
        self.tem_session = session if session is not None else TemSession(config)
        self._gui = gui
        self.sleep = sleep
        #: How a tool is run: ``tools.call`` (its ``main`` in this process), or canned replies.
        self.call_tool = call_tool if call_tool is not None else tools.call
        #: The step's actions in order, for its record: each ``autoacem tem`` command and GUI
        #: action, with its step-log number.
        self.actions: list[dict[str, Any]] = []
        #: Whether anything that can change the column ran: a ``tem`` command that was sent,
        #: or a GUI action that acted. A failure reports "maybe" only then.
        self.changed = False

    @property
    def journal(self) -> Any:
        return self.tem_session.journal

    def close(self) -> None:
        self.tem_session.close()

    # -- the column -------------------------------------------------------------------------

    def tem(self, name: str, why: str, **raw: Any) -> ActionOutcome:
        """One ``autoacem tem`` command; a failure stops the step."""
        shown = " ".join(f"{k}={v}" for k, v in raw.items())
        outcome = run_action(
            self.tem_session,
            name,
            raw,
            why=why,
            src=self.src,
            frames=False,
            cmd_line=f"{TOOL}: tem {name} {shown}".strip(),
        )
        seq = outcome.entry.get("seq")
        self.actions.append({"tem": name, "seq": seq, "ok": outcome.ok, "result": outcome.result})
        if outcome.ok or outcome.column_changed == "maybe":
            self.changed = True
        if not outcome.ok:
            if isinstance(outcome.error, EStopEngaged):
                raise outcome.error
            raise StepFailed(f"tem {name}: {outcome.result}", outcome.column_changed)
        return outcome

    def state(self, why: str) -> TemState:
        """The column's state, read-only, logged as an observation."""
        return read_state(self.tem_session, why=why, src=self.src)

    def stage_step_um(self) -> float:
        return min(self.trial.max_stage_step_um, self.config.tem.bounds.max_stage_step_um)

    # -- the GUI ----------------------------------------------------------------------------

    @property
    def gui(self) -> Gui:
        if self._gui is None:
            from ..adapters.gui import create_gui

            config = self.config.gui
            if config is None:
                raise StepFailed("the site config has no gui: block (DESIGN §3.33)", "no")
            if config.kind != "twin" and self.tem_session.door.stop_flag is None:
                raise EStopEngaged(
                    "tem.stop_flag is not configured: the operator's E-stop could not refuse the "
                    "GUI actions, so they will not run. Set tem.stop_flag in the site config"
                )
            twin = self.tem_session.microscope if config.kind == "twin" else None
            self._gui = create_gui(config, before_call=self.tem_session.door.check, microscope=twin)
        return self._gui

    def gui_do(self, what: str, why: str, kind: str, action: Callable[[Gui], T]) -> T:
        """One GUI action, written to the step log with every call it made."""
        gui = self.gui
        first = len(gui.calls)
        t0 = time.monotonic()
        error: BaseException | None = None
        result: Any = None
        try:
            result = action(gui)
        except Exception as exc:
            error = exc
            raise
        finally:
            calls = gui.calls[first:]
            acted = any(c["kind"] == "act" and "error" not in c for c in calls)
            self.changed = self.changed or acted
            verdict = "unverified" if kind == "act" else "n/a"
            entry = self.journal.add(
                kind,
                what,
                why,
                self.src,
                verdict="failed" if error is not None else verdict,
                result=(f"EXCEPTION {type(error).__name__}: {error}" if error else str(result)),
                steps=calls,
                duration_s=round(time.monotonic() - t0, 2),
                tool=f"{TOOL} gui",
                server=gui.server_info,
                **({"column_changed": "maybe" if acted else "no"} if error is not None else {}),
            )
            self.actions.append({"gui": what, "seq": entry.get("seq"), "ok": error is None})
        return result

    # -- a plan of the step's own ----------------------------------------------------------

    def drive(self, what: str, why: str, plan: Any, **extra: Any) -> Any:
        """Run a plan through the driver (door, bounds, stop, provenance); one step-log entry.

        For a step whose work is a plan of its own rather than ``autoacem tem`` commands (the
        image chain). The entry holds every intent the plan stated with its steps, and, on a
        failure, whether a write may have reached the column.
        """
        from ..tem.runner import column_changed

        driver = self.tem_session.driver()
        t0 = time.monotonic()
        error: BaseException | None = None
        value: Any = None
        try:
            value = driver.drive(plan)
            return value
        except BaseException as exc:
            error = exc
            raise
        finally:
            steps = [s for p in driver.provenance for s in p.get("steps", [])]
            changed = column_changed(steps)
            self.changed = self.changed or changed == "maybe"
            entry = self.journal.add(
                "act",
                what,
                why,
                self.src,
                verdict="failed" if error is not None else "unverified",
                result=(f"EXCEPTION {type(error).__name__}: {error}" if error else "done"),
                steps=driver.provenance,
                duration_s=round(time.monotonic() - t0, 2),
                tool=f"{TOOL} plan",
                **({"column_changed": changed} if error is not None else {}),
                **extra,
            )
            self.actions.append({"plan": what, "seq": entry.get("seq"), "ok": error is None})

    # -- the standalone tools ---------------------------------------------------------------

    def need(self, *names: str) -> None:
        """Refuse now, before anything is sent, if a tool the step uses is not set up."""
        for name in names:
            tools.check(self.config, name)

    def tool(
        self, name: str, command: str, why: str, args: list[str], *, kind: str = "act"
    ) -> ToolReply:
        """One call of a standalone tool, behind the door, in the step log with its record.

        A refusal sent nothing. Anything else that did not end ``done`` may have changed the
        column (a stage leg, a focus step, a corrector write), and the step says so.
        """
        ledger = Path(self.journal.root) / "corrector-ledger.jsonl"
        argv = tools.argv_for(
            self.config,
            name,
            command,
            args,
            ledger=ledger if name == "probetune" else None,
            started_by=f"{TOOL}: {'; '.join(self.src)}",
        )
        self.tem_session.door.check()
        t0 = time.monotonic()
        try:
            reply = self.call_tool(name, argv)
        except Exception as exc:  # noqa: BLE001 - what the tools' --json promises: one result
            failed = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
            reply = ToolReply(name, argv, 2, failed)
        if kind == "act" and reply.status != "refused":
            self.changed = True
        verdict = "ok" if reply.done else "n/a" if reply.status == "refused" else "failed"
        extra: dict[str, Any] = {}
        if not reply.done:
            acted = kind == "act" and reply.status != "refused"
            extra["column_changed"] = "maybe" if acted else "no"
        entry = self.journal.add(
            kind,
            f"{name} {' '.join([command, *args])}",
            why,
            self.src,
            verdict=verdict,
            cmd=" ".join(argv),
            result=f"{reply.status}: {reply.reason}",
            duration_s=round(time.monotonic() - t0, 2),
            tool=f"{TOOL} {name}",
            record=reply.record,
            **extra,
        )
        self.actions.append(
            {
                "tool": f"{name} {command}",
                "seq": entry.get("seq"),
                "status": reply.status,
                "record": reply.record,
            }
        )
        return reply

    # -- the corrector ledger ---------------------------------------------------------------

    def rebase(self, reason: str) -> dict[str, Any]:
        """``autoacem corrector rebase``: after a reload nothing sent before is outstanding."""
        from ..corrector.client import Ledger

        ledger = Ledger(Path(self.journal.root) / "corrector-ledger.jsonl")
        entry = ledger.rebase(reason)
        self.journal.add(
            "act",
            "corrector rebase",
            reason,
            self.src,
            verdict="unverified",
            result=f"ledger #{entry['seq']}: rebased (dropped {entry['dropped']})",
            tool="autoacem corrector",
        )
        self.actions.append({"corrector": "rebase", "ledger_seq": entry["seq"]})
        return entry

    # -- the record -------------------------------------------------------------------------

    def log(self, step: str, start: Any, data: dict[str, Any]) -> None:
        """One row of the record, with the actions since the last row; the next row starts empty."""
        if self.record is not None:
            self.record.log(step, start, {**data, "actions": self.actions})
        self.actions = []


__all__ = ["TOOL", "StepFailed", "ToolReply", "TrialContext", "now"]
