"""HTTP service layer: the FastAPI app exposing health, recipes, runs, and data.

The service owns exactly one instrument connection and mirrors the physical
column's single-operator discipline: at most one recipe run at a time. Runs
start asynchronously in a daemon worker thread; while a run is active, a bus
subscription captures every event into that run's record for polling clients.
A failed recipe never turns into an HTTP error — it surfaces as run state
"failed" with the error string, and status polls keep returning 200.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, png
from .compute import create_manager
from .compute.manager import ComputeManager
from .config import SampleSpec, SiteConfig, create_microscope, load_config
from .errors import AutoAcemError, ComputeError
from .events import Event, EventBus
from .instrument.types import utc_now
from .observation import ObservationLog
from .recipes import RECIPES
from .recipes.engine import Engine, Recipe, RecipeResult

#: "stopped" is a fourth terminal state, not a flavour of failure: the
#: operator asked, the column was restored, and whatever the plan earned and
#: already archived is kept (see Engine._finish_stopped).
RunState = Literal["running", "succeeded", "failed", "stopped"]

# Bounded buffers: a long atlas run can emit tens of thousands of events, and a
# long session can start hundreds of runs — nothing here may grow without
# limit. The JSONL audit log on disk keeps the full history; RAM keeps a window.
EVENT_WINDOW = 2000
RUN_RETENTION = 50
THUMBNAIL_MAX_PX = 512

_WEBUI_INDEX = Path(__file__).resolve().parent / "webui" / "index.html"
_PLACEHOLDER_HTML = (
    "<!doctype html><html><head><meta charset='utf-8'><title>AutoACEM</title></head>"
    "<body><p>AutoACEM UI not built yet</p></body></html>"
)


class RunConflictError(AutoAcemError):
    """A run is already active; the service admits one run at a time."""

    def __init__(self, active_run_id: str) -> None:
        super().__init__(f"a run is already active: {active_run_id}")
        self.active_run_id = active_run_id


class EventWindow:
    """A bounded, sequence-numbered view of a run's event stream.

    ``append`` is called by the single engine worker thread; readers take
    snapshots. Old events beyond the cap fall out of RAM but keep their
    sequence numbers, so cursors stay meaningful (the JSONL sink has the
    full history on disk).
    """

    def __init__(self, cap: int = EVENT_WINDOW) -> None:
        self._events: deque[Event] = deque(maxlen=cap)
        self._total = 0
        self._lock = threading.Lock()

    def append(self, event: Event) -> None:
        with self._lock:
            self._events.append(event)
            self._total += 1

    def since(self, cursor: int) -> tuple[list[Event], int]:
        """Events at sequence >= cursor still in the window, and the next cursor."""
        with self._lock:
            total = self._total
            window = list(self._events)
        window_start = total - len(window)
        start = max(cursor, window_start, 0)
        return window[start - window_start :], total

    @property
    def total(self) -> int:
        with self._lock:
            return self._total


@dataclass
class RunRecord:
    """Mutable record of one recipe run, owned by the RunManager."""

    run_id: str
    recipe: str
    state: RunState
    started_at: datetime
    finished_at: datetime | None = None
    result: RecipeResult | None = None
    error: str | None = None
    events: EventWindow = field(default_factory=EventWindow)
    #: Set to ask the run to stop. Cooperative: the plan driver delivers it
    #: between steps, never mid-acquisition, so the worst-case latency is one
    #: frame and the column is always left in a defined state.
    stop: threading.Event = field(default_factory=threading.Event)
    #: Last progress payload from the plan driver: scalars only, no arrays.
    progress: dict[str, Any] | None = None


class RunManager:
    """Single-owner run scheduler: at most one recipe run at any moment."""

    def __init__(
        self,
        engine: Engine,
        events: EventBus,
        recipes: dict[str, type[Recipe]],
    ) -> None:
        self._engine = engine
        self._events = events
        self._recipes = recipes
        self._records: dict[str, RunRecord] = {}
        self._active_id: str | None = None
        self._lock = threading.Lock()

    @property
    def active_run_id(self) -> str | None:
        """The run that owns the instrument right now, or None. The single-owner
        rule (DESIGN §4.0) is what any other writer to the column must ask."""
        with self._lock:
            return self._active_id

    def start(self, recipe_name: str, params: dict[str, Any]) -> str:
        """Start a run in a daemon worker thread and return its run id.

        Raises KeyError for an unknown recipe and RunConflictError when a run
        is already active.
        """
        recipe_cls = self._recipes[recipe_name]  # KeyError propagates to the caller
        with self._lock:
            if self._active_id is not None:
                raise RunConflictError(self._active_id)
            run_id = secrets.token_hex(4)
            while run_id in self._records:  # vanishing odds, but stay correct
                run_id = secrets.token_hex(4)
            record = RunRecord(
                run_id=run_id, recipe=recipe_name, state="running", started_at=utc_now()
            )
            self._records[run_id] = record
            self._active_id = run_id
            while len(self._records) > RUN_RETENTION:
                oldest = next(iter(self._records))
                if oldest == self._active_id:
                    break
                del self._records[oldest]
        worker = threading.Thread(
            target=self._execute,
            args=(record, recipe_cls, params),
            name=f"autoacem-run-{run_id}",
            daemon=True,
        )
        worker.start()
        return run_id

    def get(self, run_id: str) -> RunRecord | None:
        with self._lock:
            return self._records.get(run_id)

    def request_stop(self, run_id: str) -> bool:
        """Ask a running run to stop. Returns False if it is already over.

        Idempotent, and never blocks: the worker notices at its next step
        boundary. A stop is not a cancel — the plan finishes the acquisition
        in flight, archives what it has, and the engine restores the column.
        """
        record = self.get(run_id)
        if record is None or record.state != "running":
            return False
        record.stop.set()
        return True

    def list_runs(self) -> list[RunRecord]:
        """All run records, newest first."""
        with self._lock:
            return list(reversed(self._records.values()))

    def _execute(
        self, record: RunRecord, recipe_cls: type[Recipe], params: dict[str, Any]
    ) -> None:
        unsubscribe = self._events.subscribe(record.events.append)

        def note_progress(payload: dict[str, Any]) -> None:
            record.progress = payload

        try:
            result = self._engine.run(
                recipe_cls(), params, stop=record.stop, progress=note_progress
            )
        except Exception as exc:  # noqa: BLE001 — failures surface as run state, never HTTP errors
            record.error = str(exc)
            record.finished_at = utc_now()
            record.state = "failed"  # written last: a terminal state implies the rest is set
        else:
            record.result = result
            record.finished_at = utc_now()
            # Written last: a terminal state implies the rest is set.
            record.state = "stopped" if result.stopped else "succeeded"
        finally:
            unsubscribe()
            with self._lock:
                if self._active_id == record.run_id:
                    self._active_id = None


class _RunRequest(BaseModel):
    recipe: str
    params: dict[str, Any] = Field(default_factory=dict)


def _run_summary(record: RunRecord) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "recipe": record.recipe,
        "state": record.state,
        "started_at": record.started_at.isoformat(),
        "finished_at": (
            record.finished_at.isoformat() if record.finished_at is not None else None
        ),
        "stop_requested": record.stop.is_set(),
        "progress": record.progress,
    }


def _recipe_title(recipe_cls: type[Recipe]) -> str:
    # The `title` ClassVar is the single source; it is what the Qt console and
    # this page must agree on. The docstring alone can differ from it.
    if getattr(recipe_cls, "title", ""):
        return recipe_cls.title
    # Own docstring only (never the inherited Recipe base docstring), first line.
    doc = recipe_cls.__dict__.get("__doc__")
    if doc:
        first_line = doc.strip().splitlines()[0].strip()
        if first_line:
            return first_line
    return recipe_cls.name


class _ComputeTaskRequest(BaseModel):
    """``POST /api/compute/tasks``: a kind by name and its parameters, never a command line."""

    kind: str
    params: dict[str, Any] = {}


class _LeaseRequest(BaseModel):
    """``POST /api/compute/lease``: which GPU type and for how long; both default to the site's."""

    gpu_type: str | None = None
    hours: float | None = None


class ProbeCurrentBody(BaseModel):
    """``POST /api/twin/probe-current``: the declared beam current, in amperes."""

    probe_current_a: float = Field(gt=0.0)



def create_app(
    config: SiteConfig,
    *,
    recipes: dict[str, type[Recipe]] | None = None,
    session_path: str | Path | None = None,
) -> FastAPI:
    """Build the AutoACEM FastAPI application for one site config.

    ``recipes`` defaults to the package registry; tests may inject their own.
    ``session_path`` names the work session (a ``.acem`` file or its folder)
    every run lands in; ``None`` is the scratch session on the data root.
    """
    from .session import Session

    registry: dict[str, type[Recipe]] = dict(RECIPES if recipes is None else recipes)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        events = EventBus()
        session = (
            Session.scratch(config.data.root, events=events)
            if session_path is None
            else Session.open(session_path, events=events, central_root=config.data.root)
        )
        try:
            observations = ObservationLog(config.data.root)
            microscope = create_microscope(config)
            try:
                app.state.events = events
                app.state.session = session
                app.state.datastore = session.datastore
                app.state.observations = observations
                app.state.microscope = microscope
                app.state.runs = RunManager(
                    Engine(
                        microscope,
                        session.datastore,
                        events,
                        observation_log=observations,
                        survey_contract=config.survey,
                        session=session.observation_ref(),
                    ),
                    events,
                    registry,
                )
                # The compute plane beside the instrument plane:
                # its own manager, its own ledger, never the run lock. A site
                # without a ``compute:`` block has none, and the routes say so.
                app.state.compute = None
                app.state.compute_error = None
                if config.compute is not None:
                    try:
                        app.state.compute = create_manager(config.compute, session, events)
                        app.state.compute.start()
                    except AutoAcemError as exc:
                        app.state.compute_error = str(exc)
                try:
                    yield
                finally:
                    if app.state.compute is not None:
                        app.state.compute.close()
            finally:
                microscope.close()
        finally:
            session.close()

    app = FastAPI(title="AutoACEM", version=__version__, lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        info = request.app.state.microscope.describe()
        return {
            "status": "ok",
            "version": __version__,
            "site": config.name,
            "backend": config.backend.kind,
            "session": request.app.state.session.describe(),
            "instrument": {
                "vendor": info.vendor,
                "model": info.model,
                "backend": info.backend,
            },
        }

    @app.get("/api/recipes")
    def list_recipes() -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "optical_mode": recipe_cls.optical_mode.value,
                "title": _recipe_title(recipe_cls),
                "summary": getattr(recipe_cls, "summary", ""),
                "category": getattr(recipe_cls, "category", "acquire"),
                "schema": recipe_cls.Params.model_json_schema(),
            }
            for name, recipe_cls in registry.items()
        ]

    @app.post("/api/runs", status_code=202)
    def start_run(body: _RunRequest, request: Request) -> JSONResponse:
        runs: RunManager = request.app.state.runs
        try:
            run_id = runs.start(body.recipe, body.params)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"unknown recipe: {body.recipe!r}"},
            )
        except RunConflictError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "run_id": exc.active_run_id},
            )
        return JSONResponse(status_code=202, content={"run_id": run_id})

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str, request: Request) -> dict[str, Any]:
        runs: RunManager = request.app.state.runs
        record = runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown run: {run_id!r}")
        return {"run_id": run_id, "stopping": runs.request_stop(run_id)}

    @app.get("/api/runs")
    def list_runs(request: Request) -> list[dict[str, Any]]:
        return [_run_summary(record) for record in request.app.state.runs.list_runs()]

    def _record_or_404(request: Request, run_id: str) -> RunRecord:
        record = request.app.state.runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown run: {run_id!r}")
        return record

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, request: Request) -> dict[str, Any]:
        record = _record_or_404(request, run_id)
        payload = _run_summary(record)
        payload["result"] = (
            record.result.model_dump(mode="json") if record.result is not None else None
        )
        payload["error"] = record.error
        payload["events_count"] = record.events.total
        return payload

    @app.get("/api/runs/{run_id}/events")
    def get_run_events(run_id: str, request: Request, after: int = 0) -> dict[str, Any]:
        record = _record_or_404(request, run_id)
        events, next_cursor = record.events.since(max(0, after))
        return {
            "events": [event.model_dump(mode="json") for event in events],
            "next": next_cursor,
        }

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run(run_id: str, request: Request) -> StreamingResponse:
        """Server-sent events: pushes run events live, then a final state message.

        One long-lived response replaces hundreds of poll round trips per run.
        """
        record = _record_or_404(request, run_id)

        async def generate() -> AsyncIterator[str]:
            cursor = 0
            while True:
                events, cursor = record.events.since(cursor)
                for event in events:
                    yield f"data: {json.dumps(event.model_dump(mode='json'))}\n\n"
                if record.state != "running":
                    payload = _run_summary(record)
                    payload["result"] = (
                        record.result.model_dump(mode="json") if record.result else None
                    )
                    payload["error"] = record.error
                    yield f"event: state\ndata: {json.dumps(payload)}\n\n"
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.1)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # -- the compute plane ---------------------------------------------------

    def _compute_or_409(request: Request) -> ComputeManager:
        manager = request.app.state.compute
        if manager is None:
            detail = request.app.state.compute_error or "no compute plane is configured at this site"
            raise HTTPException(status_code=409, detail=detail)
        return manager

    @app.get("/api/compute")
    def compute_state(request: Request) -> dict[str, Any]:
        manager = request.app.state.compute
        if manager is None:
            return {
                "configured": False,
                "error": request.app.state.compute_error,
                "lease": None,
                "tasks": [],
                "kinds": [],
            }
        return manager.describe()

    @app.get("/api/compute/lease")
    def compute_lease(request: Request) -> dict[str, Any]:
        return _compute_or_409(request).lease().summary()

    @app.get("/api/compute/lease/estimates")
    def compute_lease_estimates(request: Request, hours: float | None = None) -> dict[str, Any]:
        manager = _compute_or_409(request)
        estimates = manager.estimate_starts(hours)
        return {
            "hours": manager.config.default_lease_hours if hours is None else hours,
            "estimates": {k: (None if v is None else v.isoformat()) for k, v in estimates.items()},
        }

    @app.post("/api/compute/lease", status_code=202)
    def request_compute_lease(body: _LeaseRequest, request: Request) -> dict[str, Any]:
        try:
            return _compute_or_409(request).request_lease(gpu_type=body.gpu_type, hours=body.hours).summary()
        except ComputeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.delete("/api/compute/lease")
    def release_compute_lease(request: Request) -> dict[str, Any]:
        return _compute_or_409(request).release_lease().summary()

    @app.post("/api/compute/tasks", status_code=202)
    def submit_compute_task(body: _ComputeTaskRequest, request: Request) -> dict[str, Any]:
        manager = _compute_or_409(request)
        try:
            record = manager.submit(body.kind, body.params)
        except ComputeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return record.summary()

    @app.get("/api/compute/tasks/{task_id}")
    def get_compute_task(task_id: str, request: Request) -> dict[str, Any]:
        record = _compute_or_409(request).task(task_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown compute task: {task_id!r}")
        return record.summary()

    @app.get("/api/compute/tasks/{task_id}/log")
    def get_compute_task_log(task_id: str, request: Request, offset: int = 0) -> dict[str, Any]:
        manager = _compute_or_409(request)
        if manager.task(task_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown compute task: {task_id!r}")
        data, next_offset = manager.log_tail(task_id, offset=max(0, offset))
        return {"task_id": task_id, "log": data.decode("utf-8", "replace"), "next": next_offset}

    @app.post("/api/compute/tasks/{task_id}/cancel")
    def cancel_compute_task(task_id: str, request: Request) -> dict[str, Any]:
        try:
            return _compute_or_409(request).cancel(task_id).summary()
        except ComputeError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None

    @app.get("/api/twin/truth/sample")
    def get_twin_sample(request: Request) -> dict[str, Any]:
        """The whole spec of the sample on the twin's stage: its kind, seed, thickness, twist and
        mount. Truth (DESIGN §3.42): a scorer's and the console's read, which an operator's
        seat does not pass on. Every route under ``/api/twin/truth/`` is of this kind."""
        microscope = request.app.state.microscope
        current = getattr(microscope, "current_sample", None)
        if current is None:
            raise HTTPException(status_code=404, detail="this backend has no sample to report")
        try:
            spec = current()
        except AutoAcemError as exc:  # a hybrid whose vendor session is gone
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"sample": spec.model_dump(mode="json")}

    @app.post("/api/twin/sample")
    def load_twin_sample(body: SampleSpec, request: Request) -> JSONResponse:
        """Put a different sample on the twin's stage (a twin/hybrid-only door).

        Refused while a run owns the instrument: the single-owner rule
        (DESIGN §4.0) lives here, where the run scheduler is, not in the
        adapter — a plan mid-atlas must not have the world swapped under it.
        """
        microscope = request.app.state.microscope
        runs: RunManager = request.app.state.runs
        active = runs.active_run_id
        if active is not None:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": f"a run is active: {active}; the sample stays",
                    "run_id": active,
                },
            )
        load = getattr(microscope, "load_sample", None)
        if load is None:
            raise HTTPException(status_code=400, detail="this backend has no sample to load")
        try:
            load(body)
        except AutoAcemError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # What is on the stage, asked of the backend rather than echoed from
        # the request: the spec that came back is the one the twin normalised
        # and built, and it is what the operator's next frame is rendered from.
        # If the backend cannot answer, the request body stands in: the load
        # already happened, and a 500 here would read as "nothing happened"
        # about a world that has already changed.
        current = getattr(microscope, "current_sample", None)
        loaded = body
        if current is not None:
            try:
                loaded = current()
            except AutoAcemError:
                loaded = body
        payload: dict[str, Any] = {"sample": loaded.model_dump(mode="json")}
        # The load is the operation; writing it into the door is bookkeeping.
        # A session folder on a share that went offline must not turn a swap
        # the instrument has already taken into a 500 the client reads as
        # "nothing happened" — the failure rides along as a warning instead.
        try:
            request.app.state.session.record_twin_sample(body)
        except AutoAcemError as exc:
            payload["warning"] = f"the sample is loaded, but the session did not record it: {exc}"
        return JSONResponse(status_code=200, content=payload)

    @app.get("/api/twin/probe-current")
    def get_twin_probe_current(request: Request) -> dict[str, Any]:
        microscope = request.app.state.microscope
        read = getattr(microscope, "current_probe_current", None)
        if read is None:
            raise HTTPException(status_code=404, detail="this backend has no probe current to report")
        try:
            amps = read()
        except AutoAcemError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"probe_current_a": float(amps)}

    @app.post("/api/twin/probe-current")
    def set_twin_probe_current(body: ProbeCurrentBody, request: Request) -> JSONResponse:
        """Declare the twin's probe current (a twin/hybrid-only door).

        Refused while a run owns the instrument, like a sample load: the
        adapter itself does not refuse (``set_noise``'s reason), but a run's
        dose record assumes the current it was told, so the single-owner rule
        holds the door here.
        """
        microscope = request.app.state.microscope
        runs: RunManager = request.app.state.runs
        active = runs.active_run_id
        if active is not None:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": f"a run is active: {active}; the probe current stays",
                    "run_id": active,
                },
            )
        setter = getattr(microscope, "set_probe_current", None)
        if setter is None:
            raise HTTPException(status_code=400, detail="this backend has no probe current to set")
        try:
            setter(body.probe_current_a)
        except AutoAcemError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        read = getattr(microscope, "current_probe_current", None)
        amps = body.probe_current_a if read is None else float(read())
        return JSONResponse(status_code=200, content={"probe_current_a": amps})

    @app.get("/api/data")
    def list_data(request: Request) -> dict[str, Any]:
        return {"keys": request.app.state.datastore.list_keys()}

    @app.get("/api/observations")
    def list_observations(request: Request, limit: int = 50) -> dict[str, Any]:
        # Served from the log's bounded RAM tail — no disk read per request.
        log: ObservationLog = request.app.state.observations
        limit = max(1, min(int(limit), 256))
        return {
            "total": log.total,
            "recent": [r.model_dump(mode="json") for r in log.recent(limit)],
        }

    def _frames_or_404(request: Request, key: str) -> list:
        try:
            return request.app.state.datastore.get_frames(key)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown data key: {key!r}") from None

    @app.get("/api/data/{key}")
    def get_data(key: str, request: Request) -> dict[str, Any]:
        frames = _frames_or_404(request, key)
        metadata = frames[0].metadata.model_dump(mode="json") if frames else None
        return {"key": key, "frames": len(frames), "metadata": metadata}

    @app.get("/api/data/{key}/frames/{index}.png")
    def get_frame_png(key: str, index: int, request: Request, size: int | None = None) -> Response:
        # Acquired frames are immutable: a key is minted once and never rewritten,
        # so aggressive HTTP caching is safe and saves an HDF5 read + PNG encode
        # on every gallery refresh.
        etag = f'"{key}/{index}/{size or 0}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304)
        frames = _frames_or_404(request, key)
        if not 0 <= index < len(frames):
            raise HTTPException(status_code=404, detail=f"data key {key!r} has no frame {index}")
        data = frames[index].data
        if size is not None and size > 0:
            target = min(size, THUMBNAIL_MAX_PX)
            step = max(1, -(-max(data.shape) // target))  # ceil division
            data = data[::step, ::step]
        return Response(
            content=png.to_png_gray8(data),
            media_type="image/png",
            headers={
                "ETag": etag,
                "Cache-Control": "public, max-age=31536000, immutable",
            },
        )

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        if _WEBUI_INDEX.is_file():
            return FileResponse(_WEBUI_INDEX, media_type="text/html")
        return HTMLResponse(_PLACEHOLDER_HTML)

    return app


def build_app_from_path(config_path: str | Path, session_path: str | Path | None = None) -> FastAPI:
    """Load a site config YAML and build the app. Raises ConfigError / SessionError on failure.

    The session is validated here, before uvicorn starts, so a bad path is a
    one-line error on stderr rather than a failed lifespan.
    """
    from .session import Session

    if session_path is not None:
        Session.peek(session_path)
    return create_app(load_config(config_path), session_path=session_path)


__all__ = [
    "EVENT_WINDOW",
    "RUN_RETENTION",
    "EventWindow",
    "RunConflictError",
    "RunManager",
    "RunRecord",
    "RunState",
    "build_app_from_path",
    "create_app",
]
