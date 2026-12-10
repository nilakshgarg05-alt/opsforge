"""
Benchmark runs.

    GET  /runs                       list (leaderboard data)
    POST /runs                       start a run in the background -> 202 + run_id
    GET  /runs/compare?a=1&b=2       paired comparison over shared tasks
    GET  /runs/{id}                  status, config, episode list
    GET  /runs/{id}/metrics          all metrics
    GET  /runs/{id}/export           episodes as JSONL (trajectories or preference pairs)
    POST /runs/{id}/cancel           stop the active run

Only one run at a time: with one local Ollama, two runs would just share the
same CPU/GPU and both get slower.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from opsforge.agents.ollama_agent import OllamaUnavailable, check_ollama
from opsforge.api.deps import get_db, not_found
from opsforge.bench.export import KINDS, export_jsonl
from opsforge.bench.metrics import compute_metrics
from opsforge.bench.service import RunConfig, execute_run, prepare_run
from opsforge.bench.compare import compare_runs
from opsforge.store import db as store
from opsforge.store.models import Run

router = APIRouter(prefix="/runs", tags=["runs"])


class RunCreate(BaseModel):
    agent: str = Field("ollama", pattern="^(ollama|oracle|noop)$")
    model: str = "qwen2.5:7b"
    task_filter: str = "*"
    n_tasks: int | None = Field(None, ge=1)
    trials: int = Field(1, ge=1, le=20)
    concurrency: int = Field(1, ge=1, le=8)
    timeout_s: float = Field(900, gt=0)
    temperature: float = Field(0.7, ge=0, le=2)
    only_approved: bool = False
    variants: list[str] = ["base"]


def run_summary(run: Run) -> dict:
    scored = [e for e in run.episodes if not e.error]
    return {"id": run.id, "model": run.model.name, "provider": run.model.provider,
            "rescored_from": run.config_json.get("rescored_from"),
            "status": run.status, "started_at": run.started_at, "finished_at": run.finished_at,
            "episodes": len(run.episodes),
            "success_rate": sum(e.success for e in scored) / len(scored) if scored else None}


def get_run(db: Session, run_id: int) -> Run:
    run = db.get(Run, run_id)
    if run is None:
        raise not_found(f"Run {run_id}")
    return run


@router.get("")
def list_runs(db: Session = Depends(get_db)) -> list[dict]:
    return [run_summary(r) for r in db.scalars(select(Run).order_by(Run.id.desc()))]


@router.post("", status_code=202)
async def start_run(body: RunCreate, request: Request) -> dict:
    state = request.app.state
    if state.active_run is not None and not state.active_run[1].done():
        raise HTTPException(409, f"Run {state.active_run[0]} is still running")
    try:
        cfg = RunConfig(**body.model_dump())
    except ValueError as exc:  # unknown variant name
        raise HTTPException(422, str(exc))
    if cfg.agent == "ollama":
        try:
            await check_ollama(cfg.model, cfg.ollama_url)
        except OllamaUnavailable as exc:
            raise HTTPException(503, str(exc))

    session = state.Session()
    try:
        # prepare_run may validate new task versions (CPU work): keep it off the event loop
        prepared = await run_in_threadpool(prepare_run, session, cfg, state.tasks_dir)
    finally:
        session.close()
    if not prepared.specs:
        raise HTTPException(422, {"message": "No runnable tasks", "skipped": prepared.skipped})

    job = asyncio.create_task(execute_run(state.Session, prepared, cfg))
    job.add_done_callback(lambda t: t.cancelled() or t.exception())  # don't leave errors unread
    state.active_run = (prepared.run_id, job)
    return {"run_id": prepared.run_id, "tasks": [s.id for s in prepared.specs],
            "episodes": len(prepared.specs) * cfg.trials * len(cfg.variants), "skipped": prepared.skipped}


@router.get("/compare")
def compare(a: int, b: int, db: Session = Depends(get_db)) -> dict:
    """Paired comparison: per task, success rate of A minus success rate of B.
    Pairing by task removes "this task is just hard" from the comparison."""
    get_run(db, a), get_run(db, b)
    return {"a": a, "b": b, **compare_runs(store.run_records(db, a), store.run_records(db, b))}


@router.get("/{run_id}")
def run_detail(run_id: int, db: Session = Depends(get_db)) -> dict:
    run = get_run(db, run_id)
    return {**run_summary(run), "config": run.config_json, "git_sha": run.git_sha,
            "episode_list": [{"id": e.id, "task_id": e.task_version.task.slug,
                              "trial_idx": e.trial_idx, "variant": e.variant,
                              "success": e.success,
                              "failure_tag": e.failure_tag, "steps": e.steps,
                              "latency_ms": e.latency_ms, "error": e.error}
                             for e in run.episodes]}


@router.get("/{run_id}/metrics")
def run_metrics(run_id: int, db: Session = Depends(get_db)) -> dict:
    get_run(db, run_id)
    return compute_metrics(store.run_records(db, run_id))


@router.get("/{run_id}/export")
def export(run_id: int, kind: str = Query("trajectories", pattern=f"^({'|'.join(KINDS)})$"),
           only_success: bool = False, db: Session = Depends(get_db)) -> PlainTextResponse:
    get_run(db, run_id)
    suffix = "-success" if only_success and kind == "trajectories" else ""
    return PlainTextResponse(
        export_jsonl(db, [run_id], kind, only_success), media_type="application/x-ndjson",
        headers={"Content-Disposition":
                 f'attachment; filename="opsforge-run{run_id}-{kind}{suffix}.jsonl"'})


@router.post("/{run_id}/cancel")
def cancel(run_id: int, request: Request) -> dict:
    active = request.app.state.active_run
    if active is None or active[0] != run_id or active[1].done():
        raise HTTPException(409, f"Run {run_id} is not running")
    active[1].cancel()  # finished episodes stay saved; the run is marked interrupted
    return {"run_id": run_id, "status": "cancelling"}
