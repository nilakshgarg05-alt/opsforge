"""
Connecting to the platform DB, and the few read/write helpers the runner needs.

The URL comes from OPSFORGE_DB_URL; default is a SQLite file next to backend/.
Switching to Postgres later = setting that variable, no code change.
"""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from opsforge.store.models import Base, Episode, Model, Run, Step, Task, TaskVersion, utcnow
from opsforge.tasks.spec import TaskError, TaskSpec

DEFAULT_URL = f"sqlite:///{Path(__file__).resolve().parents[2] / 'opsforge.db'}"


def make_sessionmaker(url: str | None = None) -> sessionmaker[Session]:
    """Create the engine, create missing tables, return a session factory."""
    url = url or os.environ.get("OPSFORGE_DB_URL", DEFAULT_URL)
    kwargs = {}
    if url.startswith("sqlite"):
        # FastAPI handles requests on several threads; let them share the SQLite file.
        kwargs["connect_args"] = {"check_same_thread": False}
        if url == "sqlite://":  # in-memory (tests): every session must see the same DB
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)
    Base.metadata.create_all(engine)
    add_missing_columns(engine)
    return sessionmaker(engine, expire_on_commit=False)


def add_missing_columns(engine) -> None:
    """
    A tiny hand-written migration. create_all() makes missing TABLES but never
    adds a column to a table that already exists, so a DB created before Phase 7
    lacks episodes.variant. Old episodes were all played on the base task.
    (With more schema changes than this, Alembic would be the right tool.)
    """
    columns = {c["name"] for c in inspect(engine).get_columns("episodes")}
    if "variant" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE episodes ADD COLUMN variant VARCHAR(20) "
                              "NOT NULL DEFAULT 'base'"))


# ---------- tasks ----------

def sync_task_version(session: Session, spec: TaskSpec, *, oracle_passed: bool,
                      noop_failed: bool, mutation_score: float) -> TaskVersion:
    """
    Make sure this task version exists in the DB and return it.
    Versions are immutable: if a file changed but kept the same version number,
    refuse, because past episodes point at the old content.
    """
    task = session.scalar(select(Task).where(Task.slug == spec.id))
    if task is None:
        task = Task(slug=spec.id)
        session.add(task)
        session.flush()  # assigns task.id

    spec_json = spec.model_dump(mode="json")
    version = session.scalar(select(TaskVersion).where(
        TaskVersion.task_id == task.id, TaskVersion.version == spec.version))
    if version is None:
        version = TaskVersion(task_id=task.id, version=spec.version, spec_json=spec_json,
                              world_seed=spec.world_seed, oracle_passed=oracle_passed,
                              noop_failed=noop_failed, mutation_score=mutation_score)
        session.add(version)
    elif version.spec_json != spec_json:
        raise TaskError(f"{spec.id} v{spec.version} changed since it was stored. "
                        f"Increase its version number instead of editing it in place.")
    session.flush()
    return version


# ---------- runs and episodes ----------

def get_or_create_model(session: Session, provider: str, name: str) -> Model:
    model = session.scalar(select(Model).where(Model.provider == provider, Model.name == name))
    if model is None:
        model = Model(provider=provider, name=name)
        session.add(model)
        session.flush()
    return model


def create_run(session: Session, model: Model, config: dict, git_sha: str | None) -> Run:
    run = Run(model_id=model.id, config_json=config, git_sha=git_sha)
    session.add(run)
    session.commit()
    return run


def save_episode(session: Session, run_id: int, task_version_id: int, result) -> Episode:
    """Store one finished episode and all its steps (`result` is a runner.EpisodeResult)."""
    episode = Episode(
        run_id=run_id, task_version_id=task_version_id, trial_idx=result.trial_idx,
        seed=result.seed, success=result.success, reward=result.reward,
        steps=len(result.trajectory), latency_ms=result.latency_ms,
        termination_reason=result.termination_reason, failure_tag=result.failure_tag,
        checks_json=result.checks, error=result.error, variant=result.variant)
    session.add(episode)
    session.flush()
    for s in result.trajectory:
        session.add(Step(
            episode_id=episode.id, idx=s["idx"],
            action_json={"tool": s["tool"], "args": s["args"]},
            observation_json=s["observation"], valid=s["valid"],
            llm_latency_ms=s.get("llm_latency_ms"), tool_latency_ms=s["tool_latency_ms"],
            prompt_tokens=s.get("prompt_tokens"), completion_tokens=s.get("completion_tokens"),
            generation_ms=s.get("generation_ms")))
    session.commit()  # commit per episode: a crash mid-run keeps finished episodes
    return episode


def finish_run(session: Session, run: Run, status: str = "finished") -> None:
    run.status = status
    run.finished_at = utcnow()
    session.commit()


def run_records(session: Session, run_id: int) -> list[dict]:
    """Episodes of a run as plain dicts (with their steps), ready for metrics."""
    episodes = session.scalars(select(Episode).where(Episode.run_id == run_id)
                               .order_by(Episode.id)).all()
    return [{
        "task_id": e.task_version.task.slug,
        "family": e.task_version.spec_json["family"],
        "trial_idx": e.trial_idx, "variant": e.variant, "success": e.success,
        "steps": e.steps,
        "latency_ms": e.latency_ms, "termination_reason": e.termination_reason,
        "failure_tag": e.failure_tag, "checks": e.checks_json, "error": e.error,
        "step_rows": [{"valid": s.valid, "llm_latency_ms": s.llm_latency_ms,
                       "tool_latency_ms": s.tool_latency_ms,
                       "completion_tokens": s.completion_tokens,
                       "generation_ms": s.generation_ms} for s in e.step_rows],
    } for e in episodes]


def analysis_records(session: Session) -> list[dict]:
    """Every scored episode of every LLM run, labelled with its model, for the
    task-difficulty analysis. Built-in agents (oracle, no-op) are left out."""
    rows = session.execute(
        select(Episode, Model.name)
        .join(Run, Episode.run_id == Run.id).join(Model, Run.model_id == Model.id)
        .where(Model.provider == "ollama").order_by(Episode.id)).all()
    return [{"model": model, "task_id": e.task_version.task.slug,
             "family": e.task_version.spec_json["family"], "success": e.success,
             "error": e.error, "variant": e.variant} for e, model in rows]
