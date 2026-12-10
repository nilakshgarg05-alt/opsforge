"""
Platform database tables (SQLAlchemy 2.0 ORM).

This is NOT the world database. The world DB is the simulated company that
agents act on; this DB stores the benchmark itself: which tasks exist, which
runs happened, and every episode and step.

Key design choices:
  * Episodes point at a task VERSION, not a task. Editing a task creates a new
    version, so old results always refer to exactly the task they were run on.
  * One row per step (not one JSON blob per episode), so we can query
    "all invalid calls" or "p95 step latency" with plain SQL.
  * Differences from the original plan: Task has no current_version_id (the
    current version is simply the highest version number, avoiding a circular
    foreign key); Episode stores failure_tag and the verifier's checks; Step
    stores generation_ms so tokens/second uses pure generation time.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Task(Base):
    __tablename__ = "tasks"
    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(200), unique=True)
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft|in_review|approved|retired
    author_id: Mapped[str | None]
    versions: Mapped[list[TaskVersion]] = relationship(back_populates="task",
                                                       order_by="TaskVersion.version")


class TaskVersion(Base):
    __tablename__ = "task_versions"
    __table_args__ = (UniqueConstraint("task_id", "version"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("tasks.id"))
    version: Mapped[int]
    spec_json: Mapped[dict] = mapped_column(JSON)
    world_seed: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    # Results of the validity gate for this exact version:
    oracle_passed: Mapped[bool]
    noop_failed: Mapped[bool]
    mutation_score: Mapped[float]
    task: Mapped[Task] = relationship(back_populates="versions")


class Review(Base):
    __tablename__ = "reviews"
    id: Mapped[int] = mapped_column(primary_key=True)
    task_version_id: Mapped[int] = mapped_column(ForeignKey("task_versions.id"))
    reviewer_id: Mapped[str]
    decision: Mapped[str] = mapped_column(String(20))  # approve|reject
    comment: Mapped[str] = mapped_column(default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Model(Base):
    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("provider", "name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(50))  # ollama | builtin
    name: Mapped[str] = mapped_column(String(200))
    params_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    config_json: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running|finished|failed
    started_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime | None]
    git_sha: Mapped[str | None]
    model: Mapped[Model] = relationship()
    episodes: Mapped[list[Episode]] = relationship(back_populates="run")


class Episode(Base):
    __tablename__ = "episodes"
    __table_args__ = (Index("ix_episodes_run_task", "run_id", "task_version_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"))
    task_version_id: Mapped[int] = mapped_column(ForeignKey("task_versions.id"))
    trial_idx: Mapped[int]
    seed: Mapped[int]
    success: Mapped[bool]
    reward: Mapped[float]
    steps: Mapped[int]
    latency_ms: Mapped[float]
    termination_reason: Mapped[str | None]
    failure_tag: Mapped[str | None]
    checks_json: Mapped[list] = mapped_column(JSON, default=list)
    error: Mapped[str | None]  # infrastructure error (Ollama down...), not an agent mistake
    variant: Mapped[str] = mapped_column(String(20), default="base")  # robustness variant
    run: Mapped[Run] = relationship(back_populates="episodes")
    task_version: Mapped[TaskVersion] = relationship()
    step_rows: Mapped[list[Step]] = relationship(order_by="Step.idx")


class Step(Base):
    __tablename__ = "steps"
    __table_args__ = (Index("ix_steps_episode_idx", "episode_id", "idx"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    episode_id: Mapped[int] = mapped_column(ForeignKey("episodes.id"))
    idx: Mapped[int]
    action_json: Mapped[dict] = mapped_column(JSON)       # {"tool": ..., "args": ...}
    observation_json: Mapped[dict] = mapped_column(JSON)
    valid: Mapped[bool]
    llm_latency_ms: Mapped[float | None]
    tool_latency_ms: Mapped[float]
    prompt_tokens: Mapped[int | None]
    completion_tokens: Mapped[int | None]
    generation_ms: Mapped[float | None]
