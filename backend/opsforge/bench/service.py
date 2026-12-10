"""
Starting and executing a benchmark run. Shared by the CLI and the API,
so both behave exactly the same.

    prepare_run  (sync)  pick tasks, make sure their versions are stored, create the Run row
    execute_run  (async) play every episode, save each one as it finishes, close the Run
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from sqlalchemy.orm import Session, sessionmaker

from opsforge.agents.base import Agent
from opsforge.agents.noop import NoopAgent
from opsforge.agents.ollama_agent import OllamaAgent
from opsforge.agents.oracle import OracleAgent
from opsforge.bench.runner import EpisodeResult, run_benchmark
from opsforge.env.variants import VARIANTS
from opsforge.store import db
from opsforge.store.models import Run
from opsforge.tasks.catalog import gate_passed, store_version
from opsforge.tasks.loader import TASKS_DIR, load_tasks
from opsforge.tasks.spec import TaskSpec


@dataclass
class RunConfig:
    agent: str = "ollama"            # ollama | oracle | noop
    model: str = "qwen2.5:7b"
    task_filter: str = "*"
    n_tasks: int | None = None
    trials: int = 1
    concurrency: int = 1
    timeout_s: float = 900.0
    base_seed: int = 0
    temperature: float = 0.7
    num_ctx: int = 8192
    ollama_url: str = "http://localhost:11434"
    only_approved: bool = False      # benchmark only human-approved tasks
    variants: list[str] = field(default_factory=lambda: ["base"])  # robustness variants

    def __post_init__(self):
        # "base" is always played first: robustness is measured against it.
        unknown = [v for v in self.variants if v not in VARIANTS]
        if unknown:
            raise ValueError(f"Unknown variants {unknown}; choose from {VARIANTS}")
        self.variants = ["base"] + [v for v in VARIANTS[1:] if v in self.variants]

    @property
    def model_name(self) -> str:
        return self.model if self.agent == "ollama" else self.agent


@dataclass
class PreparedRun:
    run_id: int
    specs: list[TaskSpec]
    version_ids: dict[str, int]
    skipped: list[str] = field(default_factory=list)


def select_tasks(specs: list[TaskSpec], n: int | None) -> list[TaskSpec]:
    """Pick n tasks spread evenly over families (round-robin), not just the first n
    files, which would all come from the first one or two families."""
    if n is None or n >= len(specs):
        return specs
    by_family: dict[str, list[TaskSpec]] = defaultdict(list)
    for spec in specs:
        by_family[spec.family].append(spec)
    queues = [by_family[f] for f in sorted(by_family)]
    chosen: list[TaskSpec] = []
    while len(chosen) < n:
        for queue in queues:
            if queue and len(chosen) < n:
                chosen.append(queue.pop(0))
    return chosen


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # not a git repo yet


def prepare_run(session: Session, cfg: RunConfig, tasks_dir: Path = TASKS_DIR) -> PreparedRun:
    candidates = load_tasks(tasks_dir, cfg.task_filter)
    runnable, version_ids, skipped = [], {}, []
    for spec in candidates:
        version = store_version(session, spec, author_id="generator")
        if not gate_passed(version):
            skipped.append(f"{spec.id}: fails the validity gate")
        elif cfg.only_approved and version.task.status != "approved":
            skipped.append(f"{spec.id}: not approved (status {version.task.status})")
        else:
            runnable.append(spec)
            version_ids[spec.id] = version.id
    session.commit()

    runnable = select_tasks(runnable, cfg.n_tasks)
    provider = "ollama" if cfg.agent == "ollama" else "builtin"
    model = db.get_or_create_model(session, provider, cfg.model_name)
    config = {**asdict(cfg), "tasks": [s.id for s in runnable]}
    run = db.create_run(session, model, config, git_sha())
    return PreparedRun(run.id, runnable, {s.id: version_ids[s.id] for s in runnable}, skipped)


def make_agent(cfg: RunConfig, spec: TaskSpec, seed: int) -> Agent:
    if cfg.agent == "oracle":
        return OracleAgent(spec)
    if cfg.agent == "noop":
        return NoopAgent()
    return OllamaAgent(cfg.model, base_url=cfg.ollama_url, temperature=cfg.temperature,
                       seed=seed, num_ctx=cfg.num_ctx)


async def execute_run(Session: sessionmaker, prepared: PreparedRun, cfg: RunConfig,
                      on_episode: Callable[[TaskSpec, EpisodeResult], None] | None = None) -> str:
    """Play the whole run. Returns the final status. Each episode is saved as it finishes."""
    session = Session()

    def on_done(spec: TaskSpec, result: EpisodeResult) -> None:
        db.save_episode(session, prepared.run_id, prepared.version_ids[spec.id], result)
        if on_episode is not None:
            on_episode(spec, result)

    run = session.get(Run, prepared.run_id)
    status = "finished"
    try:
        await run_benchmark(prepared.specs, lambda spec, trial, seed: make_agent(cfg, spec, seed),
                            trials=cfg.trials, concurrency=cfg.concurrency,
                            timeout_s=cfg.timeout_s, base_seed=cfg.base_seed,
                            variants=tuple(cfg.variants), on_done=on_done)
    except BaseException:  # Ctrl+C, cancellation, or a bug: keep what finished, mark the run
        status = "interrupted"
        raise
    finally:
        db.finish_run(session, run, status)
        session.close()
    return status
