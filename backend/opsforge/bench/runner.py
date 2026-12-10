"""
Async benchmark runner.

    for every task, for every trial:   play one episode, verify it, report it

  * asyncio.Semaphore(concurrency) caps how many episodes run at once. With a
    local Ollama on one CPU/GPU, more than 1-2 doesn't help: the model serves
    requests one after another anyway.
  * asyncio.wait_for(..., timeout) stops an episode that takes too long; the
    in-flight HTTP request is cancelled and the episode is tagged "timeout".
  * Agent mistakes are results (reward 0). Infrastructure failures (Ollama
    down, HTTP error) are stored as `error` and excluded from the metrics.

The runner knows nothing about the database: `on_done` is called after each
episode, and the CLI uses it to save and print.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass
from typing import Awaitable, Callable

from opsforge.agents.base import Agent, play_episode_async
from opsforge.env.core import OpsforgeEnv
from opsforge.tasks.spec import TaskSpec
from opsforge.tasks.verifier import verify


@dataclass
class EpisodeResult:
    task_id: str
    trial_idx: int
    seed: int
    success: bool
    reward: float
    failure_tag: str | None
    termination_reason: str | None
    latency_ms: float
    trajectory: list[dict]
    checks: list[dict]
    error: str | None = None
    variant: str = "base"


def refine_tag(tag: str | None, env: OpsforgeEnv) -> str | None:
    """The verifier says 'incomplete'; the trace often says why."""
    if tag != "incomplete":
        return tag  # policy / wrong entity / collateral are more informative: keep them
    if env.termination_reason == "timeout":
        return "timeout"
    steps = env.trajectory
    if steps and sum(not s["valid"] for s in steps) * 2 >= len(steps):
        return "invalid_tool_calls"  # at least half of its calls were rejected
    return tag


async def run_episode(spec: TaskSpec, agent: Agent, trial_idx: int, seed: int,
                      timeout_s: float, variant: str = "base") -> EpisodeResult:
    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    started = time.perf_counter()
    error = None
    try:
        await asyncio.wait_for(play_episode_async(env, agent, spec.ticket_id, variant),
                               timeout_s)
    except TimeoutError:
        env.stop("timeout")
    except Exception as exc:  # infrastructure problem, not an agent mistake
        error = f"{type(exc).__name__}: {exc}"
    finally:
        await agent.close()
    latency_ms = (time.perf_counter() - started) * 1000

    if error is not None or env.conn is None:
        return EpisodeResult(spec.id, trial_idx, seed, False, 0.0, None, "error",
                             latency_ms, getattr(env, "trajectory", []), [],
                             error or "environment never started", variant)

    verdict = verify(spec, env.initial_conn, env.conn, env.trajectory, env.termination_reason)
    return EpisodeResult(
        task_id=spec.id, trial_idx=trial_idx, seed=seed, success=verdict.passed,
        reward=verdict.reward, failure_tag=refine_tag(verdict.failure_tag, env),
        termination_reason=env.termination_reason, latency_ms=latency_ms,
        trajectory=env.trajectory, checks=[asdict(c) for c in verdict.checks], variant=variant)


async def run_benchmark(
    specs: list[TaskSpec],
    make_agent: Callable[[TaskSpec, int, int], Agent],
    *, trials: int, concurrency: int, timeout_s: float, base_seed: int = 0,
    variants: tuple[str, ...] = ("base",),
    on_done: Callable[[TaskSpec, EpisodeResult], Awaitable[None] | None] | None = None,
) -> list[EpisodeResult]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(spec: TaskSpec, variant: str, trial_idx: int) -> EpisodeResult:
        async with semaphore:
            # Same seed for a trial across tasks, variants and re-runs: a variant
            # episode differs from its base episode only by the variant (a paired test).
            seed = base_seed + trial_idx
            result = await run_episode(spec, make_agent(spec, trial_idx, seed),
                                       trial_idx, seed, timeout_s, variant)
            if on_done is not None:
                maybe = on_done(spec, result)
                if asyncio.iscoroutine(maybe):
                    await maybe
            return result

    jobs = [one(spec, variant, trial)
            for spec in specs for variant in variants for trial in range(trials)]
    return await asyncio.gather(*jobs)
