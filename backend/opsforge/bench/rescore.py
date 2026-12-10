"""
Re-score a stored run with the current task versions, without calling the model again.

When a verifier weakness is found and the tasks get a new version, old results
are not edited in place: run N stays the record of what the old version said.
Instead we create a NEW run with the same model whose episodes are the old
episodes' exact actions, replayed in the environment and judged by the current
task versions.

This works because the environment is deterministic: replaying the stored
actions rebuilds exactly the same final database. We check that on every step
(the replayed observation must equal the stored one) and refuse to re-score if
anything differs, because then the new verdict would judge a different episode.

Timing and token numbers are copied from the original episodes: the model was
not run again, so they describe the original run.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from sqlalchemy.orm import Session

from opsforge.bench.runner import EpisodeResult, refine_tag
from opsforge.bench.service import git_sha
from opsforge.env.core import OpsforgeEnv
from opsforge.store import db
from opsforge.store.models import Episode, Run
from opsforge.tasks.catalog import store_version
from opsforge.tasks.loader import TASKS_DIR, load_tasks
from opsforge.tasks.verifier import verify


class ReplayMismatch(RuntimeError):
    """A stored episode no longer replays identically (the world or tools changed)."""


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def replay(episode: Episode, spec) -> EpisodeResult:
    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    env.reset(spec.ticket_id, episode.variant)
    for step in episode.step_rows:
        if env.done:
            raise ReplayMismatch(f"episode {episode.id}: replay ended before step {step.idx}")
        result = env.step(step.action_json["tool"], step.action_json["args"])
        if not same(result.observation, step.observation_json):
            raise ReplayMismatch(f"episode {episode.id} step {step.idx}: observation differs")
        # keep the original measurements (LLM latency, tokens) on the replayed step
        env.trajectory[-1].update({
            "llm_latency_ms": step.llm_latency_ms, "prompt_tokens": step.prompt_tokens,
            "completion_tokens": step.completion_tokens, "generation_ms": step.generation_ms,
            "tool_latency_ms": step.tool_latency_ms})
    if not env.done:
        env.stop(episode.termination_reason)  # e.g. timeout or agent_stopped
    if env.termination_reason != episode.termination_reason:
        raise ReplayMismatch(f"episode {episode.id}: ended by {env.termination_reason}, "
                             f"stored {episode.termination_reason}")

    verdict = verify(spec, env.initial_conn, env.conn, env.trajectory, env.termination_reason)
    return EpisodeResult(
        task_id=spec.id, trial_idx=episode.trial_idx, seed=episode.seed,
        success=verdict.passed, reward=verdict.reward,
        failure_tag=refine_tag(verdict.failure_tag, env),
        termination_reason=env.termination_reason, latency_ms=episode.latency_ms,
        trajectory=env.trajectory, checks=[asdict(c) for c in verdict.checks],
        variant=episode.variant)


def rescore_run(session: Session, run_id: int, tasks_dir: Path = TASKS_DIR) -> tuple[int, list[dict]]:
    """Returns (new run id, list of episodes whose verdict changed)."""
    old = session.get(Run, run_id)
    if old is None:
        raise ValueError(f"No run {run_id}")
    current = {spec.id: spec for spec in load_tasks(tasks_dir)}

    # Replay everything first: if one episode mismatches, nothing is written.
    plan = []
    for episode in old.episodes:
        slug = episode.task_version.task.slug
        if slug not in current:
            raise ValueError(f"Task {slug} has no task file any more")
        spec = current[slug]
        if episode.error:  # infrastructure error: nothing to judge, carry it over as it was
            result = EpisodeResult(spec.id, episode.trial_idx, episode.seed, False, 0.0, None,
                                   episode.termination_reason, episode.latency_ms, [], [],
                                   episode.error, episode.variant)
        else:
            result = replay(episode, spec)
        plan.append((episode, spec, result))

    versions = {spec.id: store_version(session, spec, author_id="generator").id
                for _, spec, _ in plan}
    config = {**old.config_json, "rescored_from": run_id,
              "task_versions": {slug: current[slug].version for slug in versions}}
    new = db.create_run(session, old.model, config, git_sha())
    changed = []
    for episode, spec, result in plan:
        db.save_episode(session, new.id, versions[spec.id], result)
        if result.success != episode.success or result.failure_tag != episode.failure_tag:
            changed.append({"episode": episode.id, "task_id": spec.id,
                            "trial_idx": episode.trial_idx, "variant": episode.variant,
                            "before": "PASS" if episode.success else f"FAIL {episode.failure_tag}",
                            "after": "PASS" if result.success else f"FAIL {result.failure_tag}"})
    db.finish_run(session, new, "finished")
    return new.id, changed
