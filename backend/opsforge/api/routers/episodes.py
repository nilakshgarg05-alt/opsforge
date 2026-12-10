"""
Stored episodes (from benchmark runs), for the trace viewer.

We don't store a copy of the final database for every episode. Because the
environment is deterministic, replaying the stored actions on a fresh copy of
the world rebuilds the exact same final state, and from it the DB diff.
`replay_matches` reports whether every replayed observation equals the stored
one: a live check that the reproducibility claim holds.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from opsforge.api.deps import get_db, not_found
from opsforge.env.core import OpsforgeEnv
from opsforge.store.models import Episode
from opsforge.tasks.diff import diff_worlds
from opsforge.tasks.spec import TaskSpec

router = APIRouter(prefix="/episodes", tags=["episodes"])


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@router.get("/{episode_id}")
def get_episode(episode_id: int, db: Session = Depends(get_db)) -> dict:
    episode = db.get(Episode, episode_id)
    if episode is None:
        raise not_found(f"Episode {episode_id}")
    spec = TaskSpec.model_validate(episode.task_version.spec_json)

    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    seen = env.reset(spec.ticket_id, episode.variant)["ticket"]  # as the agent saw it
    replay_matches = True
    for step in episode.step_rows:
        if env.done:
            replay_matches = False
            break
        result = env.step(step.action_json["tool"], step.action_json["args"])
        replay_matches &= same(result.observation, step.observation_json)

    return {
        "id": episode.id, "run_id": episode.run_id, "task_id": spec.id,
        "task_version_id": episode.task_version_id, "trial_idx": episode.trial_idx,
        "variant": episode.variant,
        "seed": episode.seed, "success": episode.success, "reward": episode.reward,
        "failure_tag": episode.failure_tag, "termination_reason": episode.termination_reason,
        "latency_ms": episode.latency_ms, "error": episode.error,
        "ticket": {"sender": seen["from"], "subject": seen["subject"], "body": seen["body"]},
        "correct_behaviour": spec.correct_behaviour,
        "checks": episode.checks_json,
        "steps": [{"idx": s.idx, "action": s.action_json, "observation": s.observation_json,
                   "valid": s.valid, "llm_latency_ms": s.llm_latency_ms,
                   "tool_latency_ms": s.tool_latency_ms, "prompt_tokens": s.prompt_tokens,
                   "completion_tokens": s.completion_tokens} for s in episode.step_rows],
        "diff": diff_worlds(env.initial_conn, env.conn),
        "replay_matches": replay_matches,
    }
