"""
Export stored episodes as JSONL training data.

Two kinds:

  trajectories  one line per episode: the full chat (system prompt, ticket,
                every tool call and tool result) plus the verifier's reward.
                Keeping only reward-1 lines (only_success=True) is the input to
                rejection-sampling fine-tuning: sample many attempts, train on
                the ones that verifiably worked.

  preferences   one line per (passing, failing) pair of episodes on the same
                task version and variant: the shared prompt, a "chosen" and a
                "rejected" continuation. This is the usual input format for
                preference training such as DPO.

Opsforge only produces these files. No model has been trained on them.

The chat is rebuilt with the same helpers the Ollama agent used to build its
prompt, and the ticket comes from a fresh env.reset() on the same variant, so
the export matches what the model saw. One gap: the free text a model wrote
next to a tool call is not stored, so assistant messages with a tool call have
empty content.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from opsforge.agents.ollama_agent import (NO_TOOL_CALL, feedback_message, opening_messages,
                                          tool_call_message)
from opsforge.env.core import OpsforgeEnv
from opsforge.store.models import Episode
from opsforge.tasks.spec import TaskSpec

KINDS = ("trajectories", "preferences")


def episode_messages(episode: Episode) -> tuple[list[dict], list[dict]]:
    """(tools as the agent saw them, chat messages) for one stored episode."""
    spec = TaskSpec.model_validate(episode.task_version.spec_json)
    first = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps) \
        .reset(spec.ticket_id, episode.variant)
    messages = opening_messages(first)
    previous = None  # (tool, observation) of the previous step
    for step in episode.step_rows:
        if previous is not None:
            messages.append(feedback_message(*previous))
        tool, args = step.action_json["tool"], step.action_json["args"]
        if tool == NO_TOOL_CALL:  # the model wrote text instead of calling a tool
            messages.append({"role": "assistant", "content": args.get("text", "")})
        else:
            messages.append(tool_call_message(tool, args))
        previous = (tool, step.observation_json)
    if previous is not None and previous[0] != NO_TOOL_CALL:
        messages.append(feedback_message(*previous))  # result of the final call
    return first["tools"], messages


def episode_record(episode: Episode) -> dict:
    tools, messages = episode_messages(episode)
    return {
        "episode_id": episode.id, "run_id": episode.run_id,
        "model": episode.run.model.name, "task_id": episode.task_version.task.slug,
        "task_version": episode.task_version.version,
        "family": episode.task_version.spec_json["family"], "variant": episode.variant,
        "trial_idx": episode.trial_idx, "seed": episode.seed,
        "reward": episode.reward, "success": episode.success,
        "failure_tag": episode.failure_tag, "termination_reason": episode.termination_reason,
        "tools": tools, "messages": messages,
    }


def load_episodes(session: Session, run_ids: list[int]) -> list[Episode]:
    """Scored episodes of the given runs. Infrastructure errors say nothing about
    the model, so they are never exported."""
    return list(session.scalars(select(Episode)
                                .where(Episode.run_id.in_(run_ids), Episode.error.is_(None))
                                .order_by(Episode.id)))


def trajectories(session: Session, run_ids: list[int], only_success: bool = False) -> list[dict]:
    return [episode_record(e) for e in load_episodes(session, run_ids)
            if e.success or not only_success]


def preference_pairs(session: Session, run_ids: list[int], max_pairs_per_task: int = 4) -> list[dict]:
    """Pair passing and failing episodes of the same task version and variant.
    Tasks where every episode passed (or every one failed) give no pairs."""
    groups: dict[tuple[int, str], list[Episode]] = defaultdict(list)
    for e in load_episodes(session, run_ids):
        groups[(e.task_version_id, e.variant)].append(e)

    pairs = []
    for episodes in groups.values():
        passed = [e for e in episodes if e.success]
        failed = [e for e in episodes if not e.success]
        for good, bad in itertools.islice(itertools.product(passed, failed), max_pairs_per_task):
            chosen, rejected = episode_record(good), episode_record(bad)
            pairs.append({
                "task_id": chosen["task_id"], "task_version": chosen["task_version"],
                "variant": chosen["variant"], "tools": chosen["tools"],
                "prompt": chosen["messages"][:2],     # system + ticket: identical for both
                "chosen": chosen["messages"][2:], "rejected": rejected["messages"][2:],
                "chosen_episode": good.id, "rejected_episode": bad.id,
                "rejected_failure_tag": bad.failure_tag,
            })
    return pairs


def export_jsonl(session: Session, run_ids: list[int], kind: str,
                 only_success: bool = False) -> str:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rows = (trajectories(session, run_ids, only_success) if kind == "trajectories"
            else preference_pairs(session, run_ids))
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
