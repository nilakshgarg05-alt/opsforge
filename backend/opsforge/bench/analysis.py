"""
Which tasks are useful for telling models apart?

A benchmark task earns its place by separating models. A task every model
fails (or every model passes) costs evaluation time and says nothing about
which model is better; it may also be broken or ambiguous, so it deserves a
second look from a reviewer.

Two views, from base-variant episodes of LLM runs (the oracle and no-op agents
are pipeline checks, not models, so they are left out):

1. Simple, per task:
     model_rates  success rate of each model on the task
     spread       best model's rate minus worst model's rate (0 = no separation)
     flag         all_fail | all_pass | no_spread | None

2. A Rasch model (1-parameter item response theory):

       P(model m solves task t) = sigmoid(ability[m] - difficulty[t])

   Fitted by gradient ascent on the log-likelihood of every episode. A small
   L2 penalty pulls values toward 0, which keeps all-pass / all-fail tasks at a
   finite difficulty instead of running off to infinity. Difficulty is on the
   logit scale: 0 means an average model solves it about half the time.

Honest limit: with only one or two models, abilities and difficulties are
weakly determined (the difficulties are then mostly a rescaled success rate).
The report states how many models it was fitted on.
"""

from __future__ import annotations

import math
from collections import defaultdict


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def fit_rasch(observations: list[tuple[str, str, bool]], *, steps: int = 500,
              learning_rate: float = 0.5, l2: float = 0.05) -> tuple[dict, dict]:
    """
    observations: (model, task, success) for every episode.
    Returns (ability per model, difficulty per task).

    For one episode, d log-likelihood / d ability = (y - p) and
    d log-likelihood / d difficulty = -(y - p), where y is 1 or 0 and p the
    predicted probability. We average those gradients per model / per task.
    """
    models = sorted({m for m, _, _ in observations})
    tasks = sorted({t for _, t, _ in observations})
    ability = {m: 0.0 for m in models}
    difficulty = {t: 0.0 for t in tasks}
    n_model = defaultdict(int)
    n_task = defaultdict(int)
    for m, t, _ in observations:
        n_model[m] += 1
        n_task[t] += 1

    for _ in range(steps):
        grad_a = defaultdict(float)
        grad_d = defaultdict(float)
        for m, t, y in observations:
            residual = float(y) - sigmoid(ability[m] - difficulty[t])
            grad_a[m] += residual
            grad_d[t] -= residual
        for m in models:
            ability[m] += learning_rate * (grad_a[m] / n_model[m] - l2 * ability[m])
        for t in tasks:
            difficulty[t] += learning_rate * (grad_d[t] / n_task[t] - l2 * difficulty[t])
        # Only differences matter (ability - difficulty), so fix the scale:
        # the average task has difficulty 0.
        shift = sum(difficulty.values()) / len(difficulty)
        difficulty = {t: d - shift for t, d in difficulty.items()}
        ability = {m: a - shift for m, a in ability.items()}
    return ability, difficulty


def flag_for(rates: list[float]) -> str | None:
    if all(r == 0 for r in rates):
        return "all_fail"
    if all(r == 1 for r in rates):
        return "all_pass"
    if len(rates) > 1 and max(rates) == min(rates):
        return "no_spread"
    return None


def analyse_tasks(records: list[dict]) -> dict:
    """
    records: dicts with model, task_id, family, success, error, variant.
    Episodes with infrastructure errors and non-base variants are ignored.
    """
    usable = [r for r in records if not r["error"] and r.get("variant", "base") == "base"]
    outcomes: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    family: dict[str, str] = {}
    for r in usable:
        outcomes[r["task_id"]][r["model"]].append(r["success"])
        family[r["task_id"]] = r["family"]

    observations = [(r["model"], r["task_id"], r["success"]) for r in usable]
    ability, difficulty = fit_rasch(observations) if observations else ({}, {})

    tasks = []
    for task_id, per_model in outcomes.items():
        rates = {m: sum(v) / len(v) for m, v in sorted(per_model.items())}
        all_outcomes = [s for v in per_model.values() for s in v]
        tasks.append({
            "task_id": task_id, "family": family[task_id],
            "episodes": len(all_outcomes),
            "success_rate": sum(all_outcomes) / len(all_outcomes),
            "model_rates": rates,
            "spread": max(rates.values()) - min(rates.values()),
            "difficulty": round(difficulty[task_id], 3),
            "flag": flag_for(list(rates.values())),
        })
    # Most useful first: biggest spread, then success rate closest to 50%.
    tasks.sort(key=lambda t: (-t["spread"], abs(t["success_rate"] - 0.5), t["task_id"]))

    return {
        "models": [{"model": m, "ability": round(a, 3),
                    "episodes": sum(1 for r in usable if r["model"] == m)}
                   for m, a in sorted(ability.items(), key=lambda x: -x[1])],
        "tasks": tasks,
        "flag_counts": {f: sum(t["flag"] == f for t in tasks)
                        for f in ("all_fail", "all_pass", "no_spread")},
        "note": None if len(ability) >= 3 else
                f"Fitted on {len(ability)} model(s). Difficulty is only a rough ordering "
                f"until at least 3 models have been run on the same tasks.",
    }
