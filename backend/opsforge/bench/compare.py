"""
Paired comparison of two runs, shared by the API (/runs/compare) and the CLI.

Per task: success rate in run A minus success rate in run B, over the tasks both
runs played. Pairing by task removes "this task is just hard" from the
comparison. A bootstrap over tasks gives a 95% interval for the mean difference;
if it excludes 0 the difference is called significant.
"""

from __future__ import annotations

from opsforge.bench.metrics import compute_metrics
from opsforge.bench.stats import bootstrap_mean_ci


def compare_runs(records_a: list[dict], records_b: list[dict]) -> dict:
    by_task_a = compute_metrics(records_a)["by_task"]
    by_task_b = compute_metrics(records_b)["by_task"]
    shared = sorted(by_task_a.keys() & by_task_b.keys())
    diffs = [by_task_a[t]["success_rate"] - by_task_b[t]["success_rate"] for t in shared]
    lo, hi = bootstrap_mean_ci(diffs)
    return {
        "shared_tasks": len(shared),
        "mean_difference": sum(diffs) / len(diffs) if diffs else None,
        "ci95": [lo, hi],
        "significant": bool(diffs) and (lo > 0 or hi < 0),
        "a_better": sum(d > 0 for d in diffs), "b_better": sum(d < 0 for d in diffs),
        "ties": sum(d == 0 for d in diffs),
        "per_task": [{"task_id": t, "a": by_task_a[t]["success_rate"],
                      "b": by_task_b[t]["success_rate"]} for t in shared],
    }
