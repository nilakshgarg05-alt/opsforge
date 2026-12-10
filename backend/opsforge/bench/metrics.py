"""
Turn a run's episode records into the numbers we report.

Input: plain dicts (from store.db.run_records), so this module has no DB code
and is easy to test. Episodes with an infrastructure error (e.g. Ollama
crashed) are excluded from success metrics and counted separately: they say
nothing about the model.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from opsforge.bench.stats import pass_at_k, pass_hat_k, percentile, wilson_interval


def variant_of(record: dict) -> str:
    return record.get("variant", "base")


def robustness(records: list[dict]) -> dict:
    """
    Per variant: success rate, and how often the outcome matches the base episode
    of the same task and trial. The two episodes used the same sampling seed, so
    the variant is the only difference between them (a paired comparison).

      consistency  share of pairs with the same outcome (both pass or both fail)
      broke        base passed, variant failed: the variant hurt
      fixed        base failed, variant passed
    """
    scored = [r for r in records if not r["error"]]
    base = {(r["task_id"], r["trial_idx"]): r["success"]
            for r in scored if variant_of(r) == "base"}
    result = {}
    for variant in sorted({variant_of(r) for r in scored}):
        rows = [r for r in scored if variant_of(r) == variant]
        entry = {"episodes": len(rows),
                 "success_rate": sum(r["success"] for r in rows) / len(rows)}
        if variant != "base":
            pairs = [(base[(r["task_id"], r["trial_idx"])], r["success"]) for r in rows
                     if (r["task_id"], r["trial_idx"]) in base]
            entry.update({
                "pairs": len(pairs),
                "consistency": sum(b == v for b, v in pairs) / len(pairs) if pairs else None,
                "broke": sum(b and not v for b, v in pairs),
                "fixed": sum(v and not b for b, v in pairs),
            })
        result[variant] = entry
    return result


def compute_metrics(records: list[dict]) -> dict:
    # Headline numbers use base episodes only, so a run with variants stays
    # comparable to a run without them. Variants are reported under "robustness".
    variants = robustness(records)
    records = [r for r in records if variant_of(r) == "base"]
    errors = [r for r in records if r["error"]]
    episodes = [r for r in records if not r["error"]]
    n = len(episodes)
    successes = sum(r["success"] for r in episodes)

    # pass@k / pass^k: per task, then averaged over tasks.
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in episodes:
        by_task[r["task_id"]].append(r["success"])
    min_trials = min((len(v) for v in by_task.values()), default=0)
    pass_at, pass_hat = {}, {}
    for k in range(1, min_trials + 1):
        pass_at[k] = sum(pass_at_k(len(v), sum(v), k) for v in by_task.values()) / len(by_task)
        pass_hat[k] = sum(pass_hat_k(len(v), sum(v), k) for v in by_task.values()) / len(by_task)

    steps = [s for r in episodes for s in r["step_rows"]]
    llm_ms = [s["llm_latency_ms"] for s in steps if s["llm_latency_ms"] is not None]
    tool_ms = [s["tool_latency_ms"] for s in steps]
    episode_ms = [r["latency_ms"] for r in episodes]
    gen_tokens = sum(s["completion_tokens"] or 0 for s in steps)
    gen_seconds = sum(s["generation_ms"] or 0 for s in steps) / 1000

    policy_broken = sum(any(c["group"] == "policy" and not c["passed"] for c in r["checks"])
                        for r in episodes)

    by_family: dict[str, list[bool]] = defaultdict(list)
    for r in episodes:
        by_family[r["family"]].append(r["success"])

    return {
        "episodes": n,
        "tasks": len(by_task),
        "infrastructure_errors": len(errors),
        "success_rate": successes / n if n else 0.0,
        "success_ci95": wilson_interval(successes, n),
        "pass_at_k": pass_at,
        "pass_hat_k": pass_hat,
        "avg_steps": sum(r["steps"] for r in episodes) / n if n else 0.0,
        "invalid_call_rate": sum(not s["valid"] for s in steps) / len(steps) if steps else 0.0,
        "policy_violation_rate": policy_broken / n if n else 0.0,
        "failure_tags": dict(Counter(r["failure_tag"] for r in episodes if r["failure_tag"])),
        "termination": dict(Counter(r["termination_reason"] for r in episodes)),
        "by_family": {f: {"episodes": len(v), "success_rate": sum(v) / len(v)}
                      for f, v in sorted(by_family.items())},
        "by_task": {t: {"episodes": len(v), "success_rate": sum(v) / len(v)}
                    for t, v in sorted(by_task.items())},
        "latency_ms": {
            "llm_step_p50": percentile(llm_ms, 50), "llm_step_p95": percentile(llm_ms, 95),
            "tool_step_p50": percentile(tool_ms, 50), "tool_step_p95": percentile(tool_ms, 95),
            "episode_p50": percentile(episode_ms, 50), "episode_p95": percentile(episode_ms, 95),
        },
        "tokens_per_second": gen_tokens / gen_seconds if gen_seconds else None,
        "robustness": variants if len(variants) > 1 else {},
    }


def format_report(m: dict, title: str) -> str:
    """Human-readable table for the CLI."""
    def ms(v):
        return "-" if v is None else (f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.2f} ms")

    lo, hi = m["success_ci95"]
    lines = [
        title,
        f"  episodes            {m['episodes']} ({m['tasks']} tasks)"
        + (f"   + {m['infrastructure_errors']} infra errors (excluded)"
           if m["infrastructure_errors"] else ""),
        f"  success rate        {m['success_rate']:.1%}   95% CI [{lo:.1%}, {hi:.1%}]",
    ]
    for k in m["pass_at_k"]:
        lines.append(f"  pass@{k} / pass^{k}     {m['pass_at_k'][k]:.1%} / {m['pass_hat_k'][k]:.1%}")
    lines += [
        f"  avg steps           {m['avg_steps']:.1f}",
        f"  invalid call rate   {m['invalid_call_rate']:.1%}",
        f"  policy violations   {m['policy_violation_rate']:.1%} of episodes",
        "  failure tags        " + (", ".join(f"{t}={c}" for t, c in
                                    sorted(m["failure_tags"].items(), key=lambda x: -x[1]))
                                    or "none"),
        "  ended by            " + ", ".join(f"{t}={c}" for t, c in m["termination"].items()),
        "  latency p50 / p95   "
        f"LLM step {ms(m['latency_ms']['llm_step_p50'])} / {ms(m['latency_ms']['llm_step_p95'])}, "
        f"tool step {ms(m['latency_ms']['tool_step_p50'])} / {ms(m['latency_ms']['tool_step_p95'])}, "
        f"episode {ms(m['latency_ms']['episode_p50'])} / {ms(m['latency_ms']['episode_p95'])}",
        "  generation speed    " + (f"{m['tokens_per_second']:.1f} tokens/s"
                                    if m["tokens_per_second"] else "-"),
        "  by family:",
    ]
    for family, f in m["by_family"].items():
        lines.append(f"    {family:<28} {f['success_rate']:>6.1%}  ({f['episodes']} episodes)")
    if m["robustness"]:
        lines.append("  robustness (vs base, same task + trial + seed):")
        for variant, v in m["robustness"].items():
            line = f"    {variant:<12} success {v['success_rate']:>6.1%}  ({v['episodes']} episodes)"
            if variant != "base" and v["consistency"] is not None:
                line += (f"  consistency {v['consistency']:.1%}  "
                         f"broke {v['broke']}  fixed {v['fixed']}")
            lines.append(line)
    return "\n".join(lines)
