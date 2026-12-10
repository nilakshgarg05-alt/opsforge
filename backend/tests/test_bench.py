"""
Tests for Phase 4: statistics, metrics, runner, platform DB, Ollama agent, CLI helpers.
No real LLM is used: the Ollama agent is tested against a fake HTTP server.
"""

import asyncio
import json

import httpx
import pytest

from opsforge.agents.base import Agent
from opsforge.agents.noop import NoopAgent
from opsforge.agents.ollama_agent import NO_TOOL_CALL, OllamaAgent
from opsforge.agents.oracle import OracleAgent
from opsforge.bench.metrics import compute_metrics, format_report
from opsforge.bench.runner import run_benchmark, run_episode
from opsforge.bench.stats import pass_at_k, pass_hat_k, percentile, wilson_interval
from opsforge.cli import select_tasks
from opsforge.store import db
from opsforge.tasks.generate import tasks_for_seed
from opsforge.tasks.spec import TaskError


@pytest.fixture(scope="module")
def specs():
    return tasks_for_seed(4417)


def family(specs, name):
    return next(s for s in specs if s.family == name)


# ---------- statistics (values worked out by hand) ----------

def test_pass_at_k_and_pass_hat_k():
    # 4 trials, 2 successes
    assert pass_at_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)   # 1 - C(2,2)/C(4,2)
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)      # C(2,2)/C(4,2)
    assert pass_hat_k(4, 4, 4) == 1.0 and pass_at_k(4, 0, 4) == 0.0
    with pytest.raises(ValueError):
        pass_at_k(2, 1, 3)


def test_pass_hat_k_falls_as_k_grows_for_an_inconsistent_model():
    assert pass_hat_k(5, 3, 1) > pass_hat_k(5, 3, 2) > pass_hat_k(5, 3, 3)


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29                  # 0/10 is not "certainly 0"
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(1 - hi)                     # symmetric around 0.5
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(101)), 95) == 95


# ---------- metrics ----------

def record(task, success, *, tag=None, error=None, steps=None, policy_failed=False):
    steps = steps or [{"valid": True, "llm_latency_ms": 1000.0, "tool_latency_ms": 1.0,
                       "completion_tokens": 10, "generation_ms": 1000.0}]
    return {"task_id": task, "family": task.split("#")[0], "trial_idx": 0, "success": success,
            "steps": len(steps), "latency_ms": 5000.0, "termination_reason": "replied",
            "failure_tag": tag, "error": error, "step_rows": steps,
            "checks": [{"group": "policy", "passed": not policy_failed}]}


def test_metrics_on_known_records():
    records = [record("a#1", True), record("a#1", False, tag="incomplete"),
               record("b#1", True), record("b#1", True),
               record("b#1", False, error="ConnectError")]  # infra error: excluded
    m = compute_metrics(records)
    assert m["episodes"] == 4 and m["infrastructure_errors"] == 1
    assert m["success_rate"] == 0.75
    assert m["pass_at_k"][2] == pytest.approx(1.0)        # both tasks solved at least once
    assert m["pass_hat_k"][2] == pytest.approx(0.5)       # only task b solved every time
    assert m["failure_tags"] == {"incomplete": 1}
    assert m["tokens_per_second"] == pytest.approx(10.0)
    assert "success rate" in format_report(m, "test")


def test_policy_violation_and_invalid_rates():
    bad_step = {"valid": False, "llm_latency_ms": None, "tool_latency_ms": 1.0,
                "completion_tokens": None, "generation_ms": None}
    m = compute_metrics([record("a#1", False, policy_failed=True, steps=[bad_step]),
                         record("a#1", True)])
    assert m["policy_violation_rate"] == 0.5
    assert m["invalid_call_rate"] == 0.5


# ---------- runner ----------

def test_runner_with_oracle_and_noop(specs):
    chosen = specs[:3]
    oracle = asyncio.run(run_benchmark(chosen, lambda s, t, seed: OracleAgent(s),
                                       trials=2, concurrency=2, timeout_s=30))
    noop = asyncio.run(run_benchmark(chosen, lambda s, t, seed: NoopAgent(),
                                     trials=1, concurrency=1, timeout_s=30))
    assert len(oracle) == 6 and all(r.success for r in oracle)
    assert all(not r.success for r in noop)
    assert {r.seed for r in oracle} == {0, 1}


class SlowAgent(Agent):
    async def act_async(self, observation):
        await asyncio.sleep(10)

    def act(self, observation):
        raise NotImplementedError


class BrokenAgent(Agent):
    def act(self, observation):
        raise ConnectionError("Ollama is down")


def test_timeout_is_tagged(specs):
    result = asyncio.run(run_episode(specs[0], SlowAgent(), 0, 0, timeout_s=0.2))
    assert result.termination_reason == "timeout"
    assert result.failure_tag == "timeout" and not result.success


def test_infrastructure_error_is_recorded_not_scored(specs):
    result = asyncio.run(run_episode(specs[0], BrokenAgent(), 0, 0, timeout_s=5))
    assert result.error.startswith("ConnectionError")
    assert result.failure_tag is None


# ---------- platform DB ----------

def test_episodes_are_stored_and_read_back(specs):
    session = db.make_sessionmaker("sqlite://")()  # in-memory
    spec = specs[0]
    version = db.sync_task_version(session, spec, oracle_passed=True, noop_failed=True,
                                   mutation_score=1.0)
    run = db.create_run(session, db.get_or_create_model(session, "builtin", "oracle"), {}, None)
    result = asyncio.run(run_episode(spec, OracleAgent(spec), 0, 0, timeout_s=30))
    db.save_episode(session, run.id, version.id, result)
    records = db.run_records(session, run.id)
    assert len(records) == 1 and records[0]["success"]
    assert len(records[0]["step_rows"]) == len(spec.reference_solution)


def test_task_versions_are_immutable(specs):
    session = db.make_sessionmaker("sqlite://")()
    spec = specs[0]
    db.sync_task_version(session, spec, oracle_passed=True, noop_failed=True, mutation_score=1.0)
    db.sync_task_version(session, spec, oracle_passed=True, noop_failed=True, mutation_score=1.0)
    edited = spec.model_copy(update={"max_steps": 99})  # same version number, new content
    with pytest.raises(TaskError):
        db.sync_task_version(session, edited, oracle_passed=True, noop_failed=True,
                             mutation_score=1.0)
    bumped = edited.model_copy(update={"version": spec.version + 1})
    db.sync_task_version(session, bumped, oracle_passed=True, noop_failed=True, mutation_score=1.0)


# ---------- Ollama agent against a fake server ----------

def fake_ollama(replies: list[dict], seen: list[dict]) -> httpx.MockTransport:
    """Answers /api/chat with the given messages, one per request, and records requests."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        message = replies[len(seen) - 1]
        return httpx.Response(200, json={"message": message, "prompt_eval_count": 100,
                                         "eval_count": 20, "eval_duration": 2_000_000_000})
    return httpx.MockTransport(handler)


def first_observation():
    return {"ticket": {"id": "tkt_1", "from": "a@b.example", "subject": "s", "body": "b"},
            "policy": "POLICY", "tools": [{"type": "function", "function": {"name": "x"}}]}


def test_ollama_agent_turns_tool_calls_into_actions():
    seen = []
    replies = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_customer", "arguments": {"customer_id": "cus_1"}}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "reply_to_customer", "arguments": '{"message": "hi"}'}}]},
    ]
    agent = OllamaAgent("m", seed=7, transport=fake_ollama(replies, seen))

    async def go():
        agent.reset(first_observation())
        a1 = await agent.act_async({})
        a2 = await agent.act_async({"customer": {"id": "cus_1"}})
        await agent.close()
        return a1, a2

    a1, a2 = asyncio.run(go())
    assert a1 == ("get_customer", {"customer_id": "cus_1"})
    assert a2 == ("reply_to_customer", {"message": "hi"})  # JSON-string arguments are parsed
    assert seen[0]["options"]["seed"] == 7 and seen[0]["options"]["num_ctx"] == 8192
    assert "POLICY" in seen[0]["messages"][0]["content"]
    assert seen[1]["messages"][-1]["role"] == "tool"       # observation sent back as a tool message
    assert agent.last_stats["completion_tokens"] == 20


def test_ollama_agent_text_without_tool_call_is_a_wasted_turn():
    seen = []
    replies = [{"role": "assistant", "content": "Let me check that for you."},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"function": {"name": "reply_to_customer", "arguments": {"message": "ok"}}}]}]
    agent = OllamaAgent("m", transport=fake_ollama(replies, seen))

    async def go():
        agent.reset(first_observation())
        a1 = await agent.act_async({})
        await agent.act_async({"error": {"code": "unknown_tool"}})
        await agent.close()
        return a1

    assert asyncio.run(go())[0] == NO_TOOL_CALL
    assert "did not call a tool" in seen[1]["messages"][-1]["content"]


# ---------- CLI helpers ----------

def test_select_tasks_spreads_over_families(specs):
    chosen = select_tasks(specs, 6)
    assert len(chosen) == 6
    assert len({s.family for s in chosen}) == 6
    assert select_tasks(specs, None) == specs
