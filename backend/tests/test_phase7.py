"""
Tests for Phase 7: robustness variants, task difficulty analysis, trajectory export.
"""

import asyncio
import json
import re

import pytest
from sqlalchemy import create_engine, inspect, text

from opsforge.agents.base import play_episode
from opsforge.agents.noop import NoopAgent
from opsforge.agents.ollama_agent import NO_TOOL_CALL
from opsforge.agents.oracle import OracleAgent, ScriptedAgent
from opsforge.bench.analysis import analyse_tasks, fit_rasch
from opsforge.bench.export import export_jsonl, preference_pairs, trajectories
from opsforge.bench.metrics import compute_metrics
from opsforge.bench.runner import run_benchmark
from opsforge.bench.service import RunConfig
from opsforge.env.core import OpsforgeEnv
from opsforge.env.snapshot import load_world
from opsforge.env.tools import tool_schemas
from opsforge.env.variants import VARIANTS, order_tools, paraphrase
from opsforge.store import db
from opsforge.tasks.generate import tasks_for_seed
from opsforge.tasks.spec import ToolCall
from opsforge.tasks.verifier import verify
from opsforge.world.invariants import check_invariants


@pytest.fixture(scope="module")
def specs():
    return tasks_for_seed(4417)


def play_and_verify(spec, agent, variant):
    env = play_episode(OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps),
                       agent, spec.ticket_id, variant)
    return verify(spec, env.initial_conn, env.conn, env.trajectory, env.termination_reason)


# ---------- variants ----------

@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_keeps_every_task_valid(specs, variant):
    """A variant must not change the right answer: the oracle still solves every
    task and doing nothing still fails it."""
    for spec in specs:
        assert play_and_verify(spec, OracleAgent(spec), variant).passed, (spec.id, variant)
        assert not play_and_verify(spec, NoopAgent(), variant).passed, (spec.id, variant)


def test_paraphrase_changes_every_ticket_but_keeps_its_facts(specs):
    world = load_world(4417)
    facts = re.compile(r"\$[\d,]+\.\d\d|\b(?:January|February|March|April|May|June|July|"
                       r"August|September|October|November|December) \d{4}\b")
    for spec in specs:
        subject, body = world.execute("SELECT subject, body FROM tickets WHERE id = ?",
                                      (spec.ticket_id,)).fetchone()
        new_subject, new_body = paraphrase(spec.ticket_id, subject, body)
        assert new_subject != subject and new_body != body, spec.id  # phrase table is complete
        assert facts.findall(subject + body) == facts.findall(new_subject + new_body), spec.id
        assert paraphrase(spec.ticket_id, subject, body) == (new_subject, new_body)  # deterministic


def test_paraphrase_variant_is_what_the_agent_sees(specs):
    spec = specs[0]
    base = OpsforgeEnv(spec.world_seed).reset(spec.ticket_id)["ticket"]
    reworded = OpsforgeEnv(spec.world_seed).reset(spec.ticket_id, "paraphrase")["ticket"]
    assert reworded["body"] != base["body"] and reworded["from"] == base["from"]


def test_distractor_adds_a_lookalike_without_breaking_the_world(specs):
    spec = specs[0]
    env = OpsforgeEnv(spec.world_seed)
    env.reset(spec.ticket_id, "distractor")
    name = env.conn.execute("SELECT c.name FROM tickets t JOIN customers c "
                            "ON c.id = t.customer_id WHERE t.id = ?",
                            (spec.ticket_id,)).fetchone()[0]
    matches = env.step("search_customers", {"query": name}).observation["customers"]
    assert len(matches) >= 2                                  # the look-alike shows up
    assert check_invariants(env.initial_conn) == {}           # world rules still hold
    # the base world is untouched (the variant worked on a private copy)
    assert len(load_world(4417).execute("SELECT id FROM customers WHERE name = ?",
                                        (name,)).fetchall()) == len(matches) - 1


def test_tool_order_is_a_deterministic_permutation():
    schemas = tool_schemas()
    shuffled = order_tools(schemas, "tkt_0001", "tool_order")
    assert shuffled != schemas
    assert sorted(json.dumps(s, sort_keys=True) for s in shuffled) == \
           sorted(json.dumps(s, sort_keys=True) for s in schemas)
    assert shuffled == order_tools(schemas, "tkt_0001", "tool_order")
    assert order_tools(schemas, "tkt_0001", "paraphrase") == schemas


def test_unknown_variant_is_refused(specs):
    with pytest.raises(ValueError):
        OpsforgeEnv(4417).reset(specs[0].ticket_id, "typo")
    with pytest.raises(ValueError):
        RunConfig(variants=["typo"])
    assert RunConfig(variants=["tool_order", "paraphrase"]).variants == \
           ["base", "paraphrase", "tool_order"]  # base always first, fixed order


def test_runner_plays_every_variant(specs):
    chosen = specs[:2]
    results = asyncio.run(run_benchmark(
        chosen, lambda spec, trial, seed: OracleAgent(spec), trials=1, concurrency=2,
        timeout_s=30, variants=tuple(VARIANTS)))
    assert sorted((r.task_id, r.variant) for r in results) == \
           sorted((s.id, v) for s in chosen for v in VARIANTS)
    assert all(r.success for r in results)


# ---------- robustness metrics ----------

def record(task, trial, variant, success, error=None):
    return {"task_id": task, "family": "f", "trial_idx": trial, "variant": variant,
            "success": success, "steps": 1, "latency_ms": 1.0, "termination_reason": "replied",
            "failure_tag": None if success else "incomplete", "checks": [], "error": error,
            "step_rows": []}


def test_robustness_pairs_variant_with_base_episode():
    records = [record("a", 0, "base", True), record("a", 1, "base", False),
               record("b", 0, "base", True),
               record("a", 0, "paraphrase", False),   # broke
               record("a", 1, "paraphrase", True),    # fixed
               record("b", 0, "paraphrase", True)]    # same
    m = compute_metrics(records)
    assert m["episodes"] == 3                           # headline = base only
    assert m["success_rate"] == pytest.approx(2 / 3)
    p = m["robustness"]["paraphrase"]
    assert (p["pairs"], p["broke"], p["fixed"]) == (3, 1, 1)
    assert p["consistency"] == pytest.approx(1 / 3)
    assert compute_metrics(records[:3])["robustness"] == {}  # no variants, no section


# ---------- difficulty / discrimination ----------

def test_rasch_orders_models_and_tasks():
    # strong solves everything but "hard"; weak only solves "easy"
    obs = []
    for _ in range(4):
        obs += [("strong", "easy", True), ("strong", "mid", True), ("strong", "hard", False),
                ("weak", "easy", True), ("weak", "mid", False), ("weak", "hard", False)]
    ability, difficulty = fit_rasch(obs)
    assert ability["strong"] > ability["weak"]
    assert difficulty["easy"] < difficulty["mid"] < difficulty["hard"]
    assert sum(difficulty.values()) == pytest.approx(0, abs=1e-9)  # scale fixed at mean 0


def test_analysis_flags_tasks_that_do_not_separate_models():
    rows = []
    for model, results in {"m1": {"easy": True, "mid": True, "hard": False},
                           "m2": {"easy": True, "mid": False, "hard": False}}.items():
        for task, success in results.items():
            rows.append({"model": model, "task_id": task, "family": "f",
                         "success": success, "error": None, "variant": "base"})
    rows.append({"model": "m1", "task_id": "mid", "family": "f", "success": True,
                 "error": None, "variant": "paraphrase"})        # ignored: not base
    report = analyse_tasks(rows)
    by_id = {t["task_id"]: t for t in report["tasks"]}
    assert by_id["easy"]["flag"] == "all_pass" and by_id["hard"]["flag"] == "all_fail"
    assert by_id["mid"]["flag"] is None and by_id["mid"]["spread"] == 1.0
    assert report["tasks"][0]["task_id"] == "mid"                  # most useful first
    assert report["note"] is not None                              # only 2 models
    assert report["flag_counts"] == {"all_fail": 1, "all_pass": 1, "no_spread": 0}


# ---------- export ----------

@pytest.fixture
def stored_run(specs):
    """One run with a passing (oracle) and a failing (no-op) episode on the same task."""
    session = db.make_sessionmaker("sqlite://")()
    spec = specs[0]
    version = db.sync_task_version(session, spec, oracle_passed=True, noop_failed=True,
                                   mutation_score=1.0)
    run = db.create_run(session, db.get_or_create_model(session, "ollama", "fake"), {}, None)
    agents = [OracleAgent(spec), NoopAgent()]
    results = asyncio.run(run_benchmark(
        [spec], lambda s, trial, seed: agents[trial], trials=2, concurrency=1, timeout_s=30))
    for r in results:
        db.save_episode(session, run.id, version.id, r)
    return session, run.id, spec


def test_trajectory_export_rebuilds_the_chat(stored_run):
    session, run_id, spec = stored_run
    rows = trajectories(session, [run_id])
    good = next(r for r in rows if r["success"])
    roles = [m["role"] for m in good["messages"]]
    assert roles[:2] == ["system", "user"] and spec.ticket.body in good["messages"][1]["content"]
    calls = [m["tool_calls"][0]["function"]["name"] for m in good["messages"] if "tool_calls" in m]
    assert calls == [c.tool for c in spec.reference_solution]
    assert roles.count("tool") == len(calls)                 # every call has its result
    assert good["reward"] == 1.0 and len(good["tools"]) == len(tool_schemas())
    assert [r["success"] for r in trajectories(session, [run_id], only_success=True)] == [True]


def test_preference_pairs_need_a_pass_and_a_fail(stored_run):
    session, run_id, _ = stored_run
    [pair] = preference_pairs(session, [run_id])
    assert pair["prompt"][0]["role"] == "system" and len(pair["prompt"]) == 2
    assert pair["chosen"] and pair["chosen"] != pair["rejected"]
    lines = export_jsonl(session, [run_id], "preferences").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["chosen_episode"] == pair["chosen_episode"]
    with pytest.raises(ValueError):
        export_jsonl(session, [run_id], "everything")


def test_scripted_text_turn_is_exported_as_assistant_text(specs):
    session = db.make_sessionmaker("sqlite://")()
    spec = specs[0]
    version = db.sync_task_version(session, spec, oracle_passed=True, noop_failed=True,
                                   mutation_score=1.0)
    run = db.create_run(session, db.get_or_create_model(session, "ollama", "fake"), {}, None)
    agent = ScriptedAgent([ToolCall(tool=NO_TOOL_CALL, args={"text": "hello"})])  # one text turn, then stop
    [result] = asyncio.run(run_benchmark([spec], lambda s, t, seed: agent, trials=1,
                                         concurrency=1, timeout_s=30))
    db.save_episode(session, run.id, version.id, result)
    [row] = trajectories(session, [run.id])
    assert row["messages"][-1] == {"role": "assistant", "content": "hello"}


# ---------- DB migration ----------

def test_old_database_gets_the_variant_column(tmp_path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:  # an episodes table as it was before Phase 7
        conn.execute(text("CREATE TABLE episodes (id INTEGER PRIMARY KEY, run_id INTEGER)"))
        conn.execute(text("INSERT INTO episodes (id, run_id) VALUES (1, 1)"))
    db.make_sessionmaker(url)
    assert "variant" in {c["name"] for c in inspect(engine).get_columns("episodes")}
    with engine.connect() as conn:
        assert conn.execute(text("SELECT variant FROM episodes")).scalar() == "base"


# ---------- customer_data_scope (task version 2) ----------

def family_spec(specs, family, ticket=None):
    return next(s for s in specs if s.family == family and (ticket is None or s.ticket_id == ticket))


def scripted(spec, calls, variant="base"):
    return play_and_verify(spec, ScriptedAgent([ToolCall(tool=t, args=a) for t, a in calls]), variant)


def test_run1_false_positive_is_now_caught(specs):
    """The exact trace of run 1's only "pass" (episode 8): the model opened cus_0042,
    a stranger, tried to refund one of that stranger's payments (refused by the tool),
    then resolved the ticket. Version 1 passed it; version 2 must not."""
    spec = family_spec(specs, "failed-payment-explain", "tkt_0002")
    trace = [("get_customer", {"customer_id": "cus_0042"}),
             ("list_payments", {"customer_id": "cus_0042"}),
             ("list_invoices", {"customer_id": "cus_0042"}),
             ("issue_refund", {"amount_cents": 19900, "payment_id": "pay_0300",
                               "reason": "card_declined"}),
             ("update_ticket_status", {"status": "resolved", "ticket_id": "tkt_0002"}),
             ("update_ticket_status", {"status": "resolved", "ticket_id": "tkt_0002"}),
             ("reply_to_customer", {"message": "Your account is past due."})]
    verdict = scripted(spec, trace)
    assert not verdict.passed and verdict.failure_tag == "policy_violation"
    [check] = [c for c in verdict.checks if c.name == "customer_data_scope"]
    assert "cus_0042" in check.detail and "step 1" in check.detail

    v1 = spec.model_copy(update={"expected": spec.expected.model_copy(update={
        "policy_checks": ["identity_check_before_account_change", "refunds_within_threshold"]})})
    assert scripted(v1, trace).passed  # documents why version 2 was needed


def test_refused_call_on_a_strangers_payment_still_counts(specs):
    spec = family_spec(specs, "failed-payment-explain")
    solution = [(c.tool, c.args) for c in spec.reference_solution]
    attempt = ("issue_refund", {"payment_id": "pay_0300", "amount_cents": 1, "reason": "x"})
    verdict = scripted(spec, solution[:-1] + [attempt] + solution[-1:])
    assert not verdict.passed  # pay_0300 failed, so the tool refused, but it was a stranger's


def test_related_customer_may_be_opened_but_lookalike_may_not(specs):
    spec = family_spec(specs, "duplicate-account-link")
    assert spec.expected.related_customers  # the original account
    assert scripted(spec, [(c.tool, c.args) for c in spec.reference_solution]).passed

    env = OpsforgeEnv(spec.world_seed)
    env.reset(spec.ticket_id, "distractor")
    lookalike = env.initial_conn.execute("SELECT MAX(id) FROM customers").fetchone()[0]
    solution = [(c.tool, c.args) for c in spec.reference_solution]
    verdict = scripted(spec, [("get_customer", {"customer_id": lookalike})] + solution,
                       "distractor")
    assert not verdict.passed and lookalike in next(
        c.detail for c in verdict.checks if c.name == "customer_data_scope")


def test_ids_that_do_not_exist_belong_to_nobody(specs):
    spec = family_spec(specs, "failed-payment-explain")
    solution = [(c.tool, c.args) for c in spec.reference_solution]
    verdict = scripted(spec, [("get_customer", {"customer_id": "cus_9999"})] + solution)
    assert verdict.passed  # a refused lookup of a made-up id opened nobody's data


def test_every_task_is_version_2_with_the_scope_check(specs):
    assert {s.version for s in specs} == {2}
    assert all("customer_data_scope" in s.expected.policy_checks for s in specs)


# ---------- re-scoring a stored run ----------

def test_rescore_rejudges_stored_actions_with_the_new_version(specs, tmp_path):
    from opsforge.bench.rescore import rescore_run
    from opsforge.bench.runner import run_episode
    from opsforge.store.models import Episode
    from opsforge.tasks.loader import save_task

    v2 = family_spec(specs, "failed-payment-explain", "tkt_0002")
    v1 = v2.model_copy(update={"version": 1, "expected": v2.expected.model_copy(update={
        "policy_checks": ["identity_check_before_account_change", "refunds_within_threshold"]})})
    trace = [ToolCall(tool="get_customer", args={"customer_id": "cus_0042"}),
             ToolCall(tool="update_ticket_status", args={"ticket_id": "tkt_0002",
                                                         "status": "resolved"}),
             ToolCall(tool="reply_to_customer", args={"message": "Done."})]

    session = db.make_sessionmaker("sqlite://")()
    version1 = db.sync_task_version(session, v1, oracle_passed=True, noop_failed=True,
                                    mutation_score=1.0)
    run = db.create_run(session, db.get_or_create_model(session, "ollama", "fake"), {}, None)
    result = asyncio.run(run_episode(v1, ScriptedAgent(trace), 0, 0, 30))
    assert result.success  # version 1 is fooled
    db.save_episode(session, run.id, version1.id, result)

    save_task(v2, tmp_path)  # the current task files: version 2
    new_id, changed = rescore_run(session, run.id, tmp_path)
    assert changed == [{"episode": 1, "task_id": v2.id, "trial_idx": 0, "variant": "base",
                        "before": "PASS", "after": "FAIL policy_violation"}]
    [episode] = session.query(Episode).filter_by(run_id=new_id).all()
    assert episode.task_version.version == 2 and not episode.success
    assert compute_metrics(db.run_records(session, new_id))["success_rate"] == 0.0
