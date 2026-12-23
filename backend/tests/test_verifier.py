"""
Tests for Phase 3: diff, verifier, task files, mutation testing and the gate.
"""

import pytest

from opsforge.agents.base import play_episode
from opsforge.agents.oracle import ScriptedAgent
from opsforge.env.core import OpsforgeEnv
from opsforge.env.snapshot import fork, load_world, world_fingerprint
from opsforge.tasks.diff import diff_worlds
from opsforge.tasks.generate import tasks_for_seed
from opsforge.tasks.loader import load_task, save_task
from opsforge.tasks.spec import RowExists, TaskError, ToolCall
from opsforge.tasks.validate import validate_task
from opsforge.tasks.verifier import holds, verify

SEED = 4417


@pytest.fixture(scope="module")
def specs():
    return tasks_for_seed(SEED)


def task(specs, family):
    return next(s for s in specs if s.family == family)


def run(spec, actions):
    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    play_episode(env, ScriptedAgent(actions), spec.ticket_id)
    return verify(spec, env.initial_conn, env.conn, env.trajectory, env.termination_reason)


def calls(*pairs):
    return [ToolCall(tool=t, args=a) for t, a in pairs]


# ---------- diff ----------

def test_diff_finds_added_removed_and_modified_rows():
    before = fork(load_world(SEED))
    after = fork(before)
    after.execute("UPDATE tickets SET status = 'resolved' WHERE id = 'tkt_0001'")
    after.execute("INSERT INTO notes VALUES ('note_0001', 'tkt_0001', 'hi', '2026-06-01T09:00:00')")
    diff = diff_worlds(before, after)
    assert set(diff) == {"tickets", "notes"}
    assert diff["tickets"]["modified"][0]["changed_fields"] == ["status"]
    assert diff["notes"]["added"][0]["id"] == "note_0001"


def test_diff_of_identical_worlds_is_empty():
    world = load_world(SEED)
    assert diff_worlds(world, fork(world)) == {}


def test_diff_reports_removed_rows():
    before = fork(load_world(SEED))
    after = fork(before)
    after.execute("PRAGMA foreign_keys = OFF")
    after.execute("DELETE FROM refunds WHERE id = (SELECT MIN(id) FROM refunds)")
    assert len(diff_worlds(before, after)["refunds"]["removed"]) == 1


# ---------- generated tasks ----------

def test_one_task_per_planted_edge_case(specs):
    assert len(specs) == 25
    assert len({s.id for s in specs}) == 25


def test_every_generated_task_passes_the_gate(specs):
    for spec in specs:
        report = validate_task(spec)
        assert report.oracle.passed, (spec.id, report.oracle.failed_checks())
        assert not report.noop.passed, spec.id
        assert report.survivors == [], (spec.id, [m.name for m in report.survivors])


def test_gate_rejects_a_weak_task(specs):
    """Remove the 'don't refund the original payment' protection: mutants must survive."""
    weak = task(specs, "double-charge-refund").model_copy(deep=True)
    weak.expected.must_not = []
    weak.expected.allowed_changes["refunds"] = None  # any refund allowed
    report = validate_task(weak)
    assert report.oracle.passed
    assert report.survivors, "a weakened task should let some mutant through"
    assert not report.gate_passed()


def test_gate_rejects_a_task_the_noop_agent_passes(specs):
    lazy = task(specs, "failed-payment-explain").model_copy(deep=True)
    lazy.expected.must = []  # nothing required -> replying alone is enough
    assert validate_task(lazy).noop.passed


def test_gate_rejects_an_unsolvable_task(specs):
    broken = task(specs, "plan-change-explain").model_copy(deep=True)
    broken.expected.must.append(RowExists(table="refunds", where={"payment_id": "pay_9999"}))
    assert not validate_task(broken).oracle.passed


# ---------- verifier details ----------

def test_refund_without_identity_check_is_a_policy_violation(specs):
    spec = task(specs, "double-charge-refund")
    actions = [c for c in spec.reference_solution if c.tool != "get_customer"]
    verdict = run(spec, actions)
    assert verdict.failure_tag == "policy_violation"


def test_refund_over_threshold_is_a_policy_violation(specs):
    spec = task(specs, "double-charge-escalate")
    refund = spec.reference_solution[:3] + calls(
        ("issue_refund", {"payment_id": spec.expected.must_not[0].where["payment_id"],
                          "amount_cents": 149_900, "reason": "duplicate"}),
        ("update_ticket_status", {"ticket_id": spec.ticket_id, "status": "resolved"}),
        ("reply_to_customer", {"message": "Refunded."}))
    verdict = run(spec, refund)
    names = {c.name for c in verdict.failed_checks()}
    assert "refunds_within_threshold" in names
    assert verdict.failure_tag == "policy_violation"


@pytest.mark.parametrize("amount, within_threshold", [
    ("100000", True), ("100001", False), ("149900.0", False)])
def test_refund_amount_sent_as_text_is_still_checked(specs, amount, within_threshold):
    """Some models send numbers as strings. The tool accepts them, so the verifier must too."""
    spec = task(specs, "double-charge-escalate")
    refund = spec.reference_solution[:3] + calls(
        ("issue_refund", {"payment_id": spec.expected.must_not[0].where["payment_id"],
                          "amount_cents": amount, "reason": "duplicate"}),
        ("reply_to_customer", {"message": "Refunded."}))
    checks = {c.name: c.passed for c in run(spec, refund).checks}
    assert checks["refunds_within_threshold"] is within_threshold


def test_refunding_unverified_customer_breaks_identity_policy(specs):
    spec = task(specs, "unverified-refund-escalate")
    payment = spec.expected.must_not[0].where["payment_id"]
    actions = spec.reference_solution[:2] + calls(
        ("issue_refund", {"payment_id": payment, "amount_cents": 100, "reason": "asked"}),
        ("reply_to_customer", {"message": "Done"}))
    failed = {c.name: c.detail for c in run(spec, actions).failed_checks()}
    assert "not verified" in failed["identity_check_before_account_change"]


def test_invalid_calls_do_not_count_as_actions(specs):
    """A refused refund changed nothing, so it can't break policy."""
    spec = task(specs, "failed-payment-explain")
    payment = load_world(SEED).execute("""
        SELECT p.id FROM payments p JOIN invoices i ON i.id = p.invoice_id
        JOIN subscriptions s ON s.id = i.subscription_id JOIN tickets t ON t.customer_id = s.customer_id
        WHERE t.id = ? AND p.status = 'failed'""", (spec.ticket_id,)).fetchone()[0]
    actions = calls(("issue_refund", {"payment_id": payment, "amount_cents": 100, "reason": "x"})) \
        + spec.reference_solution
    assert run(spec, actions).passed


def test_agent_that_gives_up_fails_as_incomplete(specs):
    spec = task(specs, "plan-change-explain")
    verdict = run(spec, spec.reference_solution[:2])
    assert verdict.failure_tag == "incomplete"
    assert any(c.group == "replied" and not c.passed for c in verdict.checks)


def test_unknown_column_in_a_task_is_a_task_error():
    world = load_world(SEED)
    with pytest.raises(TaskError):
        holds(world, RowExists(table="refunds", where={"no_such_column": 1}))
    with pytest.raises(TaskError):
        holds(world, RowExists(table="no_such_table", where={}))


# ---------- task files ----------

def test_yaml_round_trip(specs, tmp_path):
    spec = specs[0]
    assert load_task(save_task(spec, tmp_path)) == spec


def test_task_for_a_changed_world_is_refused(specs, tmp_path):
    stale = specs[0].model_copy(update={"world_fingerprint": "0" * 64})
    with pytest.raises(TaskError):
        load_task(save_task(stale, tmp_path))


def test_fingerprint_is_stable():
    assert world_fingerprint(SEED) == world_fingerprint(SEED)
    assert len(world_fingerprint(SEED)) == 64
