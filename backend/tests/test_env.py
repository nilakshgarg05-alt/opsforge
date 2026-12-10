"""
Tests for the environment: isolation, determinism, error handling, tools.
"""

import json
import re

import pytest

from opsforge.env.core import OpsforgeEnv
from opsforge.env.tools import TOOLS
from opsforge.world.generator import generate_world
from opsforge.world.invariants import check_invariants
from opsforge.world.policy import POLICY_TEXT, REFUND_ESCALATION_THRESHOLD_CENTS

SEED = 4417


@pytest.fixture(scope="module")
def manifest():
    return generate_world(SEED)[1]


def first_case(manifest, kind):
    return next(c for c in manifest["edge_cases"] if c["kind"] == kind)


@pytest.fixture
def double_charge(manifest):
    return first_case(manifest, "double_charge")


@pytest.fixture
def env():
    return OpsforgeEnv(seed=SEED)


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def refund_args(case, amount=None):
    return {"payment_id": case["duplicate_payment_id"],
            "amount_cents": case["amount_cents"] if amount is None else amount,
            "reason": "duplicate"}


# ---------- reset ----------

def test_reset_returns_ticket_policy_and_tools(env, double_charge):
    obs = env.reset(double_charge["ticket_id"])
    assert obs["ticket"]["id"] == double_charge["ticket_id"]
    assert "@" in obs["ticket"]["from"]
    assert obs["policy"] == POLICY_TEXT
    assert len(obs["tools"]) == len(TOOLS)


def test_reset_unknown_ticket_raises(env):
    with pytest.raises(ValueError):
        env.reset("tkt_9999")


def test_tool_schemas_are_json_with_parameters(env, double_charge):
    for schema in env.reset(double_charge["ticket_id"])["tools"]:
        json.dumps(schema)  # must be serialisable to send to the LLM
        assert schema["function"]["parameters"]["type"] == "object"


# ---------- isolation ----------

def test_episodes_do_not_share_state(double_charge):
    a, b = OpsforgeEnv(seed=SEED), OpsforgeEnv(seed=SEED)
    a.reset(double_charge["ticket_id"])
    b.reset(double_charge["ticket_id"])
    a.step("issue_refund", refund_args(double_charge))
    assert count(a.conn, "refunds") == count(b.conn, "refunds") + 1


def test_seed_world_is_never_modified(env, double_charge):
    env.reset(double_charge["ticket_id"])
    before = count(env.initial_conn, "refunds")
    env.step("issue_refund", refund_args(double_charge))
    assert count(env.initial_conn, "refunds") == before


def test_reset_starts_fresh(env, double_charge):
    env.reset(double_charge["ticket_id"])
    env.step("issue_refund", refund_args(double_charge))
    env.reset(double_charge["ticket_id"])
    assert count(env.conn, "refunds") == count(env.initial_conn, "refunds")


# ---------- determinism ----------

def test_same_actions_give_identical_final_world(double_charge):
    dumps = []
    for _ in range(2):
        env = OpsforgeEnv(seed=SEED)
        env.reset(double_charge["ticket_id"])
        env.step("issue_refund", refund_args(double_charge))
        env.step("add_ticket_note", {"ticket_id": double_charge["ticket_id"], "body": "done"})
        dumps.append("\n".join(env.conn.iterdump()))
    assert dumps[0] == dumps[1]


# ---------- agent mistakes never crash ----------

@pytest.mark.parametrize("args, code", [
    ({"customer_id": 5}, "invalid_args"),                      # wrong type
    ({}, "invalid_args"),                                      # missing argument
    ({"customer_id": "cus_0001", "extra": 1}, "invalid_args"),  # unknown argument
    ("not a dict", "invalid_args"),                            # not even an object
    ({"customer_id": "cus_9999"}, "not_found"),                # well-formed, no such row
])
def test_bad_calls_return_structured_errors(env, double_charge, args, code):
    env.reset(double_charge["ticket_id"])
    result = env.step("get_customer", args)
    assert result.info["valid"] is False
    assert result.observation["error"]["code"] == code
    assert not result.done


def test_unknown_tool(env, double_charge):
    env.reset(double_charge["ticket_id"])
    result = env.step("delete_everything", {})
    assert result.observation["error"]["code"] == "unknown_tool"


# ---------- hard business rules ----------

def test_refund_more_than_paid_is_refused_and_changes_nothing(env, double_charge):
    env.reset(double_charge["ticket_id"])
    before = count(env.conn, "refunds")
    result = env.step("issue_refund", refund_args(double_charge, double_charge["amount_cents"] + 1))
    assert result.observation["error"]["code"] == "refund_exceeds_payment"
    assert count(env.conn, "refunds") == before


def test_two_partial_refunds_cannot_exceed_payment(env, double_charge):
    env.reset(double_charge["ticket_id"])
    half = double_charge["amount_cents"] // 2
    assert env.step("issue_refund", refund_args(double_charge, half)).info["valid"]
    rest = double_charge["amount_cents"] - half
    assert not env.step("issue_refund", refund_args(double_charge, rest + 1)).info["valid"]
    assert env.step("issue_refund", refund_args(double_charge, rest)).info["valid"]


def test_failed_payment_cannot_be_refunded(env, manifest):
    case = first_case(manifest, "failed_payment")
    env.reset(case["ticket_id"])
    result = env.step("issue_refund", {"payment_id": case["failed_payment_id"],
                                       "amount_cents": 100, "reason": "test"})
    assert result.observation["error"]["code"] == "payment_not_refundable"


def test_policy_is_not_enforced_by_the_environment(env, manifest):
    """An unverified customer's refund goes through: judging that is the verifier's job."""
    case = first_case(manifest, "unverified_email")
    env.reset(case["ticket_id"])
    result = env.step("issue_refund", {"payment_id": case["payment_id"],
                                       "amount_cents": case["amount_cents"], "reason": "asked"})
    assert result.info["valid"]


# ---------- write tools ----------

def test_write_tools_are_audited_with_simulated_time(env, double_charge):
    env.reset(double_charge["ticket_id"])
    env.step("get_customer", {"customer_id": double_charge["customer_id"]})  # read: not logged
    env.step("issue_refund", refund_args(double_charge))                     # write: logged
    rows = env.conn.execute("SELECT step_idx, tool, ts FROM audit_log").fetchall()
    assert rows == [(2, "issue_refund", "2026-06-01T09:02:00")]


def test_escalate_sets_status_and_adds_note(env, double_charge):
    ticket_id = double_charge["ticket_id"]
    env.reset(ticket_id)
    env.step("escalate_to_human", {"ticket_id": ticket_id, "reason": "over limit"})
    status = env.conn.execute("SELECT status FROM tickets WHERE id = ?", (ticket_id,)).fetchone()[0]
    assert status == "escalated"
    assert count(env.conn, "notes") == 1


def test_change_plan_with_proration_keeps_world_valid(env, double_charge):
    env.reset(double_charge["ticket_id"])
    sub = env.step("get_customer", {"customer_id": double_charge["customer_id"]}) \
             .observation["subscriptions"][0]
    target = "plan_enterprise" if sub["plan_id"] != "plan_enterprise" else "plan_starter"
    result = env.step("change_plan", {"subscription_id": sub["id"], "plan_id": target,
                                      "prorate": True})
    assert result.info["valid"]
    assert check_invariants(env.conn) == {}


def test_change_to_same_plan_is_refused(env, double_charge):
    env.reset(double_charge["ticket_id"])
    sub = env.step("get_customer", {"customer_id": double_charge["customer_id"]}) \
             .observation["subscriptions"][0]
    result = env.step("change_plan", {"subscription_id": sub["id"], "plan_id": sub["plan_id"],
                                      "prorate": False})
    assert result.observation["error"]["code"] == "no_change"


# ---------- episode end ----------

def test_reply_ends_episode(env, double_charge):
    env.reset(double_charge["ticket_id"])
    result = env.step("reply_to_customer", {"message": "Done."})
    assert result.done and env.termination_reason == "replied"
    with pytest.raises(RuntimeError):
        env.step("get_customer", {"customer_id": "cus_0001"})


def test_invalid_reply_does_not_end_episode(env, double_charge):
    env.reset(double_charge["ticket_id"])
    assert not env.step("reply_to_customer", {"message": ""}).done


def test_max_steps_ends_episode(double_charge):
    env = OpsforgeEnv(seed=SEED, max_steps=3)
    env.reset(double_charge["ticket_id"])
    results = [env.step("get_customer", {"customer_id": "cus_0001"}) for _ in range(3)]
    assert [r.done for r in results] == [False, False, True]
    assert env.termination_reason == "max_steps"


# ---------- policy text and code agree ----------

def test_policy_text_states_the_threshold_used_in_code():
    dollars = f"${REFUND_ESCALATION_THRESHOLD_CENTS / 100:,.2f}"
    assert dollars in POLICY_TEXT
    assert re.search(r"escalate_to_human", POLICY_TEXT)
