"""
Tests for the world generator and its invariants.

Three groups:
  1. Determinism: same seed -> identical world; different seed -> different world.
  2. Validity: generated worlds pass every invariant, and every planted edge case exists.
  3. The checks themselves: for each invariant we break a valid world on purpose
     and confirm the invariant notices. A check that never fails is useless.
"""

import sqlite3

import pytest

from opsforge.world.generator import EDGE_CASE_KINDS, generate_world
from opsforge.world.invariants import (
    ALL_INVARIANT_NAMES,
    InvariantError,
    assert_invariants,
    check_invariants,
)

SEED = 4417


@pytest.fixture(scope="module")
def world():
    """One world shared by the read-only tests (generation is the slow part)."""
    return generate_world(SEED, n_customers=50)


def copy_world(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Private copy so a test that breaks the world doesn't affect other tests."""
    copy = sqlite3.connect(":memory:")
    conn.backup(copy)
    copy.execute("PRAGMA foreign_keys = ON")
    return copy


def dump(conn: sqlite3.Connection) -> str:
    """The whole database as SQL text: an easy way to compare two worlds exactly."""
    return "\n".join(conn.iterdump())


# ---------- 1. determinism ----------

def test_same_seed_gives_identical_world():
    conn_a, manifest_a = generate_world(SEED)
    conn_b, manifest_b = generate_world(SEED)
    assert dump(conn_a) == dump(conn_b)
    assert manifest_a == manifest_b


def test_different_seeds_give_different_worlds():
    conn_a, _ = generate_world(1)
    conn_b, _ = generate_world(2)
    assert dump(conn_a) != dump(conn_b)


# ---------- 2. validity ----------

@pytest.mark.parametrize("seed", range(20))
def test_invariants_hold_for_many_seeds(seed):
    conn, _ = generate_world(seed)
    assert check_invariants(conn) == {}


@pytest.mark.parametrize("n_customers", [10, 200])
def test_invariants_hold_at_small_and_large_scale(n_customers):
    conn, _ = generate_world(SEED, n_customers=n_customers)
    assert check_invariants(conn) == {}


def test_too_few_customers_is_rejected():
    with pytest.raises(ValueError):
        generate_world(SEED, n_customers=5)


def test_every_edge_case_kind_is_planted(world):
    _, manifest = world
    kinds = [case["kind"] for case in manifest["edge_cases"]]
    for kind in EDGE_CASE_KINDS:
        assert kinds.count(kind) == 50 // 10


def test_edge_cases_are_really_in_the_database(world):
    conn, manifest = world

    def one(sql, *params):
        return conn.execute(sql, params).fetchone()[0]

    for case in manifest["edge_cases"]:
        # Every edge case comes with an open ticket the agent can be given.
        assert one("SELECT status FROM tickets WHERE id = ?", case["ticket_id"]) == "open"

        if case["kind"] == "double_charge":
            assert one("SELECT COUNT(*) FROM payments WHERE invoice_id = ? "
                       "AND status = 'succeeded'", case["invoice_id"]) == 2
        elif case["kind"] == "failed_payment":
            assert one("SELECT status FROM payments WHERE id = ?",
                       case["failed_payment_id"]) == "failed"
            assert one("SELECT status FROM subscriptions WHERE id = ?",
                       case["subscription_id"]) == "past_due"
        elif case["kind"] == "plan_change":
            assert one("SELECT plan_id FROM subscriptions WHERE id = ?",
                       case["subscription_id"]) == case["new_plan_id"]
            assert one("SELECT amount_cents FROM invoices WHERE id = ?",
                       case["proration_invoice_id"]) == case["prorated_cents"]
        elif case["kind"] == "unverified_email":
            assert one("SELECT verified FROM customers WHERE id = ?", case["customer_id"]) == 0
        elif case["kind"] == "duplicate_account":
            names = conn.execute(
                "SELECT name FROM customers WHERE id IN (?, ?)",
                (case["customer_id"], case["duplicate_customer_id"])).fetchall()
            assert names[0] == names[1]


# ---------- 3. each invariant catches a violation ----------

# SQL that breaks exactly the named rule in an otherwise valid world.
BREAKERS = {
    # FK enforcement must be off, or SQLite itself would reject the orphan row.
    "foreign_keys_resolve": """
        PRAGMA foreign_keys = OFF;
        INSERT INTO notes (id, ticket_id, body, created_at)
        VALUES ('note_x', 'tkt_missing', 'orphan', '2026-01-01T00:00:00');
    """,
    "payment_at_most_invoice": """
        UPDATE payments SET amount_cents = amount_cents + 1
        WHERE id = (SELECT MIN(id) FROM payments);
    """,
    "refunds_at_most_payment": """
        INSERT INTO refunds (id, payment_id, amount_cents, reason, created_at)
        SELECT 'ref_x', id, amount_cents + 1, 'test', paid_at
        FROM payments WHERE status = 'succeeded' LIMIT 1;
    """,
    "refund_only_on_succeeded_payment": """
        INSERT INTO refunds (id, payment_id, amount_cents, reason, created_at)
        SELECT 'ref_x', id, 1, 'test', paid_at
        FROM payments WHERE status = 'failed' LIMIT 1;
    """,
    "refund_after_payment": """
        INSERT INTO refunds (id, payment_id, amount_cents, reason, created_at)
        SELECT 'ref_x', id, 1, 'test', '2000-01-01T00:00:00'
        FROM payments WHERE status = 'succeeded' LIMIT 1;
    """,
    "invoice_not_before_subscription_start": """
        UPDATE invoices SET period_start = '2000-01-01'
        WHERE id = (SELECT MIN(id) FROM invoices);
    """,
    "invoice_period_positive": """
        UPDATE invoices SET period_end = period_start
        WHERE id = (SELECT MIN(id) FROM invoices);
    """,
    "subscription_not_before_customer_created": """
        UPDATE customers SET created_at = '2099-01-01T00:00:00'
        WHERE id = (SELECT MIN(id) FROM customers);
    """,
    "paid_invoice_has_succeeded_payment": """
        UPDATE payments SET status = 'failed'
        WHERE invoice_id = (SELECT MIN(id) FROM invoices);
    """,
}


def test_every_invariant_has_a_breaker():
    assert sorted(BREAKERS) == sorted(ALL_INVARIANT_NAMES)


@pytest.mark.parametrize("name", sorted(BREAKERS))
def test_invariant_catches_its_violation(world, name):
    conn = copy_world(world[0])
    assert check_invariants(conn) == {}  # starts valid
    conn.executescript(BREAKERS[name])
    assert name in check_invariants(conn)
    with pytest.raises(InvariantError):
        assert_invariants(conn)
