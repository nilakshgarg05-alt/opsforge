"""
World invariants: rules every generated world must satisfy.

The schema already enforces single-row rules (CHECK, UNIQUE, NOT NULL,
REFERENCES). The rules here compare several rows or tables, which a
SQLite CHECK constraint cannot do, so each one is a SELECT that returns
the rows that BREAK the rule. Empty result = rule holds.

Note what is deliberately NOT an invariant: the total of successful
payments on an invoice may exceed the invoice amount. That is a planted
"double charge" bug for the agent to find, not a broken world.
"""

from __future__ import annotations

import sqlite3

# name -> query returning offending rows
INVARIANTS: dict[str, str] = {
    "payment_at_most_invoice": """
        SELECT p.id, p.amount_cents, i.amount_cents
        FROM payments p JOIN invoices i ON i.id = p.invoice_id
        WHERE p.amount_cents > i.amount_cents
    """,
    "refunds_at_most_payment": """
        SELECT p.id, p.amount_cents, SUM(r.amount_cents)
        FROM payments p JOIN refunds r ON r.payment_id = p.id
        GROUP BY p.id
        HAVING SUM(r.amount_cents) > p.amount_cents
    """,
    "refund_only_on_succeeded_payment": """
        SELECT r.id, p.id, p.status
        FROM refunds r JOIN payments p ON p.id = r.payment_id
        WHERE p.status != 'succeeded'
    """,
    "refund_after_payment": """
        SELECT r.id, r.created_at, p.paid_at
        FROM refunds r JOIN payments p ON p.id = r.payment_id
        WHERE r.created_at < p.paid_at
    """,
    "invoice_not_before_subscription_start": """
        SELECT i.id, i.period_start, s.started_at
        FROM invoices i JOIN subscriptions s ON s.id = i.subscription_id
        WHERE i.period_start < s.started_at
    """,
    "invoice_period_positive": """
        SELECT id, period_start, period_end
        FROM invoices
        WHERE period_end <= period_start
    """,
    "subscription_not_before_customer_created": """
        SELECT s.id, s.started_at, c.created_at
        FROM subscriptions s JOIN customers c ON c.id = s.customer_id
        WHERE s.started_at < date(c.created_at)
    """,
    "paid_invoice_has_succeeded_payment": """
        SELECT i.id
        FROM invoices i
        WHERE i.status = 'paid'
          AND NOT EXISTS (SELECT 1 FROM payments p
                          WHERE p.invoice_id = i.id AND p.status = 'succeeded')
    """,
}

# Foreign keys are checked with SQLite's built-in PRAGMA instead of a query.
FOREIGN_KEY_CHECK = "foreign_keys_resolve"
ALL_INVARIANT_NAMES = [FOREIGN_KEY_CHECK, *INVARIANTS]


class InvariantError(Exception):
    """Raised when a world breaks one or more invariants."""


def check_invariants(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    """Run every check. Returns {invariant_name: offending_rows} for failures only."""
    violations: dict[str, list[tuple]] = {}

    # Returns (table, rowid, parent_table, fk_index) for every dangling reference.
    dangling = conn.execute("PRAGMA foreign_key_check").fetchall()
    if dangling:
        violations[FOREIGN_KEY_CHECK] = dangling

    for name, sql in INVARIANTS.items():
        rows = conn.execute(sql).fetchall()
        if rows:
            violations[name] = rows
    return violations


def assert_invariants(conn: sqlite3.Connection) -> None:
    """Raise InvariantError with a readable report if any invariant fails."""
    violations = check_invariants(conn)
    if violations:
        lines = [f"  {name}: {len(rows)} bad row(s), e.g. {rows[:3]}"
                 for name, rows in violations.items()]
        raise InvariantError("World breaks invariants:\n" + "\n".join(lines))
