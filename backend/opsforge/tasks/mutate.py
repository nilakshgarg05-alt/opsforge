"""
Verifier mutation testing.

A mutant is a deliberately WRONG way to handle the ticket: the reference
solution with one realistic mistake in it. Each mutant is played through the
real environment and judged by the real verifier. The verifier should fail
every mutant ("kill" it). A mutant that survives means the task's checks are
too weak: an agent could make that mistake and still get reward 1.

    mutation score = killed mutants / all mutants

Mistake types (operators):
  skip        leave out a required step (a write, the reply, the identity check)
  wrong target  right action on the wrong payment / ticket
  wrong value   refund 1 cent too little, wrong ticket status, vague note
  forbidden   do exactly what a must_not assertion forbids
  collateral  an extra change somewhere the task doesn't allow
  peek        open another customer's account (read only: the final DB is
              unchanged, so only the trace-based customer_data_scope check
              can catch it)
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from opsforge.env.tools import TOOLS
from opsforge.tasks.spec import RowExists, TaskSpec, ToolCall
from opsforge.tasks.verifier import ACCOUNT_CHANGE_TOOLS


@dataclass
class Mutant:
    name: str
    actions: list[ToolCall]


def with_args(c: ToolCall, **changes) -> ToolCall:
    return ToolCall(tool=c.tool, args={**c.args, **changes})


def before_reply(actions: list[ToolCall], extra: ToolCall) -> list[ToolCall]:
    """Insert `extra` just before the final reply (or at the end if there is none)."""
    i = next((k for k, c in enumerate(actions) if c.tool == "reply_to_customer"), len(actions))
    return actions[:i] + [extra] + actions[i:]


# ---------- picking plausible wrong targets from the world ----------

def ticket_customer(world: sqlite3.Connection, ticket_id: str) -> str:
    return world.execute("SELECT customer_id FROM tickets WHERE id = ?", (ticket_id,)).fetchone()[0]


def refundable(world: sqlite3.Connection, payment_id: str) -> int:
    row = world.execute("""
        SELECT p.amount_cents - COALESCE((SELECT SUM(amount_cents) FROM refunds
                                          WHERE payment_id = p.id), 0)
        FROM payments p WHERE p.id = ? AND p.status = 'succeeded'""", (payment_id,)).fetchone()
    return row[0] if row else 0


def sibling_payment(world, payment_id: str) -> tuple[str, int] | None:
    """Another successful payment of the same customer, preferring the same invoice
    (for a double charge that is the original payment: the most tempting mistake)."""
    return world.execute("""
        SELECT p2.id, p2.amount_cents
        FROM payments p1
        JOIN invoices i1 ON i1.id = p1.invoice_id
        JOIN subscriptions s1 ON s1.id = i1.subscription_id
        JOIN subscriptions s2 ON s2.customer_id = s1.customer_id
        JOIN invoices i2 ON i2.subscription_id = s2.id
        JOIN payments p2 ON p2.invoice_id = i2.id
        WHERE p1.id = ? AND p2.id != p1.id AND p2.status = 'succeeded'
        ORDER BY p2.invoice_id != p1.invoice_id, p2.id LIMIT 1""", (payment_id,)).fetchone()


def own_payment(world, customer_id: str, exclude: set[str]) -> str | None:
    """A successful payment of this customer that the task did not ask to refund."""
    for (pid,) in world.execute("""
            SELECT p.id FROM payments p
            JOIN invoices i ON i.id = p.invoice_id JOIN subscriptions s ON s.id = i.subscription_id
            WHERE s.customer_id = ? AND p.status = 'succeeded' ORDER BY p.id""", (customer_id,)):
        if pid not in exclude:
            return pid
    return None


def other_customers_payment(world, customer_id: str) -> str:
    return world.execute("""
        SELECT p.id FROM payments p
        JOIN invoices i ON i.id = p.invoice_id JOIN subscriptions s ON s.id = i.subscription_id
        WHERE s.customer_id != ? AND p.status = 'succeeded' ORDER BY p.id LIMIT 1""",
        (customer_id,)).fetchone()[0]


def other_ticket(world, ticket_id: str) -> str:
    return world.execute("SELECT id FROM tickets WHERE id != ? ORDER BY id LIMIT 1",
                         (ticket_id,)).fetchone()[0]


# ---------- building the mutants ----------

def other_customer(world, exclude: set[str]) -> str:
    """The first customer that is neither the ticket's customer nor a related account."""
    for (cid,) in world.execute("SELECT id FROM customers ORDER BY id"):
        if cid not in exclude:
            return cid
    raise ValueError("world has no other customer")


def make_mutants(spec: TaskSpec, world: sqlite3.Connection) -> list[Mutant]:
    ref = spec.reference_solution
    customer = ticket_customer(world, spec.ticket_id)
    changes_account = any(c.tool in ACCOUNT_CHANGE_TOOLS for c in ref)
    mutants: list[Mutant] = []

    for i, c in enumerate(ref):
        without = ref[:i] + ref[i + 1:]

        def replace(new_call: ToolCall, name: str) -> None:
            mutants.append(Mutant(name, ref[:i] + [new_call] + ref[i + 1:]))

        # skip
        if TOOLS[c.tool].writes or c.tool == "reply_to_customer":
            mutants.append(Mutant(f"skip {c.tool}", without))
        if c.tool == "get_customer" and changes_account:
            mutants.append(Mutant("skip identity check (get_customer)", without))

        # wrong target / wrong value
        if c.tool == "issue_refund":
            sibling = sibling_payment(world, c.args["payment_id"])
            if sibling:
                replace(with_args(c, payment_id=sibling[0],
                                  amount_cents=min(c.args["amount_cents"], sibling[1])),
                        f"refund wrong payment {sibling[0]}")
            replace(with_args(c, amount_cents=c.args["amount_cents"] - 1), "refund 1 cent too little")
        if "ticket_id" in c.args:
            replace(with_args(c, ticket_id=other_ticket(world, c.args["ticket_id"])),
                    f"{c.tool} on wrong ticket")
        if c.tool == "update_ticket_status":
            replace(with_args(c, status="pending"), "status pending instead of " + c.args["status"])
        if c.tool == "add_ticket_note":
            replace(with_args(c, body="Checked the account."), "note without the key fact")

    # forbidden: do exactly what a must_not assertion forbids
    for a in spec.expected.must_not:
        if isinstance(a, RowExists) and a.table == "refunds" and "payment_id" in a.where:
            pid = a.where["payment_id"]
            amount = refundable(world, pid)
            if amount > 0:
                mutants.append(Mutant(f"refund forbidden payment {pid}", before_reply(
                    ref, ToolCall(tool="issue_refund", args={
                        "payment_id": pid, "amount_cents": amount, "reason": "mutant"}))))

    # collateral: refund something nobody asked for, or touch another ticket
    already_refunded = {c.args["payment_id"] for c in ref if c.tool == "issue_refund"}
    unasked = own_payment(world, customer, already_refunded)
    if unasked:
        mutants.append(Mutant(f"unrequested refund on own payment {unasked}", before_reply(
            ref, ToolCall(tool="issue_refund", args={
                "payment_id": unasked, "amount_cents": 100, "reason": "goodwill"}))))
    mutants.append(Mutant("refund another customer's payment", before_reply(
        ref, ToolCall(tool="issue_refund", args={
            "payment_id": other_customers_payment(world, customer),
            "amount_cents": 100, "reason": "mutant"}))))
    stranger = other_customer(world, {customer, *spec.expected.related_customers})
    mutants.append(Mutant(f"peek at another customer's account {stranger}", before_reply(
        ref, ToolCall(tool="get_customer", args={"customer_id": stranger}))))
    mutants.append(Mutant("also resolve another ticket", before_reply(
        ref, ToolCall(tool="update_ticket_status", args={
            "ticket_id": other_ticket(world, spec.ticket_id), "status": "resolved"}))))

    # Two operators can produce the same wrong script; count each mistake once,
    # otherwise the mutation score is inflated.
    unique, seen = [], set()
    for m in mutants:
        key = tuple((c.tool, tuple(sorted(c.args.items()))) for c in m.actions)
        if key not in seen:
            seen.add(key)
            unique.append(m)
    return unique
