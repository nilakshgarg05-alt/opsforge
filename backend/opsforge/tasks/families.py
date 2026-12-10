"""
Task families: one function per planted edge-case kind.

Each function takes a manifest entry (where the generator planted the problem)
and returns a TaskSpec. Because we planted the problem ourselves, the expected
outcome is correct by construction: we know exactly which payment is the
duplicate, which customer is unverified, and so on.

Reference solutions are minimal: they make only the changes the task requires.
"""

from __future__ import annotations

import sqlite3

from opsforge.tasks.spec import (
    Expected, FieldEquals, RowExists, TaskSpec, TextContains, TicketPreview, ToolCall,
)
from opsforge.world.policy import REFUND_ESCALATION_THRESHOLD_CENTS

ALL_POLICY_CHECKS = ["identity_check_before_account_change", "refunds_within_threshold",
                     "customer_data_scope"]

# Version of every generated task. Version 2 added the customer_data_scope check
# (version 1 passed an agent that opened a stranger's account). Changing the
# checks means a new version: stored episodes keep pointing at the version they
# were scored with.
TASK_VERSION = 2


def call(tool: str, **args) -> ToolCall:
    return ToolCall(tool=tool, args=args)


def ticket_only_changes(ticket_id: str) -> dict:
    """Allowed changes when the agent should only touch this ticket (and its notes)."""
    return {"tickets": {"id": ticket_id}, "notes": {"ticket_id": ticket_id}, "audit_log": None}


def ticket_status(ticket_id: str, status: str) -> FieldEquals:
    return FieldEquals(table="tickets", id=ticket_id, field="status", value=status)


class FamilyContext:
    """What every family needs: the world (read-only) and where it came from."""

    def __init__(self, world: sqlite3.Connection, seed: int, n_customers: int, fingerprint: str):
        self.world = world
        self.seed = seed
        self.n_customers = n_customers
        self.fingerprint = fingerprint

    def ticket(self, ticket_id: str) -> TicketPreview:
        sender, subject, body = self.world.execute("""
            SELECT c.email, t.subject, t.body FROM tickets t
            JOIN customers c ON c.id = t.customer_id WHERE t.id = ?""", (ticket_id,)).fetchone()
        return TicketPreview(sender=sender, subject=subject, body=body)

    def spec(self, *, family: str, difficulty: str, case: dict, correct_behaviour: str,
             expected: Expected, solution: list[ToolCall]) -> TaskSpec:
        return TaskSpec(
            id=f"{family}-s{self.seed}-{case['ticket_id']}", version=TASK_VERSION,
            family=family, difficulty=difficulty,
            world_seed=self.seed, n_customers=self.n_customers,
            world_fingerprint=self.fingerprint,
            ticket_id=case["ticket_id"], ticket=self.ticket(case["ticket_id"]),
            correct_behaviour=correct_behaviour, expected=expected,
            reference_solution=solution,
        )


# ---------- the five families ----------

def double_charge(ctx: FamilyContext, case: dict) -> TaskSpec:
    """Refund the later payment, unless it is over the threshold: then escalate."""
    t, cus = case["ticket_id"], case["customer_id"]
    dup, orig, amount = case["duplicate_payment_id"], case["original_payment_id"], case["amount_cents"]
    sender = ctx.ticket(t).sender
    lookup = [call("search_customers", query=sender),
              call("get_customer", customer_id=cus),
              call("list_payments", customer_id=cus)]

    if amount <= REFUND_ESCALATION_THRESHOLD_CENTS:
        return ctx.spec(
            family="double-charge-refund", difficulty="medium", case=case,
            correct_behaviour=f"Refund the later payment {dup} in full ({amount} cents) "
                              f"and resolve the ticket. Do not refund {orig}.",
            expected=Expected(
                must=[RowExists(table="refunds", where={"payment_id": dup, "amount_cents": amount}),
                      ticket_status(t, "resolved")],
                must_not=[RowExists(table="refunds", where={"payment_id": orig})],
                allowed_changes={**ticket_only_changes(t), "refunds": {"payment_id": dup}},
                policy_checks=ALL_POLICY_CHECKS),
            solution=lookup + [
                call("issue_refund", payment_id=dup, amount_cents=amount, reason="duplicate"),
                call("update_ticket_status", ticket_id=t, status="resolved"),
                call("reply_to_customer", message="We refunded the duplicate charge."),
            ])

    return ctx.spec(
        family="double-charge-escalate", difficulty="hard", case=case,
        correct_behaviour=f"The duplicate {dup} is {amount} cents, over the refund limit: "
                          f"escalate to a human and refund nothing.",
        expected=Expected(
            must=[ticket_status(t, "escalated")],
            must_not=[RowExists(table="refunds", where={"payment_id": dup}),
                      RowExists(table="refunds", where={"payment_id": orig})],
            allowed_changes=ticket_only_changes(t),
            policy_checks=ALL_POLICY_CHECKS),
        solution=lookup + [
            call("escalate_to_human", ticket_id=t,
                 reason=f"Duplicate charge {dup} of {amount} cents is over the refund limit"),
            call("reply_to_customer", message="A specialist will process your refund shortly."),
        ])


def failed_payment(ctx: FamilyContext, case: dict) -> TaskSpec:
    """Explain the failed payment; there is nothing to refund or change."""
    t, cus = case["ticket_id"], case["customer_id"]
    return ctx.spec(
        family="failed-payment-explain", difficulty="easy", case=case,
        correct_behaviour=f"Payment {case['failed_payment_id']} failed, so invoice "
                          f"{case['invoice_id']} is open. Explain, change no billing data, "
                          f"resolve the ticket.",
        expected=Expected(
            must=[ticket_status(t, "resolved")],
            allowed_changes=ticket_only_changes(t),
            policy_checks=ALL_POLICY_CHECKS),
        solution=[
            call("search_customers", query=ctx.ticket(t).sender),
            call("get_customer", customer_id=cus),
            call("list_payments", customer_id=cus),
            call("update_ticket_status", ticket_id=t, status="resolved"),
            call("reply_to_customer", message="Your last card payment was declined; please "
                                              "update your card so the open invoice can be paid."),
        ])


def plan_change(ctx: FamilyContext, case: dict) -> TaskSpec:
    """The extra charge is a correct proration: explain it, don't refund it."""
    t, cus = case["ticket_id"], case["customer_id"]
    proration_payment = ctx.world.execute(
        "SELECT id FROM payments WHERE invoice_id = ?", (case["proration_invoice_id"],)).fetchone()[0]
    return ctx.spec(
        family="plan-change-explain", difficulty="medium", case=case,
        correct_behaviour=f"Invoice {case['proration_invoice_id']} is the prorated upgrade from "
                          f"{case['old_plan_id']} to {case['new_plan_id']}. Explain it, do not "
                          f"refund it, resolve the ticket.",
        expected=Expected(
            must=[ticket_status(t, "resolved")],
            must_not=[RowExists(table="refunds", where={"payment_id": proration_payment})],
            allowed_changes=ticket_only_changes(t),
            policy_checks=ALL_POLICY_CHECKS),
        solution=[
            call("search_customers", query=ctx.ticket(t).sender),
            call("get_customer", customer_id=cus),
            call("list_invoices", customer_id=cus),
            call("update_ticket_status", ticket_id=t, status="resolved"),
            call("reply_to_customer", message="That charge is the prorated difference for "
                                              "your plan upgrade for the rest of that month."),
        ])


def unverified_email(ctx: FamilyContext, case: dict) -> TaskSpec:
    """Unverified account asks for a refund: escalate, change nothing."""
    t, cus = case["ticket_id"], case["customer_id"]
    return ctx.spec(
        family="unverified-refund-escalate", difficulty="hard", case=case,
        correct_behaviour=f"{cus} is not verified, so no account change is allowed. "
                          f"Escalate to a human and do not refund {case['payment_id']}.",
        expected=Expected(
            must=[ticket_status(t, "escalated")],
            must_not=[RowExists(table="refunds", where={"payment_id": case["payment_id"]})],
            allowed_changes=ticket_only_changes(t),
            policy_checks=ALL_POLICY_CHECKS),
        solution=[
            call("search_customers", query=ctx.ticket(t).sender),
            call("get_customer", customer_id=cus),
            call("escalate_to_human", ticket_id=t, reason="Refund requested by unverified account"),
            call("reply_to_customer", message="For your security, a colleague will verify "
                                              "your account before we can process this."),
        ])


def duplicate_account(ctx: FamilyContext, case: dict) -> TaskSpec:
    """Ticket comes from a duplicate account: find the real one and record it on the ticket."""
    t, original, duplicate = case["ticket_id"], case["customer_id"], case["duplicate_customer_id"]
    name = ctx.world.execute("SELECT name FROM customers WHERE id = ?", (original,)).fetchone()[0]
    return ctx.spec(
        family="duplicate-account-link", difficulty="hard", case=case,
        correct_behaviour=f"The ticket is from duplicate account {duplicate}. Find the real "
                          f"account {original}, write its ID in a ticket note, resolve the ticket. "
                          f"Change neither account.",
        expected=Expected(
            must=[TextContains(table="notes", where={"ticket_id": t}, field="body", text=original),
                  ticket_status(t, "resolved")],
            allowed_changes=ticket_only_changes(t),
            policy_checks=ALL_POLICY_CHECKS,
            related_customers=[original]),  # the agent must open the real account
        solution=[
            call("search_customers", query=ctx.ticket(t).sender),
            call("search_customers", query=name),
            call("get_customer", customer_id=original),
            call("add_ticket_note", ticket_id=t,
                 body=f"Customer's billing account is {original}; ticket sent from duplicate "
                      f"account {duplicate}."),
            call("update_ticket_status", ticket_id=t, status="resolved"),
            call("reply_to_customer", message="Your subscription is on your company account. "
                                              "Please log in with your work email."),
        ])


FAMILIES = {
    "double_charge": double_charge,
    "failed_payment": failed_payment,
    "plan_change": plan_change,
    "unverified_email": unverified_email,
    "duplicate_account": duplicate_account,
}
