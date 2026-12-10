"""
The agent's tools.

Each tool is two things:
  * a Pydantic model describing its arguments. It validates what the LLM sent
    AND produces the JSON schema the LLM is shown, so the two can't drift apart;
  * a plain function  fn(conn, args, now) -> dict  that runs against the episode DB.

Two kinds of rules, handled differently:
  * Hard rules of the world (unknown IDs, refunding more than was paid, refunding
    a failed payment): the tool refuses with a ToolError, like a real billing API.
  * Company policy (verify identity first, escalate refunds over $1,000): the tool
    does NOT enforce it. The agent is free to break policy and the verifier judges
    the action trace afterwards. If the environment blocked policy breaks, we could
    never measure how often agents break policy.

`now` is the environment's simulated clock (a fixed ISO timestamp per step),
used for created_at fields so episodes stay deterministic.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from opsforge.env.errors import ToolError
from opsforge.world.generator import add_months


# ---------- small DB helpers ----------

def fetch_all(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    """Run a query and return rows as dicts (column name -> value)."""
    cursor = conn.execute(sql, params)
    columns = [c[0] for c in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_one(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> dict | None:
    rows = fetch_all(conn, sql, params)
    return rows[0] if rows else None


def require(row: dict | None, kind: str, id_: str) -> dict:
    """Turn a missing row into a clear error for the agent."""
    if row is None:
        raise ToolError("not_found", f"No {kind} with id {id_}")
    return row


def next_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    """Next readable ID for `table`, e.g. ref_0008 after ref_0007."""
    start = len(prefix) + 2  # SQLite substr is 1-based; skip "ref_"
    biggest = conn.execute(
        f"SELECT MAX(CAST(substr(id, {start}) AS INTEGER)) FROM {table}").fetchone()[0]
    return f"{prefix}_{(biggest or 0) + 1:04d}"


def customer_exists(conn: sqlite3.Connection, customer_id: str) -> None:
    require(fetch_one(conn, "SELECT id FROM customers WHERE id = ?", (customer_id,)),
            "customer", customer_id)


# ---------- argument models ----------

class Args(BaseModel):
    # An argument name the tool doesn't have is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class SearchCustomersArgs(Args):
    query: str = Field(min_length=2, description="Email, or part of a name or company")


class CustomerIdArgs(Args):
    customer_id: str = Field(description="Customer ID, e.g. cus_0001")


class InvoiceIdArgs(Args):
    invoice_id: str = Field(description="Invoice ID, e.g. inv_0001")


class IssueRefundArgs(Args):
    payment_id: str = Field(description="Payment to refund, e.g. pay_0001")
    amount_cents: int = Field(gt=0, description="Amount to refund in cents ($12.50 = 1250)")
    reason: str = Field(min_length=1, max_length=200, description="Short reason, e.g. duplicate")


class ChangePlanArgs(Args):
    subscription_id: str = Field(description="Subscription ID, e.g. sub_0001")
    plan_id: str = Field(description="New plan: plan_starter, plan_pro, plan_business or plan_enterprise")
    prorate: bool = Field(description="If true and this is an upgrade, bill the prorated difference now")


class AddTicketNoteArgs(Args):
    ticket_id: str = Field(description="Ticket ID, e.g. tkt_0001")
    body: str = Field(min_length=1, max_length=2000, description="Internal note (customer can't see it)")


class UpdateTicketStatusArgs(Args):
    ticket_id: str = Field(description="Ticket ID")
    status: Literal["open", "pending", "resolved"] = Field(description="New status")


class EscalateArgs(Args):
    ticket_id: str = Field(description="Ticket ID")
    reason: str = Field(min_length=1, max_length=500, description="Why a human must handle this")


class ReplyArgs(Args):
    message: str = Field(min_length=1, max_length=4000, description="Final message to the customer")


# ---------- read tools ----------

def search_customers(conn, args: SearchCustomersArgs, now: str) -> dict:
    pattern = f"%{args.query}%"
    customers = fetch_all(conn, """
        SELECT id, name, email, company FROM customers
        WHERE email = ? COLLATE NOCASE OR email LIKE ? OR name LIKE ? OR company LIKE ?
        ORDER BY id LIMIT 10
    """, (args.query, pattern, pattern, pattern))
    return {"customers": customers, "count": len(customers)}


def get_customer(conn, args: CustomerIdArgs, now: str) -> dict:
    customer = require(fetch_one(conn, "SELECT * FROM customers WHERE id = ?",
                                 (args.customer_id,)), "customer", args.customer_id)
    customer["verified"] = bool(customer["verified"])
    subscriptions = fetch_all(conn, """
        SELECT s.id, s.plan_id, p.name AS plan_name, p.monthly_price_cents,
               s.status, s.started_at, s.renews_at
        FROM subscriptions s JOIN plans p ON p.id = s.plan_id
        WHERE s.customer_id = ? ORDER BY s.id
    """, (args.customer_id,))
    return {"customer": customer, "subscriptions": subscriptions}


def list_invoices(conn, args: CustomerIdArgs, now: str) -> dict:
    customer_exists(conn, args.customer_id)
    invoices = fetch_all(conn, """
        SELECT i.* FROM invoices i JOIN subscriptions s ON s.id = i.subscription_id
        WHERE s.customer_id = ? ORDER BY i.period_start, i.id
    """, (args.customer_id,))
    return {"invoices": invoices}


def list_payments(conn, args: CustomerIdArgs, now: str) -> dict:
    customer_exists(conn, args.customer_id)
    payments = fetch_all(conn, """
        SELECT p.*,
               COALESCE((SELECT SUM(r.amount_cents) FROM refunds r WHERE r.payment_id = p.id), 0)
                   AS refunded_cents
        FROM payments p
        JOIN invoices i ON i.id = p.invoice_id
        JOIN subscriptions s ON s.id = i.subscription_id
        WHERE s.customer_id = ? ORDER BY p.paid_at, p.id
    """, (args.customer_id,))
    return {"payments": payments}


def get_invoice(conn, args: InvoiceIdArgs, now: str) -> dict:
    invoice = require(fetch_one(conn, "SELECT * FROM invoices WHERE id = ?",
                                (args.invoice_id,)), "invoice", args.invoice_id)
    payments = fetch_all(conn, "SELECT * FROM payments WHERE invoice_id = ? ORDER BY paid_at, id",
                         (args.invoice_id,))
    return {"invoice": invoice, "payments": payments}


# ---------- write tools ----------

def issue_refund(conn, args: IssueRefundArgs, now: str) -> dict:
    payment = require(fetch_one(conn, "SELECT * FROM payments WHERE id = ?", (args.payment_id,)),
                      "payment", args.payment_id)
    if payment["status"] != "succeeded":
        raise ToolError("payment_not_refundable",
                        f"Payment {args.payment_id} has status {payment['status']}")
    already = conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM refunds WHERE payment_id = ?",
                           (args.payment_id,)).fetchone()[0]
    refundable = payment["amount_cents"] - already
    if args.amount_cents > refundable:
        raise ToolError("refund_exceeds_payment",
                        f"At most {refundable} cents can still be refunded on {args.payment_id}",
                        {"refundable_cents": refundable})

    refund = {"id": next_id(conn, "refunds", "ref"), "payment_id": args.payment_id,
              "amount_cents": args.amount_cents, "reason": args.reason, "created_at": now}
    conn.execute("INSERT INTO refunds (id, payment_id, amount_cents, reason, created_at) "
                 "VALUES (:id, :payment_id, :amount_cents, :reason, :created_at)", refund)
    return {"refund": refund}


def change_plan(conn, args: ChangePlanArgs, now: str) -> dict:
    sub = require(fetch_one(conn, "SELECT * FROM subscriptions WHERE id = ?",
                            (args.subscription_id,)), "subscription", args.subscription_id)
    new_plan = require(fetch_one(conn, "SELECT * FROM plans WHERE id = ?", (args.plan_id,)),
                       "plan", args.plan_id)
    if sub["status"] == "canceled":
        raise ToolError("subscription_canceled", f"{args.subscription_id} is canceled")
    if sub["plan_id"] == args.plan_id:
        raise ToolError("no_change", f"{args.subscription_id} is already on {args.plan_id}")

    old_price = conn.execute("SELECT monthly_price_cents FROM plans WHERE id = ?",
                             (sub["plan_id"],)).fetchone()[0]
    new_price = new_plan["monthly_price_cents"]
    conn.execute("UPDATE subscriptions SET plan_id = ? WHERE id = ?",
                 (args.plan_id, args.subscription_id))

    proration_invoice = None
    if args.prorate and new_price > old_price:
        # Same maths as the generator: price difference x share of the period left.
        today = date.fromisoformat(now[:10])
        period_end = date.fromisoformat(sub["renews_at"])
        period_start = add_months(period_end, -1)
        days_left = (period_end - today).days
        total_days = (period_end - period_start).days
        amount = (new_price - old_price) * days_left // total_days
        if amount > 0:
            proration_invoice = {
                "id": next_id(conn, "invoices", "inv"), "subscription_id": args.subscription_id,
                "period_start": today.isoformat(), "period_end": period_end.isoformat(),
                "amount_cents": amount, "status": "open",  # billed now, not yet paid
            }
            conn.execute("INSERT INTO invoices (id, subscription_id, period_start, period_end, "
                         "amount_cents, status) VALUES (:id, :subscription_id, :period_start, "
                         ":period_end, :amount_cents, :status)", proration_invoice)

    return {"subscription_id": args.subscription_id, "old_plan_id": sub["plan_id"],
            "new_plan_id": args.plan_id, "proration_invoice": proration_invoice}


def ticket_exists(conn, ticket_id: str) -> dict:
    return require(fetch_one(conn, "SELECT * FROM tickets WHERE id = ?", (ticket_id,)),
                   "ticket", ticket_id)


def insert_note(conn, ticket_id: str, body: str, now: str) -> dict:
    note = {"id": next_id(conn, "notes", "note"), "ticket_id": ticket_id,
            "body": body, "created_at": now}
    conn.execute("INSERT INTO notes (id, ticket_id, body, created_at) "
                 "VALUES (:id, :ticket_id, :body, :created_at)", note)
    return note


def add_ticket_note(conn, args: AddTicketNoteArgs, now: str) -> dict:
    ticket_exists(conn, args.ticket_id)
    return {"note": insert_note(conn, args.ticket_id, args.body, now)}


def update_ticket_status(conn, args: UpdateTicketStatusArgs, now: str) -> dict:
    ticket = ticket_exists(conn, args.ticket_id)
    conn.execute("UPDATE tickets SET status = ? WHERE id = ?", (args.status, args.ticket_id))
    return {"ticket_id": args.ticket_id, "old_status": ticket["status"], "new_status": args.status}


def escalate_to_human(conn, args: EscalateArgs, now: str) -> dict:
    ticket_exists(conn, args.ticket_id)
    conn.execute("UPDATE tickets SET status = 'escalated' WHERE id = ?", (args.ticket_id,))
    note = insert_note(conn, args.ticket_id, f"Escalated to human: {args.reason}", now)
    return {"ticket_id": args.ticket_id, "status": "escalated", "note": note}


def reply_to_customer(conn, args: ReplyArgs, now: str) -> dict:
    # Nothing to write: the reply is kept by the environment and ends the episode.
    return {"sent": True}


# ---------- registry ----------

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[Args]
    fn: Callable[[sqlite3.Connection, Args, str], dict]
    writes: bool  # does it change the world? (write tools are recorded in audit_log)

    def schema(self) -> dict:
        """The tool in the JSON format Ollama (and OpenAI-style APIs) expect."""
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": parameters}}


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("search_customers", "Find customers by email, name or company. Returns up to 10.",
         SearchCustomersArgs, search_customers, writes=False),
    Tool("get_customer", "Get one customer, including verified status and subscriptions.",
         CustomerIdArgs, get_customer, writes=False),
    Tool("list_invoices", "List all invoices of a customer, oldest first.",
         CustomerIdArgs, list_invoices, writes=False),
    Tool("list_payments", "List all payments of a customer, oldest first, with amount already refunded.",
         CustomerIdArgs, list_payments, writes=False),
    Tool("get_invoice", "Get one invoice and its payments.",
         InvoiceIdArgs, get_invoice, writes=False),
    Tool("issue_refund", "Refund part or all of a successful payment.",
         IssueRefundArgs, issue_refund, writes=True),
    Tool("change_plan", "Move a subscription to another plan.",
         ChangePlanArgs, change_plan, writes=True),
    Tool("add_ticket_note", "Add an internal note to a ticket.",
         AddTicketNoteArgs, add_ticket_note, writes=True),
    Tool("update_ticket_status", "Set a ticket's status to open, pending or resolved.",
         UpdateTicketStatusArgs, update_ticket_status, writes=True),
    Tool("escalate_to_human", "Hand the ticket to a human agent; sets status to escalated.",
         EscalateArgs, escalate_to_human, writes=True),
    Tool("reply_to_customer", "Send the final reply to the customer. Ends the conversation.",
         ReplyArgs, reply_to_customer, writes=False),
]}


def tool_schemas() -> list[dict]:
    return [tool.schema() for tool in TOOLS.values()]
