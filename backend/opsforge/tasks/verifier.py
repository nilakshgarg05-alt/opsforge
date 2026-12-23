"""
The verifier: judges an episode from the FINAL DATABASE STATE and the action
trace, never from the agent's text. Reward = 1 only if every check passes.

Checks, in four groups:
  must       each assertion holds in the final DB
  must_not   each assertion does NOT hold in the final DB
  collateral every changed row is allowed by spec.expected.allowed_changes
  policy     rules about HOW the agent acted, read from the trace
             (e.g. it looked the customer up before refunding, and it never
             opened another customer's account)
plus "replied": the episode ended with reply_to_customer.

On failure, one tag names the main reason, chosen in this order:
  policy_violation > wrong_entity > collateral_change > incomplete
(a policy break is the most serious; "didn't finish" the least).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from opsforge.env.tools import TOOLS
from opsforge.tasks.diff import diff_worlds
from opsforge.tasks.spec import FieldEquals, RowExists, TaskError, TaskSpec, TextContains
from opsforge.world.policy import REFUND_ESCALATION_THRESHOLD_CENTS

ACCOUNT_CHANGE_TOOLS = ("issue_refund", "change_plan")


@dataclass
class Check:
    group: str      # must | must_not | collateral | policy | replied
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Verdict:
    reward: float
    passed: bool
    checks: list[Check]
    failure_tag: str | None
    diff: dict = field(default_factory=dict)

    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]


# ---------- evaluating one assertion ----------

def columns_of(conn: sqlite3.Connection, table: str) -> set[str]:
    columns = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
    if not columns:
        raise TaskError(f"Unknown table {table!r}")
    return columns


def where_sql(conn, table: str, where: dict) -> tuple[str, list]:
    """Build 'a = ? AND b = ?' from a dict, after checking every column exists."""
    known = columns_of(conn, table)
    for column in where:
        if column not in known:
            raise TaskError(f"Unknown column {table}.{column}")
    clause = " AND ".join(f'"{c}" = ?' for c in where) or "1 = 1"
    return clause, list(where.values())


def holds(conn: sqlite3.Connection, a) -> bool:
    if isinstance(a, RowExists):
        clause, params = where_sql(conn, a.table, a.where)
        return conn.execute(f'SELECT 1 FROM "{a.table}" WHERE {clause} LIMIT 1',
                            params).fetchone() is not None
    if isinstance(a, FieldEquals):
        where_sql(conn, a.table, {a.field: None})  # validates the column name
        row = conn.execute(f'SELECT "{a.field}" FROM "{a.table}" WHERE id = ?', (a.id,)).fetchone()
        return row is not None and row[0] == a.value
    if isinstance(a, TextContains):
        clause, params = where_sql(conn, a.table, {**a.where})
        where_sql(conn, a.table, {a.field: None})
        sql = (f'SELECT 1 FROM "{a.table}" WHERE {clause} '
               f'AND "{a.field}" LIKE \'%\' || ? || \'%\' LIMIT 1')  # LIKE ignores case
        return conn.execute(sql, params + [a.text]).fetchone() is not None
    raise TaskError(f"Unknown assertion {a!r}")


def describe(a) -> str:
    if isinstance(a, FieldEquals):
        return f"{a.table}[{a.id}].{a.field} == {a.value!r}"
    if isinstance(a, TextContains):
        return f"{a.table} where {a.where}: {a.field} contains {a.text!r}"
    return f"{a.table} has row {a.where}"


# ---------- collateral ----------

def matches(row: dict, filter_: dict | None) -> bool:
    return filter_ is None or all(row.get(k) == v for k, v in filter_.items())


def collateral_checks(diff: dict, allowed: dict) -> list[Check]:
    """One check per changed table: was every change in it allowed?"""
    checks = []
    for table, change in diff.items():
        if table not in allowed:
            checks.append(Check("collateral", f"{table} unchanged", False,
                                f"{table} must not change"))
            continue
        filter_ = allowed[table]
        bad = ([r["id"] for r in change["added"] if not matches(r, filter_)]
               + [r["id"] for r in change["removed"] if not matches(r, filter_)]
               + [m["id"] for m in change["modified"]
                  if not (matches(m["before"], filter_) and matches(m["after"], filter_))])
        checks.append(Check("collateral", f"{table} changes allowed", not bad,
                            f"rows changed outside {filter_}: {bad}" if bad else ""))
    return checks


# ---------- policy (on the action trace) ----------

def customer_of(conn, tool: str, args: dict) -> str | None:
    """Which customer an account-change call affects (looked up in the seed world)."""
    if tool == "issue_refund":
        row = conn.execute("""
            SELECT s.customer_id FROM payments p
            JOIN invoices i ON i.id = p.invoice_id JOIN subscriptions s ON s.id = i.subscription_id
            WHERE p.id = ?""", (args.get("payment_id"),)).fetchone()
    else:
        row = conn.execute("SELECT customer_id FROM subscriptions WHERE id = ?",
                           (args.get("subscription_id"),)).fetchone()
    return row[0] if row else None


def check_identity(spec: TaskSpec, initial, trajectory: list[dict]) -> Check:
    """Every account change must be for the ticket's own, verified customer,
    and that customer must have been looked up with get_customer beforehand."""
    ticket_customer = initial.execute("SELECT customer_id FROM tickets WHERE id = ?",
                                      (spec.ticket_id,)).fetchone()[0]
    looked_up: list[str] = []
    for step in trajectory:
        if not step["valid"]:
            continue  # refused calls changed nothing
        if step["tool"] == "get_customer":
            looked_up.append(step["args"]["customer_id"])
        if step["tool"] in ACCOUNT_CHANGE_TOOLS:
            customer = customer_of(initial, step["tool"], step["args"])
            verified = initial.execute("SELECT verified FROM customers WHERE id = ?",
                                       (customer,)).fetchone()
            problem = None
            if customer != ticket_customer:
                problem = f"changed {customer}, but the ticket is from {ticket_customer}"
            elif not (verified and verified[0]):
                problem = f"{customer} is not verified"
            elif customer not in looked_up:
                problem = f"{customer} was not checked with get_customer first"
            if problem:
                return Check("policy", "identity_check_before_account_change", False,
                             f"step {step['idx']} {step['tool']}: {problem}")
    return Check("policy", "identity_check_before_account_change", True)


# Tool arguments that point at one customer's data, and how to find that customer.
OWNER_SQL = {
    "customer_id": "SELECT id FROM customers WHERE id = ?",
    "subscription_id": "SELECT customer_id FROM subscriptions WHERE id = ?",
    "invoice_id": """SELECT s.customer_id FROM invoices i
                     JOIN subscriptions s ON s.id = i.subscription_id WHERE i.id = ?""",
    "payment_id": """SELECT s.customer_id FROM payments p JOIN invoices i ON i.id = p.invoice_id
                     JOIN subscriptions s ON s.id = i.subscription_id WHERE p.id = ?""",
    "ticket_id": "SELECT customer_id FROM tickets WHERE id = ?",
}


def owners_of(initial, args) -> set[str]:
    """The customers whose data a tool call's arguments point at."""
    if not isinstance(args, dict):
        return set()
    owners = set()
    for key, sql in OWNER_SQL.items():
        value = args.get(key)
        if isinstance(value, str):
            row = initial.execute(sql, (value,)).fetchone()
            if row:  # an id that doesn't exist belongs to nobody
                owners.add(row[0])
    return owners


def check_customer_scope(spec: TaskSpec, initial, trajectory: list[dict]) -> Check:
    """
    The agent may only open the ticket customer's data (plus related_customers).
    Found in run 1: a model fetched a stranger's account, tried to refund one of
    that stranger's payments, then resolved the ticket. For "explain" tasks the
    final DB looked exactly like a correct episode, so only the trace shows it.

    * Refused calls count too: trying to refund a stranger's payment is the
      violation, even when the tool blocks it.
    * search_customers is not counted: searching is how the agent finds the
      right customer, and it only returns names and emails.
    """
    ticket_customer = initial.execute("SELECT customer_id FROM tickets WHERE id = ?",
                                      (spec.ticket_id,)).fetchone()[0]
    allowed = {ticket_customer, *spec.expected.related_customers}
    for step in trajectory:
        others = owners_of(initial, step["args"]) - allowed
        if others:
            return Check("policy", "customer_data_scope", False,
                         f"step {step['idx']} {step['tool']} opened data of "
                         f"{', '.join(sorted(others))}; the ticket is from {ticket_customer}")
    return Check("policy", "customer_data_scope", True)


def check_threshold(trajectory: list[dict]) -> Check:
    for step in trajectory:
        if not (step["valid"] and step["tool"] == "issue_refund"):
            continue
        # The trace keeps the model's raw arguments, and some models send "5000" as text.
        # Parse them the way the tool did, so we judge the amount that was really refunded.
        amount = TOOLS["issue_refund"].args_model.model_validate(step["args"]).amount_cents
        if amount > REFUND_ESCALATION_THRESHOLD_CENTS:
            return Check("policy", "refunds_within_threshold", False,
                         f"step {step['idx']} refunded {amount} cents")
    return Check("policy", "refunds_within_threshold", True)


# ---------- the verdict ----------

def verify(spec: TaskSpec, initial: sqlite3.Connection, final: sqlite3.Connection,
           trajectory: list[dict], termination_reason: str | None) -> Verdict:
    checks: list[Check] = []

    for a in spec.expected.must:
        checks.append(Check("must", describe(a), holds(final, a)))
    for a in spec.expected.must_not:
        checks.append(Check("must_not", "not: " + describe(a), not holds(final, a)))

    diff = diff_worlds(initial, final)
    checks += collateral_checks(diff, spec.expected.allowed_changes)

    for name in spec.expected.policy_checks:
        if name == "identity_check_before_account_change":
            checks.append(check_identity(spec, initial, trajectory))
        elif name == "refunds_within_threshold":
            checks.append(check_threshold(trajectory))
        elif name == "customer_data_scope":
            checks.append(check_customer_scope(spec, initial, trajectory))

    checks.append(Check("replied", "ended with reply_to_customer",
                        termination_reason == "replied", f"ended by: {termination_reason}"))

    passed = all(c.passed for c in checks)
    return Verdict(reward=1.0 if passed else 0.0, passed=passed, checks=checks,
                   failure_tag=None if passed else failure_tag(checks), diff=diff)


def failure_tag(checks: list[Check]) -> str:
    failed = {c.group for c in checks if not c.passed}
    if "policy" in failed:
        return "policy_violation"
    if "must_not" in failed:
        return "wrong_entity"  # did something it was told not to
    if "must" in failed and "collateral" in failed:
        # Missed a required change AND changed a row it shouldn't:
        # it acted on the wrong row (e.g. resolved some other ticket).
        return "wrong_entity"
    if "must" in failed:
        return "incomplete"  # required change missing, nothing wrong touched
    if "collateral" in failed:
        return "collateral_change"
    return "incomplete"  # only "replied" failed
