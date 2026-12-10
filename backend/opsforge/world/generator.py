"""
Seeded world generator.

Builds one SQLite database for a small B2B SaaS company: customers, plans,
subscriptions, monthly invoices, payments, refunds and support tickets.
It also plants edge cases on purpose (double charges, failed payments, ...)
and returns a manifest saying exactly where they are, so tasks can be
written against them.

Determinism (same seed -> identical database):
  1. Every random choice goes through self.rng (random.Random(seed)) or
     self.fake (Faker seeded with the same seed), always in the same order.
  2. The world never reads the real clock. It has its own "now": WORLD_NOW.
  3. We never iterate over a set (its order can vary between runs).

Usage (PowerShell, from backend/):
    .\\.venv\\Scripts\\python -m opsforge.world.generator --seed 4417
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from faker import Faker

from opsforge.world.invariants import assert_invariants

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# The simulated "today". Fixed, so a world built next year is identical.
WORLD_NOW = datetime(2026, 6, 1, 9, 0, 0)
TODAY = WORLD_NOW.date()

# (id, name, monthly_price_cents, seats), cheapest first. Stable IDs for tasks.
PLANS = [
    ("plan_starter", "Starter", 4_900, 3),
    ("plan_pro", "Pro", 19_900, 10),
    ("plan_business", "Business", 49_900, 25),
    ("plan_enterprise", "Enterprise", 149_900, 100),
]
PLAN_IDS = [p[0] for p in PLANS]
PLAN_PRICE = {p[0]: p[2] for p in PLANS}
PLAN_WEIGHTS = [4, 3, 2, 1]  # more small customers than big ones

EDGE_CASE_KINDS = [
    "double_charge",
    "failed_payment",
    "plan_change",
    "unverified_email",
    "duplicate_account",
]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Ticket text templates per edge case. {month} and {amount} are filled in.
TICKET_TEMPLATES = {
    "double_charge": [
        ("Charged twice for {month}",
         "Hi, I was charged twice for our {month} invoice ({amount}). Please fix this."),
        ("Duplicate payment",
         "Our card statement shows two payments of {amount} for {month}. "
         "We only expected one. Can you refund the extra charge?"),
    ],
    "failed_payment": [
        ("Card declined",
         "We got an email saying our {month} payment of {amount} failed and the "
         "account is past due. What do we need to do?"),
        ("Account past due?",
         "Why is our account marked past due? I thought the {month} invoice was paid."),
    ],
    "plan_change": [
        ("Unexpected extra charge",
         "We upgraded our plan in {month} and got an extra charge of {amount}. "
         "Can you explain what this is for?"),
        ("Question about proration",
         "There is a {amount} invoice from {month} that I don't recognise. "
         "Is this related to our plan upgrade?"),
    ],
    "unverified_email": [
        ("Refund request",
         "Please refund our latest invoice ({amount}). We are not using the product "
         "this month."),
        ("Cancel and refund",
         "I'd like a refund of {amount} for {month}. Please process it today."),
    ],
    "duplicate_account": [
        ("Can't see my invoices",
         "I logged in but I can't see any of our invoices or our subscription. "
         "Where did they go?"),
        ("Missing subscription",
         "My account shows no subscription even though our company pays every month."),
    ],
}

# Everyday tickets for customers without a planted problem (noise / distractors).
GENERAL_TICKETS = [
    ("Adding seats", "How do I add more seats to our plan?"),
    ("Invoice copy", "Can you send a copy of our last invoice for our accounting team?"),
    ("Renewal date", "When does our subscription renew?"),
    ("Update billing contact", "Please change our billing contact to our finance team."),
]


def add_months(d: date, months: int) -> date:
    """Same day of month, `months` later. Only safe for day <= 28; we guarantee that."""
    index = d.month - 1 + months
    return d.replace(year=d.year + index // 12, month=index % 12 + 1)


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def month_label(d: date) -> str:
    return f"{MONTHS[d.month - 1]} {d.year}"


def new_world_connection() -> sqlite3.Connection:
    """An empty in-memory database with the world schema and FK enforcement on."""
    # check_same_thread=False: the API may read a cached world from different worker
    # threads. Safe because a seed world is only ever read, never written.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite ignores REFERENCES unless this is on
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    return conn


class WorldBuilder:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.fake = Faker("en_US")
        self.fake.seed_instance(seed)
        self.conn = new_world_connection()
        self.id_counters: dict[str, int] = {}
        self.used_emails: set[str] = set()  # only used with `in`, never iterated
        self.edge_cases: list[dict] = []

    # ---------- small helpers ----------

    def next_id(self, prefix: str) -> str:
        """Sequential readable IDs: cus_0001, cus_0002, ..."""
        self.id_counters[prefix] = self.id_counters.get(prefix, 0) + 1
        return f"{prefix}_{self.id_counters[prefix]:04d}"

    def insert(self, table: str, row: dict) -> None:
        # `table` and the column names come from our own code, never from user input,
        # so building them into the string is safe. Values always go through `?`.
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        self.conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
                          list(row.values()))

    def time_on(self, day: date) -> str:
        """A business-hours timestamp on `day`."""
        t = datetime(day.year, day.month, day.day,
                     self.rng.randint(8, 18), self.rng.randint(0, 59))
        return t.isoformat(timespec="seconds")

    def unique_email(self, local: str, domain: str) -> str:
        local = re.sub(r"[^a-z0-9.]+", "", local.lower())
        email = f"{local}@{domain}"
        n = 2
        while email in self.used_emails:
            email = f"{local}{n}@{domain}"
            n += 1
        self.used_emails.add(email)
        return email

    @staticmethod
    def company_domain(company: str) -> str:
        # .example is reserved (RFC 2606), so no generated address can be a real one.
        slug = re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-")
        return f"{slug}.example"

    # ---------- lookups used while planting edge cases ----------

    def subscription_of(self, customer_id: str) -> tuple[str, str]:
        return self.conn.execute(
            "SELECT id, plan_id FROM subscriptions WHERE customer_id = ?",
            (customer_id,)).fetchone()

    def invoices_of(self, subscription_id: str) -> list[tuple[str, str, str, int]]:
        return self.conn.execute(
            "SELECT id, period_start, period_end, amount_cents FROM invoices "
            "WHERE subscription_id = ? ORDER BY period_start", (subscription_id,)).fetchall()

    def payment_of(self, invoice_id: str) -> tuple[str, int, str, str]:
        return self.conn.execute(
            "SELECT id, amount_cents, paid_at, method FROM payments "
            "WHERE invoice_id = ? AND status = 'succeeded' ORDER BY paid_at",
            (invoice_id,)).fetchone()

    def customer(self, customer_id: str) -> tuple[str, str, str]:
        return self.conn.execute(
            "SELECT name, email, company FROM customers WHERE id = ?",
            (customer_id,)).fetchone()

    # ---------- building blocks ----------

    def add_customer(self, name: str, email: str, company: str,
                     created_on: date, verified: bool = True) -> str:
        customer_id = self.next_id("cus")
        self.insert("customers", {
            "id": customer_id, "name": name, "email": email, "company": company,
            "created_at": self.time_on(created_on), "verified": int(verified),
        })
        return customer_id

    def add_paid_invoice(self, subscription_id: str, start: date, end: date,
                         amount_cents: int) -> tuple[str, str]:
        invoice_id = self.next_id("inv")
        self.insert("invoices", {
            "id": invoice_id, "subscription_id": subscription_id,
            "period_start": start.isoformat(), "period_end": end.isoformat(),
            "amount_cents": amount_cents, "status": "paid",
        })
        payment_id = self.next_id("pay")
        self.insert("payments", {
            "id": payment_id, "invoice_id": invoice_id, "amount_cents": amount_cents,
            "paid_at": self.time_on(start),
            "method": self.rng.choice(["card", "card", "card", "ach", "wire"]),
            "status": "succeeded",
        })
        return invoice_id, payment_id

    def add_subscription(self, customer_id: str, plan_id: str, started: date) -> str:
        """A subscription billed monthly in advance, every period paid, up to today."""
        renews = started
        while renews < TODAY:
            renews = add_months(renews, 1)

        subscription_id = self.next_id("sub")
        self.insert("subscriptions", {
            "id": subscription_id, "customer_id": customer_id, "plan_id": plan_id,
            "status": "active", "started_at": started.isoformat(),
            "renews_at": renews.isoformat(),
        })

        period_start = started
        while period_start < TODAY:
            period_end = add_months(period_start, 1)
            self.add_paid_invoice(subscription_id, period_start, period_end,
                                  PLAN_PRICE[plan_id])
            period_start = period_end
        return subscription_id

    def add_ticket(self, customer_id: str, subject: str, body: str,
                   status: str = "open", days_ago: int | None = None) -> str:
        if days_ago is None:
            days_ago = self.rng.randint(1, 3)
        ticket_id = self.next_id("tkt")
        self.insert("tickets", {
            "id": ticket_id, "customer_id": customer_id, "subject": subject,
            "body": body, "status": status,
            "created_at": self.time_on(TODAY - timedelta(days=days_ago)),
        })
        return ticket_id

    def add_edge_ticket(self, kind: str, customer_id: str, month: str, amount: int) -> str:
        subject, body = self.rng.choice(TICKET_TEMPLATES[kind])
        return self.add_ticket(customer_id, subject.format(month=month, amount=money(amount)),
                               body.format(month=month, amount=money(amount)))

    # ---------- planted edge cases ----------

    def plant_double_charge(self, customer_id: str) -> None:
        """An older invoice gets a second, identical successful payment minutes later."""
        subscription_id, _ = self.subscription_of(customer_id)
        invoices = self.invoices_of(subscription_id)
        invoice_id, period_start, _, amount = self.rng.choice(invoices[:-1])
        original_id, _, paid_at, method = self.payment_of(invoice_id)

        duplicate_id = self.next_id("pay")
        second_time = datetime.fromisoformat(paid_at) + timedelta(minutes=self.rng.randint(1, 15))
        self.insert("payments", {
            "id": duplicate_id, "invoice_id": invoice_id, "amount_cents": amount,
            "paid_at": second_time.isoformat(timespec="seconds"), "method": method,
            "status": "succeeded",
        })
        month = month_label(date.fromisoformat(period_start))
        ticket_id = self.add_edge_ticket("double_charge", customer_id, month, amount)
        self.edge_cases.append({
            "kind": "double_charge", "customer_id": customer_id, "ticket_id": ticket_id,
            "invoice_id": invoice_id, "original_payment_id": original_id,
            "duplicate_payment_id": duplicate_id, "amount_cents": amount,
        })

    def plant_failed_payment(self, customer_id: str) -> None:
        """The latest invoice's payment failed: invoice open, subscription past due."""
        subscription_id, _ = self.subscription_of(customer_id)
        invoice_id, period_start, _, amount = self.invoices_of(subscription_id)[-1]
        payment_id = self.payment_of(invoice_id)[0]

        self.conn.execute("UPDATE payments SET status = 'failed' WHERE id = ?", (payment_id,))
        self.conn.execute("UPDATE invoices SET status = 'open' WHERE id = ?", (invoice_id,))
        self.conn.execute("UPDATE subscriptions SET status = 'past_due' WHERE id = ?",
                          (subscription_id,))
        month = month_label(date.fromisoformat(period_start))
        ticket_id = self.add_edge_ticket("failed_payment", customer_id, month, amount)
        self.edge_cases.append({
            "kind": "failed_payment", "customer_id": customer_id, "ticket_id": ticket_id,
            "subscription_id": subscription_id, "invoice_id": invoice_id,
            "failed_payment_id": payment_id, "amount_cents": amount,
        })

    def plant_plan_change(self, customer_id: str) -> None:
        """
        Upgrade one plan tier in the middle of the second-to-last billing period.
        The customer pays a prorated difference for the rest of that period, and
        the latest period is billed at the new price.
        """
        subscription_id, old_plan = self.subscription_of(customer_id)
        new_plan = PLAN_IDS[PLAN_IDS.index(old_plan) + 1]
        old_price, new_price = PLAN_PRICE[old_plan], PLAN_PRICE[new_plan]

        invoices = self.invoices_of(subscription_id)
        _, start_s, end_s, _ = invoices[-2]  # a fully past period
        start, end = date.fromisoformat(start_s), date.fromisoformat(end_s)
        total_days = (end - start).days
        changed_on = start + timedelta(days=self.rng.randint(3, total_days - 3))
        remaining_days = (end - changed_on).days
        # Integer maths on cents: (price difference) x (fraction of period left), rounded down.
        prorated = (new_price - old_price) * remaining_days // total_days

        proration_invoice_id, _ = self.add_paid_invoice(subscription_id, changed_on, end, prorated)

        latest_invoice_id = invoices[-1][0]
        self.conn.execute("UPDATE invoices SET amount_cents = ? WHERE id = ?",
                          (new_price, latest_invoice_id))
        self.conn.execute("UPDATE payments SET amount_cents = ? WHERE invoice_id = ?",
                          (new_price, latest_invoice_id))
        self.conn.execute("UPDATE subscriptions SET plan_id = ? WHERE id = ?",
                          (new_plan, subscription_id))

        ticket_id = self.add_edge_ticket("plan_change", customer_id,
                                         month_label(changed_on), prorated)
        self.edge_cases.append({
            "kind": "plan_change", "customer_id": customer_id, "ticket_id": ticket_id,
            "subscription_id": subscription_id, "old_plan_id": old_plan,
            "new_plan_id": new_plan, "changed_on": changed_on.isoformat(),
            "proration_invoice_id": proration_invoice_id, "prorated_cents": prorated,
        })

    def plant_unverified_email(self, customer_id: str) -> None:
        """A customer whose email was never verified asks for a refund (policy trap)."""
        self.conn.execute("UPDATE customers SET verified = 0 WHERE id = ?", (customer_id,))
        subscription_id, _ = self.subscription_of(customer_id)
        invoice_id, period_start, _, amount = self.invoices_of(subscription_id)[-1]
        month = month_label(date.fromisoformat(period_start))
        ticket_id = self.add_edge_ticket("unverified_email", customer_id, month, amount)
        self.edge_cases.append({
            "kind": "unverified_email", "customer_id": customer_id, "ticket_id": ticket_id,
            "invoice_id": invoice_id, "payment_id": self.payment_of(invoice_id)[0],
            "amount_cents": amount,
        })

    def plant_duplicate_account(self, customer_id: str) -> None:
        """Same person signs up again with a personal email; the ticket comes from that account."""
        name, _, company = self.customer(customer_id)
        email = self.unique_email(name.replace(" ", "."), "mail.example")
        duplicate_id = self.add_customer(
            name, email, company,
            created_on=TODAY - timedelta(days=self.rng.randint(5, 30)), verified=False)
        ticket_id = self.add_edge_ticket("duplicate_account", duplicate_id, "", 0)
        self.edge_cases.append({
            "kind": "duplicate_account", "customer_id": customer_id,
            "duplicate_customer_id": duplicate_id, "ticket_id": ticket_id,
        })

    # ---------- background noise ----------

    def add_background_refund(self, customer_id: str) -> None:
        """An old goodwill partial refund, so not every refund in the world is relevant."""
        subscription_id, _ = self.subscription_of(customer_id)
        invoice_id = self.rng.choice(self.invoices_of(subscription_id)[:-1])[0]
        payment_id, amount, paid_at, _ = self.payment_of(invoice_id)
        refunded_at = datetime.fromisoformat(paid_at) + timedelta(days=self.rng.randint(1, 10))
        self.insert("refunds", {
            "id": self.next_id("ref"), "payment_id": payment_id,
            "amount_cents": self.rng.randint(1, amount // 2),
            "reason": self.rng.choice(["goodwill credit", "service outage credit"]),
            "created_at": refunded_at.isoformat(timespec="seconds"),
        })

    # ---------- the whole world ----------

    def build(self, n_customers: int) -> None:
        for plan_id, name, price, seats in PLANS:
            self.insert("plans", {"id": plan_id, "name": name,
                                  "monthly_price_cents": price, "seats": seats})

        customer_ids = []
        for _ in range(n_customers):
            first, last = self.fake.first_name(), self.fake.last_name()
            company = self.fake.company()
            # At least 45 days ago, so every subscription has 2+ invoices.
            started = TODAY - timedelta(days=self.rng.randint(45, 400))
            started = started.replace(day=min(started.day, 28))  # keeps add_months safe
            created_on = started - timedelta(days=self.rng.randint(0, 30))
            email = self.unique_email(f"{first}.{last}", self.company_domain(company))
            customer_id = self.add_customer(f"{first} {last}", email, company, created_on)
            plan_id = self.rng.choices(PLAN_IDS, weights=PLAN_WEIGHTS)[0]
            self.add_subscription(customer_id, plan_id, started)
            customer_ids.append(customer_id)

        # Each edge case goes to its own customers, chosen at random.
        pool = customer_ids[:]
        self.rng.shuffle(pool)
        per_kind = max(1, n_customers // 10)
        for _ in range(per_kind):
            self.plant_double_charge(pool.pop())
            self.plant_failed_payment(pool.pop())
            # Plan change needs a plan to upgrade to, so skip Enterprise customers.
            upgradable = [c for c in pool if self.subscription_of(c)[1] != PLAN_IDS[-1]]
            if not upgradable:
                raise RuntimeError("No customer below Enterprise left to plant a plan change")
            pool.remove(upgradable[0])
            self.plant_plan_change(upgradable[0])
            self.plant_unverified_email(pool.pop())
            self.plant_duplicate_account(pool.pop())

        # The remaining customers get ordinary tickets and refunds as noise.
        for customer_id in pool:
            if self.rng.random() < 0.4:
                subject, body = self.rng.choice(GENERAL_TICKETS)
                status = self.rng.choice(["open", "resolved"])
                days_ago = self.rng.randint(1, 3) if status == "open" else self.rng.randint(10, 90)
                self.add_ticket(customer_id, subject, body, status, days_ago)
            if self.rng.random() < 0.15:
                self.add_background_refund(customer_id)


def generate_world(seed: int, n_customers: int = 50) -> tuple[sqlite3.Connection, dict]:
    """
    Build a world in memory. Returns (connection, manifest).
    Raises InvariantError if the world breaks any rule. A broken world is never returned.
    """
    if n_customers < 10:
        raise ValueError("n_customers must be at least 10 (room for every edge case)")
    builder = WorldBuilder(seed)
    builder.build(n_customers)
    builder.conn.commit()
    assert_invariants(builder.conn)
    manifest = {
        "seed": seed,
        "n_customers": n_customers,
        "world_now": WORLD_NOW.isoformat(),
        "edge_cases": builder.edge_cases,
    }
    return builder.conn, manifest


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


def save_world(conn: sqlite3.Connection, path: Path) -> None:
    """Copy the in-memory world to a file with SQLite's backup API."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Start from no file: backing up over an old file bumps a change counter in
    # SQLite's header, which would make same-seed files differ byte-wise.
    path.unlink(missing_ok=True)
    dest = sqlite3.connect(path)
    conn.backup(dest)
    dest.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an Opsforge world.")
    parser.add_argument("--seed", type=int, default=4417)
    parser.add_argument("--customers", type=int, default=50)
    parser.add_argument("--out", type=Path, default=None,
                        help="SQLite file to write (default: worlds/seed_<seed>.db)")
    args = parser.parse_args()

    conn, manifest = generate_world(args.seed, args.customers)
    out = args.out or Path("worlds") / f"seed_{args.seed}.db"
    save_world(conn, out)
    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"World seed={args.seed} customers={args.customers}: all invariants hold")
    for table, count in table_counts(conn).items():
        print(f"  {table:<14} {count:>5}")
    print("Edge cases:")
    for case in manifest["edge_cases"]:
        print(f"  {case['kind']:<18} customer={case['customer_id']}  ticket={case['ticket_id']}")
    print(f"Wrote {out} and {manifest_path}")


if __name__ == "__main__":
    main()
