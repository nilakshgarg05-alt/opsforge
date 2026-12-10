-- Opsforge world schema. Every episode gets its own private copy of this database.
--
-- Conventions
--   * IDs are readable text with a type prefix (cus_0001, pay_0042) so tasks,
--     traces and LLM prompts are easy to read and an ID's type is obvious.
--   * Money is integer cents. Never floats: 0.1 + 0.2 != 0.3.
--   * Dates are ISO-8601 text ('2026-03-01', '2026-03-01T10:15:00'). ISO strings
--     sort in time order, so plain string comparison works in SQL.
--   * Single-row rules live here (CHECK / UNIQUE / NOT NULL / REFERENCES).
--     Rules that span several rows live in invariants.py.

CREATE TABLE customers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE COLLATE NOCASE,  -- 'A@x.example' and 'a@x.example' clash
    company     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    verified    INTEGER NOT NULL CHECK (verified IN (0, 1))  -- SQLite has no BOOL type
);

CREATE TABLE plans (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL UNIQUE,
    monthly_price_cents  INTEGER NOT NULL CHECK (monthly_price_cents > 0),
    seats                INTEGER NOT NULL CHECK (seats > 0)
);

CREATE TABLE subscriptions (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    plan_id      TEXT NOT NULL REFERENCES plans(id),
    status       TEXT NOT NULL CHECK (status IN ('active', 'past_due', 'canceled')),
    started_at   TEXT NOT NULL,  -- date
    renews_at    TEXT NOT NULL   -- date
);

CREATE TABLE invoices (
    id               TEXT PRIMARY KEY,
    subscription_id  TEXT NOT NULL REFERENCES subscriptions(id),
    period_start     TEXT NOT NULL,  -- date, inclusive
    period_end       TEXT NOT NULL,  -- date, exclusive
    amount_cents     INTEGER NOT NULL CHECK (amount_cents >= 0),
    status           TEXT NOT NULL CHECK (status IN ('paid', 'open', 'void'))
);

CREATE TABLE payments (
    id            TEXT PRIMARY KEY,
    invoice_id    TEXT NOT NULL REFERENCES invoices(id),
    amount_cents  INTEGER NOT NULL CHECK (amount_cents > 0),
    paid_at       TEXT NOT NULL,  -- timestamp of the attempt
    method        TEXT NOT NULL CHECK (method IN ('card', 'ach', 'wire')),
    status        TEXT NOT NULL CHECK (status IN ('succeeded', 'failed'))
);

CREATE TABLE refunds (
    id            TEXT PRIMARY KEY,
    payment_id    TEXT NOT NULL REFERENCES payments(id),
    amount_cents  INTEGER NOT NULL CHECK (amount_cents > 0),
    reason        TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE tickets (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    subject      TEXT NOT NULL,
    body         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('open', 'pending', 'resolved', 'escalated')),
    created_at   TEXT NOT NULL
);

CREATE TABLE notes (
    id          TEXT PRIMARY KEY,
    ticket_id   TEXT NOT NULL REFERENCES tickets(id),
    body        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

-- Written by the environment (Phase 2): one row per tool call that changed state.
CREATE TABLE audit_log (
    id         INTEGER PRIMARY KEY,
    step_idx   INTEGER NOT NULL,
    tool       TEXT NOT NULL,
    args_json  TEXT NOT NULL,
    ts         TEXT NOT NULL
);

-- Tools look rows up by these foreign keys, so index them.
CREATE INDEX idx_subscriptions_customer ON subscriptions(customer_id);
CREATE INDEX idx_invoices_subscription ON invoices(subscription_id);
CREATE INDEX idx_payments_invoice      ON payments(invoice_id);
CREATE INDEX idx_refunds_payment       ON refunds(payment_id);
CREATE INDEX idx_tickets_customer      ON tickets(customer_id);
CREATE INDEX idx_notes_ticket          ON notes(ticket_id);
