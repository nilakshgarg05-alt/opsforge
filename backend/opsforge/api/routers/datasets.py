"""
World datasets.

    POST /datasets/generate {seed, scale}   build a world, return its validation report
    GET  /datasets/{id}/report              same report, id like "seed4417-n50"

Worlds are deterministic, so nothing needs storing: (seed, scale) fully
identifies a world, and the report can always be rebuilt.
"""

from __future__ import annotations

import re
from collections import Counter

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from opsforge.env.snapshot import load_world, world_fingerprint
from opsforge.world.generator import generate_world, table_counts
from opsforge.world.invariants import ALL_INVARIANT_NAMES, InvariantError, check_invariants

router = APIRouter(prefix="/datasets", tags=["datasets"])


class GenerateRequest(BaseModel):
    seed: int
    scale: int = Field(50, ge=10, le=2000, description="number of customers")


def count_by(conn, sql: str) -> dict:
    return dict(conn.execute(sql).fetchall())


def report(seed: int, scale: int) -> dict:
    try:
        conn, manifest = generate_world(seed, scale)
    except InvariantError as exc:
        raise HTTPException(422, f"World breaks invariants: {exc}")
    violations = check_invariants(conn)
    return {
        "id": f"seed{seed}-n{scale}", "seed": seed, "scale": scale,
        "fingerprint": world_fingerprint(seed, scale),
        "tables": table_counts(conn),
        "invariants": {name: len(violations.get(name, [])) for name in ALL_INVARIANT_NAMES},
        "edge_cases": dict(Counter(c["kind"] for c in manifest["edge_cases"])),
        "manifest": manifest["edge_cases"],
        "distributions": {
            "plans": count_by(conn, "SELECT plan_id, COUNT(*) FROM subscriptions GROUP BY plan_id"),
            "subscription_status": count_by(conn, "SELECT status, COUNT(*) FROM subscriptions GROUP BY status"),
            "invoice_status": count_by(conn, "SELECT status, COUNT(*) FROM invoices GROUP BY status"),
            "payment_status": count_by(conn, "SELECT status, COUNT(*) FROM payments GROUP BY status"),
            "payment_method": count_by(conn, "SELECT method, COUNT(*) FROM payments GROUP BY method"),
            "ticket_status": count_by(conn, "SELECT status, COUNT(*) FROM tickets GROUP BY status"),
        },
    }


@router.post("/generate", status_code=201)
def generate(body: GenerateRequest) -> dict:
    return report(body.seed, body.scale)


def parse_dataset_id(dataset_id: str) -> tuple[int, int]:
    match = re.fullmatch(r"seed(-?\d+)-n(\d+)", dataset_id)
    if not match:
        raise HTTPException(404, "Dataset id must look like seed4417-n50")
    scale = int(match.group(2))
    if not 10 <= scale <= 2000:
        raise HTTPException(422, "scale must be between 10 and 2000")
    return int(match.group(1)), scale


@router.get("/{dataset_id}/report")
def get_report(dataset_id: str) -> dict:
    return report(*parse_dataset_id(dataset_id))


@router.get("/{dataset_id}/tickets")
def list_tickets(dataset_id: str) -> list[dict]:
    """Every ticket in the world, for the task authoring form."""
    seed, scale = parse_dataset_id(dataset_id)
    rows = load_world(seed, scale).execute("""
        SELECT t.id, c.email, t.subject, t.body, t.status, t.customer_id
        FROM tickets t JOIN customers c ON c.id = t.customer_id ORDER BY t.id""").fetchall()
    return [{"id": r[0], "sender": r[1], "subject": r[2], "body": r[3], "status": r[4],
             "customer_id": r[5]} for r in rows]
