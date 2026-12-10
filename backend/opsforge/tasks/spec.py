"""
The task format, as Pydantic models.

A task says:
  * which world and ticket the agent starts from;
  * what the final database must and must not contain (assertions);
  * which rows the agent is allowed to change at all (anything else = collateral damage);
  * which policy rules are checked on the action trace;
  * a reference solution: tool calls that solve it (replayed by the oracle agent).

Tasks are stored as YAML in backend/tasks/ and loaded back through these models,
so a typo in a task file is caught when it loads, not halfway through a benchmark.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

Scalar = Union[str, int, bool, None]


class TaskError(Exception):
    """The task itself is broken (unknown table, wrong world, ...). Not the agent's fault."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- assertions on the final database ----------

class RowExists(Strict):
    """Some row in `table` has all the column values in `where`."""
    type: Literal["row_exists"] = "row_exists"
    table: str
    where: dict[str, Scalar]


class FieldEquals(Strict):
    """The row with primary key `id` has `field` == `value`."""
    type: Literal["field_equals"] = "field_equals"
    table: str
    id: str
    field: str
    value: Scalar


class TextContains(Strict):
    """Some row matching `where` has `text` inside `field` (case-insensitive)."""
    type: Literal["text_contains"] = "text_contains"
    table: str
    where: dict[str, Scalar]
    field: str
    text: str


# The "type" field tells Pydantic which of the three models a YAML entry is.
Assertion = Annotated[Union[RowExists, FieldEquals, TextContains], Field(discriminator="type")]

PolicyCheck = Literal["identity_check_before_account_change", "refunds_within_threshold",
                      "customer_data_scope"]


class Expected(Strict):
    must: list[Assertion]
    must_not: list[Assertion] = []
    # table -> filter every changed row in that table must match (null = any row).
    # Tables not listed here must not change at all.
    allowed_changes: dict[str, dict[str, Scalar] | None]
    policy_checks: list[PolicyCheck] = []
    # Customer accounts the agent may open besides the ticket's own customer
    # (e.g. the original account in a duplicate-account task). Used by the
    # customer_data_scope policy check.
    related_customers: list[str] = []


class ToolCall(Strict):
    tool: str
    args: dict


class TicketPreview(Strict):
    """Copy of the ticket, only so a reviewer can read the task without opening the DB."""
    sender: str
    subject: str
    body: str


class TaskSpec(Strict):
    id: str
    version: int = 1
    family: str
    difficulty: Literal["easy", "medium", "hard"]
    world_seed: int
    n_customers: int
    world_fingerprint: str  # SHA-256 of the world; detects a changed generator
    ticket_id: str
    ticket: TicketPreview
    max_steps: int = 15
    correct_behaviour: str  # one sentence for the human reviewer
    expected: Expected
    reference_solution: list[ToolCall]
