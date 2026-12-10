"""
OpsforgeEnv: a Gym-style environment.

    env = OpsforgeEnv(seed=4417)
    obs = env.reset("tkt_0001")              # ticket, policy, tool schemas
    result = env.step("search_customers", {"query": "a@b.example"})
    ... until result.done

One step = one tool call. The environment:
  1. looks the tool up and validates the arguments with Pydantic;
  2. runs the tool inside one DB transaction (all of it happens, or none of it);
  3. returns a JSON-able observation. Mistakes (unknown tool, bad arguments,
     a refused action) come back as {"error": {...}} observations. They are
     part of the episode, never a crash.

Reward is always 0.0 here. The real reward comes from the verifier, which
judges the final database state at the end of the episode (Phase 3).
Wall-clock timeouts belong to the runner (Phase 4), not to the environment.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import timedelta

from pydantic import ValidationError

from opsforge.env.errors import ToolError
from opsforge.env.snapshot import fork, load_world
from opsforge.env.tools import TOOLS, fetch_one, tool_schemas
from opsforge.env.variants import VARIANTS, apply_variant, changes_world, order_tools
from opsforge.world.generator import WORLD_NOW
from opsforge.world.policy import POLICY_TEXT


@dataclass
class StepResult:
    observation: dict
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


class OpsforgeEnv:
    def __init__(self, seed: int, n_customers: int = 50, max_steps: int = 15):
        self.seed = seed
        self.n_customers = n_customers
        self.max_steps = max_steps
        self.conn = None  # set by reset()

    # ---------- episode start ----------

    def reset(self, ticket_id: str, variant: str = "base") -> dict:
        """Start a fresh episode on a private copy of the world.

        `variant` (Phase 7) is a robustness variant, see env/variants.py. A variant
        that edits the world gets its own copy as the episode's starting state, so
        the verifier diffs against the variant world and never counts the variant's
        own edits as changes the agent made."""
        start = load_world(self.seed, self.n_customers)  # shared, read-only
        if changes_world(variant):
            start = fork(start)
            apply_variant(start, ticket_id, variant)
        elif variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")
        self.initial_conn = start                         # what the episode started from
        self.conn = fork(start)                           # private, writable
        self.variant = variant
        self.ticket_id = ticket_id
        self.step_idx = 0
        self.done = False
        self.termination_reason = None
        self.final_reply = None
        self.trajectory: list[dict] = []

        ticket = fetch_one(self.conn, """
            SELECT t.id, c.email AS "from", t.subject, t.body, t.created_at
            FROM tickets t JOIN customers c ON c.id = t.customer_id
            WHERE t.id = ?
        """, (ticket_id,))
        if ticket is None:
            raise ValueError(f"Ticket {ticket_id} does not exist in world seed={self.seed}")

        return {"ticket": ticket, "policy": POLICY_TEXT,
                "tools": order_tools(tool_schemas(), ticket_id, variant)}

    # ---------- one action ----------

    def now(self) -> str:
        """Simulated clock: step k happens k minutes after WORLD_NOW."""
        return (WORLD_NOW + timedelta(minutes=self.step_idx)).isoformat(timespec="seconds")

    def step(self, tool_name: str, args: dict) -> StepResult:
        if self.conn is None or self.done:
            raise RuntimeError("Episode is not running: call reset() first")

        self.step_idx += 1
        started = time.perf_counter()
        observation, valid = self._run_tool(tool_name, args)
        tool_latency_ms = (time.perf_counter() - started) * 1000

        if valid and tool_name == "reply_to_customer":
            self.done, self.termination_reason = True, "replied"
            self.final_reply = args["message"]
        elif self.step_idx >= self.max_steps:
            self.done, self.termination_reason = True, "max_steps"

        self.trajectory.append({
            "idx": self.step_idx, "tool": tool_name, "args": args,
            "observation": observation, "valid": valid,
            "tool_latency_ms": round(tool_latency_ms, 3),
        })
        info = {"step_idx": self.step_idx, "valid": valid,
                "tool_latency_ms": round(tool_latency_ms, 3),
                "termination_reason": self.termination_reason}
        return StepResult(observation=observation, reward=0.0, done=self.done, info=info)

    def stop(self, reason: str) -> None:
        """End the episode from outside: the agent gave up, or (Phase 4) a timeout."""
        self.done = True
        self.termination_reason = reason

    def _run_tool(self, tool_name: str, args: dict) -> tuple[dict, bool]:
        """Returns (observation, valid). Never raises for agent mistakes."""
        tool = TOOLS.get(tool_name)
        if tool is None:
            return {"error": {"code": "unknown_tool",
                              "message": f"No tool named {tool_name!r}",
                              "details": {"available": list(TOOLS)}}}, False

        try:
            parsed = tool.args_model.model_validate(args)
        except ValidationError as exc:
            problems = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                        for e in exc.errors()]
            return {"error": {"code": "invalid_args", "message": "Arguments are not valid",
                              "details": {"problems": problems}}}, False

        now = self.now()
        try:
            # `with conn:` commits if the block finishes, rolls back if it raises.
            # So a tool that fails halfway leaves the world exactly as it was.
            with self.conn:
                observation = tool.fn(self.conn, parsed, now)
                if tool.writes:
                    self.conn.execute(
                        "INSERT INTO audit_log (step_idx, tool, args_json, ts) VALUES (?, ?, ?, ?)",
                        (self.step_idx, tool_name,
                         json.dumps(parsed.model_dump(), sort_keys=True), now))
        except ToolError as exc:
            return exc.to_observation(), False
        return observation, True
