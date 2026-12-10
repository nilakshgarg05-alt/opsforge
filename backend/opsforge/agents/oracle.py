"""
Scripted agents. The oracle replays a task's reference solution. Mutation
testing reuses the same class to replay deliberately wrong scripts.
"""

from __future__ import annotations

from opsforge.agents.base import Agent
from opsforge.tasks.spec import TaskSpec, ToolCall


class ScriptedAgent(Agent):
    name = "scripted"

    def __init__(self, actions: list[ToolCall]):
        self.actions = actions
        self.next_index = 0

    def reset(self, first_observation: dict) -> None:
        self.next_index = 0

    def act(self, observation: dict) -> tuple[str, dict] | None:
        if self.next_index >= len(self.actions):
            return None  # script finished without ending the episode
        call = self.actions[self.next_index]
        self.next_index += 1
        return call.tool, call.args


class OracleAgent(ScriptedAgent):
    """Plays the reference solution. If it fails a task, the task is broken."""
    name = "oracle"

    def __init__(self, spec: TaskSpec):
        super().__init__(spec.reference_solution)
