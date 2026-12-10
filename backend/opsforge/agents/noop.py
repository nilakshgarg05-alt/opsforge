"""
The no-op agent: replies politely and does nothing else.
If it PASSES a task, the task doesn't require any real work, so the task is broken.
"""

from opsforge.agents.base import Agent


class NoopAgent(Agent):
    name = "noop"

    def act(self, observation: dict) -> tuple[str, dict]:
        return "reply_to_customer", {"message": "Thanks for reaching out, we're looking into it."}
