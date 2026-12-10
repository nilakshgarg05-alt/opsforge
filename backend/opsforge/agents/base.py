"""
The agent interface and the loop that connects an agent to the environment.

The environment never calls the agent and the agent never touches the DB:
they only exchange (tool, args) and observations. That separation is what lets
the same environment judge an LLM, a scripted oracle or a random agent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from opsforge.env.core import OpsforgeEnv


class Agent(ABC):
    name: str = "agent"
    # Measurements for the last act() call (LLM latency, tokens). Empty for scripted agents.
    last_stats: dict = {}

    def reset(self, first_observation: dict) -> None:
        """Called once at the start of an episode with the ticket, policy and tools."""

    @abstractmethod
    def act(self, observation: dict) -> tuple[str, dict] | None:
        """Return the next (tool, args), or None to give up."""

    async def act_async(self, observation: dict) -> tuple[str, dict] | None:
        """Async version used by the benchmark runner. Agents that wait on the
        network (the LLM agent) override this; scripted agents just reuse act()."""
        return self.act(observation)

    async def close(self) -> None:
        """Release resources (e.g. the HTTP client) at the end of an episode."""


async def play_episode_async(env: OpsforgeEnv, agent: Agent, ticket_id: str,
                             variant: str = "base") -> OpsforgeEnv:
    """Same loop as play_episode, but awaits the agent and records its stats per step."""
    observation = env.reset(ticket_id, variant)
    agent.reset(observation)
    while not env.done:
        action = await agent.act_async(observation)
        if action is None:
            env.stop("agent_stopped")
            break
        tool, args = action
        result = env.step(tool, args)
        env.trajectory[-1].update(agent.last_stats)  # llm latency + tokens, if any
        observation = result.observation
    return env


def play_episode(env: OpsforgeEnv, agent: Agent, ticket_id: str,
                 variant: str = "base") -> OpsforgeEnv:
    """Run one episode to the end. Returns the env (trajectory, final DB, reason)."""
    observation = env.reset(ticket_id, variant)
    agent.reset(observation)
    while not env.done:
        action = agent.act(observation)
        if action is None:
            env.stop("agent_stopped")
            break
        tool, args = action
        observation = env.step(tool, args).observation
    return env
