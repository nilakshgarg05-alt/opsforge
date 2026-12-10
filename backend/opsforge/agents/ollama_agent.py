"""
LLM agent backed by a local Ollama model, using Ollama's native tool calling.

No framework: we keep the chat history as a list of messages and POST it to
/api/chat with the tool schemas. Each call returns either a tool call (we pass
it to the environment) or plain text.

Decisions:
  * One tool call per turn. If the model returns several, only the first is
    executed, because one environment step = one action.
  * Plain text with no tool call is a wasted turn: it becomes an invalid step
    named "<no_tool_call>", and the model is told to call a tool.
  * num_ctx = 8192: Ollama's default context window is smaller than our prompt
    (policy + 11 tool schemas + growing history) and it silently drops what
    doesn't fit.
  * temperature > 0 with a per-trial seed: trials differ from each other (so
    pass^k means something) but each trial can be re-run with the same seed.
"""

from __future__ import annotations

import json
import time

import httpx

from opsforge.agents.base import Agent

NO_TOOL_CALL = "<no_tool_call>"

SYSTEM_PROMPT = """You are a customer support agent for a B2B SaaS company.
Resolve the customer's ticket by calling the tools, exactly one tool call per turn.
Look things up before acting. Follow the policy below exactly.
When you are finished, call reply_to_customer with your final message.

{policy}"""

NO_TOOL_CALL_NUDGE = ("You did not call a tool. Every turn must be exactly one tool call. "
                      "To answer the customer, call reply_to_customer.")


# The three message builders below are shared with bench/export.py, so an
# exported trajectory is built by the same code as the prompt the model saw.

def opening_messages(first_observation: dict) -> list[dict]:
    ticket = first_observation["ticket"]
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(policy=first_observation["policy"])},
        {"role": "user", "content": f"Ticket {ticket['id']} from {ticket['from']}\n"
                                    f"Subject: {ticket['subject']}\n\n{ticket['body']}"},
    ]


def feedback_message(last_tool: str, observation: dict) -> dict:
    """What the model is told about the result of its previous turn."""
    if last_tool == NO_TOOL_CALL:
        return {"role": "user", "content": NO_TOOL_CALL_NUDGE}
    return {"role": "tool", "tool_name": last_tool, "content": json.dumps(observation)}


def tool_call_message(name: str, arguments, content: str = "") -> dict:
    return {"role": "assistant", "content": content,
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class OllamaAgent(Agent):
    def __init__(self, model: str, *, base_url: str = "http://localhost:11434",
                 temperature: float = 0.7, seed: int = 0, num_ctx: int = 8192,
                 request_timeout_s: float = 300.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.name = model
        self.model = model
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}
        # `transport` lets tests swap in a fake Ollama server; normally it is None.
        self.client = httpx.AsyncClient(base_url=base_url, timeout=request_timeout_s,
                                        transport=transport)
        self.last_stats = {}

    def reset(self, first_observation: dict) -> None:
        self.tools = first_observation["tools"]
        self.messages = opening_messages(first_observation)
        self.last_tool = None  # the tool we asked for on the previous turn

    def act(self, observation: dict):
        raise NotImplementedError("OllamaAgent is async: use act_async")

    async def act_async(self, observation: dict) -> tuple[str, dict]:
        # 1. Tell the model what happened on its previous turn.
        if self.last_tool is not None:
            self.messages.append(feedback_message(self.last_tool, observation))

        # 2. Ask the model for its next move.
        started = time.perf_counter()
        response = await self.client.post("/api/chat", json={
            "model": self.model, "messages": self.messages, "tools": self.tools,
            "stream": False, "options": self.options})
        response.raise_for_status()
        data = response.json()
        self.last_stats = {
            "llm_latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "generation_ms": round(data.get("eval_duration", 0) / 1e6, 1),  # ns -> ms
        }

        # 3. Turn the reply into an action.
        message = data["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            self.messages.append({"role": "assistant", "content": message.get("content", "")})
            self.last_tool = NO_TOOL_CALL
            return NO_TOOL_CALL, {"text": message.get("content", "")}

        function = calls[0]["function"]
        args = function.get("arguments") or {}
        if isinstance(args, str):  # some models send arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass  # leave it as a string; the environment reports invalid_args
        self.messages.append(tool_call_message(function["name"], args,
                                               message.get("content", "")))
        self.last_tool = function["name"]
        return function["name"], args

    async def close(self) -> None:
        await self.client.aclose()


class OllamaUnavailable(RuntimeError):
    """Ollama is down or the model isn't pulled."""


async def check_ollama(model: str, base_url: str = "http://localhost:11434") -> None:
    """Fail early with a clear message if Ollama is down or the model isn't pulled."""
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10) as client:
            tags = (await client.get("/api/tags")).json()
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(f"Ollama is not reachable at {base_url} ({exc}). Is it running?")
    names = [m["name"] for m in tags.get("models", [])]
    if model not in names and f"{model}:latest" not in names:
        raise OllamaUnavailable(f"Model {model!r} not found in Ollama. Pulled models: {names}. "
                                f"Run: ollama pull {model}")
