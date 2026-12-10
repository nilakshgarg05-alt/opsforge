"""
Live episodes over HTTP: the Gym interface for agents outside this process
(another language, an RL trainer, ...).

    POST /sessions                    {task_version_id}            -> reset
    POST /sessions/{id}/step          {step_idx, tool, args}       -> one action
    GET  /sessions/{id}                                            -> trajectory, diff, verdict
    DELETE /sessions/{id}

step_idx makes retries safe. Networks fail: a client may send the same step
twice because it never saw the first answer.
  * step_idx == next step          -> apply it
  * step_idx already applied, same action      -> return the stored answer, apply nothing
  * step_idx already applied, different action -> 409 Conflict
  * step_idx skips ahead           -> 409 Conflict
Live sessions are kept in memory (lost on restart, capped at MAX_LIVE).
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from opsforge.api.deps import get_db, not_found
from opsforge.env.core import OpsforgeEnv
from opsforge.store.models import TaskVersion
from opsforge.tasks.diff import diff_worlds
from opsforge.tasks.spec import TaskSpec
from opsforge.tasks.verifier import Verdict, verify

router = APIRouter(prefix="/sessions", tags=["live sessions"])
MAX_LIVE = 100


class SessionCreate(BaseModel):
    task_version_id: int


class StepRequest(BaseModel):
    step_idx: int = Field(ge=1)
    tool: str
    args: Any = Field(default_factory=dict)  # anything: bad args are the env's job to report


@dataclass
class LiveSession:
    env: OpsforgeEnv
    spec: TaskSpec
    task_version_id: int
    actions: list[tuple[str, Any]] = field(default_factory=list)
    responses: list[dict] = field(default_factory=list)
    verdict: Verdict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)  # one step at a time


def verdict_json(v: Verdict) -> dict:
    return {"reward": v.reward, "passed": v.passed, "failure_tag": v.failure_tag,
            "checks": [asdict(c) for c in v.checks]}


def get_live(request: Request, session_id: str) -> LiveSession:
    live = request.app.state.live.get(session_id)
    if live is None:
        raise not_found(f"Session {session_id}")
    return live


@router.post("", status_code=201)
def create_session(body: SessionCreate, request: Request, db: Session = Depends(get_db)) -> dict:
    version = db.get(TaskVersion, body.task_version_id)
    if version is None:
        raise not_found(f"Task version {body.task_version_id}")
    spec = TaskSpec.model_validate(version.spec_json)
    env = OpsforgeEnv(spec.world_seed, spec.n_customers, spec.max_steps)
    observation = env.reset(spec.ticket_id)

    store = request.app.state.live
    while len(store) >= MAX_LIVE:
        store.popitem(last=False)  # forget the oldest session
    session_id = uuid.uuid4().hex
    store[session_id] = LiveSession(env=env, spec=spec, task_version_id=version.id)
    return {"session_id": session_id, "task_id": spec.id, "max_steps": spec.max_steps,
            "observation": observation}


@router.post("/{session_id}/step")
def step(session_id: str, body: StepRequest, request: Request) -> dict:
    live = get_live(request, session_id)
    with live.lock:
        applied = len(live.responses)
        if body.step_idx <= applied:
            if live.actions[body.step_idx - 1] == (body.tool, body.args):
                return live.responses[body.step_idx - 1]  # safe retry
            raise HTTPException(409, f"Step {body.step_idx} was already applied with a "
                                     f"different action")
        if body.step_idx != applied + 1:
            raise HTTPException(409, f"Expected step_idx {applied + 1}, got {body.step_idx}")
        if live.env.done:
            raise HTTPException(409, "Episode is finished")

        result = live.env.step(body.tool, body.args)
        response = {"step_idx": body.step_idx, "observation": result.observation,
                    "reward": 0.0, "done": result.done, "info": result.info}
        if result.done:
            # Sparse reward, as in RL: the verifier's verdict arrives on the last step.
            live.verdict = verify(live.spec, live.env.initial_conn, live.env.conn,
                                  live.env.trajectory, live.env.termination_reason)
            response["reward"] = live.verdict.reward
            response["verdict"] = verdict_json(live.verdict)
        live.actions.append((body.tool, body.args))
        live.responses.append(response)
        return response


@router.get("/{session_id}")
def get_session(session_id: str, request: Request) -> dict:
    live = get_live(request, session_id)
    with live.lock:
        return {"session_id": session_id, "task_id": live.spec.id,
                "task_version_id": live.task_version_id, "done": live.env.done,
                "termination_reason": live.env.termination_reason,
                "trajectory": live.env.trajectory,
                "diff": diff_worlds(live.env.initial_conn, live.env.conn),
                "verdict": verdict_json(live.verdict) if live.verdict else None}


@router.delete("/{session_id}", status_code=204)
def delete_session(session_id: str, request: Request) -> None:
    get_live(request, session_id)
    del request.app.state.live[session_id]
