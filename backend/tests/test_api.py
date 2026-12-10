"""
Tests for the REST API (Phase 5). Each test gets its own temporary task folder
and database, so the real opsforge.db is never touched. No LLM is used.
"""

import time

import pytest
from fastapi.testclient import TestClient

from opsforge.api.main import create_app
from opsforge.tasks.generate import tasks_for_seed
from opsforge.tasks.loader import save_task

FAMILIES = ["double-charge-refund", "failed-payment-explain", "plan-change-explain"]


@pytest.fixture(scope="module")
def specs():
    all_specs = tasks_for_seed(4417)
    return [next(s for s in all_specs if s.family == f) for f in FAMILIES]


@pytest.fixture
def client(tmp_path, specs):
    tasks_dir = tmp_path / "tasks"
    for spec in specs:
        save_task(spec, tasks_dir)
    app = create_app(f"sqlite:///{tmp_path / 'test.db'}", tasks_dir)
    with TestClient(app) as c:  # `with` runs the startup code (DB + task sync)
        yield c


def version_id(client, slug):
    return next(t["task_version_id"] for t in client.get("/tasks").json() if t["slug"] == slug)


def wait_for_run(client, run_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.1)
    raise AssertionError("run did not finish")


# ---------- startup ----------

def test_health_and_task_sync(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["tasks"] == 3
    tasks = client.get("/tasks").json()
    assert {t["status"] for t in tasks} == {"draft"}
    assert all(t["gate"]["passed"] for t in tasks)


# ---------- live sessions (HTTP reset/step) ----------

def test_session_plays_reference_solution_to_reward_1(client, specs):
    spec = specs[0]
    created = client.post("/sessions", json={"task_version_id": version_id(client, spec.id)})
    assert created.status_code == 201
    sid = created.json()["session_id"]
    assert created.json()["observation"]["ticket"]["id"] == spec.ticket_id

    for i, call in enumerate(spec.reference_solution, start=1):
        response = client.post(f"/sessions/{sid}/step",
                               json={"step_idx": i, "tool": call.tool, "args": call.args})
        assert response.status_code == 200
    last = response.json()
    assert last["done"] and last["reward"] == 1.0 and last["verdict"]["passed"]

    detail = client.get(f"/sessions/{sid}").json()
    assert "refunds" in detail["diff"]


def test_step_retries_are_idempotent_and_conflicts_rejected(client, specs):
    spec = specs[0]
    sid = client.post("/sessions", json={"task_version_id": version_id(client, spec.id)}) \
        .json()["session_id"]
    step = {"step_idx": 1, "tool": "search_customers", "args": {"query": spec.ticket.sender}}
    first = client.post(f"/sessions/{sid}/step", json=step).json()
    assert client.post(f"/sessions/{sid}/step", json=step).json() == first  # same answer
    assert len(client.get(f"/sessions/{sid}").json()["trajectory"]) == 1   # applied once

    different = {**step, "args": {"query": "someone else"}}
    assert client.post(f"/sessions/{sid}/step", json=different).status_code == 409
    skip_ahead = {**step, "step_idx": 5}
    assert client.post(f"/sessions/{sid}/step", json=skip_ahead).status_code == 409


def test_bad_args_are_an_observation_not_an_http_error(client, specs):
    sid = client.post("/sessions", json={"task_version_id": version_id(client, specs[0].id)}) \
        .json()["session_id"]
    response = client.post(f"/sessions/{sid}/step",
                           json={"step_idx": 1, "tool": "get_customer", "args": "nonsense"})
    assert response.status_code == 200
    assert response.json()["observation"]["error"]["code"] == "invalid_args"


def test_step_after_episode_end_is_rejected(client, specs):
    sid = client.post("/sessions", json={"task_version_id": version_id(client, specs[0].id)}) \
        .json()["session_id"]
    end = client.post(f"/sessions/{sid}/step", json={
        "step_idx": 1, "tool": "reply_to_customer", "args": {"message": "bye"}}).json()
    assert end["done"] and end["reward"] == 0.0
    late = client.post(f"/sessions/{sid}/step", json={
        "step_idx": 2, "tool": "reply_to_customer", "args": {"message": "again"}})
    assert late.status_code == 409


def test_unknown_session_and_task_version(client):
    assert client.get("/sessions/nope").status_code == 404
    assert client.post("/sessions", json={"task_version_id": 9999}).status_code == 404


# ---------- authoring and review workflow ----------

def test_review_workflow(client, specs):
    slug = specs[1].id
    assert client.post(f"/tasks/{slug}/review", json={
        "reviewer_id": "alice", "decision": "approve"}).status_code == 409   # not submitted yet
    assert client.post(f"/tasks/{slug}/submit").json()["status"] == "in_review"
    assert client.post(f"/tasks/{slug}/review", json={
        "reviewer_id": "generator", "decision": "approve"}).status_code == 409  # own task
    approved = client.post(f"/tasks/{slug}/review", json={
        "reviewer_id": "alice", "decision": "approve", "comment": "checked the IDs"})
    assert approved.json()["status"] == "approved"
    detail = client.get(f"/tasks/{slug}").json()
    assert detail["reviews"][0]["reviewer_id"] == "alice"


def test_editing_a_task_creates_a_new_draft_version(client, specs, tmp_path):
    spec = specs[2]
    client.post(f"/tasks/{spec.id}/submit")
    client.post(f"/tasks/{spec.id}/review", json={"reviewer_id": "alice", "decision": "approve"})

    edited = spec.model_copy(update={"correct_behaviour": "Explain the proration clearly."})
    saved = client.post("/tasks", json={"spec": edited.model_dump(mode="json"), "author_id": "bob"})
    assert saved.status_code == 201
    new_version = spec.version + 1
    assert saved.json()["version"] == new_version and saved.json()["status"] == "draft"  # review again
    assert (tmp_path / "tasks" / f"{spec.id}.yaml").read_text().count(f"version: {new_version}") == 1
    assert len(client.get(f"/tasks/{spec.id}").json()["versions"]) == 2


def test_draft_with_wrong_world_fingerprint_is_rejected(client, specs):
    bad = specs[0].model_copy(update={"id": "new-task", "world_fingerprint": "0" * 64})
    response = client.post("/tasks", json={"spec": bad.model_dump(mode="json"),
                                           "author_id": "bob"})
    assert response.status_code == 422


def test_validate_endpoint_reports_every_mutant(client, specs):
    report = client.post(f"/tasks/{specs[0].id}/validate").json()
    assert report["gate_passed"] and report["oracle"]["passed"] and not report["noop"]["passed"]
    assert report["mutants"] and all(m["killed"] for m in report["mutants"])


# ---------- runs, metrics, comparison, stored episodes ----------

def test_runs_metrics_compare_and_episode_replay(client, specs):
    oracle = client.post("/runs", json={"agent": "oracle", "trials": 2})
    assert oracle.status_code == 202 and oracle.json()["episodes"] == 6
    oracle_run = wait_for_run(client, oracle.json()["run_id"])
    assert oracle_run["status"] == "finished" and oracle_run["success_rate"] == 1.0

    noop_id = client.post("/runs", json={"agent": "noop"}).json()["run_id"]
    wait_for_run(client, noop_id)

    metrics = client.get(f"/runs/{oracle_run['id']}/metrics").json()
    assert metrics["pass_hat_k"]["2"] == 1.0 and len(metrics["by_task"]) == 3

    comparison = client.get(f"/runs/compare?a={oracle_run['id']}&b={noop_id}").json()
    assert comparison["mean_difference"] == 1.0 and comparison["significant"]
    assert comparison["a_better"] == 3

    episode_id = client.get(f"/runs/{oracle_run['id']}").json()["episode_list"][0]["id"]
    episode = client.get(f"/episodes/{episode_id}").json()
    assert episode["replay_matches"] is True       # deterministic replay rebuilds the trace
    assert episode["success"] and episode["diff"]

    assert [r["id"] for r in client.get("/runs").json()] == [noop_id, oracle_run["id"]]


def test_run_with_variants_export_and_analysis(client):
    started = client.post("/runs", json={"agent": "oracle",
                                         "variants": ["distractor", "paraphrase"]})
    assert started.status_code == 202 and started.json()["episodes"] == 9  # 3 tasks x 3 variants
    run = wait_for_run(client, started.json()["run_id"])

    metrics = client.get(f"/runs/{run['id']}/metrics").json()
    assert metrics["episodes"] == 3                                  # headline = base only
    assert metrics["robustness"]["paraphrase"]["consistency"] == 1.0  # oracle never flips

    episodes = client.get(f"/runs/{run['id']}").json()["episode_list"]
    distractor = next(e for e in episodes if e["variant"] == "distractor")
    replay = client.get(f"/episodes/{distractor['id']}").json()
    assert replay["variant"] == "distractor" and replay["replay_matches"] is True
    paraphrased = next(e for e in episodes if e["variant"] == "paraphrase")
    shown = client.get(f"/episodes/{paraphrased['id']}").json()["ticket"]
    base_ep = next(e for e in episodes if e["variant"] == "base"
                   and e["task_id"] == paraphrased["task_id"])
    assert shown["body"] != client.get(f"/episodes/{base_ep['id']}").json()["ticket"]["body"]

    export = client.get(f"/runs/{run['id']}/export?kind=trajectories")
    assert export.status_code == 200 and "attachment" in export.headers["content-disposition"]
    assert len(export.text.splitlines()) == 9
    assert client.get(f"/runs/{run['id']}/export?kind=preferences").text == ""  # no failures
    assert client.get(f"/runs/{run['id']}/export?kind=nope").status_code == 422

    # oracle runs are pipeline checks, not models: the analysis leaves them out
    assert client.get("/analysis/tasks").json()["tasks"] == []
    assert client.post("/runs", json={"agent": "oracle",
                                      "variants": ["typo"]}).status_code == 422


def test_run_with_no_matching_tasks_is_rejected(client):
    response = client.post("/runs", json={"agent": "oracle", "task_filter": "no-such-task*"})
    assert response.status_code == 422


def test_only_approved_runs_skip_drafts(client):
    response = client.post("/runs", json={"agent": "oracle", "only_approved": True})
    assert response.status_code == 422  # nothing is approved yet
    assert len(response.json()["detail"]["skipped"]) == 3


# ---------- datasets ----------

def test_dataset_generate_and_report(client):
    generated = client.post("/datasets/generate", json={"seed": 4417, "scale": 50})
    assert generated.status_code == 201
    report = generated.json()
    assert report["id"] == "seed4417-n50"
    assert set(report["invariants"].values()) == {0}
    assert report["edge_cases"]["double_charge"] == 5
    again = client.get("/datasets/seed4417-n50/report").json()
    assert again["fingerprint"] == report["fingerprint"]
    assert client.get("/datasets/whatever/report").status_code == 404
    tickets = client.get("/datasets/seed4417-n50/tickets").json()
    assert len(tickets) == report["tables"]["tickets"]
    assert tickets[0]["id"] == "tkt_0001" and "@" in tickets[0]["sender"]
    assert client.post("/datasets/generate", json={"seed": 1, "scale": 5}).status_code == 422
