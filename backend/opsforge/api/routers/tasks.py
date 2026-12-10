"""
Task authoring and review.

    GET  /tasks                    list with status and gate results
    GET  /tasks/{slug}             detail: versions, latest spec, reviews
    POST /tasks                    save a draft (new task, or new version of one)
    POST /tasks/{slug}/validate    full gate report: oracle, no-op, every mutant
    POST /tasks/{slug}/submit      draft -> in_review (gate must pass)
    POST /tasks/{slug}/review      approve / reject (not by the author)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from opsforge.api.deps import get_db, not_found
from opsforge.store.models import Review, Task, TaskVersion
from opsforge.tasks import catalog
from opsforge.tasks.spec import TaskError, TaskSpec
from opsforge.tasks.validate import validate_task

router = APIRouter(prefix="/tasks", tags=["tasks"])


class DraftRequest(BaseModel):
    spec: TaskSpec
    author_id: str


class ReviewRequest(BaseModel):
    reviewer_id: str
    decision: str  # approve | reject
    comment: str = ""


def gate_json(v: TaskVersion) -> dict:
    return {"oracle_passed": v.oracle_passed, "noop_failed": v.noop_failed,
            "mutation_score": v.mutation_score, "passed": catalog.gate_passed(v)}


def get_task(db: Session, slug: str) -> Task:
    task = db.scalar(select(Task).where(Task.slug == slug))
    if task is None:
        raise not_found(f"Task {slug}")
    return task


def workflow_errors(fn):
    """Turn catalog errors into HTTP errors: 409 for workflow, 422 for a broken task."""
    try:
        return fn()
    except catalog.WorkflowError as exc:
        raise HTTPException(409, str(exc))
    except TaskError as exc:
        raise HTTPException(422, str(exc))


@router.get("")
def list_tasks(db: Session = Depends(get_db)) -> list[dict]:
    rows = []
    for task in db.scalars(select(Task).order_by(Task.slug)):
        v = catalog.latest_version(task)
        rows.append({"slug": task.slug, "status": task.status, "author_id": task.author_id,
                     "version": v.version, "task_version_id": v.id,
                     "family": v.spec_json["family"], "difficulty": v.spec_json["difficulty"],
                     "gate": gate_json(v)})
    return rows


@router.get("/{slug}")
def task_detail(slug: str, db: Session = Depends(get_db)) -> dict:
    task = get_task(db, slug)
    latest = catalog.latest_version(task)
    version_ids = [v.id for v in task.versions]
    reviews = db.scalars(select(Review).where(Review.task_version_id.in_(version_ids))
                         .order_by(Review.id)).all()
    return {
        "slug": task.slug, "status": task.status, "author_id": task.author_id,
        "spec": latest.spec_json,
        "versions": [{"id": v.id, "version": v.version, "created_at": v.created_at,
                      "gate": gate_json(v)} for v in task.versions],
        "reviews": [{"task_version_id": r.task_version_id, "reviewer_id": r.reviewer_id,
                     "decision": r.decision, "comment": r.comment, "created_at": r.created_at}
                    for r in reviews],
    }


@router.post("", status_code=201)
def save_draft(body: DraftRequest, request: Request, db: Session = Depends(get_db)) -> dict:
    version = workflow_errors(lambda: catalog.save_draft(
        db, body.spec, body.author_id, request.app.state.tasks_dir))
    return {"slug": version.task.slug, "version": version.version,
            "task_version_id": version.id, "status": version.task.status,
            "gate": gate_json(version)}


@router.post("/{slug}/validate")
def validate(slug: str, db: Session = Depends(get_db)) -> dict:
    spec = TaskSpec.model_validate(catalog.latest_version(get_task(db, slug)).spec_json)
    report = validate_task(spec)
    return {
        "slug": slug, "version": spec.version, "gate_passed": report.gate_passed(),
        "oracle": {"passed": report.oracle.passed,
                   "failed_checks": [c.__dict__ for c in report.oracle.failed_checks()]},
        "noop": {"passed": report.noop.passed},
        "mutation_score": report.mutation_score,
        "mutants": [{"name": m.name, "killed": not v.passed, "failure_tag": v.failure_tag}
                    for m, v in report.mutants],
    }


@router.post("/{slug}/submit")
def submit(slug: str, db: Session = Depends(get_db)) -> dict:
    task = get_task(db, slug)
    workflow_errors(lambda: catalog.submit_for_review(db, task))
    return {"slug": slug, "status": task.status}


@router.post("/{slug}/review")
def review(slug: str, body: ReviewRequest, db: Session = Depends(get_db)) -> dict:
    task = get_task(db, slug)
    workflow_errors(lambda: catalog.review(db, task, body.reviewer_id, body.decision,
                                           body.comment))
    return {"slug": slug, "status": task.status}
