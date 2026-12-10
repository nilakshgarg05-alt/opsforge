"""
The task catalog: keeps task files (YAML, version-controlled) and the platform
DB (status, versions, reviews) in step, and implements the authoring workflow:

    draft --submit--> in_review --approve--> approved
                          |
                          +------reject-----> draft (author fixes it, new version)

Rules:
  * Every stored version has gate results (oracle / no-op / mutation score).
  * Only a version that passes the gate can be submitted or approved.
  * The author cannot approve their own task (a second person must review).
  * Saving changed content creates a NEW version; old versions never change.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from opsforge.env.snapshot import world_fingerprint
from opsforge.store import db
from opsforge.store.models import Review, Task, TaskVersion
from opsforge.tasks.loader import TASKS_DIR, load_task, save_task
from opsforge.tasks.spec import TaskError, TaskSpec
from opsforge.tasks.validate import validate_task


class WorkflowError(Exception):
    """An action that the review workflow doesn't allow (shown to the user as 409)."""


def gate_passed(version: TaskVersion) -> bool:
    return version.oracle_passed and version.noop_failed and version.mutation_score >= 1.0


def latest_version(task: Task) -> TaskVersion:
    return task.versions[-1]  # versions are ordered by version number


def store_version(session: Session, spec: TaskSpec, author_id: str | None) -> TaskVersion:
    """Validate a spec and store it (no-op if this exact version is already stored)."""
    task = session.scalar(select(Task).where(Task.slug == spec.id))
    if task is not None:
        existing = session.scalar(select(TaskVersion).where(
            TaskVersion.task_id == task.id, TaskVersion.version == spec.version))
        if existing is not None and existing.spec_json == spec.model_dump(mode="json"):
            return existing  # already stored: skip the (slower) validation
    report = validate_task(spec)
    version = db.sync_task_version(session, spec, oracle_passed=report.oracle.passed,
                                   noop_failed=not report.noop.passed,
                                   mutation_score=report.mutation_score)
    if version.task.author_id is None:
        version.task.author_id = author_id
    return version


def sync_from_files(session: Session, directory: Path = TASKS_DIR) -> list[str]:
    """Store every task file's version. Returns problems (e.g. edited without a version bump)."""
    problems = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            store_version(session, load_task(path), author_id="generator")
        except TaskError as exc:
            problems.append(str(exc))
    session.commit()
    return problems


def save_draft(session: Session, spec: TaskSpec, author_id: str,
               directory: Path = TASKS_DIR) -> TaskVersion:
    """
    Authoring: store a new task, or a new version of an existing one.
    The version number is chosen here (latest + 1), so authors never overwrite history.
    """
    if spec.world_fingerprint != world_fingerprint(spec.world_seed, spec.n_customers):
        raise TaskError(f"world_fingerprint does not match world seed {spec.world_seed} "
                        f"with {spec.n_customers} customers")
    task = session.scalar(select(Task).where(Task.slug == spec.id))
    if task is not None:
        latest = latest_version(task)
        if latest.spec_json == spec.model_copy(update={"version": latest.version}) \
                .model_dump(mode="json"):
            return latest  # nothing changed
        if task.author_id not in (None, "generator", author_id):
            raise WorkflowError(f"{spec.id} belongs to {task.author_id}")
        next_version = session.scalar(select(func.max(TaskVersion.version))
                                      .where(TaskVersion.task_id == task.id)) + 1
        spec = spec.model_copy(update={"version": next_version})
        task.status = "draft"  # changed content must be reviewed again
    else:
        spec = spec.model_copy(update={"version": 1})
    version = store_version(session, spec, author_id)
    save_task(spec, directory)
    session.commit()
    return version


def submit_for_review(session: Session, task: Task) -> None:
    if task.status != "draft":
        raise WorkflowError(f"Only drafts can be submitted (status is {task.status})")
    if not gate_passed(latest_version(task)):
        raise WorkflowError("The latest version fails the validity gate; fix it first")
    task.status = "in_review"
    session.commit()


def review(session: Session, task: Task, reviewer_id: str, decision: str, comment: str) -> Review:
    if task.status != "in_review":
        raise WorkflowError(f"Task is not in review (status is {task.status})")
    if reviewer_id == task.author_id:
        raise WorkflowError("Authors cannot review their own task")
    if decision not in ("approve", "reject"):
        raise WorkflowError("decision must be 'approve' or 'reject'")
    version = latest_version(task)
    if decision == "approve" and not gate_passed(version):
        raise WorkflowError("Cannot approve a version that fails the validity gate")
    record = Review(task_version_id=version.id, reviewer_id=reviewer_id,
                    decision=decision, comment=comment)
    session.add(record)
    task.status = "approved" if decision == "approve" else "draft"
    session.commit()
    return record
