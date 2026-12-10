"""
Read and write task files (backend/tasks/*.yaml).

Loading does two checks:
  1. Pydantic validates the structure (typo in a field name -> clear error);
  2. the world fingerprint must match the world we generate today for that seed,
     otherwise the task's IDs might point at different data.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from opsforge.env.snapshot import world_fingerprint
from opsforge.tasks.spec import TaskError, TaskSpec

TASKS_DIR = Path(__file__).resolve().parents[2] / "tasks"  # backend/tasks


def save_task(spec: TaskSpec, directory: Path = TASKS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{spec.id}.yaml"
    text = yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False,
                          allow_unicode=True, width=100)
    path.write_text(text, encoding="utf-8")
    return path


def load_task(path: Path) -> TaskSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = TaskSpec.model_validate(data)
    expected = world_fingerprint(spec.world_seed, spec.n_customers)
    if spec.world_fingerprint != expected:
        raise TaskError(f"{path.name}: world seed {spec.world_seed} has changed since this task "
                        f"was written (fingerprint mismatch). Regenerate or update the task.")
    return spec


def load_tasks(directory: Path = TASKS_DIR, pattern: str = "*") -> list[TaskSpec]:
    """All tasks whose file name matches `pattern`, sorted by file name."""
    return [load_task(p) for p in sorted(directory.glob(f"{pattern}.yaml"))]
