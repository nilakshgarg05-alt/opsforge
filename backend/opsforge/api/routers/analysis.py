"""
Benchmark-level analysis.

    GET /analysis/tasks    difficulty and discrimination of every task across models
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from opsforge.api.deps import get_db
from opsforge.bench.analysis import analyse_tasks
from opsforge.store.db import analysis_records

router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.get("/tasks")
def task_analysis(db: Session = Depends(get_db)) -> dict:
    return analyse_tasks(analysis_records(db))
