"""
The FastAPI application.

Start it (PowerShell, from backend/):
    .\\.venv\\Scripts\\opsforge serve
then open http://127.0.0.1:8000/docs for interactive documentation of every route
(FastAPI generates it from the Pydantic models).

At startup the app connects to the platform DB and stores every task file's
version (validating only versions it hasn't seen before).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

from opsforge.api.routers import analysis, datasets, episodes, runs, sessions, tasks
from opsforge.store.db import make_sessionmaker
from opsforge.store.models import Run, Task
from opsforge.tasks.catalog import sync_from_files
from opsforge.tasks.loader import TASKS_DIR


def create_app(db_url: str | None = None, tasks_dir: Path = TASKS_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.Session = make_sessionmaker(db_url)
        app.state.tasks_dir = tasks_dir
        app.state.live = OrderedDict()   # live sessions, oldest first
        app.state.active_run = None      # (run_id, asyncio.Task) of the running benchmark
        session = app.state.Session()
        app.state.sync_problems = sync_from_files(session, tasks_dir)
        session.close()
        yield
        if app.state.active_run and not app.state.active_run[1].done():
            app.state.active_run[1].cancel()  # shutting down: stop the run cleanly

    app = FastAPI(title="Opsforge API", version="0.1.0", lifespan=lifespan)
    # The Next.js dev server (Phase 6) runs on port 3000 and calls this API from the browser.
    app.add_middleware(CORSMiddleware,
                       allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                       allow_methods=["*"], allow_headers=["*"])
    for module in (sessions, episodes, tasks, runs, datasets, analysis):
        app.include_router(module.router)

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        session = app.state.Session()
        try:
            return {"status": "ok",
                    "tasks": session.scalar(select(func.count(Task.id))),
                    "runs": session.scalar(select(func.count(Run.id))),
                    "task_sync_problems": app.state.sync_problems}
        finally:
            session.close()

    return app


app = create_app()  # what `uvicorn opsforge.api.main:app` serves
