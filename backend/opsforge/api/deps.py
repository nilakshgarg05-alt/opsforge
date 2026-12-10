"""Shared pieces for the routers."""

from __future__ import annotations

from typing import Iterator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session


def get_db(request: Request) -> Iterator[Session]:
    """One DB session per request, always closed afterwards (FastAPI dependency)."""
    session = request.app.state.Session()
    try:
        yield session
    finally:
        session.close()


def not_found(what: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"{what} not found")
