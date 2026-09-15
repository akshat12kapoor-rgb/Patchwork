from fastapi import APIRouter
from sqlalchemy import text

from patchwork import __version__
from patchwork.db import get_engine

router = APIRouter(tags=["ops"])


@router.get("/healthz")
def healthz() -> dict:
    """Liveness. Deliberately does not touch the database: a dead database should not
    make the process look dead and get restarted in a loop."""
    return {"status": "ok", "version": __version__}


@router.get("/readyz")
def readyz() -> dict:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - readiness reports, it does not raise
        return {"status": "degraded", "database": type(exc).__name__}
    return {"status": "ok", "database": "ok"}
