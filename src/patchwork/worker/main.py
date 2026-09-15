"""The triage worker.

M0 shape only: lease a job, open a run, close it. The staged agent loop (S1-S5) is
wired into `handle_triage_issue` at M3; until then a run records that the event was
seen and what it would have triaged.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time
from typing import Any

from sqlalchemy.orm import Session

from patchwork.config import get_settings
from patchwork.db import session_scope
from patchwork.jobs.queue import complete, fail, lease, reap_expired_leases
from patchwork.models import Job, RunStatus
from patchwork.runs.recorder import finish_run, open_run

log = logging.getLogger("patchwork.worker")

_stop = False


def _request_stop(signum: int, _frame: Any) -> None:
    """Finish the job in hand, then exit. Killing mid-run would leave the lease to
    expire and the job to be retried from the top."""
    global _stop
    _stop = True
    log.info("stop requested (signal %s); finishing current job", signum)


def worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def handle_triage_issue(session: Session, job: Job) -> dict:
    repo = job.payload.get("repo")
    issue_number = job.payload.get("issue_number")
    run = open_run(session, job_id=job.id, repo_id=None, issue_number=issue_number)
    # M3 replaces this with the staged pipeline; the run log shape does not change.
    report = {
        "stub": True,
        "repo": repo,
        "issue": issue_number,
        "trigger": job.payload.get("trigger"),
        "note": "pipeline lands at M3",
    }
    finish_run(session, run, status=RunStatus.incomplete, report=report)
    return {"run_id": run.id}


def handle_reindex_repo(session: Session, job: Job) -> dict:
    run = open_run(session, job_id=job.id, repo_id=None, issue_number=None,
                   snapshot_sha=job.payload.get("after"))
    finish_run(
        session,
        run,
        status=RunStatus.incomplete,
        report={"stub": True, "repo": job.payload.get("repo"), "note": "indexer lands at M2"},
    )
    return {"run_id": run.id}


HANDLERS = {
    "triage_issue": handle_triage_issue,
    "reindex_repo": handle_reindex_repo,
}


def process_once(wid: str, batch_size: int = 1) -> int:
    """Lease and handle at most `batch_size` jobs. Returns how many were handled."""
    handled = 0
    with session_scope() as session:
        reap_expired_leases(session)

    with session_scope() as session:
        jobs = lease(session, worker_id=wid, limit=batch_size)
        # The lease commits here, so a crash inside a handler leaves a leased job that
        # the reaper returns to the pool rather than a job nobody ever claimed.

    for job_id in [j.id for j in jobs]:
        with session_scope() as session:
            job = session.get(Job, job_id)
            if job is None:
                continue
            handler = HANDLERS.get(job.kind)
            try:
                if handler is None:
                    raise ValueError(f"no handler for job kind {job.kind!r}")
                result = handler(session, job)
                complete(session, job)
                log.info("job %s (%s) done: %s", job.id, job.kind, result)
            except Exception as exc:  # noqa: BLE001 - the queue decides what is fatal
                session.rollback()
                job = session.get(Job, job_id)
                if job is not None:
                    fail(session, job, f"{type(exc).__name__}: {exc}")
                log.exception("job %s (%s) failed", job_id, job.kind if job else "?")
            handled += 1
    return handled


def run() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    wid = worker_id()
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    log.info("worker %s polling every %.1fs", wid, settings.worker_poll_seconds)

    while not _stop:
        try:
            handled = process_once(wid, batch_size=settings.worker_batch_size)
        except Exception:
            log.exception("poll failed; backing off")
            time.sleep(settings.worker_poll_seconds * 2)
            continue
        if handled == 0:
            time.sleep(settings.worker_poll_seconds)
    log.info("worker %s stopped", wid)


if __name__ == "__main__":
    run()
