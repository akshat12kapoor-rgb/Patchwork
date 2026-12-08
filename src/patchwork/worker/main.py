"""The triage worker.

Leases a job, opens a run, and drives the staged pipeline (S1-S5) over the repository
snapshot. Writes never leave the loop: the pipeline proposes actions and the gate
applies repo policy afterwards.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from patchwork.config import get_settings
from patchwork.db import session_scope
from patchwork.gate.apply import apply_actions
from patchwork.gate.policy import DEFAULT_POLICY, PolicyError, RepoPolicy
from patchwork.jobs.queue import complete, fail, lease, reap_expired_leases
from patchwork.models import IndexSnapshot, Job, RunStatus, SnapshotStatus
from patchwork.pipeline.run import TriageInput, run_triage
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


def latest_snapshot(session: Session, repo: str) -> IndexSnapshot | None:
    return session.execute(
        select(IndexSnapshot)
        .where(IndexSnapshot.repo == repo, IndexSnapshot.status == SnapshotStatus.ready.value)
        .order_by(IndexSnapshot.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()


def handle_triage_issue(session: Session, job: Job) -> dict:
    settings = get_settings()
    repo = job.payload["repo"]
    issue_number = job.payload["issue_number"]
    snapshot = latest_snapshot(session, repo)

    run = open_run(
        session,
        job_id=job.id,
        repo_id=None,
        issue_number=issue_number,
        snapshot_sha=snapshot.sha if snapshot else None,
    )
    if snapshot is None:
        # Not a failure: the repo has not been indexed yet, and retrying the job would
        # only burn attempts until it is.
        finish_run(
            session,
            run,
            status=RunStatus.incomplete,
            report={"repo": repo, "issue": issue_number, "note": "no ready snapshot"},
        )
        return {"run_id": run.id, "skipped": "no snapshot"}

    policy = load_repo_policy(Path(settings.checkout_root) / repo)
    outcome = run_triage(
        session,
        TriageInput(
            repo=repo,
            issue_number=issue_number,
            title=job.payload.get("title", ""),
            body=job.payload.get("body", ""),
            snapshot_id=snapshot.id,
            snapshot_sha=snapshot.sha,
            root=Path(settings.checkout_root) / repo,
            repo_url=f"https://github.com/{repo}",
        ),
        run=run,
        max_tool_calls=settings.max_tool_calls,
        policy=policy.to_tool_policy(),
    )

    # The gate runs here, after the report has validated -- never inside the loop.
    # Without a writer configured it approves and leaves the writes for a maintainer.
    decisions = apply_actions(
        session,
        run.id,
        repo=repo,
        issue=issue_number,
        policy=policy,
        writer=None,
    )
    return {
        "run_id": run.id,
        "claims": len(outcome.report.claims),
        "grounding": outcome.report.verification.grounding_rate,
        "autonomy": policy.autonomy,
        "actions": {d.kind: d.state for d in decisions},
    }


def load_repo_policy(root: Path) -> RepoPolicy:
    """Read `.patchwork/policy.yml` from the checkout, or fall back to the default.

    A missing file means the repo never stated a preference, so the conservative
    default applies. A *malformed* file is different: it is a repo that tried to say
    something, and guessing would hand the agent authority it was not given -- so the
    run falls back to the narrowest level and says why.
    """
    path = Path(root) / ".patchwork" / "policy.yml"
    if not path.exists():
        return DEFAULT_POLICY
    try:
        return RepoPolicy.parse(path.read_text(encoding="utf-8"), source=str(path))
    except PolicyError as exc:
        log.error("%s is unusable (%s); falling back to silent", path, exc)
        return RepoPolicy(autonomy="silent", source=f"{path} (unreadable)")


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
