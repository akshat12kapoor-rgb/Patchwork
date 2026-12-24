"""The Postgres-backed job queue.

Volume is low and jobs are minutes long, so SELECT ... FOR UPDATE SKIP LOCKED buys
at-least-once delivery, a visible backlog and transactional enqueue alongside the run
record -- without a second piece of infrastructure to operate.

Every deadline here is computed by Postgres, never by the calling process. The API and
the workers are separate processes on separate hosts, and the predicate that decides
whether a job is due runs in the database; mixing the two clocks makes a just-enqueued
job invisible whenever the writer's clock runs ahead of the database's, which under a
container VM is routine.
"""

from __future__ import annotations

import random

from sqlalchemy import func, literal_column, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from patchwork.config import get_settings
from patchwork.models import Delivery, Job, JobStatus


def _seconds_from_now(seconds: float):
    """A SQL expression for `now() + seconds`, evaluated by Postgres."""
    return func.now() + func.make_interval(0, 0, 0, 0, 0, 0, seconds)


def record_delivery(
    session: Session,
    *,
    delivery_id: str,
    event: str,
    action: str | None,
    repo_full_name: str | None,
    payload: dict,
) -> bool:
    """Insert the delivery. Returns False if GitHub has sent this one before.

    GitHub retries on any non-2xx and operators replay deliveries by hand, so the
    unique index on delivery_id is what stops a replay from becoming a second run.
    """
    stmt = (
        pg_insert(Delivery)
        .values(
            delivery_id=delivery_id,
            event=event,
            action=action,
            repo_full_name=repo_full_name,
            payload=payload,
        )
        .on_conflict_do_nothing(index_elements=["delivery_id"])
        .returning(Delivery.id)
    )
    return session.execute(stmt).scalar_one_or_none() is not None


def enqueue(
    session: Session, *, kind: str, dedupe_key: str, payload: dict, refresh: bool = False
) -> Job | None:
    """Enqueue unless an equivalent job is already pending or leased.

    Returns None when an active job already covers this key. The caller treats that as
    success: the work will happen, just not twice.

    With `refresh`, the active job takes the new payload, so a queued issue is triaged
    against its latest text. A run already in progress has read its payload and only
    sees the change if it is retried.
    """
    # Partial unique index: Postgres only infers it when the predicate is restated, so
    # index_where must mirror uq_jobs_active_dedupe exactly.
    conflict = {
        "index_elements": ["dedupe_key"],
        "index_where": text("status IN ('pending','leased')"),
    }
    insert = pg_insert(Job).values(
        kind=kind, dedupe_key=dedupe_key, payload=payload, run_after=func.now()
    )
    if refresh:
        stmt = insert.on_conflict_do_update(
            **conflict, set_={"payload": insert.excluded.payload, "updated_at": func.now()}
        )
    else:
        stmt = insert.on_conflict_do_nothing(**conflict)

    # xmax is 0 only on a freshly inserted row, which tells an insert from a refresh.
    row = session.execute(
        stmt.returning(Job.id, literal_column("(jobs.xmax = 0)").label("inserted"))
    ).one_or_none()
    if row is None or not row.inserted:
        return None
    return session.get(Job, row.id)


def lease(session: Session, *, worker_id: str, limit: int = 1) -> list[Job]:
    """Claim up to `limit` runnable jobs.

    SKIP LOCKED lets N workers poll the same table without serialising on the head of
    the queue: each transaction takes the rows nobody else has locked.
    """
    settings = get_settings()

    rows = session.execute(
        text(
            """
            WITH claimed AS (
                SELECT id FROM jobs
                 WHERE status = 'pending' AND run_after <= now()
                 ORDER BY run_after
                 FOR UPDATE SKIP LOCKED
                 LIMIT :limit
            )
            UPDATE jobs j
               SET status = 'leased',
                   leased_until = now() + make_interval(secs => :lease_seconds),
                   leased_by = :worker_id,
                   attempts = j.attempts + 1
              FROM claimed
             WHERE j.id = claimed.id
            RETURNING j.id
            """
        ),
        {"limit": limit, "lease_seconds": settings.job_lease_seconds, "worker_id": worker_id},
    ).scalars().all()

    if not rows:
        return []
    # populate_existing: the raw UPDATE bypassed the ORM, so any Job already in this
    # session's identity map still reads status='pending', attempts=n-1. Without this
    # the caller gets a stale object and re-leases a job it already holds.
    return list(
        session.execute(
            select(Job).where(Job.id.in_(rows)).execution_options(populate_existing=True)
        ).scalars()
    )


def complete(session: Session, job: Job) -> None:
    job.status = JobStatus.done.value
    job.leased_until = None
    job.leased_by = None
    job.last_error = None


def fail(session: Session, job: Job, error: str) -> None:
    """Reschedule with jittered exponential backoff, or bury the job past max attempts.

    Jitter matters more than the curve: without it, a GitHub outage puts every failed
    job on the same retry tick and the recovery stampedes.
    """
    settings = get_settings()
    job.last_error = error[:4000]
    job.leased_until = None
    job.leased_by = None

    if job.attempts >= settings.job_max_attempts:
        job.status = JobStatus.dead.value
        return

    delay = min(
        settings.job_backoff_base_seconds * (2 ** (job.attempts - 1)),
        settings.job_backoff_cap_seconds,
    )
    delay *= 0.5 + random.random()  # noqa: S311 - jitter, not cryptography
    job.status = JobStatus.pending.value
    job.run_after = _seconds_from_now(delay)


def reap_expired_leases(session: Session) -> int:
    """Return jobs whose worker died mid-run to the pending pool.

    A lease is a deadline, not a lock: the worker holding it may have been OOM-killed,
    and nothing else will ever mark the job failed.
    """
    result = session.execute(
        text(
            """
            UPDATE jobs
               SET status = 'pending', leased_until = NULL, leased_by = NULL,
                   last_error = COALESCE(last_error, 'lease expired')
             WHERE status = 'leased' AND leased_until < now()
            """
        )
    )
    return result.rowcount or 0
