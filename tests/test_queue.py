import pytest
from sqlalchemy import text

from patchwork.jobs.queue import (
    complete,
    enqueue,
    fail,
    lease,
    reap_expired_leases,
    record_delivery,
)
from patchwork.models import Job, JobStatus

pytestmark = pytest.mark.db


def _delivery(session, delivery_id="d-1"):
    return record_delivery(
        session,
        delivery_id=delivery_id,
        event="issues",
        action="opened",
        repo_full_name="acme/widgets",
        payload={"action": "opened"},
    )


def test_redelivery_is_a_no_op(session):
    assert _delivery(session, "d-1") is True
    session.commit()
    assert _delivery(session, "d-1") is False
    session.commit()
    assert _delivery(session, "d-2") is True


def test_active_job_coalesces_on_dedupe_key(session):
    first = enqueue(session, kind="triage_issue", dedupe_key="k", payload={"n": 1})
    session.commit()
    assert first is not None
    assert enqueue(session, kind="triage_issue", dedupe_key="k", payload={"n": 2}) is None
    session.commit()


def test_a_finished_job_frees_the_key_for_the_next_event(session):
    first = enqueue(session, kind="triage_issue", dedupe_key="k", payload={})
    complete(session, first)
    session.commit()
    # The unique index is partial on (pending, leased), so a later comment on the same
    # issue can queue a fresh run.
    assert enqueue(session, kind="triage_issue", dedupe_key="k", payload={}) is not None


def test_lease_marks_and_counts_attempts(session):
    # Also the regression test for clock skew: a job enqueued a millisecond ago must be
    # due immediately, which only holds while both run_after and the lease predicate
    # come from the database clock.
    enqueue(session, kind="triage_issue", dedupe_key="k", payload={})
    session.commit()

    leased = lease(session, worker_id="w1", limit=5)
    session.commit()
    assert [j.status for j in leased] == [JobStatus.leased.value]
    assert leased[0].attempts == 1
    assert leased[0].leased_by == "w1"

    assert lease(session, worker_id="w2", limit=5) == []


def test_two_workers_never_claim_the_same_job(session, engine):
    from sqlalchemy.orm import sessionmaker

    for i in range(4):
        enqueue(session, kind="triage_issue", dedupe_key=f"k{i}", payload={})
    session.commit()

    Session = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    a, b = Session(), Session()
    try:
        claimed_a = [j.id for j in lease(a, worker_id="wa", limit=2)]
        # b polls while a still holds its rows locked: SKIP LOCKED must hand it the
        # other two rather than block on the head of the queue.
        claimed_b = [j.id for j in lease(b, worker_id="wb", limit=2)]
        a.commit()
        b.commit()
    finally:
        a.close()
        b.close()

    assert len(claimed_a) == 2
    assert len(claimed_b) == 2
    assert set(claimed_a).isdisjoint(claimed_b)


def test_failure_reschedules_with_backoff_then_buries(session, monkeypatch):
    from patchwork.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("PATCHWORK_JOB_MAX_ATTEMPTS", "2")
    get_settings.cache_clear()

    enqueue(session, kind="triage_issue", dedupe_key="k", payload={})
    session.commit()

    job = lease(session, worker_id="w1", limit=1)[0]
    fail(session, job, "boom")
    session.commit()
    session.refresh(job)  # run_after was written as a SQL expression, not a value
    assert job.status == JobStatus.pending.value
    assert job.leased_by is None
    assert session.execute(
        text("SELECT run_after > now() FROM jobs WHERE id = :i"), {"i": job.id}
    ).scalar_one()

    # Fast-forward past the backoff, in database time.
    session.execute(
        text("UPDATE jobs SET run_after = now() - interval '1 second' WHERE id = :i"),
        {"i": job.id},
    )
    session.commit()
    job = lease(session, worker_id="w1", limit=1)[0]
    assert job.attempts == 2
    fail(session, job, "boom again")
    session.commit()
    assert job.status == JobStatus.dead.value

    get_settings.cache_clear()


def test_expired_lease_returns_to_the_pool(session):
    enqueue(session, kind="triage_issue", dedupe_key="k", payload={})
    session.commit()
    job = lease(session, worker_id="dead-worker", limit=1)[0]
    session.execute(
        text("UPDATE jobs SET leased_until = now() - interval '1 minute' WHERE id = :i"),
        {"i": job.id},
    )
    session.commit()

    assert reap_expired_leases(session) == 1
    session.commit()
    session.expire_all()
    assert session.get(Job, job.id).status == JobStatus.pending.value
