import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from patchwork.api.app import create_app
from patchwork.ingest.signature import compute_signature
from patchwork.pipeline.run import run_triage
from patchwork.worker import main as worker

REPO = {"full_name": "acme/widgets", "default_branch": "main"}


@pytest.fixture
def client():
    return TestClient(create_app())


def post(client, secret, payload, *, event="issues", delivery="d-1", sign=True):
    body = json.dumps(payload).encode()
    headers = {
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "Content-Type": "application/json",
    }
    if sign:
        headers["X-Hub-Signature-256"] = compute_signature(secret, body)
    return client.post("/webhooks/github", content=body, headers=headers)


def issue_event(number=482, action="opened", **issue_extra):
    return {"action": action, "repository": REPO, "issue": {"number": number, **issue_extra}}


def test_unsigned_request_is_rejected_before_any_database_work(client, webhook_secret):
    # No bound_app_db fixture here on purpose: if this ever touched the database it
    # would error rather than return 401.
    resp = post(client, webhook_secret, issue_event(), sign=False)
    assert resp.status_code == 401
    assert "missing" in resp.json()["detail"]


def test_wrong_secret_is_rejected(client, webhook_secret):
    body = json.dumps(issue_event()).encode()
    resp = client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": "issues",
            "X-GitHub-Delivery": "d-1",
            "X-Hub-Signature-256": compute_signature("not-the-secret", body),
        },
    )
    assert resp.status_code == 401


def test_healthz_does_not_need_a_database(client):
    assert client.get("/healthz").json()["status"] == "ok"


@pytest.mark.db
def test_signed_issue_event_queues_one_job(client, webhook_secret, bound_app_db, session):
    resp = post(client, webhook_secret, issue_event(), delivery="d-1")
    assert resp.status_code == 202
    assert resp.json()["status"] == "queued"

    jobs = session.execute(text("SELECT kind FROM jobs")).all()
    assert [j.kind for j in jobs] == ["triage_issue"]


@pytest.mark.db
def test_replayed_delivery_does_not_queue_twice(client, webhook_secret, bound_app_db, session):
    post(client, webhook_secret, issue_event(), delivery="d-1")
    again = post(client, webhook_secret, issue_event(), delivery="d-1")
    assert again.status_code == 200
    assert again.json()["status"] == "duplicate_delivery"


@pytest.mark.db
def test_rapid_edits_coalesce_onto_one_job(client, webhook_secret, bound_app_db, session):
    post(client, webhook_secret, issue_event(action="opened"), delivery="d-1")
    resp = post(client, webhook_secret, issue_event(action="edited"), delivery="d-2")
    assert resp.status_code == 202
    assert resp.json()["status"] == "coalesced"


@pytest.mark.db
def test_edit_replaces_the_text_of_the_queued_job(client, webhook_secret, bound_app_db, session):
    post(client, webhook_secret, issue_event(title="Old", body="old"), delivery="d-1")
    edit = issue_event(action="edited", title="New", body="new")
    assert post(client, webhook_secret, edit, delivery="d-2").json()["status"] == "coalesced"

    payloads = session.execute(text("SELECT payload FROM jobs")).scalars().all()
    assert [(p["title"], p["body"]) for p in payloads] == [("New", "new")]


@pytest.mark.db
def test_worker_triages_the_text_from_the_webhook(
    client, webhook_secret, bound_app_db, session, indexed, monkeypatch
):
    seen = []

    def spy(session, inp, **kwargs):
        seen.append((inp.title, inp.body))
        return run_triage(session, inp, **kwargs)

    monkeypatch.setattr(worker, "run_triage", spy)
    post(client, webhook_secret, issue_event(title="Uploads hang", body="TimeoutError"))

    assert worker.process_once("w-1") == 1
    assert seen == [("Uploads hang", "TimeoutError")]
    assert session.execute(text("SELECT status FROM jobs")).scalar_one() == "done"


@pytest.mark.db
def test_ignored_event_is_recorded_but_not_queued(client, webhook_secret, bound_app_db, session):
    resp = post(client, webhook_secret, issue_event(action="labeled"), delivery="d-9")
    assert resp.json() == {"status": "recorded", "job": None}


@pytest.mark.db
def test_ping_is_answered_without_a_job(client, webhook_secret, bound_app_db):
    resp = post(client, webhook_secret, {"zen": "Design for failure."}, event="ping", delivery="p")
    assert resp.json()["status"] == "pong"
