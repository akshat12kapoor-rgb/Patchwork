"""The GitHub webhook endpoint.

Four things and nothing else: verify the signature, insert the delivery, enqueue a job
in the same transaction, return 202. GitHub's delivery timeout is ten seconds, so
anything slower than a database round-trip belongs in the worker.
"""

import json

from fastapi import APIRouter, Header, HTTPException, Request, Response, status

from patchwork.config import get_settings
from patchwork.db import session_scope
from patchwork.ingest.events import plan_job, repo_full_name
from patchwork.ingest.signature import SignatureError, verify_signature
from patchwork.jobs.queue import enqueue, record_delivery

router = APIRouter(prefix="/webhooks", tags=["ingest"])


@router.post("/github", status_code=status.HTTP_202_ACCEPTED)
async def github_webhook(
    request: Request,
    response: Response,
    x_github_event: str | None = Header(default=None),
    x_github_delivery: str | None = Header(default=None),
    x_hub_signature_256: str | None = Header(default=None),
) -> dict:
    body = await request.body()
    settings = get_settings()

    try:
        verify_signature(settings.github_webhook_secret, body, x_hub_signature_256)
    except SignatureError as exc:
        # 401, not 400: this is an authentication failure, and GitHub should not retry
        # a request that was never ours.
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    if not x_github_event or not x_github_delivery:
        raise HTTPException(status_code=400, detail="missing GitHub event headers")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="body is not JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="body is not a JSON object")

    if x_github_event == "ping":
        return {"status": "pong"}

    with session_scope() as session:
        fresh = record_delivery(
            session,
            delivery_id=x_github_delivery,
            event=x_github_event,
            action=payload.get("action"),
            repo_full_name=repo_full_name(payload),
            payload=payload,
        )
        if not fresh:
            response.status_code = status.HTTP_200_OK
            return {"status": "duplicate_delivery", "delivery": x_github_delivery}

        planned = plan_job(x_github_event, payload)
        if planned is None:
            return {"status": "recorded", "job": None}

        job = enqueue(
            session,
            kind=planned.kind,
            dedupe_key=planned.dedupe_key,
            payload=planned.payload,
            # An edit must reach the job already waiting, or it triages the old text.
            refresh=planned.kind == "triage_issue",
        )
        if job is None:
            # An active job already covers this key; the work will happen, once.
            return {"status": "coalesced", "dedupe_key": planned.dedupe_key}
        return {"status": "queued", "job_id": job.id, "kind": job.kind}
