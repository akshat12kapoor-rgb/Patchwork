"""Writes to the run log.

If the agent can only affect the world through typed tool calls, recording those calls
records the entire run -- which is what makes cassette replay and stage-by-stage
re-runs possible later. M0 opens and closes runs; S1-S5 fill them in from M3.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from patchwork.models import Action, ActionState, Run, RunStatus, Step, ToolCall

MAX_RESULT_BYTES = 32 * 1024


def open_run(
    session: Session,
    *,
    job_id: int | None,
    repo_id: int | None,
    issue_number: int | None,
    snapshot_sha: str | None = None,
    model: str | None = None,
) -> Run:
    run = Run(
        job_id=job_id,
        repo_id=repo_id,
        issue_number=issue_number,
        snapshot_sha=snapshot_sha,
        model=model,
        status=RunStatus.running.value,
    )
    session.add(run)
    session.flush()
    return run


def finish_run(
    session: Session,
    run: Run,
    *,
    status: RunStatus,
    report: dict | None = None,
    error: str | None = None,
) -> Run:
    run.status = status.value
    run.report = report
    run.error = error[:4000] if error else None
    run.finished_at = datetime.now(UTC)
    return run


def record_step(
    session: Session,
    run: Run,
    *,
    stage: str,
    io: dict | None = None,
    prompt: str | None = None,
    model: str | None = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
    duration_ms: int | None = None,
    status: str = "ok",
) -> Step:
    step = Step(
        run_id=run.id,
        stage=stage,
        prompt_hash=hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
        model=model,
        io=io,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        duration_ms=duration_ms,
        status=status,
    )
    run.tokens_used += tokens_in + tokens_out
    session.add(step)
    session.flush()
    return step


def _truncate(result: Any) -> dict | None:
    """Keep the row readable. The full payload belongs in object storage."""
    if result is None:
        return None
    encoded = json.dumps(result, default=str)
    if len(encoded.encode("utf-8")) <= MAX_RESULT_BYTES:
        return result if isinstance(result, dict) else {"value": result}
    return {
        "truncated": True,
        "bytes": len(encoded.encode("utf-8")),
        "preview": encoded[:2000],
    }


def record_tool_call(
    session: Session,
    run: Run,
    *,
    name: str,
    args: dict,
    result: Any = None,
    error_class: str | None = None,
    error_message: str | None = None,
    attempts: int = 1,
    duration_ms: int | None = None,
    step: Step | None = None,
) -> ToolCall:
    call = ToolCall(
        run_id=run.id,
        step_id=step.id if step else None,
        name=name,
        args=args,
        result=_truncate(result),
        error_class=error_class,
        error_message=error_message[:4000] if error_message else None,
        attempts=attempts,
        duration_ms=duration_ms,
    )
    run.tool_calls_used += 1
    session.add(call)
    session.flush()
    return call


def idempotency_key(*, issue_id: str, kind: str, body: str) -> str:
    digest = hashlib.sha256()
    for part in (issue_id, kind, body):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def propose_action(
    session: Session,
    run: Run,
    *,
    kind: str,
    payload: dict,
    issue_id: str,
    body: str,
) -> Action | None:
    """Append a proposed write. Returns None when this exact write already exists.

    The unique index on idempotency_key is what stops a retried post_comment -- after a
    timeout on a request that in fact succeeded -- from double-posting on someone's
    issue.
    """
    key = idempotency_key(issue_id=issue_id, kind=kind, body=body)
    stmt = (
        pg_insert(Action)
        .values(
            run_id=run.id,
            kind=kind,
            payload=payload,
            idempotency_key=key,
            state=ActionState.proposed.value,
        )
        .on_conflict_do_nothing(index_elements=["idempotency_key"])
        .returning(Action.id)
    )
    action_id = session.execute(stmt).scalar_one_or_none()
    if action_id is None:
        return None
    return session.get(Action, action_id)
