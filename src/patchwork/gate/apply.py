"""The gate: policy in, writes out.

Runs after the pipeline, over the actions it proposed. Three things decide each one --
the repository's autonomy level, its protected-label list, and the per-issue write
ceiling -- and an action that survives all three is executed through a writer that
cannot post twice.

A run of the gate is itself replayable: an action already `applied` is skipped, so
re-running after a crash finishes the remainder instead of repeating the start.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from patchwork.gate.policy import DEFAULT_POLICY, RepoPolicy
from patchwork.github.writes import WriteError, Writer
from patchwork.models import Action, ActionState


@dataclass
class Decision:
    action_id: int
    kind: str
    state: str
    reason: str = ""
    external_id: str | None = None
    created: bool = False

    @property
    def applied(self) -> bool:
        return self.state == ActionState.applied.value


def _reject(action: Action, reason: str) -> Decision:
    action.state = ActionState.rejected.value
    action.denied_reason = reason
    return Decision(action.id, action.kind, action.state, reason)


def _label_check(action: Action, policy: RepoPolicy) -> str | None:
    labels = action.payload.get("labels") or []
    blocked = [label for label in labels if not policy.label_allowed(label)]
    if blocked:
        return f"{', '.join(blocked)} is protected or outside this repo's allowed labels"
    return None


def apply_actions(
    session: Session,
    run_id: int,
    *,
    repo: str,
    issue: int,
    policy: RepoPolicy | None = None,
    writer: Writer | None = None,
) -> list[Decision]:
    """Decide and execute the proposed actions for one run.

    With no writer, every permitted action is approved but left unexecuted -- the
    dry-run path, which is also how the evaluation asserts on writes without touching
    GitHub.
    """
    policy = policy or DEFAULT_POLICY
    actions = list(
        session.execute(
            select(Action).where(Action.run_id == run_id).order_by(Action.id)
        ).scalars()
    )

    decisions: list[Decision] = []
    written = 0

    for action in actions:
        if action.state == ActionState.applied.value:
            # Already done on an earlier pass; re-executing is the double-post.
            decisions.append(
                Decision(action.id, action.kind, action.state, "already applied",
                         action.external_id)
            )
            continue
        if action.state == ActionState.rejected.value:
            decisions.append(
                Decision(action.id, action.kind, action.state, action.denied_reason or "rejected")
            )
            continue

        if not policy.permits(action.kind):
            decisions.append(
                _reject(
                    action,
                    f"autonomy '{policy.autonomy}' does not permit {action.kind}",
                )
            )
            continue

        if action.kind == "apply_labels":
            problem = _label_check(action, policy)
            if problem:
                decisions.append(_reject(action, problem))
                continue

        if written >= policy.max_writes_per_issue:
            decisions.append(
                _reject(
                    action,
                    f"this run already wrote {written} times, the ceiling for this repo",
                )
            )
            continue

        action.state = ActionState.approved.value
        if writer is None:
            decisions.append(Decision(action.id, action.kind, action.state, "dry run"))
            written += 1
            continue

        try:
            result = _execute(writer, action, repo=repo, issue=issue)
        except WriteError as exc:
            # Left approved, not failed: the write may well have landed, and the next
            # pass will find its own marker rather than post again.
            decisions.append(
                Decision(action.id, action.kind, action.state, f"write error: {exc}")
            )
            continue

        action.state = ActionState.applied.value
        action.external_id = result.external_id
        action.applied_at = datetime.now(UTC)
        written += 1
        decisions.append(
            Decision(
                action.id,
                action.kind,
                action.state,
                result.detail or ("created" if result.created else "already present"),
                result.external_id,
                result.created,
            )
        )

    session.flush()
    return decisions


def _execute(writer: Writer, action: Action, *, repo: str, issue: int):
    key = action.idempotency_key
    payload = action.payload or {}
    target = int(payload.get("issue", issue))

    if action.kind == "post_comment":
        return writer.post_comment(repo=repo, issue=target, body=payload["body"], key=key)
    if action.kind == "apply_labels":
        return writer.apply_labels(
            repo=repo, issue=target, labels=list(payload.get("labels") or []), key=key
        )
    if action.kind == "link_duplicate":
        return writer.link_duplicate(
            repo=repo,
            issue=target,
            canonical=int(payload["canonical"]),
            body=payload["body"],
            key=key,
        )
    raise WriteError(f"no executor for action kind {action.kind!r}", retryable=False)
