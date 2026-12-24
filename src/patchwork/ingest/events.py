"""Webhook event -> job.

Only a small set of events is worth a run. Everything else is recorded as a delivery
and dropped, so the deliveries table stays a complete audit trail even though the job
table does not.
"""

from dataclasses import dataclass
from typing import Any

TRIAGE_ACTIONS = {"opened", "reopened", "edited"}


@dataclass(frozen=True)
class PlannedJob:
    kind: str
    dedupe_key: str
    payload: dict[str, Any]


def repo_full_name(payload: dict[str, Any]) -> str | None:
    return (payload.get("repository") or {}).get("full_name")


def _triage_payload(repo: str, issue: dict[str, Any], trigger: str) -> dict[str, Any]:
    """What the worker needs to triage without calling GitHub back.

    GitHub sends `"body": null` for an issue opened with an empty description.
    """
    return {
        "repo": repo,
        "issue_number": issue["number"],
        "title": issue.get("title") or "",
        "body": issue.get("body") or "",
        "trigger": trigger,
    }


def plan_job(event: str, payload: dict[str, Any]) -> PlannedJob | None:
    action = payload.get("action")
    repo = repo_full_name(payload)

    if event == "issues" and action in TRIAGE_ACTIONS:
        issue = payload.get("issue") or {}
        number = issue.get("number")
        if repo is None or number is None:
            return None
        # Pull requests arrive on the issues event too; they are not triage subjects.
        if "pull_request" in issue:
            return None
        return PlannedJob(
            kind="triage_issue",
            # Keyed on the issue, not the delivery: five edits in a minute collapse to
            # one run against the final text.
            dedupe_key=f"triage_issue:{repo}#{number}",
            payload=_triage_payload(repo, issue, action),
        )

    if event == "issue_comment" and action == "created":
        issue = payload.get("issue") or {}
        number = issue.get("number")
        sender = (payload.get("sender") or {}).get("type")
        if repo is None or number is None or sender == "Bot":
            return None
        return PlannedJob(
            kind="triage_issue",
            dedupe_key=f"triage_issue:{repo}#{number}",
            payload=_triage_payload(repo, issue, "comment"),
        )

    if event == "push":
        after = payload.get("after")
        ref = payload.get("ref")
        default_branch = (payload.get("repository") or {}).get("default_branch", "main")
        if repo is None or not after or ref != f"refs/heads/{default_branch}":
            return None
        return PlannedJob(
            kind="reindex_repo",
            # Coalesce on the repo: a burst of pushes needs one reindex, at the tip.
            dedupe_key=f"reindex_repo:{repo}",
            payload={"repo": repo, "before": payload.get("before"), "after": after},
        )

    return None
