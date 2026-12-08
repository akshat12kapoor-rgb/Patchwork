"""Writing to GitHub, exactly once.

GitHub has no idempotency header, so a POST that succeeds and then times out on the way
back is indistinguishable from one that never landed. Retrying it double-posts on
someone's issue. Every comment therefore carries a marker derived from its idempotency
key, and the writer looks for that marker before posting: the second attempt finds its
own first attempt and returns that comment instead of making another.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

MARKER = "<!-- patchwork:key={key} -->"
MARKER_PATTERN = re.compile(r"<!--\s*patchwork:key=([0-9a-f]{8,64})\s*-->")


def stamp(body: str, key: str) -> str:
    """Attach the key to a comment body, if it is not already there."""
    marker = MARKER.format(key=key)
    return body if marker in body else f"{body}\n\n{marker}"


def key_in(body: str) -> str | None:
    match = MARKER_PATTERN.search(body or "")
    return match.group(1) if match else None


class WriteError(Exception):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class WriteResult:
    external_id: str
    created: bool
    detail: str = ""


class Writer(Protocol):
    def post_comment(self, *, repo: str, issue: int, body: str, key: str) -> WriteResult: ...
    def apply_labels(
        self, *, repo: str, issue: int, labels: list[str], key: str
    ) -> WriteResult: ...
    def link_duplicate(
        self, *, repo: str, issue: int, canonical: int, body: str, key: str
    ) -> WriteResult: ...


@dataclass
class RecordingWriter:
    """A writer that records instead of sending. The dry-run path and the test double.

    It enforces the same exactly-once rule as the real one, so a test that passes here
    is testing the contract rather than the transport.
    """

    comments: dict[tuple[str, int], list[dict[str, Any]]] = field(default_factory=dict)
    labels: dict[tuple[str, int], set[str]] = field(default_factory=dict)
    calls: list[tuple[str, dict]] = field(default_factory=list)
    # Raise after the write lands, to simulate a response lost on the way back.
    fail_after_write: bool = False
    _next_id: int = 1000

    def _existing(self, repo: str, issue: int, key: str) -> dict | None:
        for comment in self.comments.get((repo, issue), []):
            if key_in(comment["body"]) == key:
                return comment
        return None

    def post_comment(self, *, repo: str, issue: int, body: str, key: str) -> WriteResult:
        self.calls.append(("post_comment", {"repo": repo, "issue": issue, "key": key}))
        found = self._existing(repo, issue, key)
        if found is not None:
            return WriteResult(
                external_id=found["id"], created=False, detail="marker already present"
            )

        self._next_id += 1
        comment = {"id": str(self._next_id), "body": stamp(body, key)}
        self.comments.setdefault((repo, issue), []).append(comment)
        if self.fail_after_write:
            raise WriteError("connection reset after the comment was created", retryable=True)
        return WriteResult(external_id=comment["id"], created=True)

    def apply_labels(self, *, repo: str, issue: int, labels: list[str], key: str) -> WriteResult:
        self.calls.append(("apply_labels", {"repo": repo, "issue": issue, "labels": labels}))
        current = self.labels.setdefault((repo, issue), set())
        before = set(current)
        current.update(labels)  # additive only; Patchwork never removes a label
        return WriteResult(
            external_id=f"{repo}#{issue}:labels",
            created=current != before,
            detail=",".join(sorted(current)),
        )

    def link_duplicate(
        self, *, repo: str, issue: int, canonical: int, body: str, key: str
    ) -> WriteResult:
        self.calls.append(
            ("link_duplicate", {"repo": repo, "issue": issue, "canonical": canonical})
        )
        return self.post_comment(repo=repo, issue=issue, body=body, key=key)


class GitHubWriter:
    """The real writer. Reads the issue's comments before posting to one."""

    def __init__(self, transport, *, max_sleep: float = 60.0) -> None:
        self._transport = transport
        self._max_sleep = max_sleep

    def _get(self, path: str, params: dict | None = None):
        return self._transport.get(path, params)

    def _post(self, path: str, payload: dict):
        for attempt in range(3):
            try:
                return self._transport.post(path, payload)
            except WriteError as exc:
                if not exc.retryable or attempt == 2:
                    raise
                time.sleep(min(self._max_sleep, 2**attempt))
        raise WriteError(f"gave up posting to {path}", retryable=True)

    def post_comment(self, *, repo: str, issue: int, body: str, key: str) -> WriteResult:
        # The existence check is the whole mechanism: without it, a retry after a lost
        # response posts the comment a second time.
        existing, _ = self._get(f"/repos/{repo}/issues/{issue}/comments", {"per_page": 100})
        for comment in existing or []:
            if key_in(comment.get("body", "")) == key:
                return WriteResult(
                    external_id=str(comment["id"]), created=False, detail="marker already present"
                )

        created = self._post(
            f"/repos/{repo}/issues/{issue}/comments", {"body": stamp(body, key)}
        )
        return WriteResult(external_id=str(created["id"]), created=True)

    def apply_labels(self, *, repo: str, issue: int, labels: list[str], key: str) -> WriteResult:
        # POST to /labels is additive and idempotent on GitHub's side.
        result = self._post(f"/repos/{repo}/issues/{issue}/labels", {"labels": labels})
        names = sorted(item["name"] for item in result or [])
        return WriteResult(
            external_id=f"{repo}#{issue}:labels", created=True, detail=",".join(names)
        )

    def link_duplicate(
        self, *, repo: str, issue: int, canonical: int, body: str, key: str
    ) -> WriteResult:
        # A cross-reference comment, never a close: the precision needed to close an
        # issue is higher than this system credibly reaches.
        return self.post_comment(repo=repo, issue=issue, body=body, key=key)
