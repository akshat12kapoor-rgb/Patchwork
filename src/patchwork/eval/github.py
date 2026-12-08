"""A small read-only GitHub client for corpus mining.

Two transports behind one interface: HTTP against api.github.com, and a fixture
transport that replays recorded JSON. Mining is the only part of Patchwork that walks
thousands of pages, so it is also the only part that needs its own pagination and
rate-limit handling; §05's tool layer covers the per-run calls.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import httpx

API = "https://api.github.com"
USER_AGENT = "patchwork-eval/0.1"


class RateLimited(Exception):
    """The remaining budget cannot cover this request before the reset."""


class Transport(Protocol):
    def get(self, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
        """Return (payload, next_page_path_or_None)."""


class HttpTransport:
    def __init__(self, token: str | None = None, *, max_sleep: float = 90.0) -> None:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(headers=headers, timeout=30.0, follow_redirects=True)
        self._max_sleep = max_sleep
        self.requests = 0

    def close(self) -> None:
        self._client.close()

    def get(self, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
        url = path if path.startswith("http") else f"{API}{path}"
        for attempt in range(4):
            response = self._client.get(url, params=params)
            self.requests += 1

            if response.status_code in (403, 429) and _is_rate_limit(response):
                wait = _rate_limit_wait(response)
                # Unauthenticated mining gets 60 requests an hour; waiting out a reset
                # that far away is not a retry, it is a hang. Fail loudly instead.
                if wait > self._max_sleep:
                    raise RateLimited(
                        f"GitHub rate limit exhausted; resets in {wait:.0f}s. "
                        "Set GITHUB_TOKEN to raise the ceiling to 5,000/hour."
                    )
                time.sleep(wait)
                continue

            if response.status_code >= 500 and attempt < 3:
                time.sleep(2**attempt)
                continue

            response.raise_for_status()
            return response.json(), response.links.get("next", {}).get("url")

        raise RateLimited(f"gave up on {url} after repeated rate limiting")


class FixtureTransport:
    """Replays recordings so the miner is testable without a token or a network.

    Fixture files are named after the request path with '/' replaced by '_', which
    keeps a recording readable next to the call that produced it.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.requests = 0

    @staticmethod
    def filename_for(path: str) -> str:
        return path.strip("/").replace("/", "_").replace("?", "_") + ".json"

    def get(self, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
        self.requests += 1
        file = self.directory / self.filename_for(path)
        if not file.exists():
            raise FileNotFoundError(f"no fixture for {path} (expected {file})")
        return json.loads(file.read_text(encoding="utf-8")), None

    def close(self) -> None:
        return None


def _is_rate_limit(response: httpx.Response) -> bool:
    if response.headers.get("x-ratelimit-remaining") == "0":
        return True
    return "rate limit" in response.text.lower() or "retry-after" in response.headers


def _rate_limit_wait(response: httpx.Response) -> float:
    retry_after = response.headers.get("retry-after")
    if retry_after:
        return float(retry_after)
    reset = response.headers.get("x-ratelimit-reset")
    if reset:
        return max(0.0, float(reset) - time.time()) + 1.0
    return 60.0


class GitHub:
    def __init__(self, transport: Transport) -> None:
        self.transport = transport

    def paginate(
        self, path: str, params: dict[str, Any] | None = None, *, limit: int | None = None
    ) -> Iterator[dict[str, Any]]:
        params = {"per_page": 100, **(params or {})}
        seen = 0
        next_path: str | None = path
        while next_path:
            payload, next_path = self.transport.get(next_path, params)
            params = None  # the Link header already carries the query
            if isinstance(payload, dict):
                payload = payload.get("items", [])
            for item in payload:
                yield item
                seen += 1
                if limit is not None and seen >= limit:
                    return

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        payload, _ = self.transport.get(path, params)
        return payload

    # -- the three calls the miner makes ------------------------------------------

    def merged_pulls(self, repo: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        # The limit counts merged pull requests yielded, not raw items scanned: the
        # closed-PR feed is mostly unmerged, so counting items under-delivers badly.
        yielded = 0
        for pull in self.paginate(
            f"/repos/{repo}/pulls", {"state": "closed", "sort": "updated", "direction": "desc"}
        ):
            if not pull.get("merged_at"):
                continue
            yield pull
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def pull_files(self, repo: str, number: int) -> list[dict[str, Any]]:
        return list(self.paginate(f"/repos/{repo}/pulls/{number}/files"))

    def closed_issues(self, repo: str, *, limit: int | None = None) -> Iterator[dict[str, Any]]:
        yielded = 0
        for issue in self.paginate(
            f"/repos/{repo}/issues", {"state": "closed", "sort": "updated", "direction": "desc"}
        ):
            # Pull requests come back on the issues endpoint too, and on a busy repo
            # they are most of the feed.
            if "pull_request" in issue:
                continue
            yield issue
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def issue_timeline(self, repo: str, number: int) -> list[dict[str, Any]]:
        return list(self.paginate(f"/repos/{repo}/issues/{number}/timeline"))

    def search_duplicates(self, repo: str, *, limit: int = 200) -> Iterator[dict[str, Any]]:
        """Issues a maintainer actually marked as duplicates.

        Sampling recent closed issues and hoping duplicates appear in it does not work:
        across 450 closed issues from three well-run repos, six were marked duplicate.
        Searching for them directly is the difference between two labelled pairs and
        enough to fit a scorer on.

        Two queries, because repos mark duplicates in two different ways and most use
        only one: the newer `reason:duplicate` close state, and a `duplicate` label.
        """
        seen: set[int] = set()
        for qualifier in ("reason:duplicate", 'label:"duplicate"'):
            try:
                found = self.paginate(
                    "/search/issues",
                    {"q": f"repo:{repo} is:issue is:closed {qualifier}", "per_page": 100},
                    limit=limit,
                )
                for issue in found:
                    number = issue.get("number")
                    if number and number not in seen and "pull_request" not in issue:
                        seen.add(number)
                        yield issue
            except Exception:
                # A qualifier a repo's issues do not support is not a failure of the
                # other one; an empty result from this pass just means fewer pairs.
                continue

    def issue(self, repo: str, number: int) -> dict[str, Any]:
        return self.get(f"/repos/{repo}/issues/{number}")

    def default_branch_sha(self, repo: str) -> tuple[str, str]:
        meta = self.get(f"/repos/{repo}")
        branch = meta.get("default_branch", "main")
        ref = self.get(f"/repos/{repo}/commits/{branch}")
        return branch, ref["sha"]
