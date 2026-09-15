#!/usr/bin/env python
"""Sign and POST a sample GitHub webhook at a locally running Patchwork API.

    python scripts/send_webhook.py issues.opened --repo acme/widgets --issue 482

Reads PATCHWORK_GITHUB_WEBHOOK_SECRET so the signature matches what the API expects.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import uuid

from patchwork.config import get_settings
from patchwork.ingest.signature import compute_signature

SAMPLES = {
    "issues.opened": lambda a: {
        "action": "opened",
        "repository": {"full_name": a.repo, "default_branch": "main", "id": 1},
        "issue": {
            "number": a.issue,
            "title": "Uploads hang forever on flaky wifi",
            "body": (
                "Client 2.4.1 on macOS 15.3.\n\n"
                "```\nTraceback (most recent call last):\n"
                '  File "src/upload/session.py", line 141, in send\n'
                '  File "src/upload/retry.py", line 96, in _sleep_then_retry\n'
                "TimeoutError: read timed out\n```\n"
            ),
        },
        "sender": {"type": "User", "login": "reporter"},
    },
    "issue_comment.created": lambda a: {
        "action": "created",
        "repository": {"full_name": a.repo, "default_branch": "main", "id": 1},
        "issue": {"number": a.issue},
        "comment": {"body": "Still happening on 2.4.2."},
        "sender": {"type": "User", "login": "reporter"},
    },
    "push": lambda a: {
        "repository": {"full_name": a.repo, "default_branch": "main", "id": 1},
        "ref": "refs/heads/main",
        "before": "a" * 40,
        "after": "b" * 40,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=sorted(SAMPLES))
    parser.add_argument("--url", default="http://localhost:8000/webhooks/github")
    parser.add_argument("--repo", default="acme/widgets")
    parser.add_argument("--issue", type=int, default=482)
    parser.add_argument("--delivery", default=None)
    args = parser.parse_args()

    payload = SAMPLES[args.sample](args)
    body = json.dumps(payload).encode()
    event = args.sample.split(".")[0]

    request = urllib.request.Request(
        args.url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": event,
            "X-GitHub-Delivery": args.delivery or str(uuid.uuid4()),
            "X-Hub-Signature-256": compute_signature(
                get_settings().github_webhook_secret, body
            ),
        },
    )
    with urllib.request.urlopen(request) as response:  # noqa: S310 - local dev only
        print(response.status, response.read().decode())


if __name__ == "__main__":
    main()
