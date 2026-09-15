"""Issue text -> ranked file paths.

The deterministic half of stage S3. It seeds the search from the highest-precision
signal the report actually contains and widens only when that comes back empty: stack
frames name a file outright, error strings are exact substrings, and paraphrase is the
last resort rather than the first.
"""

from __future__ import annotations

import re

from sqlalchemy.orm import Session

from patchwork.index.embed import Embedder
from patchwork.index.query import path_hints, salient_text
from patchwork.index.search import Hit, hybrid, ranked_paths
from patchwork.index.text import frames

EXCEPTION_LINE = re.compile(
    r"^\s*(?P<exc>[\w.]*(?:Error|Exception|Warning|Panic|Failure))\b\s*:?\s*(?P<msg>.*)$",
    re.MULTILINE,
)
BACKTICKED = re.compile(r"`([^`\n]{4,80})`")
MAX_LITERALS = 6


def extract_literals(text: str) -> list[str]:
    """Substrings worth searching for verbatim.

    Exception class names and inline-code spans are what a reporter copies out of a log
    unchanged, which makes them the one part of an issue that will match source exactly.
    """
    found: dict[str, None] = {}
    for match in EXCEPTION_LINE.finditer(text or ""):
        found.setdefault(match.group("exc"), None)
        message = match.group("msg").strip()
        # Keep only the stable prefix; the tail usually carries a value or a path.
        if 8 <= len(message) <= 80 and not message.startswith("Traceback"):
            found.setdefault(message.split(":")[0].strip(), None)
    for match in BACKTICKED.finditer(text or ""):
        candidate = match.group(1).strip()
        if candidate and not candidate.startswith(("http", "/", "$ ")):
            found.setdefault(candidate, None)
    return [f for f in found if len(f) >= 4][:MAX_LITERALS]


def localize(
    session: Session,
    snapshot_id: int,
    *,
    title: str,
    body: str,
    embedder: Embedder | None = None,
    limit: int = 20,
) -> list[Hit]:
    # A path a reporter typed in backticks is as direct an answer as a stack frame, so
    # it seeds the path search rather than being searched for inside file contents.
    seeds = frames(body) + [(hint, None) for hint in path_hints(body)]
    return hybrid(
        session,
        snapshot_id,
        salient_text(title, body),
        embedder=embedder,
        limit=limit,
        frames=seeds,
        literals=extract_literals(body),
    )


def localize_paths(
    session: Session,
    snapshot_id: int,
    *,
    title: str,
    body: str,
    embedder: Embedder | None = None,
    limit: int = 20,
) -> list[str]:
    hits = localize(
        session, snapshot_id, title=title, body=body, embedder=embedder, limit=limit * 4
    )
    return ranked_paths(hits, limit=limit)
