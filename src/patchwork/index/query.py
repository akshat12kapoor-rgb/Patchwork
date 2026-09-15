"""Turning an issue report into a query.

Most of an issue body is not about the bug. Repos hand reporters a template, and the
template's own words -- "Initial Checks", "Description", "Confirm" -- appear in every
issue in the repo, so a query built from the whole body is mostly noise that matches
everything. What the reporter typed themselves is the code they pasted, the names they
put in backticks, and the traceback.
"""

from __future__ import annotations

import re

CODE_FENCE = re.compile(r"```[\w+-]*\n(.*?)```", re.DOTALL)
BACKTICKED = re.compile(r"`([^`\n]{2,120})`")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CHECKBOX = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s*", re.MULTILINE)
TEMPLATE_HEADING = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
EXCEPTION_LINE = re.compile(r"^.*\b\w*(?:Error|Exception|Warning|Panic)\b.*$", re.MULTILINE)

# Looks like a repository path rather than a symbol or a phrase.
PATH_LIKE = re.compile(r"^[\w./-]+/[\w.-]+\.[A-Za-z0-9]{1,6}$")

MIN_SALIENT_CHARS = 40


def strip_template(body: str) -> str:
    """Remove the scaffolding a repo's issue form contributes to every report."""
    text = HTML_COMMENT.sub(" ", body or "")
    text = CHECKBOX.sub("", text)
    return TEMPLATE_HEADING.sub("", text)


def salient_text(title: str, body: str) -> str:
    """The parts of a report the reporter actually wrote about their own failure.

    Falls back to the whole (de-templated) body when there is nothing structured to
    prefer -- a sparse issue is still worth querying, just with worse odds.
    """
    body = body or ""
    parts: list[str] = [title or ""]
    parts.extend(CODE_FENCE.findall(body))
    parts.extend(BACKTICKED.findall(body))
    parts.extend(EXCEPTION_LINE.findall(body))

    salient = "\n".join(p.strip() for p in parts if p.strip())
    if len(salient) < MIN_SALIENT_CHARS + len(title or ""):
        return f"{title}\n{strip_template(body)}"
    return salient


def path_hints(body: str) -> list[str]:
    """Repository paths a reporter named in backticks.

    Reporters point at files constantly -- "the bug is in
    `pydantic/_internal/_validate_call.py`" -- and treating that as a phrase to search
    for inside file *contents* throws away the most direct answer in the report.
    """
    hints: dict[str, None] = {}
    for candidate in BACKTICKED.findall(body or ""):
        candidate = candidate.strip()
        if PATH_LIKE.match(candidate) and not candidate.startswith(("http", "//")):
            hints.setdefault(candidate, None)
    return list(hints)
