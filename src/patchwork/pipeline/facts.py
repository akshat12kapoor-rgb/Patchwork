"""S1 -- normalize.

Deterministic extraction. A model is not needed to notice that a report has no version
number, and making this stage rule-based means it costs nothing, never hallucinates a
stack frame, and produces the same IssueFacts on every replay.
"""

from __future__ import annotations

import re

from patchwork.index.query import CODE_FENCE, strip_template
from patchwork.index.text import frames as extract_frames
from patchwork.pipeline.contract import Frame, IssueFacts

VERSION_LINE = re.compile(
    r"(?im)^.*\b(?:version|release|running|installed)\b[^\n]*?"
    r"(?P<version>v?\d+\.\d+(?:\.\d+)?(?:[-.\w]*)?)",
)
BARE_VERSION = re.compile(r"\bv?(\d+\.\d+(?:\.\d+)?)\b")
PLATFORMS = {
    "macos": r"\b(macos|mac os|osx|darwin)\b",
    "linux": r"\b(linux|ubuntu|debian|fedora|alpine|centos)\b",
    "windows": r"\b(windows|win32|win64)\b",
}
RUNTIMES = (
    ("python", re.compile(r"\bpython\s*v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("node", re.compile(r"\bnode(?:\.js)?\s*v?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("go", re.compile(r"\bgo\s*(?:version\s*)?go?(\d+\.\d+(?:\.\d+)?)", re.IGNORECASE)),
)
EXCEPTION = re.compile(
    r"^\s*(?P<text>[\w.]*(?:Error|Exception|Panic|Warning|Failure)\b[^\n]{0,160})$",
    re.MULTILINE,
)
NUMBERED_STEP = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+(?P<step>\S[^\n]{3,200})$", re.MULTILINE)
STEPS_HEADING = re.compile(
    r"(?im)^#{1,6}\s*.*\b(reproduc\w*|steps|how to)\b.*$"
)


def _dedupe(values: list[str], limit: int) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        cleaned = value.strip()
        if cleaned:
            seen.setdefault(cleaned, None)
    return list(seen)[:limit]


def extract_repro_steps(body: str) -> list[str]:
    """Numbered or bulleted lines, preferring the ones under a "steps" heading.

    Falls back to the whole body's list items: plenty of reporters write the steps
    without labelling them, and a checkbox from the repo's template is not a step.
    """
    sections = []
    for match in STEPS_HEADING.finditer(body or ""):
        sections.append(body[match.end() : match.end() + 1200])
    haystacks = sections or [body or ""]

    steps: list[str] = []
    for haystack in haystacks:
        for match in NUMBERED_STEP.finditer(strip_template(haystack)):
            step = match.group("step").strip()
            if not step.lower().startswith(("i confirm", "i have", "i am", "this is")):
                steps.append(step)
    return _dedupe(steps, 12)


def normalize(title: str, body: str) -> IssueFacts:
    body = body or ""
    text = f"{title or ''}\n{body}"

    versions = [m.group("version") for m in VERSION_LINE.finditer(body)]
    if not versions:
        # Only fall back to bare numbers inside prose; a version in a code block is
        # usually the reporter's own data, not the version they are running.
        prose = CODE_FENCE.sub(" ", body)
        versions = BARE_VERSION.findall(prose)

    platforms = [name for name, pattern in PLATFORMS.items() if re.search(pattern, text, re.I)]
    runtimes = [
        f"{name} {version}" for name, pattern in RUNTIMES for version in pattern.findall(text)
    ]

    frames = [Frame(path=path, function=function) for path, function in extract_frames(body)]
    errors = _dedupe([m.group("text") for m in EXCEPTION.finditer(body)], 6)
    steps = extract_repro_steps(body)
    code_blocks = len(CODE_FENCE.findall(body))

    missing = []
    if not versions:
        missing.append("version")
    if not platforms and not runtimes:
        missing.append("platform or runtime")
    if not frames and not errors:
        missing.append("traceback or error message")
    if not steps:
        missing.append("steps to reproduce")
    if not code_blocks:
        missing.append("a code sample")

    return IssueFacts(
        versions=_dedupe(versions, 5),
        platforms=platforms,
        runtimes=_dedupe(runtimes, 4),
        frames=frames[:10],
        error_messages=errors,
        code_blocks=code_blocks,
        repro_steps=steps,
        missing=missing,
    )


def repro_confidence(facts: IssueFacts) -> str:
    if facts.repro_steps and facts.code_blocks:
        return "steps_given"
    if facts.frames or facts.error_messages:
        return "steps_given"
    return "insufficient"
