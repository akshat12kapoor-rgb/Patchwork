"""Mining gold labels out of repositories that already did the labelling work.

Three targets come out of this, and only the first is free:

  routing       the component label maintainers actually applied
  localization  the files the fixing PR touched, minus tests and generated noise
  duplicates    issues a maintainer marked as duplicates of another

Localization is the strongest signal available anywhere in this project: it says where
the bug really was, judged by the person who fixed it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from patchwork.eval.corpus import DupPair, EvalIssue, FixLink
from patchwork.eval.github import GitHub
from patchwork.eval.labels import derive_component

# GitHub's own closing-keyword set.
CLOSING = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+"
    r"(?:https?://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/issues/|#)(?P<number>\d+)\b",
    re.IGNORECASE,
)

DUPLICATE_OF = re.compile(r"\b(?:duplicate|dup(?:e)?)\s+of\s+#(\d+)\b", re.IGNORECASE)

# Paths that a fix touches without being where the bug was.
NOISE_PATHS = re.compile(
    r"(^|/)(tests?|__tests__|spec|testdata|fixtures?|examples?|docs?|vendor|"
    r"node_modules|third_party)/|"
    r"(^|/)test_[^/]+$|"
    r"[._-](test|spec)\.[a-z]+$|"
    r"_test\.[a-z]+$|"
    r"(^|/)(CHANGELOG|CHANGES|HISTORY|AUTHORS|NOTICE|LICENSE)[^/]*$|"
    r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Cargo\.lock|"
    r"go\.sum|Gemfile\.lock)$|"
    r"(^|/)(pyproject\.toml|setup\.(py|cfg)|package\.json|Cargo\.toml|go\.mod|"
    r"Makefile|Dockerfile|requirements[^/]*\.txt|tox\.ini|noxfile\.py)$|"
    r"(^|/)\.github/|"
    r"\.(md|rst|txt|lock|snap)$",
    re.IGNORECASE,
)

TRACEBACK = re.compile(
    r"Traceback \(most recent call last\)|"
    r'^\s*File "[^"]+", line \d+|'
    r"^\s*at [\w.$<>]+\([^)]*:\d+\)|"
    r"^\s*at [\w./-]+:\d+:\d+|"
    r"^[\w.]+(?:Error|Exception|Panic):",
    re.MULTILINE,
)
VERSION = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b")
CODE_BLOCK = re.compile(r"```")


def extract_closing_refs(text: str, repo: str) -> set[int]:
    """Issue numbers this text closes. Cross-repo references are dropped."""
    found: set[int] = set()
    for match in CLOSING.finditer(text or ""):
        other = match.group("repo")
        if other and other.lower() != repo.lower():
            continue
        found.add(int(match.group("number")))
    return found


def is_fix_evidence(path: str, status: str) -> bool:
    """Does this changed file plausibly locate the bug?

    Tests are excluded even though a fix almost always adds one: scoring the agent on
    finding `tests/test_upload.py` would reward it for locating the symptom's harness
    rather than the fault.
    """
    if status == "removed":
        return False
    return not NOISE_PATHS.search(path)


def assess_quality(body: str) -> str:
    """rich | partial | sparse -- a stratification key, never a target.

    The corpus deliberately keeps sparse issues. Those are the ones triage is for, and
    a corpus sampled only from well-written reports flatters every metric.
    """
    body = body or ""
    signals = sum(
        [
            bool(TRACEBACK.search(body)),
            bool(CODE_BLOCK.search(body)),
            bool(VERSION.search(body)),
            len(body) > 400,
        ]
    )
    if signals >= 3:
        return "rich"
    if signals >= 1:
        return "partial"
    return "sparse"


# A fix that rewrites half the tree tells you nothing about where the bug was, and
# scoring recall@5 against 30 files rewards breadth over precision.
MAX_FIX_FILES = 10


def mine_fix_links(
    github: GitHub,
    repo: str,
    *,
    pull_limit: int | None = None,
    max_fix_files: int = MAX_FIX_FILES,
) -> dict[int, FixLink]:
    """Walk merged PRs and invert their closing keywords into issue -> fix links.

    One pass over pull requests is far cheaper than asking each issue what closed it,
    and the closing keyword is written by the person who fixed the bug.
    """
    links: dict[int, FixLink] = {}
    for pull in github.merged_pulls(repo, limit=pull_limit):
        text = f"{pull.get('title', '')}\n{pull.get('body') or ''}"
        issues = extract_closing_refs(text, repo)
        if not issues:
            continue

        files = [
            f["filename"]
            for f in github.pull_files(repo, pull["number"])
            if is_fix_evidence(f["filename"], f.get("status", "modified"))
        ]
        if not files or len(files) > max_fix_files:
            continue

        for number in issues:
            existing = links.get(number)
            # A later PR can also close the issue; keep the one with the tightest
            # change set, which is the one most likely to be the actual fix.
            if existing is None or len(files) < len(existing.files):
                links[number] = FixLink(
                    pr_number=pull["number"],
                    merge_commit_sha=pull.get("merge_commit_sha"),
                    source="closing_keyword",
                    files=sorted(files),
                )
    return links


def extract_duplicate_of(issue: dict, timeline: list[dict]) -> tuple[int, str] | None:
    for event in timeline:
        if event.get("event") == "marked_as_duplicate":
            source = (event.get("source") or {}).get("issue") or {}
            if source.get("number"):
                return int(source["number"]), "timeline"

    if issue.get("state_reason") == "duplicate":
        for event in timeline:
            if event.get("event") == "cross-referenced":
                source = (event.get("source") or {}).get("issue") or {}
                if source.get("number") and "pull_request" not in source:
                    return int(source["number"]), "state_reason"

    for event in timeline:
        if event.get("event") == "commented":
            match = DUPLICATE_OF.search(event.get("body") or "")
            if match:
                return int(match.group(1)), "comment"
    return None


def mine_issues(
    github: GitHub,
    repo: str,
    *,
    fix_links: dict[int, FixLink],
    label_map: dict[str, str] | None = None,
    issue_limit: int | None = None,
    with_timeline: bool = True,
) -> Iterator[EvalIssue]:
    for raw in github.closed_issues(repo, limit=issue_limit):
        number = raw["number"]
        raw_labels = [
            label["name"] if isinstance(label, dict) else str(label)
            for label in raw.get("labels", [])
        ]
        link = fix_links.get(number)

        duplicate_of = None
        if with_timeline:
            found = extract_duplicate_of(raw, github.issue_timeline(repo, number))
            if found:
                duplicate_of, _ = found

        yield EvalIssue(
            repo=repo,
            number=number,
            title=raw.get("title") or "",
            body=raw.get("body") or "",
            created_at=raw.get("created_at") or "",
            closed_at=raw.get("closed_at"),
            raw_labels=raw_labels,
            component=derive_component(raw_labels, label_map),
            fix_files=list(link.files) if link else [],
            fix_links=[link] if link else [],
            duplicate_of=duplicate_of,
            quality=assess_quality(raw.get("body") or ""),
        )


def positive_pairs(issues: list[EvalIssue]) -> list[DupPair]:
    """Duplicate judgements a maintainer made, as ordered pairs (a < b)."""
    numbers = {issue.number for issue in issues}
    pairs: list[DupPair] = []
    for issue in issues:
        if issue.duplicate_of and issue.duplicate_of in numbers:
            a, b = sorted((issue.number, issue.duplicate_of))
            pairs.append(
                DupPair(repo=issue.repo, a=a, b=b, label=True, source="maintainer")
            )
    return pairs


def co_fixed_pairs(issues: list[EvalIssue], *, max_files: int = 3) -> list[DupPair]:
    """Issues closed by the same tightly-scoped PR.

    Mined from real repos this is a substantial free source of positives -- pydantic
    closed two separate reports of the same Decimal schema bug with one PR, and neither
    was ever marked a duplicate. It is noisier than a maintainer's judgement, because a
    PR can legitimately fix two unrelated bugs, so it is capped at small PRs and
    labelled with its own source for anyone who wants to exclude it.
    """
    by_pr: dict[tuple[str, int], list[EvalIssue]] = {}
    for issue in issues:
        for link in issue.fix_links:
            if len(link.files) <= max_files:
                by_pr.setdefault((issue.repo, link.pr_number), []).append(issue)

    pairs: list[DupPair] = []
    for (repo, pr_number), group in sorted(by_pr.items()):
        if len(group) < 2:
            continue
        numbers = sorted(i.number for i in group)
        for i, a in enumerate(numbers):
            for b in numbers[i + 1:]:
                pairs.append(
                    DupPair(
                        repo=repo,
                        a=a,
                        b=b,
                        label=True,
                        source="co_fixed",
                        note=f"both closed by PR #{pr_number}",
                    )
                )
    return pairs


def mine_duplicates(
    github: GitHub,
    repo: str,
    *,
    fix_links: dict[int, FixLink] | None = None,
    label_map: dict[str, str] | None = None,
    limit: int = 200,
) -> Iterator[EvalIssue]:
    """Mine the duplicates a maintainer marked, plus the canonical each points to.

    The canonical is pulled in explicitly: a duplicate whose partner is outside the
    corpus yields no pair, so searching for duplicates without fetching what they
    duplicate finds nothing usable.
    """
    fix_links = fix_links or {}
    pending: dict[int, dict] = {}
    canonicals: set[int] = set()

    for raw in github.search_duplicates(repo, limit=limit):
        number = raw["number"]
        found = extract_duplicate_of(raw, github.issue_timeline(repo, number))
        if not found:
            continue
        canonical, _ = found
        pending[number] = {**raw, "_duplicate_of": canonical}
        canonicals.add(canonical)

    for number in sorted(canonicals - set(pending)):
        try:
            pending[number] = github.issue(repo, number)
        except Exception:
            continue

    for number, raw in sorted(pending.items()):
        raw_labels = [
            label["name"] if isinstance(label, dict) else str(label)
            for label in raw.get("labels", [])
        ]
        link = fix_links.get(number)
        yield EvalIssue(
            repo=repo,
            number=number,
            title=raw.get("title") or "",
            body=raw.get("body") or "",
            created_at=raw.get("created_at") or "",
            closed_at=raw.get("closed_at"),
            raw_labels=raw_labels,
            component=derive_component(raw_labels, label_map),
            fix_files=list(link.files) if link else [],
            fix_links=[link] if link else [],
            duplicate_of=raw.get("_duplicate_of"),
            quality=assess_quality(raw.get("body") or ""),
        )
