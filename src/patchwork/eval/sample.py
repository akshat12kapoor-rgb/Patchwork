"""Stratified sampling down to a corpus that is worth scoring.

Target ~300 issues across 3-4 repos, spread over components and issue quality. Two
constraints drive the shape: an issue with no fixing PR cannot score localization, and
a corpus sampled only from well-written issues measures the easy half of the job.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from patchwork.eval.corpus import EvalIssue

QUALITY_TARGET = {"rich": 0.4, "partial": 0.4, "sparse": 0.2}


def _stable_rank(issue: EvalIssue, salt: str) -> str:
    """Deterministic pseudo-random order: the same inputs always yield the same corpus."""
    return hashlib.sha256(f"{salt}:{issue.key}".encode()).hexdigest()


def stratified_sample(
    issues: list[EvalIssue],
    *,
    target: int = 300,
    salt: str = "patchwork-m1",
    require_fix_files: bool = True,
) -> list[EvalIssue]:
    # An issue only needs to be able to score *something*. One with no derivable
    # component is still a valid localization and duplicate example, and the routing
    # metric already excludes it rather than scoring it against a guess -- dropping it
    # here would have thrown away most of a real repo's corpus.
    eligible = [
        issue
        for issue in issues
        if (issue.fix_files or not require_fix_files) and (issue.component or issue.fix_files)
    ]
    if not eligible:
        return []

    buckets: dict[tuple[str, str, str], list[EvalIssue]] = defaultdict(list)
    for issue in eligible:
        buckets[(issue.repo, issue.component or "(none)", issue.quality)].append(issue)
    for bucket in buckets.values():
        bucket.sort(key=lambda i: _stable_rank(i, salt))

    quotas: dict[tuple[str, str, str], int] = {}
    components = {(repo, component) for repo, component, _ in buckets}
    per_component = max(1, target // max(1, len(components)))
    for repo, component in components:
        for quality, share in QUALITY_TARGET.items():
            quotas[(repo, component, quality)] = round(per_component * share)

    chosen: list[EvalIssue] = []
    for key, bucket in buckets.items():
        chosen.extend(bucket[: quotas.get(key, 0)])

    # Round-robin the shortfall so under-filled strata do not silently shrink the corpus.
    if len(chosen) < target:
        taken = {issue.key for issue in chosen}
        leftovers = sorted(
            (i for i in eligible if i.key not in taken),
            key=lambda i: _stable_rank(i, salt),
        )
        chosen.extend(leftovers[: target - len(chosen)])

    chosen.sort(key=lambda i: (i.repo, i.number))
    return chosen[:target]


def assign_splits(issues: list[EvalIssue], *, dev_share: float = 0.3, salt: str = "split") -> None:
    """Mark a dev slice in place.

    The scorer for §07's duplicate model is fitted on dev and reported on test; without
    a split the pairwise scorer's threshold is tuned on the same pairs that certify it.
    """
    for issue in issues:
        digest = _stable_rank(issue, salt)
        issue.split = "dev" if int(digest[:8], 16) / 0xFFFFFFFF < dev_share else "test"


def describe(issues: list[EvalIssue]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {
        "repo": defaultdict(int),
        "component": defaultdict(int),
        "quality": defaultdict(int),
        "split": defaultdict(int),
    }
    for issue in issues:
        summary["repo"][issue.repo] += 1
        summary["component"][issue.component or "(none)"] += 1
        summary["quality"][issue.quality] += 1
        summary["split"][issue.split] += 1
    return {k: dict(sorted(v.items())) for k, v in summary.items()}
