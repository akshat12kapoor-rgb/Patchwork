"""Hard negatives for the duplicate scorer.

Random non-duplicate pairs are trivially separable -- a bag-of-words baseline scores
0.99 on them and tells you nothing. The pairs that matter share a component and an
error vocabulary but have different root causes, because those are the pairs a
precision gate at 0.95 actually has to survive.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from patchwork.eval.corpus import DupPair, EvalIssue

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOPWORDS = frozenset(
    """the and for with that this from when have has not you your are was were but
    all any can will would should could into out its it's them they there here what
    which while about after before over under just like get got does did doing use
    used using very much more most some such than then only also been being http
    https com www github issue issues bug error"""
    .split()
)


def tokenize(text: str) -> set[str]:
    return {t.lower() for t in TOKEN.findall(text or "") if t.lower() not in STOPWORDS}


def _idf(documents: list[set[str]]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for doc in documents:
        counts.update(doc)
    total = len(documents) or 1
    return {token: math.log(total / (1 + count)) + 1.0 for token, count in counts.items()}


def _similarity(left: set[str], right: set[str], idf: dict[str, float]) -> tuple[float, int]:
    """IDF-weighted overlap, normalized so long issues do not dominate.

    Deliberately a ranking, not a rarity threshold. The vocabulary that makes two
    issues genuinely confusable -- "upload", "retry", "timeout" -- is common inside a
    component and would be filtered out by any "shared tokens must be rare" rule, which
    is exactly backwards for this job.
    """
    shared = left & right
    if not shared:
        return 0.0, 0
    numerator = sum(idf.get(t, 0.0) for t in shared)
    norm = math.sqrt(sum(idf.get(t, 0.0) for t in left) * sum(idf.get(t, 0.0) for t in right))
    return (numerator / norm if norm else 0.0), len(shared)


def build_hard_negatives(
    issues: list[EvalIssue],
    exclude_pairs: list[DupPair],
    *,
    per_component: int = 12,
    min_shared: int = 2,
) -> list[DupPair]:
    """The most confusable non-duplicate pairs inside each component.

    Similarity here is lexical and cheap on purpose: it must not be the same signal the
    scorer under test uses, or the negatives are tuned to defeat one model rather than
    being genuinely hard.

    `exclude_pairs` must carry every pair whose duplicate status is known OR merely
    doubtful -- not just the confirmed positives. Mining pydantic surfaced two issues
    closed by a single PR that were too broad to accept as duplicates; labelling that
    pair a hard negative would have quietly capped the precision gate at a number the
    scorer could never legitimately beat.
    """
    known = {(p.a, p.b) for p in exclude_pairs} | {(p.b, p.a) for p in exclude_pairs}

    by_component: dict[tuple[str, str], list[EvalIssue]] = defaultdict(list)
    for issue in issues:
        if issue.component and issue.duplicate_of is None:
            by_component[(issue.repo, issue.component)].append(issue)

    texts = {issue.key: tokenize(f"{issue.title} {issue.body[:400]}") for issue in issues}
    idf = _idf(list(texts.values()))
    if not idf:
        return []

    negatives: list[DupPair] = []
    for (repo, component), group in sorted(by_component.items()):
        scored: list[tuple[float, int, int, int]] = []
        for i, left in enumerate(group):
            for right in group[i + 1:]:
                if (left.number, right.number) in known:
                    continue
                similarity, shared = _similarity(texts[left.key], texts[right.key], idf)
                if shared < min_shared or similarity <= 0:
                    continue
                scored.append((similarity, shared, left.number, right.number))

        scored.sort(reverse=True)
        for similarity, shared, a, b in scored[:per_component]:
            lo, hi = sorted((a, b))
            negatives.append(
                DupPair(
                    repo=repo,
                    a=lo,
                    b=hi,
                    label=False,
                    source="hard_negative",
                    note=f"{component}: {shared} shared terms, similarity {similarity:.2f}",
                )
            )
    return negatives
