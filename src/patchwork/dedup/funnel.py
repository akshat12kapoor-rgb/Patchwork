"""Blocking, then scoring, then clustering.

The thresholds are asymmetric on purpose. A false link costs a maintainer a click; a
false merge buries a distinct bug that then goes unfixed for a release cycle. The
operating point is therefore fixed by precision, and recall is whatever is left over.
"""

from __future__ import annotations

from dataclasses import dataclass

from patchwork.dedup.cluster import ClusterIndex, Member
from patchwork.dedup.features import IssueView, PairFeatures, extract
from patchwork.dedup.scorer import DuplicateScorer
from patchwork.pipeline.duplicates import block_candidates

LINK_THRESHOLD = 0.90
SUGGEST_THRESHOLD = 0.65
BLOCK_LIMIT = 40


@dataclass
class ScoredPair:
    other: int
    probability: float
    top_signal: str
    features: PairFeatures

    @property
    def decision(self) -> str:
        if self.probability >= LINK_THRESHOLD:
            return "link"
        if self.probability >= SUGGEST_THRESHOLD:
            return "suggest"
        return "none"


@dataclass
class FunnelResult:
    candidates: list[int]
    scored: list[ScoredPair]
    best: ScoredPair | None = None
    cluster_id: str | None = None

    @property
    def decision(self) -> str:
        return self.best.decision if self.best else "none"


def score_pairs(
    view: IssueView, others: list[IssueView], scorer: DuplicateScorer
) -> list[ScoredPair]:
    scored = []
    for other in others:
        features = extract(view, other)
        scored.append(
            ScoredPair(
                other=other.number,
                probability=round(scorer.probability(features), 4),
                top_signal=scorer.top_signal(features),
                features=features,
            )
        )
    return sorted(scored, key=lambda s: (-s.probability, s.other))


def run_funnel(
    view: IssueView,
    corpus: list[IssueView],
    scorer: DuplicateScorer,
    *,
    clusters: ClusterIndex | None = None,
    block_limit: int = BLOCK_LIMIT,
    link_threshold: float = LINK_THRESHOLD,
) -> FunnelResult:
    blocked = block_candidates(
        facts=view.facts,
        title=view.title,
        body=view.body,
        corpus=[(o.number, o.title, o.body, o.facts) for o in corpus if o.number != view.number],
        limit=block_limit,
    )
    candidate_numbers = [c.number for c in blocked]
    by_number = {o.number: o for o in corpus}
    scored = score_pairs(view, [by_number[n] for n in candidate_numbers if n in by_number], scorer)

    result = FunnelResult(candidates=candidate_numbers, scored=scored)
    if not scored:
        return result
    result.best = scored[0]

    if clusters is not None and result.best.probability >= link_threshold:
        member = Member(
            number=view.number,
            created_at=getattr(view, "created_at", "") or "",
            facts=view.facts,
        )
        # Only the single best-scoring partner is used: joining every above-threshold
        # partner at once is how two separate clusters get merged by one arrival.
        result.cluster_id = clusters.join(member, to=result.best.other).id
    return result
