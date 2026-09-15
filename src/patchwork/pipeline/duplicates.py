"""S2 -- recall duplicates.

Blocking only. This stage is recall-first and deliberately cheap: it narrows thousands
of issues to a few dozen candidates, and M4's calibrated scorer decides which of them
are actually duplicates. Putting the judgement here would mean tuning a threshold
against whatever the blocking pass happened to surface.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from patchwork.eval.negatives import tokenize
from patchwork.pipeline.contract import IssueFacts


@dataclass(frozen=True)
class Candidate:
    number: int
    title: str
    similarity: float
    shared_frames: int

    @property
    def signal(self) -> str:
        return "trace fingerprint" if self.shared_frames else "text overlap"


def frame_fingerprint(facts: IssueFacts, depth: int = 5) -> frozenset[str]:
    """Top frames reduced to module:function.

    Line numbers, addresses and temp paths are stripped by construction -- only the
    path and the function survive extraction -- which is what lets two reports of the
    same crash match even though nothing else about them is alike.
    """
    return frozenset(
        f"{frame.path}:{frame.function or ''}" for frame in facts.frames[:depth]
    )


def block_candidates(
    *,
    facts: IssueFacts,
    title: str,
    body: str,
    corpus: list[tuple[int, str, str, IssueFacts]],
    limit: int = 40,
) -> list[Candidate]:
    """Rank prior issues by how plausibly they are the same report.

    `corpus` entries are (number, title, body, facts). An exact frame overlap dominates
    text similarity, because two tracebacks through the same function are evidence of a
    shared cause in a way that two issues using the same nouns are not.
    """
    if not corpus:
        return []

    query_tokens = tokenize(f"{title} {body[:400]}")
    query_frames = frame_fingerprint(facts)

    documents = [tokenize(f"{t} {b[:400]}") for _, t, b, _ in corpus]
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(document)
    total = len(documents) or 1
    idf = {token: math.log(total / (1 + count)) + 1.0 for token, count in counts.items()}

    scored: list[Candidate] = []
    for (number, other_title, _, other_facts), document in zip(corpus, documents, strict=True):
        shared = query_tokens & document
        numerator = sum(idf.get(t, 0.0) for t in shared)
        norm = math.sqrt(
            sum(idf.get(t, 0.0) for t in query_tokens)
            * sum(idf.get(t, 0.0) for t in document)
        )
        similarity = numerator / norm if norm else 0.0
        overlap = len(query_frames & frame_fingerprint(other_facts))
        if similarity <= 0 and not overlap:
            continue
        scored.append(
            Candidate(
                number=number,
                title=other_title,
                similarity=round(similarity, 4),
                shared_frames=overlap,
            )
        )

    scored.sort(key=lambda c: (-c.shared_frames, -c.similarity, c.number))
    return scored[:limit]
