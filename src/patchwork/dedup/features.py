"""The signals a duplicate verdict is built from.

Five features, each cheap and each independent of the others' failure modes. None of
them may touch the corpus's gold labels: `fix_files` is the localization target, so
using it here would train the scorer on the answer.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from patchwork.index.embed import Embedder, get_embedder
from patchwork.pipeline.contract import IssueFacts
from patchwork.pipeline.duplicates import frame_fingerprint

# Everything that varies between two reports of the same failure.
NOISE_IN_MESSAGE = re.compile(
    r"0x[0-9a-fA-F]+|\b\d+\b|'[^']{0,80}'|\"[^\"]{0,80}\"|"
    r"[A-Za-z]:\\[^\s]+|/[\w./-]{4,}|\b[0-9a-f]{7,40}\b"
)
VERSION = re.compile(r"\d+(?:\.\d+)+")


def mask_message(text: str) -> str:
    """Strip the parts of an error message that carry the reporter's own data.

    `ValueError: cannot coerce 'abc' at line 42` and the same error on line 907 with a
    different value are the same message; without masking they score as different ones.
    """
    return re.sub(r"\s+", " ", NOISE_IN_MESSAGE.sub("·", text or "")).strip().lower()


def trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return {cleaned[i : i + 3] for i in range(max(0, len(cleaned) - 2))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass(frozen=True)
class PairFeatures:
    # Highest precision by a wide margin: an exact frame-set match is near-conclusive.
    fingerprint_exact: float = 0.0
    frame_jaccard: float = 0.0
    # Catches the same failure reported without a traceback.
    error_similarity: float = 0.0
    # Broad recall; alone it happily merges every "crash on startup".
    body_cosine: float = 0.0
    title_trigram: float = 0.0
    # Mostly a negative signal: disjoint version ranges veto an otherwise strong match.
    version_disjoint: float = 0.0
    # Zero unless a snapshot was available to localize both issues.
    localization_overlap: float = 0.0

    def vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


FEATURE_NAMES: tuple[str, ...] = (
    "fingerprint_exact",
    "frame_jaccard",
    "error_similarity",
    "body_cosine",
    "title_trigram",
    "version_disjoint",
    "localization_overlap",
)


@dataclass
class IssueView:
    """Everything the feature extractor needs about one issue, precomputed once."""

    number: int
    title: str
    body: str
    facts: IssueFacts
    embedding: list[float]
    paths: tuple[str, ...] = ()

    @classmethod
    def build(
        cls,
        *,
        number: int,
        title: str,
        body: str,
        facts: IssueFacts,
        embedder: Embedder | None = None,
        paths: tuple[str, ...] = (),
    ) -> IssueView:
        embedder = embedder or get_embedder()
        return cls(
            number=number,
            title=title,
            body=body,
            facts=facts,
            embedding=embedder.embed([f"{title}\n{body[:2000]}"])[0],
            paths=paths,
        )

    @property
    def fingerprint(self) -> frozenset[str]:
        return frame_fingerprint(self.facts)

    @property
    def masked_errors(self) -> list[str]:
        return [mask_message(m) for m in self.facts.error_messages]

    @property
    def versions(self) -> set[str]:
        return {v for text in self.facts.versions for v in VERSION.findall(text)}


def extract(a: IssueView, b: IssueView) -> PairFeatures:
    fa, fb = a.fingerprint, b.fingerprint
    exact = 1.0 if fa and fa == fb else 0.0

    best_error = 0.0
    for left in a.masked_errors:
        for right in b.masked_errors:
            if left and right:
                best_error = max(best_error, SequenceMatcher(None, left, right).ratio())

    versions_a, versions_b = a.versions, b.versions
    disjoint = 1.0 if versions_a and versions_b and not (versions_a & versions_b) else 0.0

    return PairFeatures(
        fingerprint_exact=exact,
        frame_jaccard=round(jaccard(set(fa), set(fb)), 4),
        error_similarity=round(best_error, 4),
        body_cosine=round(max(0.0, cosine(a.embedding, b.embedding)), 4),
        title_trigram=round(jaccard(trigrams(a.title), trigrams(b.title)), 4),
        version_disjoint=disjoint,
        localization_overlap=round(jaccard(set(a.paths), set(b.paths)), 4),
    )
