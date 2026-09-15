"""Routing: cited files -> a component label.

Repos do not label issues by directory, so the mapping has to be learned rather than
guessed. This fits path prefixes to components on the corpus's dev split and predicts
on test -- the split exists precisely so a router is not certified on the examples that
shaped it.

Deliberately a counting model, not a classifier: with a few hundred issues there is not
enough signal to fit anything larger, and a maintainer asking "why this component" gets
an answer they can check.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

MIN_EVIDENCE = 2


def prefixes(path: str) -> list[str]:
    """`a/b/c.py` -> [a, a/b]. Deeper prefixes are more specific and vote harder."""
    parts = path.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


@dataclass
class ComponentRouter:
    votes: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    trained_on: int = 0

    @classmethod
    def fit(cls, examples: list[tuple[str, list[str]]]) -> ComponentRouter:
        """`examples` are (component, files the fixing PR touched) from the dev split."""
        router = cls()
        for component, files in examples:
            if not component or not files:
                continue
            router.trained_on += 1
            for path in files:
                for depth, prefix in enumerate(prefixes(path), start=1):
                    router.votes[prefix][component] += depth
        return router

    def predict(self, ranked_paths: list[str], *, limit: int = 3) -> list[str]:
        """Ranked components, most likely first. Empty means abstain.

        Abstaining is a real answer: the routing metric scores a missing prediction as a
        miss for the true class rather than a false positive on another one, so guessing
        to avoid an empty list would cost more than it gains.
        """
        scores: Counter[str] = Counter()
        for rank, path in enumerate(ranked_paths[:10], start=1):
            weight = 1.0 / rank
            for depth, prefix in enumerate(prefixes(path), start=1):
                tally = self.votes.get(prefix)
                if not tally:
                    continue
                total = sum(tally.values())
                for component, count in tally.items():
                    scores[component] += weight * depth * (count / total)

        ranked = [c for c, _ in scores.most_common(limit)]
        if self.trained_on < MIN_EVIDENCE:
            # Not enough labelled examples to have learned anything; saying so beats
            # emitting a prediction that is really just the corpus's most common label.
            return []
        return ranked
