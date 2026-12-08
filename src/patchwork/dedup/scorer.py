"""A calibrated pairwise duplicate scorer.

Logistic regression rather than an LLM judge, for three reasons the design is explicit
about: its coefficients are inspectable when a maintainer asks why two issues were
linked, it calibrates to a real probability so the threshold has meaning, and it costs
nothing at forty pairs per issue. An LLM judge earns its place only in the ambiguous
band, where its cost is bounded and its opinion changes an outcome.

Pure Python and fully deterministic: zero initialization, a fixed iteration count and no
sampling, so the same corpus always produces the same coefficients and a committed model
artifact can be reproduced from the corpus it was fitted on.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from patchwork.dedup.features import FEATURE_NAMES, PairFeatures

MODEL_FORMAT = 1

# How far outside the training distribution a standardized feature may reach. A feature
# the training data held nearly constant has a tiny standard deviation, so an ordinary
# real value lands tens of deviations away and swamps the log-odds on its own -- a
# perfect-looking duplicate pair scored 0.0 because one feature was out of range. The
# clamp bounds any single signal's influence, which is what makes the probability mean
# something on inputs the fit never saw.
Z_CLAMP = 4.0


def sigmoid(z: float) -> float:
    # Split to avoid overflow on large-magnitude inputs.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


@dataclass
class Standardizer:
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)

    @classmethod
    def fit(cls, rows: list[list[float]]) -> Standardizer:
        width = len(rows[0])
        means = [sum(row[i] for row in rows) / len(rows) for i in range(width)]
        stds = []
        for i in range(width):
            variance = sum((row[i] - means[i]) ** 2 for row in rows) / len(rows)
            # A constant feature would divide by zero; 1.0 leaves it centred at zero,
            # which the weight then cannot use -- correct, since it carries no signal.
            stds.append(math.sqrt(variance) or 1.0)
        return cls(means=means, stds=stds)

    def apply(self, row: list[float]) -> list[float]:
        return [
            max(-Z_CLAMP, min(Z_CLAMP, (v - m) / s))
            for v, m, s in zip(row, self.means, self.stds, strict=True)
        ]


@dataclass
class DuplicateScorer:
    feature_names: tuple[str, ...] = FEATURE_NAMES
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    standardizer: Standardizer = field(default_factory=Standardizer)
    trained_on: int = 0
    positives: int = 0

    # ----------------------------------------------------------------- fitting

    @classmethod
    def fit(
        cls,
        rows: list[list[float]],
        labels: list[bool],
        *,
        l2: float = 1.0,
        iterations: int = 4000,
        learning_rate: float = 0.1,
    ) -> DuplicateScorer:
        """Fit with class weights balanced.

        Duplicate pairs are a small minority of any candidate set, so an unweighted fit
        learns to answer "no" and scores beautifully on accuracy while finding nothing.
        """
        if not rows:
            return cls()

        standardizer = Standardizer.fit(rows)
        design = [standardizer.apply(row) for row in rows]
        width = len(design[0])
        positives = sum(1 for y in labels if y)
        negatives = len(labels) - positives
        if not positives or not negatives:
            # One-class data cannot produce a decision boundary; refusing beats
            # returning a model that always answers the only label it ever saw.
            return cls(standardizer=standardizer, trained_on=len(rows), positives=positives)

        weight_positive = len(labels) / (2 * positives)
        weight_negative = len(labels) / (2 * negatives)

        weights = [0.0] * width
        bias = 0.0
        for _ in range(iterations):
            gradient = [0.0] * width
            gradient_bias = 0.0
            for row, label in zip(design, labels, strict=True):
                prediction = sigmoid(sum(w * x for w, x in zip(weights, row, strict=True)) + bias)
                sample_weight = weight_positive if label else weight_negative
                error = (prediction - (1.0 if label else 0.0)) * sample_weight
                for i, value in enumerate(row):
                    gradient[i] += error * value
                gradient_bias += error
            scale = learning_rate / len(design)
            for i in range(width):
                weights[i] -= scale * (gradient[i] + l2 * weights[i])
            bias -= scale * gradient_bias

        return cls(
            weights=weights,
            bias=bias,
            standardizer=standardizer,
            trained_on=len(rows),
            positives=positives,
        )

    # ---------------------------------------------------------------- scoring

    @property
    def fitted(self) -> bool:
        return bool(self.weights)

    def probability(self, features: PairFeatures | list[float]) -> float:
        if not self.fitted:
            return 0.0
        row = features.vector() if isinstance(features, PairFeatures) else features
        scaled = self.standardizer.apply(row)
        return sigmoid(sum(w * x for w, x in zip(self.weights, scaled, strict=True)) + self.bias)

    def explain(self, features: PairFeatures | list[float]) -> list[tuple[str, float]]:
        """Per-feature contribution to the log-odds, largest first.

        This is the answer to "why were these two linked", and the reason the model is
        linear: a maintainer can check the reasoning rather than take it on faith.
        """
        if not self.fitted:
            return []
        row = features.vector() if isinstance(features, PairFeatures) else features
        scaled = self.standardizer.apply(row)
        contributions = [
            (name, round(w * x, 4))
            for name, w, x in zip(self.feature_names, self.weights, scaled, strict=True)
        ]
        return sorted(contributions, key=lambda kv: -abs(kv[1]))

    def top_signal(self, features: PairFeatures | list[float]) -> str:
        contributions = [c for c in self.explain(features) if c[1] > 0]
        return contributions[0][0] if contributions else "no positive signal"

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        # Unrounded on purpose. Rounding the standard deviations shifts every
        # probability the model produces, so the committed artifact would score
        # differently from the model whose threshold was validated.
        return {
            "format": MODEL_FORMAT,
            "feature_names": list(self.feature_names),
            "weights": list(self.weights),
            "bias": self.bias,
            "means": list(self.standardizer.means),
            "stds": list(self.standardizer.stds),
            "trained_on": self.trained_on,
            "positives": self.positives,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> DuplicateScorer:
        if raw.get("format") != MODEL_FORMAT:
            raise ValueError(f"scorer format {raw.get('format')} != reader format {MODEL_FORMAT}")
        names = tuple(raw["feature_names"])
        if names != FEATURE_NAMES:
            # Silently scoring a model against reordered or renamed features would
            # multiply the wrong weight by the wrong signal.
            raise ValueError(f"model was fitted on different features: {names}")
        return cls(
            feature_names=names,
            weights=list(raw["weights"]),
            bias=raw["bias"],
            standardizer=Standardizer(means=list(raw["means"]), stds=list(raw["stds"])),
            trained_on=raw.get("trained_on", 0),
            positives=raw.get("positives", 0),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> DuplicateScorer:
        return cls.from_dict(json.loads(Path(path).read_text()))
