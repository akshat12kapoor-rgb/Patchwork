"""The scoreboard.

Pure functions over predictions and gold labels -- no database, no network, no model.
Every later milestone reports through here, and CI gates on the two numbers whose
failure destroys trust irrecoverably: duplicate precision and citation grounding. A
maintainer who catches one fabricated citation stops reading the reports.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import comb
from typing import Any

Key = str


# --------------------------------------------------------------------------- routing


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def macro_f1(gold: dict[Key, str], predicted: dict[Key, str]) -> tuple[float, dict[str, float]]:
    """Macro-F1 over the classes present in gold.

    Macro, not micro: a repo has two or three components carrying most of the traffic,
    and micro-averaging lets an agent that always answers "core" look competent.
    """
    classes = sorted(set(gold.values()))
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()

    for key, truth in gold.items():
        guess = predicted.get(key)
        if guess == truth:
            tp[truth] += 1
        else:
            fn[truth] += 1
            if guess is not None:
                fp[guess] += 1

    per_class = {c: _prf(tp[c], fp[c], fn[c])[2] for c in classes}
    score = sum(per_class.values()) / len(per_class) if per_class else 0.0
    return score, per_class


def top_k_accuracy(gold: dict[Key, str], ranked: dict[Key, list[str]], k: int) -> float:
    if not gold:
        return 0.0
    hits = sum(1 for key, truth in gold.items() if truth in (ranked.get(key) or [])[:k])
    return hits / len(gold)


def routing_metrics(
    gold: dict[Key, str], ranked: dict[Key, list[str]]
) -> dict[str, Any]:
    top1 = {key: (options[0] if options else None) for key, options in ranked.items()}
    score, per_class = macro_f1(gold, {k: v for k, v in top1.items() if v is not None})
    return {
        "n": len(gold),
        "macro_f1": round(score, 4),
        "top1": round(top_k_accuracy(gold, ranked, 1), 4),
        "top3": round(top_k_accuracy(gold, ranked, 3), 4),
        "per_class_f1": {c: round(v, 4) for c, v in sorted(per_class.items())},
    }


# ---------------------------------------------------------------------- localization


def recall_at_k(gold_files: list[str], ranked_files: list[str], k: int) -> float:
    """Share of the fix PR's files that appear in the top k.

    Per-issue recall, then averaged, so a single sprawling refactor cannot dominate.
    """
    if not gold_files:
        return 0.0
    top = set(ranked_files[:k])
    return len(top & set(gold_files)) / len(gold_files)


def reciprocal_rank(gold_files: list[str], ranked_files: list[str]) -> float:
    gold = set(gold_files)
    for position, path in enumerate(ranked_files, start=1):
        if path in gold:
            return 1 / position
    return 0.0


def localization_metrics(
    gold: dict[Key, list[str]],
    ranked: dict[Key, list[str]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    scored = [(files, ranked.get(key, [])) for key, files in gold.items() if files]
    if not scored:
        return {"n": 0, "mrr": 0.0, **{f"recall_at_{k}": 0.0 for k in ks}}
    return {
        "n": len(scored),
        "mrr": round(sum(reciprocal_rank(g, r) for g, r in scored) / len(scored), 4),
        **{
            f"recall_at_{k}": round(
                sum(recall_at_k(g, r, k) for g, r in scored) / len(scored), 4
            )
            for k in ks
        },
    }


# ------------------------------------------------------------------------ duplicates


def dedup_metrics(
    gold: dict[tuple[int, int], bool],
    scores: dict[tuple[int, int], float],
    *,
    threshold: float,
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for pair, truth in gold.items():
        linked = scores.get(pair, scores.get((pair[1], pair[0]), 0.0)) >= threshold
        if truth and linked:
            tp += 1
        elif truth and not linked:
            fn += 1
        elif not truth and linked:
            fp += 1
        else:
            tn += 1
    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "n": len(gold),
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def threshold_for_precision(
    gold: dict[tuple[int, int], bool],
    scores: dict[tuple[int, int], float],
    *,
    target_precision: float = 0.95,
    prefer: str = "margin",
) -> tuple[float, dict[str, Any]]:
    """A threshold that clears the precision gate, and its metrics at that point.

    The gate is fixed by what a false merge costs a maintainer; recall is whatever is
    left over. How the threshold is picked among the ones that qualify matters more
    than it looks on a small split:

    `recall` takes the lowest qualifying threshold, maximizing recall. It sits right on
    top of the highest-scoring negative, so a single new negative just above it flips
    the gate -- the most fragile choice available, and the one that does not transfer.

    `margin` (the default) takes the midpoint between the highest-scoring negative that
    must stay out and the lowest-scoring positive that should come in. It gives up
    recall for a threshold that survives contact with pairs the fit never saw.
    """
    candidates = sorted({round(s, 4) for s in scores.values()} | {0.0, 1.0})
    qualifying = [
        (t, dedup_metrics(gold, scores, threshold=t))
        for t in candidates
        if dedup_metrics(gold, scores, threshold=t)["precision"] >= target_precision
    ]
    if not qualifying:
        return 1.0, dedup_metrics(gold, scores, threshold=1.0)

    if prefer == "recall":
        return max(qualifying, key=lambda pair: pair[1]["recall"])

    floor = max(qualifying, key=lambda pair: pair[1]["recall"])[0]
    negatives_below = [
        s for pair, s in scores.items() if not gold.get(pair, False) and s < floor
    ]
    positives_above = [
        s for pair, s in scores.items() if gold.get(pair, False) and s >= floor
    ]
    if negatives_below and positives_above:
        midpoint = round((max(negatives_below) + min(positives_above)) / 2, 4)
        result = dedup_metrics(gold, scores, threshold=midpoint)
        if result["precision"] >= target_precision:
            return midpoint, result
    return floor, dedup_metrics(gold, scores, threshold=floor)


def adjusted_rand_index(gold: dict[Key, Any], predicted: dict[Key, Any]) -> float:
    """Cluster agreement, corrected for chance.

    Plain purity rewards a model that puts every issue in its own cluster; ARI does not.
    """
    keys = [k for k in gold if k in predicted]
    if len(keys) < 2:
        return 0.0

    table: dict[tuple[Any, Any], int] = defaultdict(int)
    rows: Counter[Any] = Counter()
    cols: Counter[Any] = Counter()
    for key in keys:
        table[(gold[key], predicted[key])] += 1
        rows[gold[key]] += 1
        cols[predicted[key]] += 1

    total = len(keys)
    index = sum(comb(n, 2) for n in table.values())
    expected_rows = sum(comb(n, 2) for n in rows.values())
    expected_cols = sum(comb(n, 2) for n in cols.values())
    expected = expected_rows * expected_cols / comb(total, 2)
    maximum = (expected_rows + expected_cols) / 2
    if maximum == expected:
        return 0.0
    return round((index - expected) / (maximum - expected), 4)


# ------------------------------------------------------------------------- grounding


def grounding_rate(verified: list[bool]) -> dict[str, Any]:
    """Share of citations whose quoted excerpt re-reads clean at the pinned commit."""
    if not verified:
        return {"n": 0, "rate": 1.0, "failures": 0}
    failures = verified.count(False)
    return {
        "n": len(verified),
        "rate": round((len(verified) - failures) / len(verified), 4),
        "failures": failures,
    }


# ----------------------------------------------------------------------------- gates


@dataclass(frozen=True)
class Gate:
    metric: str
    target: float
    kind: str  # hard_block | regression | report_only
    tolerance: float = 0.0  # allowed drop vs. baseline, for regression gates
    higher_is_better: bool = True


GATES: tuple[Gate, ...] = (
    Gate("routing.macro_f1", 0.78, "regression", tolerance=0.02),
    Gate("routing.top3", 0.93, "regression", tolerance=0.02),
    Gate("localization.recall_at_5", 0.65, "regression", tolerance=0.03),
    Gate("localization.mrr", 0.48, "report_only"),
    Gate("dedup.precision", 0.95, "hard_block"),
    Gate("dedup.recall", 0.60, "report_only"),
    Gate("dedup.ari", 0.55, "report_only"),
    Gate("grounding.rate", 1.0, "hard_block"),
    Gate("cost.p95_tool_calls", 40, "regression", tolerance=8, higher_is_better=False),
    Gate("cost.p95_tokens", 120_000, "regression", tolerance=24_000, higher_is_better=False),
    Gate("cost.p95_seconds", 90, "regression", tolerance=18, higher_is_better=False),
)


@dataclass
class GateResult:
    gate: Gate
    value: float | None
    baseline: float | None
    status: str  # pass | fail | missing | noted
    detail: str = ""


@dataclass
class Scorecard:
    metrics: dict[str, Any] = field(default_factory=dict)
    results: list[GateResult] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(r.status == "fail" for r in self.results)


def _lookup(metrics: dict[str, Any], dotted: str) -> float | None:
    node: Any = metrics
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, int | float) else None


def evaluate_gates(
    metrics: dict[str, Any], baseline: dict[str, Any] | None = None
) -> Scorecard:
    """Apply the release gates from the design's evaluation table.

    Hard blocks compare against an absolute target; regression gates compare against the
    last accepted baseline, because an agent that quietly gives back three points a
    release is the failure mode a fixed threshold never catches.
    """
    card = Scorecard(metrics=metrics)
    for gate in GATES:
        value = _lookup(metrics, gate.metric)
        prior = _lookup(baseline or {}, gate.metric)

        if value is None:
            card.results.append(GateResult(gate, None, prior, "missing", "not reported"))
            continue

        if gate.kind == "report_only":
            card.results.append(
                GateResult(gate, value, prior, "noted", f"target {gate.target:g}")
            )
            continue

        if gate.kind == "hard_block":
            ok = value >= gate.target if gate.higher_is_better else value <= gate.target
            card.results.append(
                GateResult(
                    gate,
                    value,
                    prior,
                    "pass" if ok else "fail",
                    f"hard block at {gate.target:g}",
                )
            )
            continue

        if prior is None:
            ok = value >= gate.target if gate.higher_is_better else value <= gate.target
            detail = f"no baseline; compared to target {gate.target:g}"
        elif gate.higher_is_better:
            ok = value >= prior - gate.tolerance
            detail = f"baseline {prior:g}, tolerance {gate.tolerance:g}"
        else:
            ok = value <= prior + gate.tolerance
            detail = f"baseline {prior:g}, tolerance +{gate.tolerance:g}"
        card.results.append(GateResult(gate, value, prior, "pass" if ok else "fail", detail))
    return card


def render(card: Scorecard) -> str:
    symbols = {"pass": "PASS", "fail": "FAIL", "missing": "----", "noted": "note"}
    width = max(len(r.gate.metric) for r in card.results) if card.results else 10
    lines = [f"{'metric'.ljust(width)}  value      status  detail"]
    for result in card.results:
        value = f"{'-':<9}" if result.value is None else f"{result.value:<9.4g}"
        lines.append(
            f"{result.gate.metric.ljust(width)}  {value}  "
            f"{symbols[result.status]:<6}  {result.detail}"
        )
    lines.append("")
    lines.append("BLOCKED" if card.blocked else "all gates satisfied")
    return "\n".join(lines)
