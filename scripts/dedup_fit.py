#!/usr/bin/env python
"""Fit the pairwise duplicate scorer, choose its operating point, and report on test.

    python scripts/dedup_fit.py --corpus corpora/v1 --out corpora/v1/dedup-model.json

The threshold is chosen on dev as the lowest one that still clears the precision gate,
and only then reported on test. Picking it on the pairs that certify it is exactly the
mistake the corpus's split exists to prevent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from patchwork.dedup.cluster import ClusterIndex, Member
from patchwork.dedup.features import FEATURE_NAMES, IssueView, extract
from patchwork.dedup.funnel import run_funnel
from patchwork.dedup.scorer import DuplicateScorer
from patchwork.eval import metrics
from patchwork.eval.corpus import cluster_map, load_issues, load_pairs
from patchwork.index.embed import get_embedder
from patchwork.pipeline.facts import normalize

TARGET_PRECISION = 0.95


def _predict_clusters(
    issues: list,
    views: dict[tuple[str, int], IssueView],
    scorer: DuplicateScorer,
    *,
    threshold: float,
) -> dict[str, str]:
    """Run the funnel over the test issues the way production would: one at a time.

    Issues arrive in creation order and each is scored only against what came before,
    so the clustering this produces is the one the incremental rule actually reaches --
    not a global re-clustering that a live system never gets to perform.
    """
    predicted: dict[str, str] = {}
    by_repo: dict[str, list] = {}
    for issue in issues:
        if issue.split == "test":
            by_repo.setdefault(issue.repo, []).append(issue)

    for repo, group in sorted(by_repo.items()):
        group.sort(key=lambda i: (i.created_at or "", i.number))
        index = ClusterIndex(repo=repo)
        seen: list[IssueView] = []
        for issue in group:
            view = views[(repo, issue.number)]
            if seen:
                result = run_funnel(
                    view, seen, scorer, clusters=index, link_threshold=threshold
                )
                if result.cluster_id is None:
                    index.join(Member(number=issue.number, created_at=issue.created_at), to=None)
            else:
                index.join(Member(number=issue.number, created_at=issue.created_at), to=None)
            seen.append(view)
        predicted.update(index.as_map())
    return predicted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", default=None, help="where to write the fitted model")
    parser.add_argument("--predictions", default=None, help="where to write eval predictions")
    parser.add_argument("--target-precision", type=float, default=TARGET_PRECISION)
    args = parser.parse_args()

    corpus = Path(args.corpus)
    issues = load_issues(corpus / "issues.jsonl")
    pairs = load_pairs(corpus / "pairs.jsonl")
    if not pairs:
        print("no labelled pairs in this corpus; nothing to fit")
        return 2

    embedder = get_embedder()
    views: dict[tuple[str, int], IssueView] = {}
    split_of: dict[tuple[str, int], str] = {}
    for issue in issues:
        views[(issue.repo, issue.number)] = IssueView.build(
            number=issue.number,
            title=issue.title,
            body=issue.body,
            facts=normalize(issue.title, issue.body),
            embedder=embedder,
        )
        split_of[(issue.repo, issue.number)] = issue.split

    rows: dict[str, list[list[float]]] = {"dev": [], "test": []}
    labels: dict[str, list[bool]] = {"dev": [], "test": []}
    keys: dict[str, list[tuple[int, int]]] = {"dev": [], "test": []}
    dropped = 0

    for pair in pairs:
        left = views.get((pair.repo, pair.a))
        right = views.get((pair.repo, pair.b))
        if left is None or right is None:
            dropped += 1
            continue
        split_a = split_of[(pair.repo, pair.a)]
        split_b = split_of[(pair.repo, pair.b)]
        if split_a != split_b:
            # A pair whose endpoints straddle the split belongs to neither: scoring it
            # on test after fitting on one of its own issues leaks the answer.
            dropped += 1
            continue
        features = extract(left, right)
        rows[split_a].append(features.vector())
        labels[split_a].append(pair.label)
        keys[split_a].append((pair.a, pair.b))

    print(
        f"pairs: {len(pairs)} labelled, {dropped} dropped (missing issue or cross-split); "
        f"dev {len(rows['dev'])} ({sum(labels['dev'])} positive), "
        f"test {len(rows['test'])} ({sum(labels['test'])} positive)"
    )
    if not rows["dev"] or not any(labels["dev"]) or all(labels["dev"]):
        print("dev split has no usable mix of positive and negative pairs; cannot fit")
        return 2

    scorer = DuplicateScorer.fit(rows["dev"], labels["dev"])
    if not scorer.fitted:
        print("fit produced no model")
        return 2

    print("\ncoefficients (standardized):")
    for name, weight in sorted(
        zip(FEATURE_NAMES, scorer.weights, strict=True), key=lambda kv: -abs(kv[1])
    ):
        print(f"  {name:<22} {weight:+.4f}")
    print(f"  {'(bias)':<22} {scorer.bias:+.4f}")

    dev_gold = {k: y for k, y in zip(keys["dev"], labels["dev"], strict=True)}
    dev_scores = {
        k: scorer.probability(row) for k, row in zip(keys["dev"], rows["dev"], strict=True)
    }
    threshold, dev_at = metrics.threshold_for_precision(
        dev_gold, dev_scores, target_precision=args.target_precision
    )
    print(
        f"\noperating point chosen on dev: threshold {threshold:.4f} -> "
        f"precision {dev_at['precision']:.3f}, recall {dev_at['recall']:.3f}"
    )

    report: dict = {"threshold": threshold, "dev": dev_at}
    if rows["test"]:
        test_gold = {k: y for k, y in zip(keys["test"], labels["test"], strict=True)}
        test_scores = {
            k: scorer.probability(row) for k, row in zip(keys["test"], rows["test"], strict=True)
        }
        test_at = metrics.dedup_metrics(test_gold, test_scores, threshold=threshold)
        predicted = _predict_clusters(issues, views, scorer, threshold=threshold)
        # Against the clusters the funnel actually produces. Comparing the gold
        # clustering to itself scores 1.000 and measures nothing.
        test_at["ari"] = metrics.adjusted_rand_index(cluster_map(pairs), predicted)
        report["test"] = test_at
        print(
            f"held-out test at that threshold: precision {test_at['precision']:.3f}, "
            f"recall {test_at['recall']:.3f}, counts {test_at['counts']}"
        )
        if args.predictions:
            out = Path(args.predictions)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "dedup_scores": {f"{a}|{b}": s for (a, b), s in test_scores.items()},
                        "clusters": predicted,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"predictions -> {out}")
    else:
        print("no usable test pairs; the operating point is unvalidated")

    if args.out:
        path = Path(args.out)
        scorer.save(path)
        path.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"model -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
