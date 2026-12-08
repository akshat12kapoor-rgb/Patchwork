"""patchwork-eval -- build, freeze and score the evaluation corpus.

    patchwork-eval mine   --repo psf/requests --out corpora/v1
    patchwork-eval build  --corpus corpora/v1 --target 300
    patchwork-eval freeze --corpus corpora/v1 --name m1-v1
    patchwork-eval score  --corpus corpora/v1 --predictions runs/latest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from patchwork.eval import metrics
from patchwork.eval.corpus import (
    DupPair,
    cluster_map,
    freeze,
    load_issues,
    load_pairs,
    verify,
    write_jsonl,
)
from patchwork.eval.github import GitHub, HttpTransport, RateLimited
from patchwork.eval.mine import (
    co_fixed_pairs,
    mine_duplicates,
    mine_fix_links,
    mine_issues,
    positive_pairs,
)
from patchwork.eval.negatives import build_hard_negatives
from patchwork.eval.sample import assign_splits, describe, stratified_sample

MINED = "mined.jsonl"
ISSUES = "issues.jsonl"
PAIRS = "pairs.jsonl"
SOURCES = "sources.json"


def cmd_mine(args: argparse.Namespace) -> int:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print(
            "warning: no GITHUB_TOKEN; unauthenticated mining is capped at 60 requests "
            "an hour and will not reach a useful corpus size.",
            file=sys.stderr,
        )

    label_map = json.loads(Path(args.label_map).read_text()) if args.label_map else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    transport = HttpTransport(token)
    github = GitHub(transport)
    mined = []
    sources: dict[str, str] = {}

    try:
        for repo in args.repo:
            branch, sha = github.default_branch_sha(repo)
            sources[repo] = sha
            print(f"{repo}: pinned to {branch}@{sha[:12]}", file=sys.stderr)

            links = mine_fix_links(github, repo, pull_limit=args.pull_limit)
            print(f"{repo}: {len(links)} issues have a fixing PR", file=sys.stderr)

            issues = list(
                mine_issues(
                    github,
                    repo,
                    fix_links=links,
                    label_map=label_map.get(repo, {}),
                    issue_limit=args.issue_limit,
                    with_timeline=not args.no_timeline,
                )
            )
            print(f"{repo}: {len(issues)} closed issues mined", file=sys.stderr)
            mined.extend(issues)

            if args.duplicates:
                known = {i.number for i in issues}
                extra = [
                    i
                    for i in mine_duplicates(
                        github, repo, fix_links=links, label_map=label_map.get(repo, {})
                    )
                    if i.number not in known
                ]
                print(
                    f"{repo}: {len(extra)} further issues from the duplicate search",
                    file=sys.stderr,
                )
                mined.extend(extra)
    except RateLimited as exc:
        print(f"stopped early: {exc}", file=sys.stderr)
        if not mined:
            return 2
    finally:
        transport.close()

    written = write_jsonl(out / MINED, mined)
    (out / SOURCES).write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")
    print(f"wrote {written} issues to {out / MINED} ({transport.requests} API requests)")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    mined = load_issues(corpus / MINED)
    if not mined:
        print(f"no records in {corpus / MINED}; run `mine` first", file=sys.stderr)
        return 2

    chosen = stratified_sample(
        mined, target=args.target, require_fix_files=not args.allow_unfixed
    )

    positives = positive_pairs(mined)
    # Any two issues closed by the same PR are at least doubtful, whatever its size.
    # Only the tightly-scoped ones become positives; the rest are merely barred from
    # being labelled negative.
    shared_pr = co_fixed_pairs(mined, max_files=10**9)
    if args.co_fixed:
        seen = {(p.repo, p.a, p.b) for p in positives}
        positives += [p for p in co_fixed_pairs(mined) if (p.repo, p.a, p.b) not in seen]

    chosen_numbers = {(i.repo, i.number) for i in chosen}
    kept_positives = [
        p for p in positives if (p.repo, p.a) in chosen_numbers and (p.repo, p.b) in chosen_numbers
    ]
    # Splits are assigned after the positives are known, so whole duplicate clusters
    # move together and no labelled pair straddles the boundary.
    assign_splits(chosen, dev_share=args.dev_share, pairs=kept_positives)

    negatives = build_hard_negatives(
        chosen, kept_positives + shared_pr, per_component=args.negatives
    )
    pairs: list[DupPair] = kept_positives + negatives

    write_jsonl(corpus / ISSUES, chosen)
    write_jsonl(corpus / PAIRS, pairs)

    summary = describe(chosen)
    print(json.dumps(summary, indent=2))
    print(
        f"\n{len(chosen)} issues, {len(kept_positives)} duplicate pairs, "
        f"{len(negatives)} hard negatives"
    )
    if not kept_positives:
        print(
            "note: no duplicate pairs survived sampling -- the dedup gate cannot be "
            "measured on this corpus yet.",
            file=sys.stderr,
        )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    sources_path = corpus / SOURCES
    repos = json.loads(sources_path.read_text()) if sources_path.exists() else {}
    manifest = freeze(corpus, name=args.name, repos=repos, notes=args.notes)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    problems = verify(Path(args.corpus))
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print("corpus matches its manifest" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


def cmd_score(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    issues = load_issues(corpus / ISSUES)
    pairs = load_pairs(corpus / PAIRS)
    predictions = json.loads(Path(args.predictions).read_text())
    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None

    only = {i.key for i in issues if args.split in (None, "all", i.split)}
    gold_component = {i.key: i.component for i in issues if i.component and i.key in only}
    gold_files = {i.key: i.fix_files for i in issues if i.fix_files and i.key in only}
    gold_pairs = {(p.a, p.b): p.label for p in pairs}

    raw_scores = predictions.get("dedup_scores", {})
    scores = {
        (int(k.split("|")[0]), int(k.split("|")[1])): float(v) for k, v in raw_scores.items()
    }

    report: dict = {
        "corpus": {"issues": len(issues), "pairs": len(pairs), "split": args.split or "all"},
        "cost": predictions.get("cost", {}),
    }

    # A dimension the run made no predictions for is left out entirely, so the gates
    # report it as missing. Scoring an unattempted dimension yields a precision of 0.0
    # and a hard-block FAIL -- a fabricated number dressed as a measurement, and one
    # that makes a retrieval-only milestone look like a broken agent.
    if "routing" in predictions:
        report["routing"] = metrics.routing_metrics(gold_component, predictions["routing"])
    if "localization" in predictions:
        report["localization"] = metrics.localization_metrics(
            gold_files, predictions["localization"]
        )
    if "dedup_scores" in predictions or "clusters" in predictions:
        dedup = metrics.dedup_metrics(gold_pairs, scores, threshold=args.threshold)
        dedup["ari"] = metrics.adjusted_rand_index(
            cluster_map(pairs), predictions.get("clusters", {})
        )
        report["dedup"] = dedup
    if "grounding" in predictions:
        report["grounding"] = metrics.grounding_rate(predictions["grounding"])

    card = metrics.evaluate_gates(report, baseline)
    if args.json:
        print(json.dumps({"metrics": report, "blocked": card.blocked}, indent=2))
    else:
        print(json.dumps(report, indent=2))
        print()
        print(metrics.render(card))
    return 1 if card.blocked else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="patchwork-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    mine = sub.add_parser("mine", help="pull gold labels out of GitHub")
    mine.add_argument("--repo", action="append", required=True, metavar="OWNER/NAME")
    mine.add_argument("--out", required=True)
    mine.add_argument("--pull-limit", type=int, default=None)
    mine.add_argument("--issue-limit", type=int, default=None)
    mine.add_argument("--label-map", default=None, help="JSON: {repo: {label: component}}")
    mine.add_argument(
        "--duplicates",
        action="store_true",
        help="also search for issues maintainers marked as duplicates, and their canonicals",
    )
    mine.add_argument(
        "--no-timeline",
        action="store_true",
        help="skip duplicate mining (one fewer request per issue)",
    )
    mine.set_defaults(func=cmd_mine)

    build = sub.add_parser("build", help="sample a corpus out of a mine")
    build.add_argument("--corpus", required=True)
    build.add_argument("--target", type=int, default=300)
    build.add_argument("--dev-share", type=float, default=0.3)
    build.add_argument("--negatives", type=int, default=12, help="hard negatives per component")
    build.add_argument("--allow-unfixed", action="store_true")
    build.add_argument(
        "--co-fixed",
        action="store_true",
        help="also treat issues closed by the same small PR as duplicates",
    )
    build.set_defaults(func=cmd_build)

    frz = sub.add_parser("freeze", help="checksum the corpus and pin its commits")
    frz.add_argument("--corpus", required=True)
    frz.add_argument("--name", required=True)
    frz.add_argument("--notes", default="")
    frz.set_defaults(func=cmd_freeze)

    vfy = sub.add_parser("verify", help="check a corpus against its manifest")
    vfy.add_argument("--corpus", required=True)
    vfy.set_defaults(func=cmd_verify)

    score = sub.add_parser("score", help="score predictions and apply the release gates")
    score.add_argument("--corpus", required=True)
    score.add_argument("--predictions", required=True)
    score.add_argument("--baseline", default=None)
    score.add_argument("--split", default="test", choices=["dev", "test", "all"])
    score.add_argument("--threshold", type=float, default=0.90)
    score.add_argument("--json", action="store_true")
    score.set_defaults(func=cmd_score)

    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(run())
