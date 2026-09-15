#!/usr/bin/env python
"""Run the full triage pipeline over a corpus and emit predictions for `patchwork-eval`.

    python scripts/triage_eval.py --snapshot 3 --corpus corpora/pydantic-sample \
        --root /tmp/pw-repos/pydantic --out runs/m3.json

Routing is fitted on the corpus's dev split and reported on test. Localization comes
from the spans the pipeline actually cited, not from raw retrieval -- M3's question is
what the report claims, not what the index returned.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from patchwork.db import session_scope
from patchwork.eval.corpus import load_issues
from patchwork.pipeline.facts import normalize
from patchwork.pipeline.routing import ComponentRouter
from patchwork.pipeline.run import TriageInput, run_triage
from patchwork.pipeline.synthesize import DeterministicSynthesizer, ModelSynthesizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--root", required=True, help="checkout of the pinned commit")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    parser.add_argument(
        "--loo",
        action="store_true",
        help="fit the router leave-one-out instead of on the dev split "
        "(for corpora too small to split; no issue informs its own prediction)",
    )
    parser.add_argument("--model", action="store_true", help="use Claude instead of the rules")
    args = parser.parse_args()

    corpus = Path(args.corpus)
    issues = load_issues(corpus / "issues.jsonl")
    if args.repo:
        issues = [i for i in issues if i.repo == args.repo]

    labelled = [(i.number, i.component, i.fix_files) for i in issues if i.component]
    dev_router = ComponentRouter.fit(
        [(c, f) for n, c, f in labelled if next(i for i in issues if i.number == n).split == "dev"]
    )

    def router_for(number: int) -> ComponentRouter:
        if not args.loo:
            return dev_router
        # Leave-one-out: the only honest way to use a corpus too small to split. The
        # issue being predicted never contributes to the model that predicts it.
        return ComponentRouter.fit([(c, f) for n, c, f in labelled if n != number])

    scored = [i for i in issues if args.split == "all" or i.split == args.split]

    if args.model and not ModelSynthesizer.available():
        print("no ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN; refusing to pretend")
        return 2
    synthesizer = ModelSynthesizer() if args.model else DeterministicSynthesizer()

    # Prior issues for S2 blocking: everything else in the corpus.
    facts_by_number = {i.number: normalize(i.title, i.body) for i in issues}

    routing: dict[str, list[str]] = {}
    localization: dict[str, list[str]] = {}
    grounding: list[bool] = []
    tool_calls: list[int] = []
    tokens: list[int] = []
    seconds: list[float] = []

    with session_scope() as session:
        for issue in scored:
            others = [
                (o.number, o.title, o.body, facts_by_number[o.number])
                for o in issues
                if o.number != issue.number and o.repo == issue.repo
            ]
            started = time.perf_counter()
            outcome = run_triage(
                session,
                TriageInput(
                    repo=issue.repo,
                    issue_number=issue.number,
                    title=issue.title,
                    body=issue.body,
                    snapshot_id=args.snapshot,
                    snapshot_sha=json.loads((corpus / "sources.json").read_text())[issue.repo],
                    root=Path(args.root),
                    corpus=others,
                ),
                synthesizer=synthesizer,
            )
            report = outcome.report
            cited = report.cited_paths
            localization[issue.key] = cited
            routing[issue.key] = router_for(issue.number).predict(cited)
            verification = report.verification
            grounding.extend(
                [True] * (verification.checked - verification.failed)
                + [False] * verification.failed
            )
            tool_calls.append(report.budget.tool_calls)
            tokens.append(report.budget.tokens)
            seconds.append(time.perf_counter() - started)

    def p95(values: list[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]

    predictions = {
        "routing": routing,
        "localization": localization,
        "grounding": grounding,
        "cost": {
            "p95_tool_calls": p95(tool_calls),
            "p95_tokens": p95(tokens),
            "p95_seconds": round(p95(seconds), 3),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(predictions, indent=2) + "\n")

    print(
        f"{len(scored)} issues triaged on the {args.split} split "
        f"({synthesizer.name}); router "
        + (
            f"fitted leave-one-out on {len(labelled)} labelled issues; "
            if args.loo
            else f"fitted on {dev_router.trained_on} dev examples; "
        )
        + 
        f"{len(grounding)} citations, {grounding.count(False)} unverifiable -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
