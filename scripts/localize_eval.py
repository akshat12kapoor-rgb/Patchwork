#!/usr/bin/env python
"""Run retrieval over a corpus and emit predictions for `patchwork-eval score`.

    python scripts/localize_eval.py --snapshot 2 --issues corpora/v1/issues.jsonl \
        --out runs/m2.json

M2 measures retrieval alone: no model, no agent loop, just the index answering with a
ranked list of files. The number that matters is localization.recall_at_5 against the
files the fixing PR touched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from patchwork.db import session_scope
from patchwork.eval.corpus import load_issues
from patchwork.index.embed import get_embedder
from patchwork.index.localize import localize_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=int, required=True)
    parser.add_argument("--issues", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--repo", default=None, help="only score issues from this repo")
    args = parser.parse_args()

    issues = [i for i in load_issues(Path(args.issues)) if i.fix_files]
    if args.repo:
        issues = [i for i in issues if i.repo == args.repo]

    embedder = get_embedder()
    localization: dict[str, list[str]] = {}
    latencies: list[float] = []

    with session_scope() as session:
        for issue in issues:
            started = time.perf_counter()
            localization[issue.key] = localize_paths(
                session,
                args.snapshot,
                title=issue.title,
                body=issue.body,
                embedder=embedder,
                limit=args.limit,
            )
            latencies.append(time.perf_counter() - started)

    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0.0
    predictions = {
        "localization": localization,
        # M2 is retrieval only: no model, so no routing, duplicates or citations yet.
        "cost": {"p95_seconds": round(p95, 3), "p95_tool_calls": 1, "p95_tokens": 0},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(predictions, indent=2) + "\n")
    print(f"{len(issues)} issues localized, p95 {p95:.3f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
