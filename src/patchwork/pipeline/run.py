"""The orchestrator: S1 -> S5, with every stage checkpointed.

Stage boundaries are checkpoints. Each writes a `steps` row with its inputs, outputs,
prompt hash, model, token counts and latency, and every repository read goes through
the tool registry so `tool_calls` records it. That is what makes a failed run resume
from the last good stage, and what will make cassette replay possible at M6.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from patchwork.dedup.cluster import ClusterIndex
from patchwork.dedup.features import IssueView
from patchwork.dedup.funnel import LINK_THRESHOLD, SUGGEST_THRESHOLD, run_funnel
from patchwork.dedup.scorer import DuplicateScorer
from patchwork.index.localize import extract_literals
from patchwork.index.query import path_hints, salient_text
from patchwork.index.search import Hit
from patchwork.models import Run, RunStatus
from patchwork.pipeline import facts as facts_module
from patchwork.pipeline.contract import (
    DuplicateVerdict,
    IssueFacts,
    Routing,
    RunBudget,
    TriageReport,
)
from patchwork.pipeline.duplicates import Candidate, block_candidates
from patchwork.pipeline.render import render_comment
from patchwork.pipeline.synthesize import Synthesizer, default_synthesizer
from patchwork.pipeline.verify import verify
from patchwork.runs.recorder import finish_run, propose_action, record_step, record_tool_call
from patchwork.tools import Budget, Policy, ToolContext

# The design caps localization at 24 calls. Reading the spans and then verifying them
# each cost one call per span, and S5 must never be the stage that runs out of budget --
# an unverified citation is dropped, so starving verification silently empties a report.
LOCALIZE_CALL_CAP = 24
EVIDENCE_SPANS = 5
VERIFY_RESERVE = EVIDENCE_SPANS
LOCALIZE_FLOOR = EVIDENCE_SPANS + VERIFY_RESERVE


@dataclass
class TriageInput:
    repo: str
    issue_number: int
    title: str
    body: str
    snapshot_id: int
    snapshot_sha: str
    root: Path | None = None
    # (number, title, body, facts) for prior issues in this repo, if a corpus is loaded.
    corpus: list[tuple[int, str, str, IssueFacts]] = field(default_factory=list)
    repo_url: str | None = None


@dataclass
class TriageOutcome:
    report: TriageReport
    comment: str
    run_id: int | None = None


def _call(ctx: ToolContext, session: Session, run: Run | None, name: str, args: dict, step):
    """One tool call, recorded. The run log is the only record a replay will have."""
    result = ctx.call(name, args)
    if run is not None:
        record_tool_call(
            session,
            run,
            name=name,
            args=args,
            result=result.output,
            error_class=(result.error or {}).get("error_class"),
            error_message=(result.error or {}).get("message"),
            duration_ms=result.duration_ms,
            step=step,
        )
    return result


def _hit_from(row: dict) -> Hit:
    return Hit(
        path=row["path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        symbol=row.get("symbol"),
        kind=row.get("kind", "chunk"),
        score=row.get("score", 0.0),
        sources=list(row.get("sources", [])),
        snippet=row.get("snippet", ""),
    )


def s3_localize(
    ctx: ToolContext, session: Session, run: Run | None, step, inp: TriageInput, facts: IssueFacts
) -> list[Hit]:
    """Seed from the most precise signal available, widen only if it comes up empty.

    A traceback names the file outright; an error string is an exact substring; a
    paraphrase is the last resort. Running them in that order costs nothing when the
    report is good and still works when it is not.
    """
    ranked: list[Hit] = []

    spent_before = ctx.budget.used
    for frame in facts.frames[:3]:
        if ctx.budget.stop_at(LOCALIZE_FLOOR):
            break
        if frame.function:
            result = _call(ctx, session, run, "get_symbol", {"name": frame.function}, step)
            if result.ok and result.output:
                for match in result.output["matches"][:2]:
                    ranked.append(
                        Hit(
                            path=match["path"],
                            start_line=match["start_line"],
                            end_line=match["end_line"],
                            symbol=match["qualified_name"],
                            kind=match["kind"],
                            score=1.0,
                            sources=["symbol"],
                        )
                    )

    for needle in extract_literals(inp.body)[:2]:
        over_cap = ctx.budget.used - spent_before >= LOCALIZE_CALL_CAP
        if over_cap or ctx.budget.stop_at(LOCALIZE_FLOOR):
            break
        result = _call(
            ctx, session, run, "search_code", {"query": needle, "mode": "literal", "limit": 3}, step
        )
        if result.ok and result.output:
            ranked.extend(_hit_from(row) for row in result.output["hits"])

    if not ctx.budget.stop_at(LOCALIZE_FLOOR):
        result = _call(
            ctx,
            session,
            run,
            "search_code",
            {"query": salient_text(inp.title, inp.body)[:4000], "mode": "hybrid", "limit": 8},
            step,
        )
        if result.ok and result.output:
            ranked.extend(_hit_from(row) for row in result.output["hits"])

    for hint in path_hints(inp.body)[:2]:
        if ctx.budget.stop_at(LOCALIZE_FLOOR):
            break
        result = _call(
            ctx, session, run, "search_code", {"query": hint, "mode": "lexical", "limit": 3}, step
        )
        if result.ok and result.output:
            ranked.extend(_hit_from(row) for row in result.output["hits"])

    seen: dict[tuple[str, int, int], Hit] = {}
    for hit in ranked:
        seen.setdefault((hit.path, hit.start_line, hit.end_line), hit)
    return list(seen.values())


def _read_spans(
    ctx: ToolContext, session: Session, run: Run | None, step, hits: list[Hit]
) -> list[tuple[Hit, str]]:
    """Read each candidate span so the evidence quotes the file, not the search snippet."""
    spans: list[tuple[Hit, str]] = []
    for hit in hits[:EVIDENCE_SPANS]:
        if ctx.budget.stop_at(VERIFY_RESERVE):
            break
        result = _call(
            ctx,
            session,
            run,
            "read_file",
            {"path": hit.path, "start_line": hit.start_line, "end_line": hit.end_line},
            step,
        )
        if result.ok and result.output:
            spans.append((hit, result.output["text"]))
    return spans


def run_triage(
    session: Session,
    inp: TriageInput,
    *,
    synthesizer: Synthesizer | None = None,
    policy: Policy | None = None,
    max_tool_calls: int = 40,
    run: Run | None = None,
    scorer: DuplicateScorer | None = None,
    clusters: ClusterIndex | None = None,
    tool_registry: Any | None = None,
) -> TriageOutcome:
    started = time.perf_counter()
    synthesizer = synthesizer or default_synthesizer()
    ctx = ToolContext(
        session=session,
        snapshot_id=inp.snapshot_id,
        root=inp.root,
        policy=policy or Policy(),
        budget=Budget(max_tool_calls=max_tool_calls),
        run_id=run.id if run else None,
        registry=tool_registry,
    )

    # S1 -- normalize (no tool calls; deterministic, so replay is free)
    stage_started = time.perf_counter()
    issue_facts = facts_module.normalize(inp.title, inp.body)
    if run:
        record_step(
            session,
            run,
            stage="S1_normalize",
            io={"facts": issue_facts.model_dump()},
            duration_ms=int((time.perf_counter() - stage_started) * 1000),
        )

    # S2 -- recall duplicates: blocking, then the fitted scorer when one is supplied
    stage_started = time.perf_counter()
    candidates: list[Candidate] = block_candidates(
        facts=issue_facts, title=inp.title, body=inp.body, corpus=inp.corpus
    )
    duplicate = None
    funnel = None

    if scorer is not None and scorer.fitted and inp.corpus:
        view = IssueView.build(
            number=inp.issue_number, title=inp.title, body=inp.body, facts=issue_facts
        )
        others = [
            IssueView.build(number=n, title=t, body=b, facts=f) for n, t, b, f in inp.corpus
        ]
        funnel = run_funnel(view, others, scorer, clusters=clusters)
        best = funnel.best
        if best is not None and best.probability >= SUGGEST_THRESHOLD:
            # Below the link threshold this still renders as "possible duplicate" for a
            # human; the comment template never closes anything either way.
            duplicate = DuplicateVerdict(
                canonical_issue=best.other,
                probability=best.probability,
                top_signal=best.top_signal,
                cluster=funnel.cluster_id,
            )
        candidates = [
            Candidate(number=s.other, title="", similarity=s.probability, shared_frames=0)
            for s in funnel.scored
        ]
    elif candidates and candidates[0].shared_frames:
        # No fitted model: only an exact frame overlap is strong enough to propose.
        duplicate = DuplicateVerdict(
            canonical_issue=candidates[0].number,
            probability=LINK_THRESHOLD,
            top_signal=candidates[0].signal,
        )

    if run:
        record_step(
            session,
            run,
            stage="S2_recall_duplicates",
            io={
                "candidates": [c.number for c in candidates[:10]],
                "corpus": len(inp.corpus),
                "scorer": scorer.to_dict()["trained_on"] if scorer and scorer.fitted else None,
                "verdict": duplicate.model_dump() if duplicate else None,
            },
            duration_ms=int((time.perf_counter() - stage_started) * 1000),
        )

    # S3 -- localize
    stage_started = time.perf_counter()
    step3 = (
        record_step(session, run, stage="S3_localize", io={"seeded": len(issue_facts.frames)})
        if run
        else None
    )
    hits = s3_localize(ctx, session, run, step3, inp, issue_facts)
    spans = _read_spans(ctx, session, run, step3, hits)
    if step3 is not None:
        step3.io = {"hits": len(hits), "spans_read": len(spans),
                    "paths": [h.path for h, _ in spans]}
        step3.duration_ms = int((time.perf_counter() - stage_started) * 1000)

    # S4 -- synthesize
    stage_started = time.perf_counter()
    synthesis = synthesizer.synthesize(
        title=inp.title, body=inp.body, facts=issue_facts, evidence=spans
    )
    draft = synthesis.draft
    if run:
        record_step(
            session,
            run,
            stage="S4_synthesize",
            io={"claims": len(draft.claims), "summary": draft.summary[:400]},
            model=synthesis.usage.model,
            tokens_in=synthesis.usage.tokens_in,
            tokens_out=synthesis.usage.tokens_out,
            duration_ms=int((time.perf_counter() - stage_started) * 1000),
        )

    report = TriageReport(
        issue=inp.issue_number,
        repo=inp.repo,
        snapshot_sha=inp.snapshot_sha,
        summary=draft.summary,
        facts=issue_facts,
        repro=draft.repro,
        missing_info=issue_facts.missing,
        claims=draft.claims,
        duplicate=duplicate,
        duplicate_candidates=[c.number for c in candidates[:5]],
        routing=Routing(
            component=draft.component,
            severity=draft.severity,
            rationale=draft.rationale,
        ),
        synthesizer=synthesizer.name,
    )

    # S5 -- verify and act
    stage_started = time.perf_counter()
    report = verify(ctx, report)
    report.budget = RunBudget(
        tool_calls=ctx.budget.used,
        tokens=synthesis.usage.tokens_in + synthesis.usage.tokens_out,
        seconds=round(time.perf_counter() - started, 3),
        # Either a stage stopped short of its reserve, or the budget ran dry outright.
        truncated=ctx.budget.starved or ctx.budget.remaining == 0,
    )
    comment = render_comment(report, repo_url=inp.repo_url)
    if run:
        record_step(
            session,
            run,
            stage="S5_verify",
            io={
                "checked": report.verification.checked,
                "failed": report.verification.failed,
                "dropped": report.verification.dropped,
                "confidence": report.confidence,
            },
            duration_ms=int((time.perf_counter() - stage_started) * 1000),
        )
        # Nothing reaches GitHub from inside the loop. The action is proposed; the gate
        # applies repo policy after the run completes and the report validates.
        propose_action(
            session,
            run,
            kind="post_comment",
            payload={"body": comment, "issue": inp.issue_number},
            issue_id=f"{inp.repo}#{inp.issue_number}",
            body=comment,
        )
        finish_run(
            session,
            run,
            status=RunStatus.incomplete if report.budget.truncated else RunStatus.completed,
            report=report.model_dump(),
        )

    return TriageOutcome(report=report, comment=comment, run_id=run.id if run else None)
