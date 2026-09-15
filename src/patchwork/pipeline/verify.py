"""S5 -- verify.

Every citation is re-read from the snapshot and its excerpt confirmed present. This is
the one stage that is mechanical on purpose: it is the difference between a report that
looks grounded and one that is, and it runs identically whether a model or a rule wrote
the claims.
"""

from __future__ import annotations

import re

from patchwork.pipeline.contract import Claim, Evidence, TriageReport, Verification
from patchwork.tools import ToolContext, registry

WHITESPACE = re.compile(r"\s+")
# A model may quote a span with different indentation or wrapping; that is a formatting
# difference, not a fabrication. Anything beyond whitespace is treated as a miss.
MIN_EXCERPT_CHARS = 12


def _normalize(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def excerpt_is_present(excerpt: str, source: str) -> bool:
    needle = _normalize(excerpt)
    if len(needle) < MIN_EXCERPT_CHARS:
        # Too short to be evidence of anything -- "return" appears everywhere.
        return False
    return needle in _normalize(source)


def verify_evidence(ctx: ToolContext, evidence: Evidence) -> bool:
    result = registry.call(
        "read_file",
        {
            "path": evidence.path,
            "start_line": evidence.start_line,
            "end_line": evidence.end_line,
        },
        ctx,
    )
    if not result.ok or not result.output:
        return False
    if not result.output.get("content_matches_index", False):
        # The checkout drifted from the pinned commit, so nothing read from this file
        # can be trusted as evidence for that commit.
        return False
    return excerpt_is_present(evidence.excerpt, result.output["text"])


def verify(ctx: ToolContext, report: TriageReport) -> TriageReport:
    """Drop citations that do not re-read clean, and lower confidence accordingly.

    A claim whose every citation fails is removed outright: the schema forbids a claim
    with no evidence, and keeping it with a note would be exactly the ungrounded
    assertion the contract exists to prevent.
    """
    verification = Verification()
    surviving: list[Claim] = []

    for claim in report.claims:
        kept: list[Evidence] = []
        for evidence in claim.evidence:
            verification.checked += 1
            if verify_evidence(ctx, evidence):
                kept.append(evidence)
            else:
                verification.failed += 1
                verification.dropped.append(evidence.citation(report.snapshot_sha))
        if kept:
            surviving.append(Claim(text=claim.text, evidence=kept))

    report.claims = surviving
    report.verification = verification

    base = 0.75 if surviving else 0.15
    if report.facts.frames:
        base += 0.1
    if report.facts.repro_steps:
        base += 0.05
    if verification.failed:
        # A report that cited something it could not substantiate is worth less than one
        # that cited nothing, so the penalty is deliberately steep.
        base *= verification.grounding_rate * 0.5
    report.confidence = round(max(0.0, min(1.0, base)), 3)
    return report
