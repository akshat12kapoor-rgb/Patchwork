"""Rendering the triage comment.

Built from the validated report, never from free-form model output. A write payload
assembled out of the reporter's text is how an issue body ends up instructing the agent
to post something on the reporter's behalf.
"""

from __future__ import annotations

import html
import re

from patchwork.pipeline.contract import TriageReport

MENTION = re.compile(r"(?<![\w/])@([A-Za-z0-9-]{1,39})")
MAX_EXCERPT_LINES = 12


def neutralize(text: str) -> str:
    """Strip markup and defuse @-mentions carried in from quoted material.

    Without this the agent is a mass-ping primitive: quote a comment that says
    "@everyone", post it back, and the whole repo gets notified.
    """
    return MENTION.sub(r"@​\1", html.escape(text or "", quote=False))


def _excerpt(text: str) -> str:
    lines = text.splitlines()
    if len(lines) > MAX_EXCERPT_LINES:
        lines = [*lines[:MAX_EXCERPT_LINES], f"... ({len(lines) - MAX_EXCERPT_LINES} more lines)"]
    return "\n".join(lines)


def render_comment(report: TriageReport, *, repo_url: str | None = None) -> str:
    sha = report.snapshot_sha
    short = sha[:12]

    def link(path: str, start: int, end: int) -> str:
        label = f"`{path}:L{start}-{end}`"
        if not repo_url:
            return label
        return f"[{label}]({repo_url}/blob/{sha}/{path}#L{start}-L{end})"

    out = ["## Patchwork triage", "", neutralize(report.summary), ""]

    if report.claims:
        out.append("### Evidence")
        out.append("")
        for claim in report.claims:
            out.append(f"**{neutralize(claim.text)}**")
            out.append("")
            for evidence in claim.evidence:
                out.append(
                    f"{link(evidence.path, evidence.start_line, evidence.end_line)}"
                    f" — {neutralize(evidence.why)}"
                )
                out.append("")
                out.append("```")
                out.append(_excerpt(evidence.excerpt))
                out.append("```")
                out.append("")
    else:
        out += ["_No span in the repository could be tied to this report._", ""]

    if report.duplicate:
        out += [
            "### Possible duplicate",
            "",
            f"Looks like a duplicate of #{report.duplicate.canonical_issue} "
            f"(p={report.duplicate.probability:.2f}, strongest signal: "
            f"{report.duplicate.top_signal}). Not closing — please confirm.",
            "",
        ]
    elif report.duplicate_candidates:
        listed = ", ".join(f"#{n}" for n in report.duplicate_candidates[:5])
        out += ["### Similar issues", "", f"May be related to {listed}.", ""]

    routing = report.routing
    out.append("### Routing")
    out.append("")
    out.append(f"- Component: `{routing.component or 'undetermined'}`")
    out.append(f"- Severity: {routing.severity}")
    if routing.suggested_reviewers:
        reviewers = ", ".join(f"`{r}`" for r in routing.suggested_reviewers)
        out.append(f"- Suggested reviewers: {reviewers}")
    if routing.rationale:
        out.append(f"- Why: {neutralize(routing.rationale)}")
    out.append("")

    if report.missing_info:
        out += [
            "### To move this forward",
            "",
            "This report is missing " + ", ".join(report.missing_info) + ".",
            "",
        ]

    verification = report.verification
    footer = (
        f"Resolved against `{short}` · {verification.checked} citation"
        f"{'' if verification.checked == 1 else 's'} verified"
    )
    if verification.failed:
        footer += f", {verification.failed} dropped as unverifiable"
    footer += f" · confidence {report.confidence:.2f} · {report.synthesizer}"
    if report.budget.truncated:
        footer += " · **partial: run hit its budget**"
    out += ["---", "", footer]
    return "\n".join(out)
