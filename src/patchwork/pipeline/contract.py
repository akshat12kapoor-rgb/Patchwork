"""The output contract.

The schema is the product. It is shaped so that the ungrounded version of the report
cannot be constructed: a Claim requires at least one Evidence, and an Evidence requires
a path, a line span and a quoted excerpt that stage S5 re-reads from the snapshot. An
uncited claim is unrepresentable rather than merely discouraged.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Repro = Literal["confirmed", "steps_given", "insufficient"]
Severity = Literal["critical", "high", "medium", "low", "unknown"]


class Frame(BaseModel):
    path: str
    function: str | None = None


class IssueFacts(BaseModel):
    """What the report actually says, pulled out of prose into fields.

    Mostly deterministic extraction. `missing` is as load-bearing as the rest: it is
    what turns "this issue cannot be triaged" into a specific request to the reporter.
    """

    versions: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    runtimes: list[str] = Field(default_factory=list)
    frames: list[Frame] = Field(default_factory=list)
    error_messages: list[str] = Field(default_factory=list)
    code_blocks: int = 0
    repro_steps: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """A span in the repository at the snapshot's commit, with the text it contains.

    `excerpt` is not decoration. S5 re-reads this span and confirms the text is really
    there; a citation that fails is dropped and the report's confidence falls with it.
    """

    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    excerpt: str = Field(min_length=1)
    why: str = Field(min_length=1, max_length=400)

    def citation(self, sha: str) -> str:
        return f"{self.path}@{sha[:12]}:L{self.start_line}-{self.end_line}"


class Claim(BaseModel):
    text: str = Field(min_length=1)
    # min_length=1 is the whole contract: there is no way to assert something about the
    # code without pointing at the code.
    evidence: list[Evidence] = Field(min_length=1)


class DuplicateVerdict(BaseModel):
    canonical_issue: int
    probability: float = Field(ge=0.0, le=1.0)
    top_signal: str
    cluster: str | None = None


class Routing(BaseModel):
    component: str | None = None
    labels: list[str] = Field(default_factory=list)
    severity: Severity = "unknown"
    suggested_reviewers: list[str] = Field(default_factory=list)
    # A routing decision a maintainer cannot audit is one they stop trusting after the
    # first miss, so the signal that decided it is part of the output.
    rationale: str = ""


class RunBudget(BaseModel):
    tool_calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    truncated: bool = False


class Verification(BaseModel):
    """The result of S5 re-reading every citation."""

    checked: int = 0
    failed: int = 0
    dropped: list[str] = Field(default_factory=list)

    @property
    def grounding_rate(self) -> float:
        return 1.0 if not self.checked else (self.checked - self.failed) / self.checked


class TriageReport(BaseModel):
    issue: int
    repo: str
    snapshot_sha: str
    summary: str = Field(min_length=1)
    facts: IssueFacts
    repro: Repro = "insufficient"
    missing_info: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    duplicate: DuplicateVerdict | None = None
    duplicate_candidates: list[int] = Field(default_factory=list)
    routing: Routing = Field(default_factory=Routing)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    budget: RunBudget = Field(default_factory=RunBudget)
    verification: Verification = Field(default_factory=Verification)
    synthesizer: str = "unknown"

    @property
    def cited_paths(self) -> list[str]:
        seen: dict[str, None] = {}
        for claim in self.claims:
            for evidence in claim.evidence:
                seen.setdefault(evidence.path, None)
        return list(seen)


class SynthesisDraft(BaseModel):
    """What a synthesizer is asked to produce -- the judgement, not the bookkeeping.

    Deliberately narrower than TriageReport: the pipeline owns the issue number, the
    snapshot, the budget and the verification result, and a model that could set those
    could claim a citation was verified when it was not.
    """

    summary: str = Field(min_length=1)
    repro: Repro = "insufficient"
    claims: list[Claim] = Field(default_factory=list)
    severity: Severity = "unknown"
    component: str | None = None
    rationale: str = ""
