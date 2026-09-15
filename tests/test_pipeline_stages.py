"""S1, S2, the contract and the renderer -- no database needed."""

import pytest
from pydantic import ValidationError

from patchwork.pipeline.contract import Claim, Evidence, IssueFacts, TriageReport, Verification
from patchwork.pipeline.duplicates import block_candidates, frame_fingerprint
from patchwork.pipeline.facts import normalize
from patchwork.pipeline.render import neutralize, render_comment

RICH = """### Description
Pydantic 2.11.4 on macOS 15.3, Python 3.12.1.

Steps to reproduce:
1. Define a model with a Decimal field
2. Call model_json_schema()

```python
from pydantic import BaseModel
```

```
Traceback (most recent call last):
  File "pydantic/json_schema.py", line 412, in generate
ValueError: lookahead regex unsupported
```
"""


# -- S1 ------------------------------------------------------------------------------


def test_normalize_pulls_the_report_apart_into_fields():
    facts = normalize("Decimal schema pattern rejected", RICH)
    assert "2.11.4" in facts.versions
    assert facts.platforms == ["macos"]
    assert "python 3.12.1" in facts.runtimes
    assert facts.frames[0].path == "pydantic/json_schema.py"
    assert facts.frames[0].function == "generate"
    assert facts.error_messages == ["ValueError: lookahead regex unsupported"]
    assert facts.repro_steps == [
        "Define a model with a Decimal field",
        "Call model_json_schema()",
    ]
    assert facts.missing == []


def test_missing_is_as_load_bearing_as_the_rest():
    """It is what turns "cannot triage this" into a specific request to the reporter."""
    facts = normalize("it crashes", "please fix")
    assert set(facts.missing) == {
        "version",
        "platform or runtime",
        "traceback or error message",
        "steps to reproduce",
        "a code sample",
    }


def test_template_checkboxes_are_not_reproduction_steps():
    body = "### Initial Checks\n- [x] I confirm this is a bug\n- [x] I have searched\n"
    assert normalize("t", body).repro_steps == []


def test_a_version_inside_a_code_block_is_not_the_reporters_version():
    # It is usually their test data, not what they are running.
    body = "Something broke.\n\n```\nassert result == 1.5\n```\n"
    assert normalize("t", body).versions == []


# -- S2 ------------------------------------------------------------------------------


def _facts(*frames):
    return IssueFacts(frames=[{"path": p, "function": f} for p, f in frames])


def test_a_shared_stack_frame_outranks_text_similarity():
    corpus = [
        (10, "totally different words here entirely", "unrelated prose", _facts(("a.py", "boom"))),
        (11, "upload retry timeout hang wifi slow", "upload retry timeout", _facts()),
    ]
    candidates = block_candidates(
        facts=_facts(("a.py", "boom")),
        title="upload retry timeout hang wifi slow",
        body="upload retry timeout",
        corpus=corpus,
    )
    assert candidates[0].number == 10
    assert candidates[0].signal == "trace fingerprint"


def test_text_overlap_still_surfaces_candidates_without_a_traceback():
    corpus = [(11, "upload retry timeout hang", "the upload retries forever", _facts())]
    candidates = block_candidates(
        facts=_facts(), title="upload retry timeout hangs", body="upload retries forever",
        corpus=corpus,
    )
    assert [c.number for c in candidates] == [11]
    assert candidates[0].signal == "text overlap"


def test_an_empty_corpus_is_not_an_error():
    assert block_candidates(facts=_facts(), title="t", body="b", corpus=[]) == []


def test_fingerprints_ignore_line_numbers_by_construction():
    a = frame_fingerprint(_facts(("pydantic/main.py", "validate")))
    b = frame_fingerprint(_facts(("pydantic/main.py", "validate")))
    assert a == b and a


# -- the contract --------------------------------------------------------------------


def test_a_claim_without_evidence_cannot_be_constructed():
    """The whole contract: no way to assert something about code without citing it."""
    with pytest.raises(ValidationError):
        Claim(text="the retry loop swallows cancellation", evidence=[])


def test_evidence_requires_a_span_and_a_quote():
    with pytest.raises(ValidationError):
        Evidence(path="a.py", start_line=0, end_line=5, excerpt="x", why="y")
    with pytest.raises(ValidationError):
        Evidence(path="a.py", start_line=1, end_line=5, excerpt="", why="y")


def test_grounding_rate_of_an_uncited_report_is_one_not_zero():
    # Nothing was claimed, so nothing was fabricated.
    assert Verification().grounding_rate == 1.0
    assert Verification(checked=4, failed=1).grounding_rate == 0.75


# -- rendering -----------------------------------------------------------------------


def _report(**over):
    base = dict(
        issue=482,
        repo="acme/widgets",
        snapshot_sha="a3f19c7b2d4e5f60",
        summary="Retrieval places this near src/upload/retry.py.",
        facts=normalize("t", RICH),
        claims=[
            Claim(
                text="retry.py caps the ladder",
                evidence=[
                    Evidence(path="src/upload/retry.py", start_line=10, end_line=14,
                             excerpt="def backoff(self, attempt):", why="matched on symbol")
                ],
            )
        ],
    )
    base.update(over)
    return TriageReport(**base)


def test_the_comment_links_to_the_pinned_commit_not_a_branch():
    out = render_comment(_report(), repo_url="https://github.com/acme/widgets")
    assert "/blob/a3f19c7b2d4e5f60/src/upload/retry.py#L10-L14" in out
    assert "/blob/main/" not in out


def test_mentions_carried_in_from_quoted_material_are_defused():
    """Otherwise the agent is a mass-ping primitive: quote @everyone, post it back."""
    out = render_comment(_report(summary="Reported by @everyone and @octocat"))
    assert "@everyone" not in out
    assert "@​everyone" in out


def test_html_in_the_report_is_escaped():
    out = render_comment(_report(summary="<script>alert(1)</script>"))
    assert "<script>" not in out


def test_the_footer_admits_dropped_citations():
    out = render_comment(
        _report(verification=Verification(checked=3, failed=1, dropped=["a.py@abc:L1-2"]))
    )
    assert "1 dropped as unverifiable" in out


def test_a_report_with_no_surviving_claims_says_so_plainly():
    out = render_comment(_report(claims=[]))
    assert "No span in the repository could be tied to this report" in out


def test_a_duplicate_is_proposed_and_never_closed():
    out = render_comment(
        _report(duplicate={"canonical_issue": 310, "probability": 0.93, "top_signal": "trace"})
    )
    assert "duplicate of #310" in out
    assert "Not closing" in out


def test_neutralize_leaves_ordinary_text_alone():
    assert neutralize("the retry ladder in src/upload/retry.py") == (
        "the retry ladder in src/upload/retry.py"
    )
