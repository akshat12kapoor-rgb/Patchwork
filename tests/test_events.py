from patchwork.ingest.events import plan_job

REPO = {"full_name": "acme/widgets", "default_branch": "main"}


def issue_payload(action="opened", number=482, **issue_extra):
    return {"action": action, "repository": REPO, "issue": {"number": number, **issue_extra}}


def test_opened_issue_becomes_a_triage_job():
    job = plan_job("issues", issue_payload(title="Uploads hang", body="TimeoutError"))
    assert job is not None
    assert job.kind == "triage_issue"
    assert job.payload == {
        "repo": "acme/widgets",
        "issue_number": 482,
        "title": "Uploads hang",
        "body": "TimeoutError",
        "trigger": "opened",
    }


def test_issue_without_a_description_has_an_empty_body():
    job = plan_job("issues", issue_payload(title="Uploads hang", body=None))
    assert job.payload["body"] == ""


def test_edits_share_the_dedupe_key_with_the_original():
    opened = plan_job("issues", issue_payload("opened"))
    edited = plan_job("issues", issue_payload("edited"))
    assert opened.dedupe_key == edited.dedupe_key == "triage_issue:acme/widgets#482"


def test_pull_requests_are_not_triage_subjects():
    assert plan_job("issues", issue_payload(pull_request={"url": "..."})) is None


def test_unhandled_issue_action_is_dropped():
    assert plan_job("issues", issue_payload("labeled")) is None


def test_human_comment_requeues_the_issue():
    payload = {
        **issue_payload(action="created", title="Uploads hang", body="TimeoutError"),
        "sender": {"type": "User"},
    }
    job = plan_job("issue_comment", payload)
    assert (job.payload["title"], job.payload["body"]) == ("Uploads hang", "TimeoutError")
    assert job.dedupe_key == "triage_issue:acme/widgets#482"
    assert job.payload["trigger"] == "comment"


def test_bot_comment_does_not_requeue():
    payload = {**issue_payload(action="created"), "sender": {"type": "Bot"}}
    assert plan_job("issue_comment", payload) is None


def test_push_to_default_branch_reindexes():
    job = plan_job(
        "push",
        {"repository": REPO, "ref": "refs/heads/main", "before": "aaa", "after": "bbb"},
    )
    assert job.kind == "reindex_repo"
    assert job.dedupe_key == "reindex_repo:acme/widgets"
    assert job.payload["after"] == "bbb"


def test_push_to_a_side_branch_is_ignored():
    payload = {"repository": REPO, "ref": "refs/heads/feature", "after": "bbb"}
    assert plan_job("push", payload) is None
