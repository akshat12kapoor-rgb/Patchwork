import pytest

from patchwork.index import search
from patchwork.index.embed import HashingEmbedder, get_embedder
from patchwork.index.search import Hit

pytestmark = pytest.mark.db


def test_the_snapshot_records_what_it_indexed(indexed):
    assert indexed.status == "ready"
    assert indexed.file_count >= 6
    assert indexed.symbol_count >= 8
    assert indexed.chunk_count >= indexed.file_count


def test_secrets_and_binaries_are_never_indexed(tmp_path):
    """Asserted against walk_repo directly, with the files written here.

    The fixture repo cannot carry a `.env`: the project's own .gitignore matches that
    name at any depth, so it is never committed and a fresh clone would make this test
    pass by the file's absence rather than by the exclusion working.
    """
    from patchwork.index.store import walk_repo

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def handler():\n    return 1\n")
    (tmp_path / ".env").write_text("SECRET_TOKEN=hunter2\n")
    (tmp_path / "id_rsa").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00binary")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("module.exports = 1\n")

    walked = {path for path, _ in walk_repo(tmp_path)}
    assert walked == {"src/app.py"}


def test_the_fixture_repo_is_indexed_without_surprises(session, indexed):
    from sqlalchemy import text

    paths = {
        r[0]
        for r in session.execute(
            text("SELECT DISTINCT path FROM chunks WHERE snapshot_id=:s"), {"s": indexed.id}
        ).all()
    }
    assert "src/upload/retry.py" in paths
    assert "src/api/server.go" in paths
    assert not any(p.startswith(".") for p in paths)


def test_lexical_search_matches_a_split_identifier(session, indexed):
    # The reporter wrote "retry"; the code says `_sleep_then_retry`.
    hits = search.lexical(session, indexed.id, "sleep retry backoff")
    assert any(h.path == "src/upload/retry.py" for h in hits)


def test_literal_search_finds_an_error_string_copied_from_a_log(session, indexed):
    hits = search.literal(session, indexed.id, "empty payload")
    assert [h.path for h in hits] == ["src/api/handlers.py"]


def test_a_literal_that_matches_everything_returns_nothing(session, indexed):
    """Regression: an unguarded literal layer put arbitrary chunks at rank 1.

    Fusion weights literal matches above text matches, so a needle that is not
    discriminative does not merely add noise -- it outranks every real result.
    """
    assert search.literal(session, indexed.id, "import", cap=1) == []


def test_a_short_needle_is_rejected_outright(session, indexed):
    assert search.literal(session, indexed.id, "def") == []


def test_symbol_lookup_is_the_first_hop_from_a_stack_frame(session, indexed):
    hits = search.by_symbol(session, indexed.id, ["_sleep_then_retry"])
    assert [h.path for h in hits] == ["src/upload/retry.py"]

    qualified = search.by_symbol(session, indexed.id, ["RetryPolicy.backoff"])
    assert qualified and qualified[0].symbol == "RetryPolicy.backoff"


def test_path_search_uses_the_file_a_traceback_named(session, indexed):
    hits = search.by_path(session, indexed.id, ["upload/retry.py"])
    assert hits and all(h.path == "src/upload/retry.py" for h in hits)


def test_semantic_search_returns_ranked_neighbours(session, indexed):
    hits = search.semantic(session, indexed.id, "retry ceiling backoff", embedder=get_embedder())
    assert hits
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_the_embedder_is_deterministic_across_instances():
    a = HashingEmbedder().embed(["retry ceiling"])[0]
    b = HashingEmbedder().embed(["retry ceiling"])[0]
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6  # L2-normalized


# -- fusion --------------------------------------------------------------------------


def _hit(path, source, line=1):
    return Hit(path=path, start_line=line, end_line=line + 5, symbol=None, kind="function",
               score=1.0, sources=[source])


def test_fusion_merges_a_span_found_by_two_layers():
    fused = search.fuse([[_hit("a.py", "lexical")], [_hit("a.py", "semantic")]])
    assert len(fused) == 1
    assert set(fused[0].sources) == {"lexical", "semantic"}


def test_a_high_weight_layer_outranks_a_low_weight_one():
    fused = search.fuse([[_hit("weak.py", "semantic")], [_hit("strong.py", "symbol")]])
    assert [h.path for h in fused] == ["strong.py", "weak.py"]


def test_tests_and_docs_are_demoted_not_dropped():
    fused = search.fuse(
        [[_hit("tests/test_upload.py", "lexical"), _hit("src/upload.py", "lexical")]]
    )
    assert [h.path for h in fused] == ["src/upload.py", "tests/test_upload.py"]


def test_file_ranking_caps_what_sheer_length_can_buy():
    """A 500-chunk test file must not out-accumulate the one-chunk answer."""
    many = [_hit("tests/huge.py", "lexical", line=n * 10) for n in range(20)]
    for hit in many:
        hit.score = 0.01
    one = _hit("src/fault.py", "lexical")
    one.score = 0.05
    assert search.ranked_paths([*many, one])[0] == "src/fault.py"


def test_hybrid_prefers_source_over_the_test_that_exercises_it(session, indexed):
    hits = search.hybrid(
        session,
        indexed.id,
        "retry backoff ceiling on upload timeout",
        frames=[("src/upload/retry.py", "_sleep_then_retry")],
    )
    paths = search.ranked_paths(hits)
    assert paths[0] == "src/upload/retry.py"
    assert paths.index("src/upload/retry.py") < paths.index("tests/test_upload.py")


def test_localization_returns_files_in_rank_order(session, indexed):
    from patchwork.index.localize import localize_paths

    paths = localize_paths(
        session,
        indexed.id,
        title="Uploads hang forever",
        body=(
            '```\n  File "src/upload/retry.py", line 20, in _sleep_then_retry\n'
            "TimeoutError: read timed out\n```"
        ),
    )
    assert paths[0] == "src/upload/retry.py"
