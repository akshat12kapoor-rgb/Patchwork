"""Hybrid retrieval over one snapshot.

Three layers answer different halves of the same question, and fusing them by rank
rather than by score is deliberate: BM25-ish text ranks and cosine similarities are not
on comparable scales, and reciprocal rank fusion needs no per-repo tuning to combine
them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.orm import Session

from patchwork.index.embed import Embedder, get_embedder
from patchwork.index.text import lexemes as to_lexemes

RRF_K = 60

# Paths that answer "where is this tested" rather than "where is the fault". Demoted,
# not excluded: the agent may still want to read the test, it just should not be the
# first thing offered when localizing a bug.
SECONDARY_PATH = re.compile(
    r"(^|/)(tests?|__tests__|spec|testdata|docs?|examples?|benchmarks?|\.github)/|"
    r"(^|/)test_[^/]+$|_test\.[a-z]+$|[._-](test|spec)\.[a-z]+$|"
    r"\.(md|rst|txt)$|(^|/)mkdocs\.ya?ml$",
    re.IGNORECASE,
)
SECONDARY_PENALTY = 20  # ranks, applied before fusion

# Reciprocal rank fusion weights each list equally by default, which is wrong here: a
# stack frame naming a file is not the same quality of evidence as a paraphrase match.
# The semantic weight is deliberately low while the default embedder is the hashing
# baseline -- it retrieves long prose for long prose, which on a repo with a docs tree
# means every query returns documentation. Raise it when a real embedder is configured.
SOURCE_WEIGHTS = {
    "path": 3.0,
    "symbol": 3.0,
    "literal": 2.0,
    "lexical": 1.5,
    "semantic": 0.3,
}

STOP_TOKENS = frozenset(
    """the and for with that this from when have has not you your are was were but all
    any can will would should could into out its it use used using very get got does
    did doing also been being http https com www github issue bug error line file
    python expected actual version steps reproduce example code output""".split()
)


@dataclass
class Hit:
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    kind: str
    score: float
    sources: list[str] = field(default_factory=list)
    snippet: str = ""

    @property
    def citation(self) -> str:
        return f"{self.path}:L{self.start_line}-{self.end_line}"

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.path, self.start_line, self.end_line)


def query_terms(query: str, *, limit: int = 40) -> list[str]:
    seen: dict[str, None] = {}
    for token in to_lexemes(query).split():
        if len(token) > 2 and token not in STOP_TOKENS and not token.isdigit():
            seen.setdefault(token, None)
        if len(seen) >= limit:
            break
    return list(seen)


_ROW_COLUMNS = "path, symbol, kind, start_line, end_line, content"


def _hit(row, source: str, score: float) -> Hit:
    return Hit(
        path=row.path,
        start_line=row.start_line,
        end_line=row.end_line,
        symbol=row.symbol,
        kind=row.kind,
        score=score,
        sources=[source],
        snippet=(row.content or "")[:600],
    )


def lexical(session: Session, snapshot_id: int, query: str, *, limit: int = 40) -> list[Hit]:
    terms = query_terms(query)
    if not terms:
        return []
    # OR, not AND: an issue body is a bag of words, and requiring every term to appear
    # in one 80-line chunk returns nothing on real reports.
    tsquery = " | ".join(terms)
    rows = session.execute(
        text(
            f"""
            SELECT {_ROW_COLUMNS}, ts_rank_cd(search_tsv, q) AS score
              FROM chunks, to_tsquery('simple', :tsquery) q
             WHERE snapshot_id = :sid AND search_tsv @@ q
             ORDER BY score DESC
             LIMIT :limit
            """
        ),
        {"sid": snapshot_id, "tsquery": tsquery, "limit": limit},
    ).all()
    return [_hit(row, "lexical", float(row.score)) for row in rows]


# A literal that matches a large share of the repository is not evidence. `self`
# appears in every Python file; promoting twenty arbitrary chunks that contain it puts
# noise at rank 1, where fusion weights it above everything the text index found.
LITERAL_SPECIFICITY_CAP = 40


def literal(
    session: Session,
    snapshot_id: int,
    needle: str,
    *,
    limit: int = 20,
    cap: int = LITERAL_SPECIFICITY_CAP,
) -> list[Hit]:
    """Exact substring search, for error strings and config keys copied out of a log.

    Two rules keep this layer from poisoning the fusion it feeds. It returns nothing
    when the needle is not discriminative, and what it does return is ordered by
    trigram similarity -- an unordered `LIMIT 20` hands rank 1 to whichever row
    Postgres happened to reach first, which fusion then trusts as the best match in
    the repository.
    """
    needle = needle.strip()
    if len(needle) < 6:
        return []

    matches = session.execute(
        text(
            """
            SELECT count(*) FROM (
                SELECT 1 FROM chunks
                 WHERE snapshot_id = :sid AND content ILIKE '%%' || :needle || '%%'
                 LIMIT :probe
            ) t
            """
        ),
        {"sid": snapshot_id, "needle": needle, "probe": cap + 1},
    ).scalar_one()
    if matches == 0 or matches > cap:
        return []

    rows = session.execute(
        text(
            f"""
            SELECT {_ROW_COLUMNS}, similarity(content, :needle) AS score
              FROM chunks
             WHERE snapshot_id = :sid AND content ILIKE '%%' || :needle || '%%'
             ORDER BY score DESC, length(content) ASC
             LIMIT :limit
            """
        ),
        {"sid": snapshot_id, "needle": needle, "limit": limit},
    ).all()
    return [_hit(row, "literal", float(row.score)) for row in rows]


def semantic(
    session: Session, snapshot_id: int, query: str, *, embedder: Embedder, limit: int = 40
) -> list[Hit]:
    vector = embedder.embed([query])[0]
    literal_vec = "[" + ",".join(f"{v:.6f}" for v in vector) + "]"
    rows = session.execute(
        text(
            f"""
            SELECT {_ROW_COLUMNS}, 1 - (embedding <=> CAST(:vec AS halfvec)) AS score
              FROM chunks
             WHERE snapshot_id = :sid AND embedding IS NOT NULL
             ORDER BY embedding <=> CAST(:vec AS halfvec)
             LIMIT :limit
            """
        ),
        {"sid": snapshot_id, "vec": literal_vec, "limit": limit},
    ).all()
    return [_hit(row, "semantic", float(row.score)) for row in rows]


def by_symbol(
    session: Session, snapshot_id: int, names: list[str], *, limit: int = 20
) -> list[Hit]:
    """Exact symbol lookup -- the first hop from a stack frame into source."""
    if not names:
        return []
    rows = session.execute(
        text(
            """
            SELECT path, qualified_name AS symbol, kind, start_line, end_line,
                   '' AS content
              FROM symbols
             WHERE snapshot_id = :sid
               AND (name = ANY(:names) OR qualified_name = ANY(:names))
             LIMIT :limit
            """
        ),
        {"sid": snapshot_id, "names": names, "limit": limit},
    ).all()
    return [_hit(row, "symbol", 1.0) for row in rows]


def by_path(
    session: Session, snapshot_id: int, suffixes: list[str], *, limit: int = 20
) -> list[Hit]:
    """Chunks from files whose path ends with one of these -- a traceback names files."""
    if not suffixes:
        return []
    clauses = " OR ".join(f"path LIKE :p{i}" for i in range(len(suffixes)))
    params: dict[str, object] = {"sid": snapshot_id, "limit": limit}
    for i, suffix in enumerate(suffixes):
        params[f"p{i}"] = f"%{suffix}"
    rows = session.execute(
        text(
            f"""
            SELECT {_ROW_COLUMNS}
              FROM chunks
             WHERE snapshot_id = :sid AND ({clauses})
             ORDER BY path, start_line
             LIMIT :limit
            """
        ),
        params,
    ).all()
    return [_hit(row, "path", 1.0) for row in rows]


def fuse(ranked_lists: list[list[Hit]], *, limit: int = 20) -> list[Hit]:
    """Weighted reciprocal rank fusion, with a rank penalty for test and docs paths."""
    merged: dict[tuple[str, int, int], Hit] = {}
    scores: dict[tuple[str, int, int], float] = {}

    for hits in ranked_lists:
        weight = SOURCE_WEIGHTS.get(hits[0].sources[0], 1.0) if hits else 1.0
        for rank, hit in enumerate(hits, start=1):
            effective = rank + (SECONDARY_PENALTY if SECONDARY_PATH.search(hit.path) else 0)
            scores[hit.key] = scores.get(hit.key, 0.0) + weight / (RRF_K + effective)
            if hit.key in merged:
                existing = merged[hit.key]
                existing.sources.extend(s for s in hit.sources if s not in existing.sources)
                if not existing.snippet:
                    existing.snippet = hit.snippet
            else:
                merged[hit.key] = hit

    for key, hit in merged.items():
        hit.score = round(scores[key], 6)
    return sorted(merged.values(), key=lambda h: (-h.score, h.path, h.start_line))[:limit]


def hybrid(
    session: Session,
    snapshot_id: int,
    query: str,
    *,
    embedder: Embedder | None = None,
    limit: int = 20,
    frames: list[tuple[str, str | None]] | None = None,
    literals: list[str] | None = None,
) -> list[Hit]:
    """Run every layer that has something to go on, then fuse.

    Frames come first because they are the highest-precision seed available: a traceback
    names the file outright, and only when it yields nothing does the search widen to
    error strings and then to paraphrase.
    """
    embedder = embedder or get_embedder()
    lists: list[list[Hit]] = []

    if frames:
        lists.append(by_path(session, snapshot_id, [path for path, _ in frames]))
        lists.append(
            by_symbol(session, snapshot_id, [fn for _, fn in frames if fn])
        )
    for needle in literals or []:
        hits = literal(session, snapshot_id, needle)
        if hits:
            lists.append(hits)

    lists.append(lexical(session, snapshot_id, query))
    lists.append(semantic(session, snapshot_id, query, embedder=embedder))

    return fuse([hits for hits in lists if hits], limit=limit)


FILE_EVIDENCE_DEPTH = 3


def ranked_paths(
    hits: list[Hit], *, limit: int = 20, depth: int = FILE_EVIDENCE_DEPTH
) -> list[str]:
    """Files ranked by their best few chunks, not by one chunk and not by all of them.

    The question is "which file is at fault", so evidence has to be aggregated at file
    level -- but summing every chunk ranks files by size. pydantic's
    `tests/test_json_schema.py` holds 542 chunks; summing let it out-accumulate the
    one-chunk answer on volume alone. Taking the top `depth` keeps "several independent
    pieces of evidence" meaningful while capping what sheer length can buy.
    """
    per_file: dict[str, list[float]] = {}
    for hit in hits:
        per_file.setdefault(hit.path, []).append(hit.score)
    totals = {
        path: sum(sorted(scores, reverse=True)[:depth]) for path, scores in per_file.items()
    }
    return [path for path, _ in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]
