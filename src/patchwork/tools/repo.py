"""The three read tools M2 ships: search_code, read_file, get_symbol.

Each returns citations rather than prose: a path, a line span, and the sha they resolve
against. A claim the agent later makes has to point at one of these, and stage S5
re-reads the span to confirm the quoted text is really there.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import text as sql

from patchwork.index import search
from patchwork.index.embed import get_embedder
from patchwork.tools.registry import (
    ErrorClass,
    SideEffect,
    ToolContext,
    ToolError,
    ToolSpec,
    registry,
)

MAX_READ_LINES = 400


# ------------------------------------------------------------------------ search_code


class SearchCodeInput(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    mode: str = Field(default="hybrid", pattern="^(hybrid|lexical|semantic|literal|symbol)$")
    path_prefix: str | None = Field(default=None, max_length=512)
    limit: int = Field(default=8, ge=1, le=50)


class HitOut(BaseModel):
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    kind: str
    score: float
    sources: list[str]
    citation: str
    snippet: str


class SearchCodeOutput(BaseModel):
    snapshot_id: int
    sha: str
    hits: list[HitOut]
    truncated: bool = False


def _snapshot_sha(ctx: ToolContext) -> str:
    row = ctx.session.execute(
        sql("SELECT sha FROM index_snapshots WHERE id = :id"), {"id": ctx.snapshot_id}
    ).scalar_one_or_none()
    if row is None:
        raise ToolError(
            ErrorClass.not_found,
            f"snapshot {ctx.snapshot_id} is not indexed",
            snapshot_id=ctx.snapshot_id,
        )
    return row


def search_code(ctx: ToolContext, args: SearchCodeInput) -> SearchCodeOutput:
    sha = _snapshot_sha(ctx)
    embedder = get_embedder()
    sid = ctx.snapshot_id
    over = args.limit * 4

    if args.mode == "lexical":
        hits = search.lexical(ctx.session, sid, args.query, limit=over)
    elif args.mode == "semantic":
        hits = search.semantic(ctx.session, sid, args.query, embedder=embedder, limit=over)
    elif args.mode == "literal":
        hits = search.literal(ctx.session, sid, args.query, limit=over)
    elif args.mode == "symbol":
        hits = search.by_symbol(ctx.session, sid, [args.query], limit=over)
    else:
        hits = search.hybrid(ctx.session, sid, args.query, embedder=embedder, limit=over)

    if args.path_prefix:
        hits = [h for h in hits if h.path.startswith(args.path_prefix)]

    # A denied path is filtered, not an error: the search found something the agent may
    # not read, which is not the caller's mistake.
    visible = []
    for hit in hits:
        try:
            ctx.policy.check_path(hit.path)
        except ToolError:
            continue
        visible.append(hit)

    return SearchCodeOutput(
        snapshot_id=sid,
        sha=sha,
        truncated=len(visible) > args.limit,
        hits=[
            HitOut(
                path=h.path,
                start_line=h.start_line,
                end_line=h.end_line,
                symbol=h.symbol,
                kind=h.kind,
                score=h.score,
                sources=h.sources,
                citation=f"{h.path}@{sha[:12]}:L{h.start_line}-{h.end_line}",
                snippet=h.snippet[:600],
            )
            for h in visible[: args.limit]
        ],
    )


# -------------------------------------------------------------------------- read_file


class ReadFileInput(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class ReadFileOutput(BaseModel):
    path: str
    sha: str
    start_line: int
    end_line: int
    total_lines: int
    text: str
    truncated: bool
    content_matches_index: bool


def read_file(ctx: ToolContext, args: ReadFileInput) -> ReadFileOutput:
    sha = _snapshot_sha(ctx)
    ctx.policy.check_path(args.path)

    row = ctx.session.execute(
        sql(
            "SELECT lines, content_sha FROM indexed_files "
            "WHERE snapshot_id = :sid AND path = :path"
        ),
        {"sid": ctx.snapshot_id, "path": args.path},
    ).one_or_none()
    if row is None:
        raise ToolError(
            ErrorClass.not_found,
            f"{args.path} is not in this snapshot",
            path=args.path,
            sha=sha,
        )

    if ctx.root is None:
        raise ToolError(
            ErrorClass.retryable,
            "no checkout is available for this snapshot",
            snapshot_id=ctx.snapshot_id,
        )
    target = Path(ctx.root) / args.path
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ToolError(ErrorClass.not_found, f"cannot read {args.path}: {exc}") from None

    lines = content.splitlines()
    if args.start_line > len(lines):
        # The model asked past the end; tell it the real bound so it can correct itself.
        raise ToolError(
            ErrorClass.invalid_input,
            f"{args.path} has {len(lines)} lines; start_line {args.start_line} is past the end",
            path=args.path,
            total_lines=len(lines),
        )

    end = min(args.end_line or len(lines), len(lines))
    if end < args.start_line:
        raise ToolError(
            ErrorClass.invalid_input,
            f"end_line {end} is before start_line {args.start_line}",
        )

    truncated = end - args.start_line + 1 > MAX_READ_LINES
    if truncated:
        end = args.start_line + MAX_READ_LINES - 1

    actual_sha = hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()
    return ReadFileOutput(
        path=args.path,
        sha=sha,
        start_line=args.start_line,
        end_line=end,
        total_lines=len(lines),
        text="\n".join(lines[args.start_line - 1 : end]),
        truncated=truncated,
        # False means the checkout has drifted from the commit the snapshot pins, which
        # would make every citation from this file unverifiable.
        content_matches_index=actual_sha == row.content_sha,
    )


# ------------------------------------------------------------------------- get_symbol


class GetSymbolInput(BaseModel):
    name: str = Field(min_length=1, max_length=512)
    kind: str | None = Field(default=None, max_length=32)
    limit: int = Field(default=10, ge=1, le=50)


class SymbolOut(BaseModel):
    path: str
    name: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    citation: str


class GetSymbolOutput(BaseModel):
    sha: str
    matches: list[SymbolOut]


def get_symbol(ctx: ToolContext, args: GetSymbolInput) -> GetSymbolOutput:
    sha = _snapshot_sha(ctx)
    rows = ctx.session.execute(
        sql(
            """
            SELECT path, name, qualified_name, kind, start_line, end_line
              FROM symbols
             WHERE snapshot_id = :sid
               AND (name = :name OR qualified_name = :name)
               -- Cast the parameter: Postgres cannot infer a type for a bare NULL
               -- placeholder, and the query fails before it filters anything.
               AND (CAST(:kind AS text) IS NULL OR kind = CAST(:kind AS text))
             ORDER BY length(qualified_name), path
             LIMIT :limit
            """
        ),
        {"sid": ctx.snapshot_id, "name": args.name, "kind": args.kind, "limit": args.limit},
    ).all()

    matches = []
    for row in rows:
        try:
            ctx.policy.check_path(row.path)
        except ToolError:
            continue
        matches.append(
            SymbolOut(
                path=row.path,
                name=row.name,
                qualified_name=row.qualified_name,
                kind=row.kind,
                start_line=row.start_line,
                end_line=row.end_line,
                citation=f"{row.path}@{sha[:12]}:L{row.start_line}-{row.end_line}",
            )
        )
    return GetSymbolOutput(sha=sha, matches=matches)


registry.register(
    ToolSpec(
        name="search_code",
        description=(
            "Search the indexed snapshot. hybrid fuses text, vector and symbol layers; "
            "literal is an exact substring match for error strings copied from a log."
        ),
        input_model=SearchCodeInput,
        output_model=SearchCodeOutput,
        handler=search_code,
        side_effect=SideEffect.read,
    )
)
registry.register(
    ToolSpec(
        name="read_file",
        description="Read a line range from a file at the snapshot's pinned commit.",
        input_model=ReadFileInput,
        output_model=ReadFileOutput,
        handler=read_file,
        side_effect=SideEffect.read,
    )
)
registry.register(
    ToolSpec(
        name="get_symbol",
        description="Locate a function, class or method by name; the first hop from a stack frame.",
        input_model=GetSymbolInput,
        output_model=GetSymbolOutput,
        handler=get_symbol,
        side_effect=SideEffect.read,
    )
)
