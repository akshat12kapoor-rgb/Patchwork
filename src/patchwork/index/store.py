"""Building a snapshot: walk a checkout, parse it, write it to Postgres."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from patchwork.index.chunks import build_chunks, chunk_lexemes
from patchwork.index.embed import Embedder, get_embedder
from patchwork.index.languages import spec_for
from patchwork.index.symbols import extract_symbols
from patchwork.models import Chunk, IndexedFile, IndexSnapshot, SnapshotStatus, SymbolRow

MAX_FILE_BYTES = 1_000_000
SKIP_DIRS = re.compile(
    r"(^|/)(\.git|\.hg|\.svn|node_modules|vendor|third_party|\.venv|venv|__pycache__|"
    r"dist|build|target|\.tox|\.mypy_cache|\.ruff_cache|\.pytest_cache|site-packages)(/|$)"
)
TEXT_EXTENSIONS = re.compile(
    r"\.(py|pyi|js|jsx|mjs|cjs|ts|tsx|go|rb|rs|java|kt|c|h|cc|cpp|hpp|cs|php|scala|swift|"
    r"sh|bash|sql|toml|cfg|ini|yaml|yml|json|md|rst|txt)$",
    re.IGNORECASE,
)


@dataclass
class IndexStats:
    files: int = 0
    symbols: int = 0
    chunks: int = 0
    skipped: int = 0


def walk_repo(root: Path) -> Iterator[tuple[str, str]]:
    """Yield (repo-relative path, text) for every indexable file under root."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root).as_posix()
        if SKIP_DIRS.search(relative) or not TEXT_EXTENSIONS.search(relative):
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:  # binary
            continue
        yield relative, raw.decode("utf-8", "replace")


def build_index(
    session: Session,
    *,
    repo: str,
    sha: str,
    root: Path,
    embedder: Embedder | None = None,
    batch_size: int = 500,
    replace: bool = True,
) -> IndexSnapshot:
    """Index a checkout at a pinned commit.

    Rebuilds rather than patches. Incremental reindex on push (diffing before..after and
    touching only changed files) is the production path; a full build is what makes the
    first snapshot and what the eval harness uses, where reproducibility beats speed.
    """
    embedder = embedder or get_embedder()

    existing = session.execute(
        select(IndexSnapshot).where(
            IndexSnapshot.repo == repo,
            IndexSnapshot.sha == sha,
            IndexSnapshot.embedder == embedder.name,
        )
    ).scalar_one_or_none()
    if existing is not None:
        if not replace:
            return existing
        session.execute(delete(IndexSnapshot).where(IndexSnapshot.id == existing.id))
        session.flush()

    snapshot = IndexSnapshot(
        repo=repo,
        sha=sha,
        embedder=embedder.name,
        dimensions=embedder.dimensions,
        status=SnapshotStatus.building.value,
    )
    session.add(snapshot)
    session.flush()

    stats = IndexStats()
    file_rows: list[dict] = []
    symbol_rows: list[dict] = []
    chunk_buffer: list[tuple[dict, str]] = []

    def flush_chunks() -> None:
        if not chunk_buffer:
            return
        vectors = embedder.embed([text for _, text in chunk_buffer])
        # The HALFVEC column adapts a plain list; handing it a "[...]" string would be
        # rejected by the bind processor.
        rows = [
            {**row, "embedding": vector}
            for (row, _), vector in zip(chunk_buffer, vectors, strict=True)
        ]
        session.execute(insert(Chunk), rows)
        chunk_buffer.clear()

    for path, content in walk_repo(root):
        symbols = extract_symbols(path, content)
        chunks = build_chunks(path, content, symbols)
        if not chunks:
            stats.skipped += 1
            continue

        language = spec_for(path)
        file_rows.append(
            {
                "snapshot_id": snapshot.id,
                "path": path,
                "language": language.name if language else None,
                "lines": content.count("\n") + 1,
                "content_sha": hashlib.sha256(content.encode("utf-8", "replace")).hexdigest(),
            }
        )
        symbol_rows.extend(
            {
                "snapshot_id": snapshot.id,
                "path": path,
                "name": symbol.name[:255],
                "qualified_name": symbol.qualified_name[:512],
                "kind": symbol.kind,
                "start_line": symbol.start_line,
                "end_line": symbol.end_line,
            }
            for symbol in symbols
        )
        for chunk in chunks:
            chunk_buffer.append(
                (
                    {
                        "snapshot_id": snapshot.id,
                        "path": chunk.path,
                        "symbol": (chunk.symbol or None) and chunk.symbol[:512],
                        "kind": chunk.kind,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "content": chunk.text,
                        "lexemes": chunk_lexemes(chunk),
                    },
                    f"{chunk.path} {chunk.symbol or ''}\n{chunk.text}",
                )
            )

        stats.files += 1
        stats.symbols += len(symbols)
        stats.chunks += len(chunks)

        if len(chunk_buffer) >= batch_size:
            flush_chunks()
        if len(file_rows) >= batch_size:
            session.execute(insert(IndexedFile), file_rows)
            file_rows.clear()
        if len(symbol_rows) >= batch_size:
            session.execute(insert(SymbolRow), symbol_rows)
            symbol_rows.clear()

    flush_chunks()
    if file_rows:
        session.execute(insert(IndexedFile), file_rows)
    if symbol_rows:
        session.execute(insert(SymbolRow), symbol_rows)

    snapshot.file_count = stats.files
    snapshot.symbol_count = stats.symbols
    snapshot.chunk_count = stats.chunks
    snapshot.status = SnapshotStatus.ready.value
    snapshot.finished_at = datetime.now(UTC)
    session.flush()
    return snapshot
