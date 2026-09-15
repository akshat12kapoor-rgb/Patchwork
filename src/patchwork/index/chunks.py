"""Symbol-bounded chunking.

A chunk that starts mid-function embeds a fragment with no subject, and its citation
span means nothing to a reader. Chunks here follow the parse: one per function, one per
method, one for the module preamble, and fixed windows only where there is no structure
to follow.
"""

from __future__ import annotations

from dataclasses import dataclass

from patchwork.index.symbols import Symbol
from patchwork.index.text import lexemes

MAX_CHUNK_LINES = 80
WINDOW_OVERLAP = 10
MIN_PREAMBLE_LINES = 2


@dataclass(frozen=True)
class Chunk:
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    kind: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.path}:L{self.start_line}-{self.end_line}"


def _slice(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1 : end])


def _windows(start: int, end: int) -> list[tuple[int, int]]:
    """Split an over-long span into overlapping windows.

    The overlap exists so a match that straddles a boundary is not lost; the symbol
    reference stays the same on every window, so the citation still names the function.
    """
    if end - start + 1 <= MAX_CHUNK_LINES:
        return [(start, end)]
    spans = []
    cursor = start
    while cursor <= end:
        stop = min(cursor + MAX_CHUNK_LINES - 1, end)
        spans.append((cursor, stop))
        if stop == end:
            break
        cursor = stop - WINDOW_OVERLAP + 1
    return spans


def build_chunks(path: str, content: str, symbols: list[Symbol]) -> list[Chunk]:
    lines = content.splitlines()
    if not lines:
        return []

    # Only leaf symbols get their own chunk. A class that also emitted its whole body
    # would duplicate every method it contains.
    containers = {
        s.qualified_name
        for s in symbols
        if any(o.parent == s.qualified_name for o in symbols)
    }
    leaves = [s for s in symbols if s.qualified_name not in containers]

    chunks: list[Chunk] = []
    if leaves:
        first = min(s.start_line for s in leaves)
        if first - 1 >= MIN_PREAMBLE_LINES:
            for start, end in _windows(1, first - 1):
                chunks.append(
                    Chunk(path, start, end, None, "preamble", _slice(lines, start, end))
                )
        for symbol in leaves:
            end_line = min(symbol.end_line, len(lines))
            for start, end in _windows(symbol.start_line, end_line):
                chunks.append(
                    Chunk(path, start, end, symbol.qualified_name, symbol.kind,
                          _slice(lines, start, end))
                )
    else:
        for start, end in _windows(1, len(lines)):
            chunks.append(Chunk(path, start, end, None, "file", _slice(lines, start, end)))

    return [c for c in chunks if c.text.strip()]


def chunk_lexemes(chunk: Chunk) -> str:
    """What the lexical index actually stores: the code, plus the path and symbol name.

    The path carries real signal -- an issue about uploads should surface
    `src/upload/retry.py` even when the body never repeats the word.
    """
    return lexemes(f"{chunk.path} {chunk.symbol or ''} {chunk.text}")
