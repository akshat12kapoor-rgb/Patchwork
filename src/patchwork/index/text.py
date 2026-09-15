"""Turning code into something a text index can match.

Issue text is bimodal: half of it is literal (a frame, an exception class, a config
key copied out of a log) and half is paraphrase. The literal half is the one a general
text index handles badly, because `_sleep_then_retry` is one opaque lexeme to Postgres
and the reporter wrote "retry". Splitting identifiers into their parts at index time
and at query time is what makes that half work.
"""

from __future__ import annotations

import re

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def split_identifier(token: str) -> list[str]:
    """`_sleep_then_retry` -> [sleep, then, retry]; `HTTPAdapter` -> [http, adapter]."""
    parts: list[str] = []
    for piece in token.split("_"):
        if not piece:
            continue
        parts.extend(p.lower() for p in CAMEL_BOUNDARY.split(piece) if p)
    return parts


def lexemes(text: str, *, limit: int = 20_000) -> str:
    """Original identifiers plus their parts, as one whitespace-joined string.

    Both forms are kept: dropping the original would lose exact-identifier matches,
    which are the highest-precision signal in a stack trace.
    """
    seen: dict[str, None] = {}
    for token in IDENTIFIER.findall(text or "")[:limit]:
        lowered = token.lower()
        seen.setdefault(lowered, None)
        parts = split_identifier(token)
        if len(parts) > 1:
            for part in parts:
                if len(part) > 1:
                    seen.setdefault(part, None)
    return " ".join(seen)


STACK_FRAME = re.compile(
    r'File "(?P<path>[^"]+)", line (?P<line>\d+), in (?P<func>[\w.<>]+)'
    r"|at (?P<jsfunc>[\w.$<>]+) \((?P<jspath>[^):]+):(?P<jsline>\d+)"
    r"|(?P<gopath>[\w./-]+\.go):(?P<goline>\d+)"
)


def frames(text: str) -> list[tuple[str, str | None]]:
    """(path, function) pairs pulled out of a pasted traceback.

    The highest-precision query seed there is: a frame names the file outright, so
    localization starts from it and only widens to paraphrase when it finds nothing.
    """
    found: list[tuple[str, str | None]] = []
    for match in STACK_FRAME.finditer(text or ""):
        if match.group("path"):
            found.append((match.group("path"), match.group("func")))
        elif match.group("jspath"):
            found.append((match.group("jspath"), match.group("jsfunc")))
        elif match.group("gopath"):
            found.append((match.group("gopath"), None))
    return found
