"""Source file -> symbols with line spans.

Every retrieval hit in Patchwork is a citation, so a symbol's span is the unit that
matters: `src/upload/retry.py@a3f19c:L88-L114` has to name something a reader
recognizes. Chunking on these boundaries instead of a fixed window is the difference
between quoting a function and quoting the middle of one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from patchwork.index.languages import LanguageSpec, parser_for, spec_for

MAX_PARSE_BYTES = 1_000_000


@dataclass(frozen=True)
class Symbol:
    name: str
    qualified_name: str
    kind: str
    start_line: int  # 1-based, inclusive
    end_line: int
    parent: str | None = None


def _node_name(node) -> str | None:
    field = node.child_by_field_name("name")
    if field is not None:
        return field.text.decode("utf-8", "replace")
    # Go type declarations wrap the spec that carries the name.
    for child in node.named_children:
        if child.type.endswith("_spec"):
            inner = child.child_by_field_name("name")
            if inner is not None:
                return inner.text.decode("utf-8", "replace")
    return None


def _walk(node, spec: LanguageSpec, parent: str | None, out: list[Symbol]) -> None:
    kind = spec.symbol_nodes.get(node.type)

    if kind == "decorated":
        # A decorated definition wraps the real one; recurse so @property methods keep
        # their own span rather than the decorator's.
        for child in node.named_children:
            _walk(child, spec, parent, out)
        return

    if kind:
        name = _node_name(node)
        if name:
            qualified = f"{parent}.{name}" if parent else name
            out.append(
                Symbol(
                    name=name,
                    qualified_name=qualified,
                    kind=kind,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    parent=parent,
                )
            )
            if kind in spec.container_kinds:
                parent = qualified

    for child in node.named_children:
        _walk(child, spec, parent, out)


def extract_symbols(path: str, content: str) -> list[Symbol]:
    spec = spec_for(path)
    if spec is None:
        return []
    raw = content.encode("utf-8", "replace")
    if len(raw) > MAX_PARSE_BYTES:
        return []
    parser = parser_for(spec.name)
    if parser is None:
        return _regex_symbols(spec, content)

    tree = parser.parse(raw)
    found: list[Symbol] = []
    _walk(tree.root_node, spec, None, found)
    found.sort(key=lambda s: (s.start_line, s.end_line))
    return found


_REGEX_DEFS = {
    "python": re.compile(r"^(?P<indent>\s*)(?:async\s+)?(?P<kw>def|class)\s+(?P<name>\w+)"),
    "javascript": re.compile(
        r"^\s*(?:export\s+)?(?:async\s+)?(?P<kw>function|class)\s+(?P<name>\w+)"
    ),
    "go": re.compile(r"^(?P<kw>func|type)\s+(?:\([^)]*\)\s*)?(?P<name>\w+)"),
}


def _regex_symbols(spec: LanguageSpec, content: str) -> list[Symbol]:
    """Fallback when a grammar is unavailable.

    Deliberately crude: it finds definitions and gives each one a span running to the
    next definition. Worse spans than a parse, but a degraded index beats none, and the
    citation still points at a real region of a real file.
    """
    pattern = _REGEX_DEFS.get(spec.name)
    if pattern is None:
        return []
    lines = content.splitlines()
    starts: list[tuple[int, str, str]] = []
    for number, line in enumerate(lines, start=1):
        match = pattern.match(line)
        if match:
            kw = match.group("kw")
            kind = {"def": "function", "func": "function", "class": "class", "type": "type"}.get(
                kw, "function"
            )
            starts.append((number, match.group("name"), kind))

    symbols = []
    for index, (line_no, name, kind) in enumerate(starts):
        end = starts[index + 1][0] - 1 if index + 1 < len(starts) else len(lines)
        symbols.append(
            Symbol(name=name, qualified_name=name, kind=kind, start_line=line_no,
                   end_line=max(line_no, end))
        )
    return symbols
