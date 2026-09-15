"""Which node types are symbols, per language.

tree-sitter gives a concrete syntax tree; this is the small amount of per-language
knowledge needed to turn one into "here is a function, it spans these lines". Adding a
language is adding a row here, not writing a parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import Any

# node type -> the symbol kind Patchwork records
PYTHON_NODES = {
    "function_definition": "function",
    "class_definition": "class",
    "decorated_definition": "decorated",
}
JAVASCRIPT_NODES = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
}
GO_NODES = {
    "function_declaration": "function",
    "method_declaration": "method",
    "type_declaration": "type",
}


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    module: str
    extensions: tuple[str, ...]
    symbol_nodes: dict[str, str] = field(default_factory=dict)
    # Nodes whose children are symbols worth qualifying (Class.method).
    container_kinds: frozenset[str] = frozenset({"class"})


SPECS: tuple[LanguageSpec, ...] = (
    LanguageSpec("python", "tree_sitter_python", (".py", ".pyi"), PYTHON_NODES),
    LanguageSpec(
        "javascript",
        "tree_sitter_javascript",
        (".js", ".jsx", ".mjs", ".cjs"),
        JAVASCRIPT_NODES,
    ),
    LanguageSpec("go", "tree_sitter_go", (".go",), GO_NODES, frozenset({"type"})),
)

BY_EXTENSION = {ext: spec for spec in SPECS for ext in spec.extensions}


def spec_for(path: str) -> LanguageSpec | None:
    for ext, spec in BY_EXTENSION.items():
        if path.endswith(ext):
            return spec
    return None


@cache
def parser_for(language: str) -> Any | None:
    """A tree-sitter parser, or None when that grammar is not installed.

    Missing grammars degrade the index for that language rather than failing the run:
    a repo with one Rust file should still index its Python.
    """
    import importlib

    spec = next((s for s in SPECS if s.name == language), None)
    if spec is None:
        return None
    try:
        from tree_sitter import Language, Parser

        grammar = importlib.import_module(spec.module)
        return Parser(Language(grammar.language()))
    except Exception:
        return None
