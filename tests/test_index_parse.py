"""Parsing, chunking and query construction -- no database needed."""

from patchwork.index.chunks import MAX_CHUNK_LINES, build_chunks
from patchwork.index.query import path_hints, salient_text, strip_template
from patchwork.index.symbols import extract_symbols
from patchwork.index.text import frames, lexemes, split_identifier

PY = '''"""Module docstring."""

import time

CEILING = 30


class RetryPolicy:
    def backoff(self, attempt):
        return min(2 ** attempt, CEILING)

    def _sleep_then_retry(self, attempt):
        time.sleep(self.backoff(attempt))


def should_give_up(attempt):
    return attempt > 5
'''


def test_methods_are_qualified_by_their_class():
    symbols = {s.qualified_name: s for s in extract_symbols("retry.py", PY)}
    assert "RetryPolicy.backoff" in symbols
    assert "RetryPolicy._sleep_then_retry" in symbols
    assert symbols["RetryPolicy.backoff"].kind == "function"
    assert symbols["RetryPolicy.backoff"].parent == "RetryPolicy"
    assert symbols["should_give_up"].parent is None


def test_spans_are_one_based_and_cover_the_definition():
    backoff = next(s for s in extract_symbols("r.py", PY) if s.name == "backoff")
    body = PY.splitlines()[backoff.start_line - 1 : backoff.end_line]
    assert body[0].strip().startswith("def backoff")
    assert "2 ** attempt" in "\n".join(body)


def test_javascript_and_go_symbols():
    js = extract_symbols("r.js", "export function go(a) {}\nclass Router { run() {} }\n")
    assert {s.name for s in js} >= {"go", "Router"}

    go = extract_symbols(
        "s.go", "package api\n\ntype Server struct{}\n\nfunc New() *Server { return nil }\n"
    )
    assert {s.name for s in go} >= {"Server", "New"}


def test_an_unknown_extension_yields_no_symbols():
    assert extract_symbols("notes.txt", "def not_code(): pass") == []


def test_a_decorated_definition_keeps_the_function_span_not_the_decorators():
    src = "@property\n@cached\ndef value(self):\n    return 1\n"
    symbol = next(s for s in extract_symbols("a.py", src) if s.name == "value")
    assert src.splitlines()[symbol.start_line - 1].startswith("def value")


# -- chunking -----------------------------------------------------------------------


def test_chunks_follow_symbols_and_keep_a_preamble():
    symbols = extract_symbols("retry.py", PY)
    chunks = build_chunks("retry.py", PY, symbols)

    assert chunks[0].kind == "preamble"
    assert "import time" in chunks[0].text
    named = {c.symbol for c in chunks if c.symbol}
    assert named == {"RetryPolicy.backoff", "RetryPolicy._sleep_then_retry", "should_give_up"}


def test_a_container_does_not_also_emit_its_whole_body():
    # Otherwise every method is indexed twice, once inside the class chunk.
    chunks = build_chunks("retry.py", PY, extract_symbols("retry.py", PY))
    assert "RetryPolicy" not in {c.symbol for c in chunks}


def test_a_file_with_no_symbols_falls_back_to_windows():
    text = "\n".join(f"line {i}" for i in range(200))
    chunks = build_chunks("data.txt", text, [])
    assert chunks and all(c.kind == "file" for c in chunks)
    assert all(c.end_line - c.start_line + 1 <= MAX_CHUNK_LINES for c in chunks)


def test_an_overlong_function_is_windowed_but_keeps_its_symbol():
    body = "def huge():\n" + "\n".join(f"    x = {i}" for i in range(200))
    chunks = build_chunks("h.py", body, extract_symbols("h.py", body))
    assert len(chunks) > 1
    assert {c.symbol for c in chunks} == {"huge"}


def test_citations_name_a_real_region():
    chunk = build_chunks("retry.py", PY, extract_symbols("retry.py", PY))[1]
    assert chunk.citation.startswith("retry.py:L")
    assert chunk.text == "\n".join(PY.splitlines()[chunk.start_line - 1 : chunk.end_line])


# -- text ---------------------------------------------------------------------------


def test_identifiers_split_on_snake_and_camel_boundaries():
    assert split_identifier("_sleep_then_retry") == ["sleep", "then", "retry"]
    assert split_identifier("HTTPAdapter") == ["http", "adapter"]
    assert split_identifier("parseURLPath") == ["parse", "url", "path"]


def test_lexemes_keep_the_original_alongside_its_parts():
    out = lexemes("def _sleep_then_retry(x):").split()
    assert "_sleep_then_retry" in out  # exact-identifier matching still works
    assert {"sleep", "then", "retry"} <= set(out)


def test_frames_are_pulled_out_of_pasted_tracebacks():
    python = '  File "src/upload/retry.py", line 96, in _sleep_then_retry'
    assert frames(python) == [("src/upload/retry.py", "_sleep_then_retry")]
    assert frames("    at Object.send (src/api/client.js:41:12)") == [
        ("src/api/client.js", "Object.send")
    ]


# -- query construction -------------------------------------------------------------


TEMPLATED = """### Initial Checks

- [x] I confirm this is a bug

### Description

Calling `validate_call` explodes.

```python
from pydantic import validate_call
```

TypeError: unexpected keyword
"""


def test_salient_text_drops_template_scaffolding():
    out = salient_text("validate_call breaks", TEMPLATED)
    assert "Initial Checks" not in out
    assert "I confirm this is a bug" not in out
    assert "validate_call" in out
    assert "TypeError" in out


def test_a_sparse_report_still_produces_a_query():
    out = salient_text("it crashes", "no idea what happened, sorry")
    assert "crashes" in out and "happened" in out


def test_strip_template_removes_comments_and_checkboxes():
    cleaned = strip_template("<!-- hidden -->\n- [ ] done\n### Heading\nreal text")
    assert "hidden" not in cleaned and "Heading" not in cleaned
    assert "real text" in cleaned


def test_backticked_paths_are_recognized_as_file_hints():
    body = "the bug is in `pydantic/_internal/_validate_call.py` when `f(self=1)` is called"
    assert path_hints(body) == ["pydantic/_internal/_validate_call.py"]


def test_prose_and_urls_are_not_mistaken_for_paths():
    assert path_hints("`some phrase` and `https://example.com/a.py`") == []
