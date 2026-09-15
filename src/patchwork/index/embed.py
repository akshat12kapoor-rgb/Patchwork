"""Embeddings behind one interface.

The vector layer is real -- pgvector, HNSW, cosine distance -- but the default embedder
is not a language model. `HashingEmbedder` projects hashed token n-grams into the
vector space: deterministic, free, offline, and a genuine baseline to measure the other
retrieval layers against. It is explicitly *not* semantic; swapping in a provider is
implementing `embed()` and re-running the index.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from patchwork.index.text import split_identifier

DEFAULT_DIMENSIONS = 256


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Signed feature hashing over unigrams and bigrams, L2-normalized.

    Deterministic across processes and machines, which matters more here than quality:
    a corpus scored today has to score the same tomorrow, and an index built by the
    worker has to be searchable by the eval harness.
    """

    name = "hashing-v1"

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS) -> None:
        self.dimensions = dimensions

    def _features(self, text: str) -> list[str]:
        tokens: list[str] = []
        for raw in text.lower().split():
            cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "._")
            if not cleaned:
                continue
            tokens.append(cleaned)
            tokens.extend(split_identifier(cleaned))
        bigrams = [f"{a}~{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        return tokens + bigrams

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                position = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[position] += sign
            norm = math.sqrt(sum(v * v for v in vector))
            vectors.append([v / norm for v in vector] if norm else vector)
        return vectors


def get_embedder(name: str = "hashing-v1", dimensions: int = DEFAULT_DIMENSIONS) -> Embedder:
    if name == "hashing-v1":
        return HashingEmbedder(dimensions)
    raise ValueError(f"unknown embedder {name!r}")
