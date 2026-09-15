"""Corpus records, JSONL storage, and the frozen manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CORPUS_FORMAT = 1


@dataclass
class FixLink:
    """An issue -> fixing-PR link mined from a closing keyword or a timeline event."""

    pr_number: int
    merge_commit_sha: str | None
    source: str  # closing_keyword | timeline_closed | state_reason
    files: list[str] = field(default_factory=list)


@dataclass
class EvalIssue:
    repo: str
    number: int
    title: str
    body: str
    created_at: str
    closed_at: str | None
    raw_labels: list[str] = field(default_factory=list)

    # Gold labels.
    component: str | None = None          # routing target
    fix_files: list[str] = field(default_factory=list)  # localization target
    fix_links: list[FixLink] = field(default_factory=list)
    duplicate_of: int | None = None

    # Stratification keys, not targets.
    quality: str = "unknown"              # rich | partial | sparse
    split: str = "test"

    @property
    def key(self) -> str:
        return f"{self.repo}#{self.number}"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> EvalIssue:
        links = [FixLink(**link) for link in raw.get("fix_links", [])]
        return cls(**{**raw, "fix_links": links})


@dataclass
class DupPair:
    """A labelled duplicate judgement.

    Hard negatives matter as much as positives: without pairs that share a component
    and an error class but have different root causes, a scorer that says "yes" often
    looks excellent.
    """

    repo: str
    a: int
    b: int
    label: bool
    source: str  # timeline | state_reason | comment | hard_negative
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> DupPair:
        return cls(**raw)


def write_jsonl(path: Path, records: Iterable[Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = record.to_json() if hasattr(record, "to_json") else record
            handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_issues(path: Path) -> list[EvalIssue]:
    return [EvalIssue.from_json(raw) for raw in read_jsonl(path)]


def load_pairs(path: Path) -> list[DupPair]:
    return [DupPair.from_json(raw) for raw in read_jsonl(path)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(
    corpus_dir: Path,
    *,
    name: str,
    repos: dict[str, str],
    notes: str = "",
) -> dict[str, Any]:
    """Write manifest.json: what this corpus is, and checksums for every file in it.

    `repos` maps full_name -> the commit SHA the corpus is pinned to. A localization
    label is only meaningful against a snapshot, so an unpinned corpus is not a corpus.
    """
    files = sorted(p for p in corpus_dir.glob("*.jsonl"))
    manifest = {
        "format": CORPUS_FORMAT,
        "name": name,
        "frozen_at": datetime.now(UTC).isoformat(),
        "repos": repos,
        "notes": notes,
        "files": {p.name: {"sha256": sha256_file(p), "records": sum(1 for _ in read_jsonl(p))}
                  for p in files},
    }
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify(corpus_dir: Path) -> list[str]:
    """Return a list of problems; empty means the corpus matches its manifest."""
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        return ["manifest.json is missing; this corpus was never frozen"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    if manifest.get("format") != CORPUS_FORMAT:
        problems.append(
            f"corpus format {manifest.get('format')} != reader format {CORPUS_FORMAT}"
        )
    for name, expected in manifest.get("files", {}).items():
        path = corpus_dir / name
        if not path.exists():
            problems.append(f"{name}: listed in the manifest but missing")
            continue
        actual = sha256_file(path)
        if actual != expected["sha256"]:
            problems.append(f"{name}: checksum changed since freeze")
    for repo, sha in manifest.get("repos", {}).items():
        if not sha:
            problems.append(f"{repo}: pinned to no commit, so file labels mean nothing")
    return problems


def cluster_map(pairs: list[DupPair]) -> dict[str, str]:
    """Union-find over positive pairs -> issue key -> cluster id.

    Incremental in production (§07); done in one pass here because a frozen corpus has
    no arrival order to respect.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for pair in pairs:
        if pair.label:
            union(f"{pair.repo}#{pair.a}", f"{pair.repo}#{pair.b}")

    return {key: find(key) for key in parent}
