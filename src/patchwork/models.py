from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _now() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class JobStatus(StrEnum):
    pending = "pending"
    leased = "leased"
    done = "done"
    failed = "failed"
    dead = "dead"


class RunStatus(StrEnum):
    running = "running"
    completed = "completed"
    incomplete = "incomplete"
    failed = "failed"


class ActionState(StrEnum):
    proposed = "proposed"
    approved = "approved"
    applied = "applied"
    rejected = "rejected"


# --------------------------------------------------------------------------- repos


class Installation(Base):
    __tablename__ = "installations"

    id: Mapped[int] = mapped_column(primary_key=True)
    github_installation_id: Mapped[int] = mapped_column(BigInteger, unique=True, nullable=False)
    account_login: Mapped[str] = mapped_column(String(255), nullable=False)
    suspended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _now()

    repos: Mapped[list[Repo]] = relationship(back_populates="installation")


class Repo(Base):
    __tablename__ = "repos"
    __table_args__ = (UniqueConstraint("github_repo_id", name="uq_repos_github_repo_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    installation_id: Mapped[int | None] = mapped_column(ForeignKey("installations.id"))
    github_repo_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    full_name: Mapped[str] = mapped_column(String(512), nullable=False)
    default_branch: Mapped[str] = mapped_column(String(255), default="main", nullable=False)
    # Autonomy is mirrored from .patchwork/policy.yml on the default branch; the repo
    # owner sets the agent's authority, in the repo, under review.
    autonomy: Mapped[str] = mapped_column(String(32), default="comment", nullable=False)
    created_at: Mapped[datetime] = _now()

    installation: Mapped[Installation | None] = relationship(back_populates="repos")


# ------------------------------------------------------------------------ ingestion


class Delivery(Base):
    """One row per X-GitHub-Delivery. The unique index is the whole redelivery story."""

    __tablename__ = "deliveries"

    id: Mapped[int] = mapped_column(primary_key=True)
    delivery_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    event: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str | None] = mapped_column(String(64))
    repo_full_name: Mapped[str | None] = mapped_column(String(512))
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    received_at: Mapped[datetime] = _now()


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        # The poll only ever reads pending rows; a partial index keeps it cheap as
        # the table grows past the working set.
        Index(
            "ix_jobs_pending",
            "run_after",
            postgresql_where=text("status = 'pending'"),
        ),
        # An issue edited five times in a minute triages once, against the final text.
        Index(
            "uq_jobs_active_dedupe",
            "dedupe_key",
            unique=True,
            postgresql_where=text("status IN ('pending','leased')"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    dedupe_key: Mapped[str] = mapped_column(String(512), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.pending.value, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    run_after: Mapped[datetime] = _now()
    leased_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    leased_by: Mapped[str | None] = mapped_column(String(128))
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


# ------------------------------------------------------------------------- run log


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id"))
    repo_id: Mapped[int | None] = mapped_column(ForeignKey("repos.id"))
    issue_number: Mapped[int | None] = mapped_column(Integer)
    # Every evidence span in the report resolves against this commit, so a citation
    # stays valid after main moves.
    snapshot_sha: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default=RunStatus.running.value, nullable=False)
    report: Mapped[dict | None] = mapped_column(JSONB)
    tool_calls_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    started_at: Mapped[datetime] = _now()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)

    steps: Mapped[list[Step]] = relationship(back_populates="run", cascade="all, delete-orphan")


class Step(Base):
    """One pipeline stage (S1-S5). Checkpoints so a failed run resumes from the last
    good stage and a puzzling report can be re-run stage by stage."""

    __tablename__ = "steps"
    __table_args__ = (UniqueConstraint("run_id", "stage", name="uq_steps_run_stage"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_hash: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(128))
    io: Mapped[dict | None] = mapped_column(JSONB)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="ok", nullable=False)
    started_at: Mapped[datetime] = _now()

    run: Mapped[Run] = relationship(back_populates="steps")


class ToolCall(Base):
    """Full args and results, because this is what makes cassette replay possible.
    Results truncate at 32 KB; partitioned monthly with a 90-day default retention."""

    __tablename__ = "tool_calls"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    step_id: Mapped[int | None] = mapped_column(ForeignKey("steps.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    args: Mapped[dict] = mapped_column(JSONB, nullable=False)
    result: Mapped[dict | None] = mapped_column(JSONB)
    error_class: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = _now()


class Action(Base):
    """A proposed write. Nothing reaches GitHub from inside the agent loop; the gate
    applies policy after the run completes and the report validates."""

    __tablename__ = "actions"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_actions_idempotency_key"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    # sha256(issue_id, kind, body) -- a retried post_comment after a timeout that in
    # fact succeeded must not double-post on someone's issue.
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(
        String(16), default=ActionState.proposed.value, nullable=False
    )
    external_id: Mapped[str | None] = mapped_column(String(128))
    denied_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ---------------------------------------------------------------------- repo index


class SnapshotStatus(StrEnum):
    building = "building"
    ready = "ready"
    failed = "failed"


class IndexSnapshot(Base):
    """One repository at one commit, indexed by one embedder.

    Indexing pins a commit. A run records the snapshot it used, so an evidence span
    stays valid forever even after the default branch moves.
    """

    __tablename__ = "index_snapshots"
    __table_args__ = (
        UniqueConstraint("repo", "sha", "embedder", name="uq_index_snapshots_identity"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    repo: Mapped[str] = mapped_column(String(512), nullable=False)
    sha: Mapped[str] = mapped_column(String(64), nullable=False)
    embedder: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), default=SnapshotStatus.building.value, nullable=False
    )
    file_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    symbol_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexedFile(Base):
    __tablename__ = "indexed_files"
    __table_args__ = (UniqueConstraint("snapshot_id", "path", name="uq_indexed_files_path"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("index_snapshots.id", ondelete="CASCADE"), nullable=False
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    language: Mapped[str | None] = mapped_column(String(32))
    lines: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_sha: Mapped[str] = mapped_column(String(64), nullable=False)


class SymbolRow(Base):
    __tablename__ = "symbols"
    __table_args__ = (
        Index("ix_symbols_lookup", "snapshot_id", "name"),
        Index("ix_symbols_qualified", "snapshot_id", "qualified_name"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("index_snapshots.id", ondelete="CASCADE"), nullable=False
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    qualified_name: Mapped[str] = mapped_column(String(512), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)


class Chunk(Base):
    """A symbol-bounded slice of a file, indexed three ways.

    `lexemes` holds identifiers and their split parts so `retry` matches
    `_sleep_then_retry`; `search_tsv` is generated from it, so the text index cannot
    drift out of sync with what was stored.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_snapshot_path", "snapshot_id", "path"),
        Index(
            "ix_chunks_tsv",
            "search_tsv",
            postgresql_using="gin",
        ),
        Index(
            "ix_chunks_trgm",
            "content",
            postgresql_using="gin",
            postgresql_ops={"content": "gin_trgm_ops"},
        ),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("index_snapshots.id", ondelete="CASCADE"), nullable=False
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    symbol: Mapped[str | None] = mapped_column(String(512))
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    lexemes: Mapped[str] = mapped_column(Text, nullable=False)
    search_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('simple', lexemes)", persisted=True),
        nullable=True,
    )
    embedding: Mapped[list[float]] = mapped_column(HALFVEC(256), nullable=True)
