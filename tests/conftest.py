import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import patchwork.db as db_module
from patchwork.config import get_settings
from patchwork.models import Base

# The fixture repository ships a test file of its own; it is indexing input, not part
# of this suite.
collect_ignore_glob = ["fixtures/*"]

TEST_DB_URL = os.environ.get(
    "PATCHWORK_TEST_DATABASE_URL",
    "postgresql+psycopg://patchwork:patchwork@localhost:5433/patchwork_test",
)


def _reachable(url: str) -> bool:
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def engine():
    if not _reachable(TEST_DB_URL):
        pytest.skip(f"no PostgreSQL at {TEST_DB_URL} (docker compose up -d db)")
    engine = create_engine(TEST_DB_URL, future=True)
    with engine.begin() as conn:
        # chunks carries a halfvec column with an HNSW index and a trigram index, so
        # create_all fails without these.
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine):
    Session = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with Session() as s:
        tables = ", ".join(t.name for t in reversed(Base.metadata.sorted_tables))
        s.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
        s.commit()
        yield s
        s.rollback()


@pytest.fixture
def bound_app_db(engine, monkeypatch):
    """Point the app's own session_scope at the test database."""
    monkeypatch.setenv("PATCHWORK_DATABASE_URL", TEST_DB_URL)
    get_settings.cache_clear()
    db_module.reset_engine()
    yield
    get_settings.cache_clear()
    db_module.reset_engine()


@pytest.fixture
def webhook_secret(monkeypatch):
    secret = "test-secret"
    monkeypatch.setenv("PATCHWORK_GITHUB_WEBHOOK_SECRET", secret)
    get_settings.cache_clear()
    yield secret
    get_settings.cache_clear()


@pytest.fixture
def fixture_repo():
    from pathlib import Path

    return Path(__file__).parent / "fixtures" / "repo"


@pytest.fixture
def indexed(session, fixture_repo):
    """A built snapshot of the fixture repository."""
    from patchwork.index.store import build_index

    snapshot = build_index(
        session, repo="acme/widgets", sha="a3f19c7b2d4e", root=fixture_repo
    )
    session.commit()
    return snapshot
