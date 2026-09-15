from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PATCHWORK_", env_file=".env", extra="ignore"
    )

    database_url: str = "postgresql+psycopg://patchwork:patchwork@localhost:5433/patchwork"

    github_webhook_secret: str = "change-me"
    github_app_id: str | None = None
    github_private_key_path: str | None = None

    # Run budgets. A run that exceeds any of these halts and reports partial results
    # rather than silently truncating its own evidence.
    max_tool_calls: int = 40
    max_tokens: int = 120_000
    run_timeout_seconds: int = 90

    # Queue. lease_seconds must exceed run_timeout_seconds, or a slow run gets its
    # job stolen out from under it while it is still working.
    job_lease_seconds: int = 300
    job_max_attempts: int = 5
    job_backoff_base_seconds: float = 5.0
    job_backoff_cap_seconds: float = 900.0
    worker_poll_seconds: float = 2.0
    worker_batch_size: int = Field(default=1, ge=1, le=32)

    # Where snapshots are checked out. read_file resolves <checkout_root>/<repo>.
    checkout_root: str = "/var/lib/patchwork/checkouts"

    sql_echo: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
