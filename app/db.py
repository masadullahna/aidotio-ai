"""SQLModel engine and session helper for the Neon Postgres database."""

from contextlib import contextmanager
from typing import Iterator

from sqlmodel import Session, create_engine

from app.config import settings


def to_sqlalchemy_url(url: str) -> str:
    """Point a plain postgresql:// URL at the psycopg (v3) driver."""
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def _runtime_url() -> str:
    url = settings.database_url_pooled or settings.database_url
    if not url:
        raise RuntimeError("DATABASE_URL must be set so the AI service can reach Neon.")
    return to_sqlalchemy_url(url)


engine = create_engine(
    _runtime_url(),
    pool_pre_ping=True,
    pool_size=5,
    # Neon's pooler (pgbouncer) does not like server-side prepared statements.
    connect_args={"prepare_threshold": None},
)


@contextmanager
def get_session() -> Iterator[Session]:
    """Yield a session that is closed when the block exits."""
    with Session(engine) as session:
        yield session
