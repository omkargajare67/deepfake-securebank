"""SQLAlchemy engine and session factory for DeepFake SecureBank.

Provides thread-safe session management, SQLite WAL & foreign-key enforcement,
and dependency injection generators for FastAPI endpoints.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Default fallback SQLite connection for local development
DEFAULT_SQLITE_URL = "sqlite:///./deepfake_securebank.db"


def get_database_url() -> str:
    """Retrieve database URL from environment or return local SQLite default."""
    return os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL)


def _configure_sqlite_connection(dbapi_connection, connection_record) -> None:
    """Enable SQLite Foreign Key constraints and WAL mode for concurrent durability."""
    # Ensure foreign keys and WAL mode are applied only to SQLite connections
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    try:
        cursor.execute("PRAGMA journal_mode=WAL;")
    except Exception:
        # Some in-memory SQLite instances or environments may disallow WAL
        pass
    cursor.close()


def create_db_engine(
    database_url: Optional[str] = None,
    echo: bool = False,
) -> Engine:
    """Create a configured SQLAlchemy engine according to target dialect."""
    url = database_url or get_database_url()
    is_sqlite = url.startswith("sqlite")

    connect_args = {}
    engine_kwargs = {"echo": echo}

    if is_sqlite:
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 30.0
        engine_kwargs["connect_args"] = connect_args
    else:
        # Standard PostgreSQL connection pool tuning
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_size"] = 10
        engine_kwargs["max_overflow"] = 20
        engine_kwargs["pool_timeout"] = 30
        engine_kwargs["pool_recycle"] = 1800

    engine = create_engine(url, **engine_kwargs)

    if is_sqlite:
        event.listen(engine, "connect", _configure_sqlite_connection)

    return engine


# Shared singleton engine and sessionmaker
# Lazily initialized when sessionmaker is first accessed or via explicit initialization
_engine: Optional[Engine] = None
_SessionFactory: Optional[sessionmaker[Session]] = None


def get_engine() -> Engine:
    """Return the active singleton database engine, creating it if necessary."""
    global _engine
    if _engine is None:
        _engine = create_db_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the active session factory."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _SessionFactory


def SessionLocal() -> Session:
    """Convenience helper to instantiate a new database session."""
    factory = get_session_factory()
    return factory()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding an isolated transaction session."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """Context manager for standalone scripts and background tasks."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine_for_testing(new_url: Optional[str] = None) -> Engine:
    """Explicitly reset and reconfigure the singleton engine (used for test isolation)."""
    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = create_db_engine(database_url=new_url)
    _SessionFactory = sessionmaker(
        bind=_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    return _engine
