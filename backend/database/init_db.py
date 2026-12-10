"""Database initialization and diagnostic utilities for DeepFake SecureBank.

Provides schema creation, dialect inspection, and non-destructive connectivity verification.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from sqlalchemy import Engine, text

from backend.database.base import Base
from backend.database.models import *  # Ensure all models are registered on Base.metadata
from backend.database.session import create_db_engine, get_database_url, get_engine


def init_db(engine: Optional[Engine] = None) -> None:
    """Create all database tables on the specified or default engine."""
    active_engine = engine or get_engine()
    Base.metadata.create_all(bind=active_engine)


import logging

logger = logging.getLogger("securebank.database")


def check_db_connection(engine: Optional[Engine] = None) -> bool:
    """Verify that the database is reachable without exposing credentials."""
    active_engine = engine or get_engine()
    try:
        with active_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database connectivity check failed: %s", type(exc).__name__)
        return False


def get_sanitized_db_info(url: Optional[str] = None) -> str:
    """Return a sanitized description of the database dialect and host."""
    target_url = url or get_database_url()
    if target_url.startswith("sqlite"):
        return f"SQLite Database (file: {target_url.split('sqlite:///')[-1]})"
    try:
        # Hide password in connection strings like postgresql://user:pass@host:port/db
        parts = target_url.split("://")
        driver = parts[0]
        rest = parts[1]
        if "@" in rest:
            user_part, host_part = rest.split("@", 1)
            username = user_part.split(":")[0] if ":" in user_part else user_part
            return f"{driver}://{username}:***@{host_part}"
        return f"{driver}://***"
    except Exception:
        return "Sanitized Relational Database"


def reset_db_dev_only(engine: Optional[Engine] = None, confirm: bool = False) -> None:
    """Explicitly drop and recreate all tables for development and testing ONLY.
    
    Guarded against accidental execution in production or without explicit confirmation.
    """
    if not confirm:
        raise ValueError("reset_db_dev_only requires explicit confirmation (confirm=True).")

    active_engine = engine or get_engine()
    url = str(active_engine.url)

    # Strictly disallow running reset on non-local / production URLs
    if not (url.startswith("sqlite") or "localhost" in url or "127.0.0.1" in url or "test" in url):
        raise RuntimeError("Refusing to reset database: destination appears to be a remote or production host.")

    Base.metadata.drop_all(bind=active_engine)
    Base.metadata.create_all(bind=active_engine)


def main():
    parser = argparse.ArgumentParser(description="DeepFake SecureBank Database Initialization Utility.")
    parser.add_argument("--init", action="store_true", help="Initialize all database tables")
    parser.add_argument("--check", action="store_true", help="Verify database connectivity")
    parser.add_argument("--info", action="store_true", help="Print sanitized database connection info")
    parser.add_argument(
        "--reset-dev-only",
        action="store_true",
        help="Drop and recreate all tables (LOCAL DEV / TESTING ONLY)",
    )

    args = parser.parse_args()

    if args.info or len(sys.argv) == 1:
        print(f"Configured Database: {get_sanitized_db_info()}")

    if args.check:
        ok = check_db_connection()
        print(f"Connectivity Check: {'PASSED [OK]' if ok else 'FAILED [ERROR]'}")
        if not ok:
            sys.exit(1)

    if args.init:
        print("Initializing database tables...")
        init_db()
        print("All tables successfully initialized.")

    if args.reset_dev_only:
        confirm = input("Are you sure you want to DROP and RECREATE all tables? (type 'yes' to confirm): ")
        if confirm.strip().lower() == "yes":
            reset_db_dev_only(confirm=True)
            print("Database tables reset successfully.")
        else:
            print("Operation aborted.")


if __name__ == "__main__":
    main()
