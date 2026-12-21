"""Database connection helper for Twiggy Genie.

Reads DATABASE_URL_UNPOOLED (optional) or DATABASE_URL from twiggy_genie/.env.
Never prints credentials and strips inner psycopg frames on OperationalError so
connection strings cannot leak into tracebacks.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"


def get_database_url() -> str:
    load_dotenv(ENV_PATH, override=False)
    url = os.getenv("DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set in environment or twiggy_genie/.env"
        )
    return url


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    """Yield a psycopg 3 connection safe for PgBouncer transaction pooling."""
    try:
        conn_ctx = psycopg.connect(get_database_url(), prepare_threshold=None)
    except psycopg.OperationalError as exc:
        raise psycopg.OperationalError(str(exc)) from None

    with conn_ctx as conn:
        yield conn
