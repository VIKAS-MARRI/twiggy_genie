"""Database connection pool helper for Twiggy Genie.

Reads DATABASE_URL (or DATABASE_URL_UNPOOLED) from twiggy_genie/.env.
Uses psycopg_pool.ConnectionPool with prepare_threshold=None (PgBouncer safe).
Never prints credentials and strips inner psycopg frames on OperationalError so
connection strings cannot leak into tracebacks.
"""

from __future__ import annotations

import atexit
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg_pool import ConnectionPool, PoolTimeout

ENV_PATH = Path(__file__).resolve().parent / ".env"

_pool_lock = threading.Lock()
_pool: ConnectionPool | None = None


def get_database_url() -> str:
    load_dotenv(ENV_PATH, override=False)
    url = os.getenv("DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set in environment or twiggy_genie/.env"
        )
    return url


def get_pool() -> ConnectionPool:
    """Lazily create and return the shared process-wide ConnectionPool."""
    global _pool
    if _pool is None or _pool.closed:
        with _pool_lock:
            if _pool is None or _pool.closed:
                conninfo = get_database_url()
                try:
                    _pool = ConnectionPool(
                        conninfo=conninfo,
                        min_size=1,
                        max_size=10,
                        kwargs={"prepare_threshold": None},
                        check=ConnectionPool.check_connection,
                        timeout=30.0,
                        max_idle=300.0,
                        open=True,
                    )
                except psycopg.OperationalError as exc:
                    raise psycopg.OperationalError(str(exc)) from None
    return _pool


def close_pool() -> None:
    """Close the shared ConnectionPool if open (safe to call repeatedly)."""
    global _pool
    with _pool_lock:
        if _pool is not None and not _pool.closed:
            _pool.close()
        _pool = None


atexit.register(close_pool)


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    """Borrow a pooled psycopg 3 connection safe for PgBouncer transaction pooling."""
    pool = get_pool()
    try:
        conn_ctx = pool.connection()
        conn = conn_ctx.__enter__()
    except (psycopg.OperationalError, PoolTimeout) as exc:
        raise psycopg.OperationalError(str(exc)) from None

    try:
        yield conn
    except BaseException as exc:
        conn_ctx.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        conn_ctx.__exit__(None, None, None)
