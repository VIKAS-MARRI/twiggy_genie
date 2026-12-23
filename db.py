"""Database connection pool helper for Twiggy Genie.

Reads DATABASE_URL (or DATABASE_URL_UNPOOLED) from twiggy_genie/.env.
Uses psycopg_pool.ConnectionPool with prepare_threshold=None (PgBouncer safe).
Never prints credentials and strips inner psycopg frames on OperationalError so
connection strings cannot leak into tracebacks.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg_pool import ConnectionPool, PoolTimeout

logger = logging.getLogger("twiggy.db")

ENV_PATH = Path(__file__).resolve().parent / ".env"

_TRANSIENT_ERROR_MARKERS = (
    "getaddrinfo",
    "failed to resolve host",
    "temporary failure in name resolution",
    "name or service not known",
    "could not connect",
    "connection refused",
    "connection reset",
    "connection timed out",
    "couldn't get a connection",
    "server closed the connection",
    "network is unreachable",
    "eof detected",
)


def _get_connect_retries() -> int:
    raw = os.getenv("DB_CONNECT_RETRIES", "3")
    try:
        return max(0, int(raw))
    except ValueError:
        return 3


def _get_connect_backoff_base() -> float:
    raw = os.getenv("DB_CONNECT_BACKOFF_BASE", "0.25")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.25


def _is_transient_db_error(exc: BaseException) -> bool:
    if isinstance(exc, PoolTimeout):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)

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
    """Borrow a pooled psycopg 3 connection safe for PgBouncer transaction pooling.

    Retries transient DNS / connection / pool-timeout errors with exponential backoff.
    """
    max_retries = _get_connect_retries()
    backoff_base = _get_connect_backoff_base()
    conn_ctx = None
    conn = None
    for attempt in range(max_retries + 1):
        pool = get_pool()
        try:
            conn_ctx = pool.connection()
            conn = conn_ctx.__enter__()
            break
        except (psycopg.OperationalError, PoolTimeout) as exc:
            if attempt < max_retries and _is_transient_db_error(exc):
                delay = min(backoff_base * (2 ** attempt), 5.0)
                logger.warning(
                    "db_connect_retry attempt=%d/%d delay_s=%.2f reason=%s",
                    attempt + 1,
                    max_retries,
                    delay,
                    str(exc)[:120],
                )
                time.sleep(delay)
                continue
            raise psycopg.OperationalError(str(exc)) from None

    assert conn_ctx is not None
    try:
        yield conn
    except BaseException as exc:
        conn_ctx.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        conn_ctx.__exit__(None, None, None)
