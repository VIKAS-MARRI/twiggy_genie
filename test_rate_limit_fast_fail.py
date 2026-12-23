"""TDD tests for rate-limit fast-fail (<= 5s sleep cap), < 10s quota return, and non-blocking async."""

from __future__ import annotations

import ast
import asyncio
import logging
import time
from pathlib import Path

import httpx2
import pytest

import evals
import genie


def test_evals_rate_limit_backoff_never_exceeds_5_seconds() -> None:
    assert evals.MAX_RETRY_AFTER_SECONDS <= 5.0
    assert evals.compute_rate_limit_backoff(0, retry_after="840") <= 5.0
    assert evals.compute_rate_limit_backoff(10, base=2.0) <= 5.0
    assert evals.compute_rate_limit_backoff(0, base=5.0, cap=60.0) <= 5.0


def test_genie_429_with_long_retry_after_fails_fast_no_sleep(caplog, monkeypatch) -> None:
    genie.reset_model_cooldowns()
    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_SUPERSECRET_TEST_KEY_123456")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySUPERSECRET_TEST_KEY_123456")

    def _groq_14m(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            429,
            headers={"Retry-After": "840"},  # 14 minutes!
            json={"error": {"message": "Rate limit exceeded. Try again in 14m."}},
        )

    def _gemini_quota(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            429,
            json={"error": {"code": 429, "message": "Generate content requests per day limit exceeded"}},
        )

    orig_gt, orig_gem, orig_sleep = genie._groq_transport, genie._gemini_transport, genie._sleep_fn
    sleeps: list[float] = []

    async def _fake_sleep(s: float) -> None:
        sleeps.append(s)

    genie._groq_transport = httpx2.MockTransport(_groq_14m)
    genie._gemini_transport = httpx2.MockTransport(_gemini_quota)
    genie._sleep_fn = _fake_sleep
    try:
        t0 = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="twiggy.genie"):
            with pytest.raises(RuntimeError) as exc_info:
                asyncio.run(
                    genie._call_model_chain(
                        "sys",
                        [genie.TurnMessage(role="user", text="hi")],
                        [],
                    )
                )
        elapsed = time.monotonic() - t0
        assert elapsed < 10.0, f"Quota exhaustion took too long: {elapsed:.2f}s"
        assert sleeps == [] or all(s <= 5.0 for s in sleeps)
        assert str(exc_info.value) == "The assistant is at its free daily limit; please try again later"
        logged = "\n".join(r.message for r in caplog.records)
        assert "groq:openai/gpt-oss-120b" in logged
        assert "gemini:gemini-3.5-flash-lite" in logged
        assert "gsk_SUPERSECRET_TEST_KEY_123456" not in logged
        assert "AIzaSySUPERSECRET_TEST_KEY_123456" not in logged
        assert "gsk_SUPERSECRET_TEST_KEY_123456" not in str(exc_info.value)
        assert "AIzaSySUPERSECRET_TEST_KEY_123456" not in str(exc_info.value)
    finally:
        genie._groq_transport = orig_gt
        genie._gemini_transport = orig_gem
        genie._sleep_fn = orig_sleep
        genie.reset_model_cooldowns()


def test_genie_transient_429_sleep_is_capped_at_5_seconds(monkeypatch) -> None:
    assert genie.MAX_RATE_LIMIT_SLEEP_SECONDS <= 5.0
    genie.reset_model_cooldowns()
    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_UNIT_TEST_KEY_999999")
    monkeypatch.setattr(genie, "RETRY_BACKOFF_SECONDS", (12.0, 30.0))

    sleeps: list[float] = []

    async def _fake_sleep(s: float) -> None:
        sleeps.append(s)

    orig_gt, orig_sleep = genie._groq_transport, genie._sleep_fn
    genie._groq_transport = httpx2.MockTransport(
        lambda _req: httpx2.Response(429, headers={"Retry-After": "3"}, json={"error": {"message": "slow down"}})
    )
    genie._sleep_fn = _fake_sleep
    try:
        with pytest.raises(RuntimeError):
            asyncio.run(genie._call_model_chain("sys", [genie.TurnMessage(role="user", text="hi")], []))
        assert all(s <= 5.0 for s in sleeps), f"Slept > 5s on 429: {sleeps}"
    finally:
        genie._groq_transport = orig_gt
        genie._sleep_fn = orig_sleep
        genie.reset_model_cooldowns()


def test_no_direct_blocking_db_or_sleep_in_async_functions() -> None:
    """Static check: async defs in runtime modules must not call get_connection() or time.sleep() directly."""
    base = Path(__file__).resolve().parent
    forbidden_calls = {"get_connection", "time.sleep"}
    for fname in ("genie.py", "mcp_server.py", "orders.py", "main.py"):
        tree = ast.parse((base / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if not isinstance(node, ast.AsyncFunctionDef):
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                fn = child.func
                name = None
                if isinstance(fn, ast.Name):
                    name = fn.id
                elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    name = f"{fn.value.id}.{fn.attr}"
                assert name not in forbidden_calls, (
                    f"Blocking call {name}() directly inside async def {node.name} in {fname}:{child.lineno}"
                )
