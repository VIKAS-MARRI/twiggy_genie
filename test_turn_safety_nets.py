"""TDD tests for chat turn safety nets:
1. Single hard deadline (60 s) around DB, MCP self-call, model calls, and code-run searches.
   Emits `error` + `done` with short message and releases resources.
2. SSE keepalive pings every 10 s + per-phase timing logs.
3. index.html 90 s client abort timeout, error + Retry button, and re-enables input.
4. No locked conversation/cart row and no leaked pool connection on timeout or failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import genie
from auth import UserProfile


def _make_user(user_id=None) -> UserProfile:
    return UserProfile(
        id=user_id or uuid4(),
        email=None,
        is_eval=True,
        diet="veg",
        allergens=[],
        city="Bengaluru",
        default_budget=Decimal("500.00"),
        delivery_address="12 MG Road, Bengaluru",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime.now(timezone.utc),
    )


def _make_conv(user_id, conv_id=None) -> dict:
    return {
        "id": conv_id or uuid4(),
        "user_id": user_id,
        "pending_confirmation_id": None,
        "pending_cart_version": None,
        "pending_total": None,
        "pending_ack_required": False,
        "pending_ack_total": None,
        "session_allergens": [],
        "session_diet": None,
        "session_max_total": None,
        "session_max_eta": None,
        "session_category": None,
        "pinned_provider": None,
        "pinned_model": None,
        "last_shown_items": [],
        "last_was_refusal": False,
    }


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    ev = "message"
    data_lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif line == "" and data_lines:
            events.append((ev, json.loads("\n".join(data_lines))))
            ev = "message"
            data_lines = []
    if data_lines:
        events.append((ev, json.loads("\n".join(data_lines))))
    return events


def _make_app(user: UserProfile) -> FastAPI:
    app = FastAPI()

    def _get_user() -> UserProfile:
        return user

    app.include_router(genie.register_genie_routes(_get_user))
    return app


def _make_fake_mcp_session(*, hang_on_init=False, hang_on_tool=None, alt_search_hang=False):
    class _FakeSession:
        def __init__(self, _r, _w):
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            self.closed = True

        async def initialize(self):
            if hang_on_init:
                await asyncio.sleep(5.0)

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="search_restaurants",
                        description="Search",
                        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
                    )
                ]
            )

        async def call_tool(self, name, args):
            if hang_on_tool and name == hang_on_tool:
                await asyncio.sleep(5.0)
            if alt_search_hang and name == "search_restaurants" and not args.get("q"):
                await asyncio.sleep(5.0)
            if name == "search_restaurants":
                return SimpleNamespace(
                    is_error=False,
                    content=[SimpleNamespace(text=json.dumps({"restaurants": [], "total": 0}))],
                )
            return SimpleNamespace(
                is_error=False,
                content=[SimpleNamespace(text=json.dumps({"items": [], "version": 0, "subtotal": "0.00"}))],
            )

    @asynccontextmanager
    async def _fake_streamable_client(_url, http_client=None):
        yield (object(), object())

    return _FakeSession, _fake_streamable_client


def _stub_common_db(monkeypatch, conv: dict, *, cart_items=None):
    monkeypatch.setattr(genie, "_create_or_load_conversation", lambda _uid, _cid: conv)
    monkeypatch.setattr(genie, "_update_session_safety_state", lambda *a, **kw: None)
    monkeypatch.setattr(genie, "_update_last_shown_items", lambda *a, **kw: None)
    monkeypatch.setattr(genie, "_update_last_was_refusal", lambda *a, **kw: None)
    monkeypatch.setattr(genie, "_update_pinned_model", lambda *a, **kw: None)
    monkeypatch.setattr(genie, "_save_message", lambda *a, **kw: None)
    monkeypatch.setattr(genie, "_load_history_for_llm", lambda *a, **kw: [])
    monkeypatch.setattr(genie, "_fetch_live_context_for_llm", lambda *a, **kw: "")
    monkeypatch.setattr(
        genie,
        "view_cart_for_user",
        lambda *a, **kw: SimpleNamespace(
            items=cart_items or [],
            version=0,
            subtotal=Decimal("0.00"),
            restaurant_id=None,
            restaurant_name=None,
        ),
    )


def test_constants_match_safety_net_contract() -> None:
    assert genie.CHAT_TURN_HARD_DEADLINE_SECONDS == 60.0
    assert genie.SSE_KEEPALIVE_SECONDS == 10
    assert genie.TURN_TIMEOUT_SECONDS == 45.0


@pytest.mark.parametrize("hang_stage", ["db_load", "mcp_init", "llm", "code_search"])
def test_hard_deadline_emits_error_and_done_across_all_stages(
    monkeypatch, caplog, hang_stage: str
) -> None:
    user = _make_user()
    conv = _make_conv(user.id)
    _stub_common_db(monkeypatch, conv)
    monkeypatch.setattr(genie, "CHAT_TURN_HARD_DEADLINE_SECONDS", 0.25)

    if hang_stage == "db_load":
        def _slow_load(_uid, _cid):
            time.sleep(2.0)
            return conv

        monkeypatch.setattr(genie, "_create_or_load_conversation", _slow_load)

    fake_sess, fake_client = _make_fake_mcp_session(
        hang_on_init=(hang_stage == "mcp_init"),
        alt_search_hang=(hang_stage == "code_search"),
    )
    monkeypatch.setattr(genie, "ClientSession", fake_sess)
    monkeypatch.setattr(genie, "streamable_http_client", fake_client)

    async def _llm_fn(_sys, _msgs, _tools):
        if hang_stage == "llm":
            await asyncio.sleep(5.0)
        return genie.LLMResponse(
            text="",
            tool_calls=[genie.ToolCall(id="c1", name="search_restaurants", args={"q": "biryani"})],
            model="fake",
            provider="fake",
        )

    monkeypatch.setattr(genie, "_llm_provider", _llm_fn)

    app = _make_app(user)
    t0 = time.monotonic()
    with caplog.at_level(logging.INFO, logger="twiggy.genie"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/genie/chat",
                json={"message": "find biryani"},
                headers={"Authorization": "Bearer test-token-123"},
            )
    elapsed = time.monotonic() - t0
    assert resp.status_code == 200
    assert elapsed < 3.0, f"stage={hang_stage} did not abort at deadline (took {elapsed:.2f}s)"

    events = _parse_sse(resp.text)
    names = [n for n, _ in events]
    assert "error" in names, f"missing error event for {hang_stage}: {events}"
    assert "done" in names, f"missing done event for {hang_stage}: {events}"
    err_payload = dict(events)["error"]
    done_payload = dict(events)["done"]
    assert "timed out" in err_payload["message"].lower()
    assert done_payload.get("timed_out") is True
    assert done_payload.get("pending_confirmation") is False
    assert done_payload.get("order_placed") is False

    logged = "\n".join(r.message for r in caplog.records)
    assert "genie_phase_timings" in logged


def test_sse_keepalive_ping_configured_and_emitted(monkeypatch, caplog) -> None:
    user = _make_user()
    conv = _make_conv(user.id)
    _stub_common_db(monkeypatch, conv)
    monkeypatch.setattr(genie, "SSE_KEEPALIVE_SECONDS", 0.1)
    monkeypatch.setattr(genie, "CHAT_TURN_HARD_DEADLINE_SECONDS", 2.0)

    fake_sess, fake_client = _make_fake_mcp_session()
    monkeypatch.setattr(genie, "ClientSession", fake_sess)
    monkeypatch.setattr(genie, "streamable_http_client", fake_client)

    async def _slow_ok_llm(_sys, _msgs, _tools):
        await asyncio.sleep(0.35)
        return genie.LLMResponse(text="Here you go!", model="fake", provider="fake")

    monkeypatch.setattr(genie, "_llm_provider", _slow_ok_llm)

    app = _make_app(user)
    with caplog.at_level(logging.INFO, logger="twiggy.genie"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/genie/chat",
                json={"message": "find dosa"},
                headers={"Authorization": "Bearer test-token-123"},
            )
    assert resp.status_code == 200
    assert ": ping" in resp.text, f"expected SSE keepalive ping comment, got: {resp.text[:300]!r}"
    logged = "\n".join(r.message for r in caplog.records)
    assert "genie_phase_timings" in logged
    assert "db_load_conv=" in logged


def test_failed_or_timed_out_turn_releases_pool_connections_and_transactions(monkeypatch) -> None:
    """Simulated pool tracking: checked-out count and open transactions must both return to 0."""
    user = _make_user()
    conv = _make_conv(user.id)

    stats = {"checked_out": 0, "open_tx": 0, "max_checked_out": 0, "rollbacks": 0}

    class _FakeCur:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute(self, sql, _params=None):
            if "INSERT INTO genie_messages" in sql and stats.get("fail_save"):
                raise RuntimeError("simulated DB failure")

        def fetchone(self):
            return (
                conv["id"],
                None,
                None,
                None,
                False,
                None,
                [],
                None,
                None,
                None,
                None,
                None,
                None,
                [],
                False,
            )

        def fetchall(self):
            return []

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        @contextmanager
        def transaction(self):
            stats["open_tx"] += 1
            try:
                yield
            except BaseException:
                stats["rollbacks"] += 1
                raise
            finally:
                stats["open_tx"] -= 1

    @contextmanager
    def _fake_get_conn():
        stats["checked_out"] += 1
        stats["max_checked_out"] = max(stats["max_checked_out"], stats["checked_out"])
        try:
            yield _FakeConn()
        finally:
            stats["checked_out"] -= 1

    monkeypatch.setattr(genie, "get_connection", _fake_get_conn)
    monkeypatch.setattr(
        genie,
        "view_cart_for_user",
        lambda *a, **kw: SimpleNamespace(
            items=[], version=0, subtotal=Decimal("0.00"), restaurant_id=None, restaurant_name=None
        ),
    )
    fake_sess, fake_client = _make_fake_mcp_session()
    monkeypatch.setattr(genie, "ClientSession", fake_sess)
    monkeypatch.setattr(genie, "streamable_http_client", fake_client)

    async def _boom_llm(_sys, _msgs, _tools):
        raise RuntimeError("boom")

    monkeypatch.setattr(genie, "_llm_provider", _boom_llm)

    app = _make_app(user)
    with TestClient(app) as client:
        resp = client.post(
            "/api/genie/chat",
            json={"message": "find biryani", "conversation_id": str(conv["id"])},
            headers={"Authorization": "Bearer test-token-123"},
        )
    assert resp.status_code == 200
    assert stats["checked_out"] == 0, f"leaked connection: {stats}"
    assert stats["open_tx"] == 0, f"unclosed transaction: {stats}"

    # Also test failure mid-transaction during _save_message rollback path
    stats["fail_save"] = True
    monkeypatch.setattr(genie, "CHAT_TURN_HARD_DEADLINE_SECONDS", 2.0)
    with TestClient(app) as client:
        resp2 = client.post(
            "/api/genie/chat",
            json={"message": "find dosa", "conversation_id": str(conv["id"])},
            headers={"Authorization": "Bearer test-token-123"},
        )
    assert resp2.status_code == 200
    assert stats["checked_out"] == 0, f"leaked connection after tx failure: {stats}"
    assert stats["open_tx"] == 0, f"unclosed transaction after tx failure: {stats}"
    assert stats["rollbacks"] >= 1


def test_index_html_has_90s_timeout_retry_button_and_reenables_input() -> None:
    html = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")
    assert "CHAT_CLIENT_TIMEOUT_MS = 90000" in html
    assert "new AbortController()" in html
    assert "signal: ctrl.signal" in html
    assert "timedOut" in html
    assert "clearTimeout(" in html
    assert "retry-btn" in html
    assert '"Retry"' in html
    assert 'el("chat-input").disabled = false' in html
    assert 'el("chat-send-btn").disabled = false' in html
    assert "sendMessage(m.retryText)" in html


@pytest.mark.integration
def test_neon_timed_out_turn_leaves_no_row_locks_or_pool_leak(monkeypatch) -> None:
    """Against live Neon: timeout/error must not hold FOR UPDATE locks on conversation or cart."""
    import db
    from commerce import add_or_set_cart_item_for_user
    from guardrails import get_now

    # Ensure fresh synthetic eval user
    user_id = None
    conv_id = None
    cart_id = None
    pool = db.get_pool()
    before_stats = pool.get_stats()
    try:
        with db.get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (diet, allergens, city, default_budget, delivery_address, delivery_lat, delivery_lng, is_eval)
                        VALUES ('veg', ARRAY[]::text[], 'Bengaluru', 500.00, '1 Test Rd', 12.96801, 77.58710, TRUE)
                        RETURNING id
                        """
                    )
                    user_id = cur.fetchone()[0]
                    cur.execute("SELECT id FROM dishes WHERE veg_type = 'veg' LIMIT 1")
                    dish_id = cur.fetchone()[0]

        user = _make_user(user_id=user_id)
        cart = add_or_set_cart_item_for_user(user, dish_id, 1, now=get_now())
        cart_id = cart.cart_id

        conv = genie._create_or_load_conversation(user_id, None)
        conv_id = conv["id"]

        fake_sess, fake_client = _make_fake_mcp_session()
        monkeypatch.setattr(genie, "ClientSession", fake_sess)
        monkeypatch.setattr(genie, "streamable_http_client", fake_client)
        monkeypatch.setattr(genie, "CHAT_TURN_HARD_DEADLINE_SECONDS", 0.5)

        async def _hang_llm(_sys, _msgs, _tools):
            await asyncio.sleep(5.0)
            return genie.LLMResponse(text="never", model="fake", provider="fake")

        monkeypatch.setattr(genie, "_llm_provider", _hang_llm)

        app = _make_app(user)
        with TestClient(app) as client:
            resp = client.post(
                "/api/genie/chat",
                json={"message": "find dosa", "conversation_id": str(conv_id)},
                headers={"Authorization": "Bearer test-token-123"},
            )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert any(n == "error" for n, _ in events)
        assert any(n == "done" and d.get("timed_out") is True for n, d in events)

        # Immediately acquire FOR UPDATE NOWAIT on both conversation and cart rows.
        with db.get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id FROM genie_conversations WHERE id = %s FOR UPDATE NOWAIT",
                        (conv_id,),
                    )
                    assert cur.fetchone() is not None
                    cur.execute(
                        "SELECT id FROM carts WHERE id = %s FOR UPDATE NOWAIT",
                        (cart_id,),
                    )
                    assert cur.fetchone() is not None

        after_stats = pool.get_stats()
        assert after_stats.get("requests_waiting", 0) == 0
        # Active checked-out count (pool_size - pool_available) must not grow vs baseline.
        in_use_before = before_stats.get("pool_size", 0) - before_stats.get("pool_available", 0)
        in_use_after = after_stats.get("pool_size", 0) - after_stats.get("pool_available", 0)
        assert in_use_after <= in_use_before + 1
    finally:
        if user_id is not None:
            with db.get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM genie_messages WHERE user_id = %s", (user_id,))
                        cur.execute("DELETE FROM genie_conversations WHERE user_id = %s", (user_id,))
                        cur.execute(
                            "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = %s)",
                            (user_id,),
                        )
                        cur.execute("DELETE FROM carts WHERE user_id = %s", (user_id,))
                        cur.execute("DELETE FROM users WHERE id = %s", (user_id,))
