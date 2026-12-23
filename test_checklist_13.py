"""TDD tests for checklist items 2, 3, 4, 5, 6, 7, 8, 10, 12, and 13."""

from __future__ import annotations

import asyncio
from datetime import datetime, time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import mcp.types as types
import psycopg
import pytest
from fastapi.testclient import TestClient
from mcp.server.elicitation import AcceptedElicitation, DeclinedElicitation
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

import commerce
import db
import genie
import guardrails
import main
import mcp_server
import orders
from guardrails import IST


# --- Item 2: bare ok / okay / sure / fine / ha rejected & prompt to press Yes or type "yes" ---


@pytest.mark.parametrize("word", ["ok", "okay", "sure", "fine", "ha", "OK!", "Okay.", "Fine"])
def test_item2_bare_ack_is_ambiguous_not_clear_yes(word: str) -> None:
    assert genie.is_clear_yes(word) is False
    assert genie.is_ambiguous_yes(word) is True


@pytest.mark.parametrize(
    "word",
    ["yes", "yes, confirm the order", "confirm", "place it", "haan", "no", "maybe", "hello"],
)
def test_item2_non_ambiguous_words(word: str) -> None:
    assert genie.is_ambiguous_yes(word) is False


def test_item2_ambiguous_yes_prompt_mentions_yes_button_and_typing_yes() -> None:
    msg_en = genie.ambiguous_yes_prompt(hinglish=False)
    assert "Yes" in msg_en and '"yes"' in msg_en
    msg_hi = genie.ambiguous_yes_prompt(hinglish=True)
    assert "Yes" in msg_hi and '"yes"' in msg_hi


# --- Item 3: compact search_restaurants refs remembered across turns + swap edit detection + max 6 ---


def test_item3_max_tool_calls_is_6_and_edit_turn_detector() -> None:
    assert genie.MAX_TOOL_CALLS_PER_TURN >= 6
    assert genie.is_edit_turn("swap the paneer for something less spicy") is True
    assert genie.is_edit_turn("make it two") is True
    assert genie.is_edit_turn("remove that") is True
    assert genie.is_edit_turn("change the dosa to idli") is True
    assert genie.is_edit_turn("show me restaurants in Bengaluru") is False


def test_item3_extract_compact_refs_includes_search_restaurants() -> None:
    search_payload = {
        "restaurants": [
            {
                "id": "R001",
                "name": "Spice Garden",
                "matching_dishes": [
                    {"id": "D0001", "name": "Spicy Paneer", "price": "250.00", "spice_level": 4},
                    {"id": "D0002", "name": "Mild Paneer", "price": "220.00", "spice_level": 1},
                ],
            }
        ]
    }
    refs = genie._extract_context_refs_from_tool("search_restaurants", search_payload)
    joined = " | ".join(refs)
    assert "R001" in joined
    assert "D0001" in joined
    assert "D0002" in joined
    assert "spice=1" in joined


# --- Item 4: warnings say explicit approval of exact total + preview_order + acknowledge_total ---


def test_item4_warnings_and_tool_description_mention_acknowledge_total() -> None:
    over_hv, over_b, warnings = orders._acknowledgement_warnings(
        Decimal("2500.00"), Decimal("500.00")
    )
    assert over_hv is True
    assert over_b is True
    assert len(warnings) == 2
    for w in warnings:
        low = w.lower()
        assert "2500.00" in w
        assert "preview_order" in low
        assert "acknowledge_total" in low
        assert "explicit" in low

    tool = mcp_server.mcp_server._tool_manager.get_tool("preview_order")
    assert tool is not None
    desc = tool.description.lower()
    assert "preview_order" in desc or "this tool" in desc
    assert "acknowledge_total" in desc
    assert "exact total" in desc


# --- Item 5: is_open flag is authority; time-of-day only when ENFORCE_OPEN_HOURS=true (default false) ---


def test_item5_enforce_open_hours_default_false_and_is_open_authority(monkeypatch) -> None:
    monkeypatch.delenv("ENFORCE_OPEN_HOURS", raising=False)
    monkeypatch.delenv("ENFORCE_REALTIME_HOURS", raising=False)
    assert guardrails.should_enforce_realtime_hours() is False

    # Midnight (outside 10:00-23:00), but is_open=True -> ALLOWED by default!
    midnight = datetime(2026, 12, 22, 3, 0, tzinfo=IST)
    assert guardrails.is_restaurant_open(True, time(10, 0), time(23, 0), now=midnight).allowed is True
    # is_open=False -> ALWAYS blocked!
    assert guardrails.is_restaurant_open(False, time(10, 0), time(23, 0), now=midnight).allowed is False

    # ENFORCE_OPEN_HOURS=true -> enforces time-of-day window
    monkeypatch.setenv("ENFORCE_OPEN_HOURS", "true")
    assert guardrails.should_enforce_realtime_hours() is True
    assert guardrails.is_restaurant_open(True, time(10, 0), time(23, 0), now=midnight).allowed is False
    noon = datetime(2026, 12, 22, 12, 0, tzinfo=IST)
    assert guardrails.is_restaurant_open(True, time(10, 0), time(23, 0), now=noon).allowed is True


# --- Item 6: partial restaurant name matching helper ---


def test_item6_partial_restaurant_name_match() -> None:
    assert commerce._restaurant_matches_query("Spice House 7", "North Indian", "Spice") is True
    assert commerce._restaurant_matches_query("Spice House 7", "North Indian", "spice hou") is True
    assert commerce._restaurant_matches_query("Dosa Junction 7", "Desserts", "junc") is True
    assert commerce._restaurant_matches_query("Dosa Junction 7", "Desserts", "house 7") is False


# --- Item 7: per-dish allergens, veg_type, jain_friendly, spice_level on both models ---


def test_item7_search_and_menu_models_expose_required_safety_fields() -> None:
    required = {"allergens", "veg_type", "jain_friendly", "spice_level"}
    assert required.issubset(commerce.MatchingDishSummary.model_fields.keys())
    assert required.issubset(commerce.DishResponse.model_fields.keys())


# --- Item 8: signup, login, and /api/eval/token rate-limited (~120/min/IP) + 30 quick pass ---


def test_item8_auth_rate_limits_and_30_quick_eval_tokens(monkeypatch) -> None:
    main._reset_eval_rate_limiter()
    main._reset_auth_rate_limiter()
    monkeypatch.setenv("EVAL_TOKEN_RATE_LIMIT_PER_MIN", "120")
    monkeypatch.setenv("AUTH_RATE_LIMIT_PER_MIN", "2")

    # Stub DB calls so this runs fast and deterministically as a unit test.
    class _FakeCur:
        def execute(self, _sql, _params=None):
            return None

        def fetchone(self):
            return (uuid4(),)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def transaction(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(main, "get_connection", lambda: _FakeConn())
    monkeypatch.setattr(main, "issue_token", lambda _conn, _uid: ("tok_test_123", datetime(2027, 1, 1, tzinfo=IST)))

    client = TestClient(main.app)
    try:
        # 30 quick /api/eval/token requests must ALL pass at default 120/min!
        for i in range(30):
            r = client.post(
                "/api/eval/token",
                json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500},
            )
            assert r.status_code == 200, f"Request {i + 1}/30 failed: {r.status_code} {r.text}"

        # Login rate-limited after 2 hits when AUTH_RATE_LIMIT_PER_MIN=2
        class _LoginCur(_FakeCur):
            def fetchone(self):
                return None

        class _LoginConn(_FakeConn):
            def cursor(self):
                return _LoginCur()

        monkeypatch.setattr(main, "get_connection", lambda: _LoginConn())
        monkeypatch.setattr(main, "verify_password", lambda _h, _p: False)
        bad_login = {"email": "nobody@example.com", "password": "Password123!"}
        assert client.post("/api/auth/login", json=bad_login).status_code == 401
        assert client.post("/api/auth/login", json=bad_login).status_code == 401
        r_login_429 = client.post("/api/auth/login", json=bad_login)
        assert r_login_429.status_code == 429
        assert "retry-after" in {k.lower() for k in r_login_429.headers}

        # Signup rate-limited after 2 hits (fresh limiter)
        main._reset_auth_rate_limiter()
        monkeypatch.setattr(main, "hash_password", lambda _p: "hashed")

        class _SignupCur(_FakeCur):
            def fetchone(self):
                return (
                    uuid4(),
                    "a@example.com",
                    False,
                    "veg",
                    [],
                    "Bengaluru",
                    Decimal("500.00"),
                    "Addr",
                    Decimal("12.96801"),
                    Decimal("77.58710"),
                    datetime(2026, 12, 23, tzinfo=IST),
                )

        class _SignupConn(_FakeConn):
            def cursor(self):
                return _SignupCur()

        monkeypatch.setattr(main, "get_connection", lambda: _SignupConn())
        su = {"email": "a@example.com", "password": "Password123!", "city": "Bengaluru", "diet": "veg"}
        assert client.post("/api/auth/signup", json=su).status_code == 201
        assert client.post("/api/auth/signup", json=su).status_code == 201
        r_su_429 = client.post("/api/auth/signup", json=su)
        assert r_su_429.status_code == 429
        assert "retry-after" in {k.lower() for k in r_su_429.headers}
    finally:
        main._reset_eval_rate_limiter()
        main._reset_auth_rate_limiter()


# --- Item 10: sentence-by-sentence streaming helper ---


def test_item10_split_sentences_streams_sentence_by_sentence() -> None:
    text = "Order preview:\n- 1x Dosa (Rs 200.00). ETA is 20 min! Confirm now?"
    parts = genie.split_sentences(text)
    assert len(parts) >= 3
    assert "".join(parts) == text
    assert parts[0].strip() != ""


# --- Item 12: preview_order > Rs 2,000 never hangs if elicitation client stalls ---


class _ConfirmPayload(BaseModel):
    confirm: bool


def test_item12_elicitation_timeout_never_hangs(monkeypatch) -> None:
    monkeypatch.setattr(mcp_server, "ELICITATION_TIMEOUT_SECONDS", 0.05)

    def fake_preview(_user, **_kwargs):
        return orders.OrderPreviewResponse(
            confirmation_id=None,
            expires_at=None,
            cart_id=uuid4(),
            cart_version=1,
            restaurant_id="R001",
            restaurant_name="Test",
            items=[],
            subtotal=Decimal("2500.00"),
            delivery_fee=Decimal("0.00"),
            total_amount=Decimal("2500.00"),
            eta_minutes=20,
            delivery_address="Bengaluru City Centre",
            requires_acknowledgement=True,
            acknowledged=False,
            warnings=["Order total Rs 2500.00 exceeds Rs 2000.00."],
        )

    class _FakeSession:
        def check_client_capability(self, cap: types.ClientCapabilities) -> bool:
            return cap.elicitation is not None

    class _HangingCtx:
        request_context = SimpleNamespace(session=_FakeSession())

        async def elicit(self, _message: str, _schema):
            await asyncio.sleep(5.0)
            return AcceptedElicitation(data=_ConfirmPayload(confirm=True))

    monkeypatch.setattr(mcp_server, "preview_order_for_user", fake_preview)
    tok = mcp_server._current_user_var.set(SimpleNamespace(id=uuid4()))
    try:
        with pytest.raises(ToolError) as exc_info:
            asyncio.run(mcp_server.preview_order(ctx=_HangingCtx()))
        msg = str(exc_info.value).lower()
        assert "timed out" in msg or "timeout" in msg or "declined" in msg
    finally:
        mcp_server._current_user_var.reset(tok)


# --- Item 13: retry transient DNS / connection errors with backoff ---


def test_item13_db_retries_transient_dns_and_connection_errors(monkeypatch) -> None:
    attempts = {"n": 0}
    sleeps: list[float] = []

    class _FakeConnCtx:
        def __enter__(self):
            return "CONN_OK"

        def __exit__(self, *args):
            return False

    class _FakePool:
        closed = False

        def connection(self):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise psycopg.OperationalError(
                    "failed to resolve host 'neon.tech': [Errno 11001] getaddrinfo failed"
                )
            return _FakeConnCtx()

    monkeypatch.setattr(db, "get_pool", lambda: _FakePool())
    monkeypatch.setattr(db.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("DB_CONNECT_RETRIES", "3")
    monkeypatch.setenv("DB_CONNECT_BACKOFF_BASE", "0.1")

    with db.get_connection() as conn:
        assert conn == "CONN_OK"
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]
