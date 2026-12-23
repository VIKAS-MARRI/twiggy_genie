"""Unit tests for Task 2/4 & Task 3/4: External MCP Server, Safety Gates, Spend Caps, Guardrails & Audit Log."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

import external_mcp_server as emcp
import mcp_auth
import mcp_server
from auth import UserProfile, hash_token


def _user(uid=None, *, diet="veg", allergens=None) -> UserProfile:
    return UserProfile(
        id=uid or uuid4(),
        email="buyer@example.com",
        is_eval=False,
        diet=diet,
        allergens=list(allergens or []),
        city="Bengaluru",
        default_budget=Decimal("5000.00"),
        delivery_address="1 MG Rd",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime.now(timezone.utc),
    )


def _principal(user: UserProfile, *, scopes=None, max_order_amount=Decimal("1000.00")) -> mcp_auth.AgentPrincipal:
    return mcp_auth.AgentPrincipal(
        user_id=user.id,
        client_id="dcr_test",
        client_name="Test Agent",
        grant_id=uuid4(),
        grant_type="oauth",
        scopes=frozenset(scopes or mcp_auth.MCP_SCOPES_SUPPORTED),
        max_order_amount=max_order_amount,
        resource="http://127.0.0.1:8000/mcp",
        user=user,
    )


def test_unauthenticated_mcp_returns_401_with_rfc9728_header() -> None:
    from main import app
    c = TestClient(app)
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401
    www = r.headers.get("www-authenticate", "")
    assert "resource_metadata=" in www
    assert "/.well-known/oauth-protected-resource/mcp" in www


def test_legacy_8_tools_and_external_21_tools_and_3_resources() -> None:
    legacy_tools = {t.name for t in asyncio.run(mcp_server.mcp_server.list_tools())}
    assert legacy_tools == {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }

    ext_tools = asyncio.run(emcp.external_mcp_server.list_tools())
    ext_names = {t.name for t in ext_tools}
    assert ext_names == set(emcp.EXTERNAL_TOOL_SCOPES.keys())
    assert len(ext_names) == 21
    by_name = {t.name: t for t in ext_tools}
    assert by_name["search_restaurants"].annotations.read_only_hint is True
    assert by_name["place_order"].annotations.destructive_hint is True
    assert by_name["cancel_scheduled_order"].annotations.destructive_hint is True
    assert by_name["update_cart_item"].annotations.idempotent_hint is True

    resources = {str(r.uri) for r in asyncio.run(emcp.external_mcp_server.list_resources())}
    assert resources == {"twiggy://me/profile", "twiggy://me/cart", "twiggy://me/schedules"}


def test_place_order_quote_validation_replay_mismatch_and_over_cap(monkeypatch) -> None:
    user = _user(diet="veg", allergens=["peanut"])
    other_user = _user(diet="veg")
    principal = _principal(user, max_order_amount=Decimal("500.00"))
    cart_id = uuid4()
    items = [{"dish_id": "D1", "dish_name": "Masala Dosa", "unit_price": "200.00", "quantity": 1, "line_total": "200.00"}]
    valid_hash = emcp._compute_cart_hash(cart_id, "R1", items, Decimal("200.00"))

    store = {
        "quotes": {},
        "orders": 0,
        "approvals": [],
    }

    def _add_quote(raw_tok, owner_id, total_dec, *, consumed_at=None, expires_at=None, items_list=None, ch=None):
        it = items_list or items
        store["quotes"][hash_token(raw_tok)] = {
            "user_id": owner_id, "grant_id": principal.grant_id, "cart_id": cart_id,
            "cart_version": 1, "cart_hash": ch or valid_hash, "restaurant_id": "R1",
            "items_snapshot": it, "subtotal": total_dec, "delivery_fee": Decimal("0.00"),
            "total_amount": total_dec, "delivery_address": "1 MG Rd", "eta_minutes": 25,
            "expires_at": expires_at or (datetime.now(timezone.utc) + timedelta(minutes=10)),
            "consumed_at": consumed_at,
        }

    class _Cur:
        def __init__(self):
            self._one = None
            self._all = []
            self._last_params = None

        def __enter__(self): return self
        def __exit__(self, *_a): return False

        def execute(self, sql, params=None):
            s = " ".join(sql.split())
            self._one = None
            self._all = []
            self._last_params = params
            if "FROM mcp_order_quotes WHERE token_hash" in s:
                q = store["quotes"].get(params[0])
                if q:
                    self._one = (
                        q["user_id"], q["grant_id"], q["cart_id"], q["cart_version"], q["cart_hash"],
                        q["restaurant_id"], q["items_snapshot"], q["subtotal"], q["delivery_fee"],
                        q["total_amount"], q["delivery_address"], q["eta_minutes"], q["expires_at"], q["consumed_at"],
                    )
            elif "FROM carts c LEFT JOIN cart_items" in s:
                self._all = [("D1", 1, Decimal("200.00"), "R1")]
            elif "FROM dishes d JOIN restaurants r" in s:
                self._all = [("D1", "Masala Dosa", "veg", True, store.get("dish_allergens", []), "known", True)]
            elif "INSERT INTO confirmations" in s:
                self._one = (uuid4(),)
            elif "INSERT INTO orders" in s:
                store["orders"] += 1
                self._one = (uuid4(), "PLACED", datetime.now(timezone.utc))
            elif "UPDATE mcp_order_quotes SET consumed_at" in s:
                q = store["quotes"].get(params[0])
                if q:
                    q["consumed_at"] = datetime.now(timezone.utc)

        def fetchone(self): return self._one
        def fetchall(self): return self._all

    class _Conn:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def cursor(self): return _Cur()
        def transaction(self): return self

    monkeypatch.setattr(emcp, "get_connection", lambda: _Conn())
    monkeypatch.setattr(
        emcp,
        "create_over_cap_approval",
        lambda _p, _qh, tot, cap, base: {
            "approval_token": "twg_appr_test",
            "approval_url": f"{base}/approve-agent-order/twg_appr_test",
            "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
        },
    )

    # 1. Missing quote_token
    with pytest.raises(ToolError, match="invalid_quote"):
        emcp.place_order_from_quote(principal, user, "", "200.00", True)

    # 2. Expired quote_token
    _add_quote("q_exp", user.id, Decimal("200.00"), expires_at=datetime.now(timezone.utc) - timedelta(seconds=5))
    with pytest.raises(ToolError, match="expired_quote"):
        emcp.place_order_from_quote(principal, user, "q_exp", "200.00", True)

    # 3. Cross-user quote_token
    _add_quote("q_other", other_user.id, Decimal("200.00"))
    with pytest.raises(ToolError, match="invalid_quote"):
        emcp.place_order_from_quote(principal, user, "q_other", "200.00", True)

    # 4. Mismatched acknowledge_total
    _add_quote("q_ok", user.id, Decimal("200.00"))
    with pytest.raises(ToolError, match="total_mismatch"):
        emcp.place_order_from_quote(principal, user, "q_ok", "199.00", True)

    # 5. Allergen guardrail block at place_order
    store["dish_allergens"] = ["peanut"]
    with pytest.raises(ToolError, match="safety_blocked"):
        emcp.place_order_from_quote(principal, user, "q_ok", "200.00", True)
    store["dish_allergens"] = []

    # 6. Valid order succeeds & consumes quote; replay is blocked!
    placed = emcp.place_order_from_quote(principal, user, "q_ok", "200.00", True)
    assert placed["status"] == "PLACED"
    assert store["orders"] == 1
    with pytest.raises(ToolError, match="replayed_quote"):
        emcp.place_order_from_quote(principal, user, "q_ok", "200.00", True)

    # 7. Over-cap order returns approval_required (never auto-places)
    big_items = [{"dish_id": "D1", "dish_name": "Masala Dosa", "unit_price": "200.00", "quantity": 1, "line_total": "200.00"}]
    big_hash = emcp._compute_cart_hash(cart_id, "R1", big_items, Decimal("900.00"))
    _add_quote("q_big", user.id, Decimal("900.00"), items_list=big_items, ch=big_hash)
    res_big = emcp.place_order_from_quote(principal, user, "q_big", "900.00", True)
    assert res_big["status"] == "approval_required"
    assert "/approve-agent-order/twg_appr_test" in res_big["approval_url"]
    assert store["orders"] == 1  # NOT placed!


def test_audit_sanitization_scope_denial_and_rate_limit(monkeypatch) -> None:
    mcp_auth.reset_grant_rate_limits()
    user = _user()
    limited_p = _principal(user, scopes=["catalog:read"])
    audits = []
    monkeypatch.setattr(
        emcp,
        "record_agent_audit",
        lambda p, tname, args, st, order_id=None: audits.append((tname, st, mcp_auth.sanitize_args_summary(args))),
    )
    tok = emcp.set_external_principal(limited_p)
    try:
        with pytest.raises(ToolError, match="insufficient_scope"):
            emcp.ext_place_order("twg_secret_quote", "200.00", True)
        assert audits[-1][0] == "place_order"
        assert audits[-1][1] == "denied"
        assert audits[-1][2]["quote_token"] == "[redacted]"
    finally:
        emcp.reset_external_principal(tok)

    # Rate limiter rejects after limit
    gid = uuid4()
    for _ in range(mcp_auth._WRITE_LIMIT_PER_MIN):
        mcp_auth.check_grant_rate_limit(gid, is_write=True)
    with pytest.raises(mcp_auth.MCPAuthError) as rl_exc:
        mcp_auth.check_grant_rate_limit(gid, is_write=True)
    assert rl_exc.value.status_code == 429
    mcp_auth.reset_grant_rate_limits()
