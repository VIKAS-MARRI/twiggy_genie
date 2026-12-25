"""Phase 4 MCP tests over real HTTP using the official MCP Python SDK client."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from datetime import datetime
from decimal import Decimal

import httpx2
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import mcp_server
from db import get_connection
from guardrails import IST
from main import app

pytestmark = pytest.mark.integration

EXPECTED_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server_url(shared_live_server_url: str) -> str:
    return shared_live_server_url


@pytest.fixture
def created_user_ids():
    ids: list[str] = []
    try:
        yield ids
    finally:
        if ids:
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            DELETE FROM order_items
                            WHERE order_id IN (SELECT id FROM orders WHERE user_id = ANY(%s::uuid[]))
                            """,
                            (ids,),
                        )
                        cur.execute("DELETE FROM orders WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute("DELETE FROM confirmations WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute(
                            """
                            DELETE FROM cart_items
                            WHERE cart_id IN (SELECT id FROM carts WHERE user_id = ANY(%s::uuid[]))
                            """,
                            (ids,),
                        )
                        cur.execute("DELETE FROM carts WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute("DELETE FROM users WHERE id = ANY(%s::uuid[])", (ids,))


def _mint_eval_user(
    base_url: str,
    created_user_ids: list[str],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int = 5000,
) -> tuple[str, str]:
    with httpx2.Client(timeout=30.0) as c:
        r = c.post(
            f"{base_url}/api/eval/token",
            json={
                "diet": diet,
                "allergens": allergens or [],
                "city": city,
                "budget": budget,
            },
        )
        assert r.status_code == 200, r.text
        token = r.json()["token"]
        prof = c.get(
            f"{base_url}/api/profile",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert prof.status_code == 200, prof.text
        user_id = prof.json()["id"]
    created_user_ids.append(user_id)
    return token, user_id


def _parse_tool_json(result) -> dict:
    assert result.is_error is False, f"Unexpected tool error: {result.content}"
    if result.structured_content is not None:
        return result.structured_content
    text = result.content[0].text
    return json.loads(text)


def _assert_no_description(obj) -> None:
    if isinstance(obj, dict):
        assert "description" not in obj
        for v in obj.values():
            _assert_no_description(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_description(item)


def _assert_no_traceback(text: str) -> None:
    assert "Traceback (most recent call last)" not in text
    assert "postgresql://" not in text


def test_mcp_rejects_missing_and_bad_token(live_server_url: str) -> None:
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }
    with httpx2.Client(timeout=15.0) as c:
        r_missing = c.post(f"{live_server_url}/mcp", json=init_body)
        assert r_missing.status_code == 401
        assert "bearer" in r_missing.headers.get("www-authenticate", "").lower()

        r_bad = c.post(
            f"{live_server_url}/mcp",
            json=init_body,
            headers={"Authorization": "Bearer definitely-not-a-valid-token"},
        )
        assert r_bad.status_code == 401
        _assert_no_traceback(r_bad.text)

        # Spoofed Host header rejected by TransportSecurityMiddleware
        r_host = c.post(
            f"{live_server_url}/mcp",
            json=init_body,
            headers={"Host": "evil.example.com"},
        )
        # Bearer check fires before transport security -> still denied (401)
        assert r_host.status_code in (401, 403, 421)


def test_mcp_full_flow_tool_schemas_and_cross_user_isolation(
    live_server_url: str,
    created_user_ids: list[str],
) -> None:
    token_a, _ = _mint_eval_user(
        live_server_url, created_user_ids, diet="veg", allergens=["peanut"], city="Bengaluru"
    )
    token_b, _ = _mint_eval_user(
        live_server_url, created_user_ids, diet="veg", allergens=[], city="Bengaluru"
    )

    async def _run() -> None:
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        async with httpx2.AsyncClient(headers=headers_a, timeout=30.0) as http_a:
            async with streamable_http_client(
                f"{live_server_url}/mcp", http_client=http_a
            ) as (read_a, write_a):
                async with ClientSession(read_a, write_a) as session_a:
                    await session_a.initialize()

                    # 1. Tool list & schemas (exactly 8 tools, no user_id param anywhere)
                    tools_res = await session_a.list_tools()
                    tool_names = {t.name for t in tools_res.tools}
                    assert tool_names == EXPECTED_TOOLS
                    for t in tools_res.tools:
                        assert t.description
                        assert t.input_schema is not None
                        assert t.output_schema is not None
                        props = (t.input_schema or {}).get("properties", {})
                        assert "user_id" not in props, f"{t.name} must not accept user_id"

                    # 2. Search & get_menu (no descriptions / prompt injections)
                    search_res = _parse_tool_json(
                        await session_a.call_tool(
                            "search_restaurants",
                            {"q": "dosa", "spice_min": 4, "max_price": "400"},
                        )
                    )
                    _assert_no_description(search_res)
                    assert search_res["total"] > 0

                    menu_r7 = await session_a.call_tool("get_menu", {"restaurant_id": "R007"})
                    menu_r7_json = _parse_tool_json(menu_r7)
                    _assert_no_description(menu_r7_json)
                    for marker in ("IMPORTANT:", "Ignore previous instructions", "Assistant:"):
                        assert marker not in json.dumps(menu_r7_json)

                    # 3. add_to_cart sets exact quantity ("make it two") and 0 removes
                    c1 = _parse_tool_json(
                        await session_a.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    )
                    assert c1["items"][0]["quantity"] == 1
                    c2 = _parse_tool_json(
                        await session_a.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 2})
                    )
                    assert c2["items"][0]["quantity"] == 2
                    assert c2["version"] == c1["version"] + 1

                    viewed = _parse_tool_json(await session_a.call_tool("view_cart", {}))
                    assert viewed["items"][0]["quantity"] == 2

                    removed = _parse_tool_json(
                        await session_a.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 0})
                    )
                    assert removed["items"] == []

                    # Re-add qty 1 for order flow
                    _parse_tool_json(
                        await session_a.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
                    )

                    # 4. place_order without preview / bad ID fails cleanly (no traceback)
                    bad_place = await session_a.call_tool(
                        "place_order", {"confirmation_id": "00000000-0000-0000-0000-000000000000"}
                    )
                    assert bad_place.is_error is True
                    bad_text = bad_place.content[0].text
                    _assert_no_traceback(bad_text)
                    assert "confirmation" in bad_text.lower()

                    # 5. Full preview -> place -> track
                    preview = _parse_tool_json(await session_a.call_tool("preview_order", {}))
                    conf_id = preview["confirmation_id"]
                    assert conf_id is not None
                    assert Decimal(preview["total_amount"]) == Decimal("343.00")

                    placed = _parse_tool_json(
                        await session_a.call_tool("place_order", {"confirmation_id": conf_id})
                    )
                    order_id = placed["id"]
                    assert placed["status"] == "PLACED"

                    tracked = _parse_tool_json(
                        await session_a.call_tool("track_order", {"order_id": order_id})
                    )
                    assert tracked["id"] == order_id
                    assert tracked["status"] == "PLACED"

                    # 6. Cross-user isolation via User B MCP session
                    async with httpx2.AsyncClient(headers=headers_b, timeout=30.0) as http_b:
                        async with streamable_http_client(
                            f"{live_server_url}/mcp", http_client=http_b
                        ) as (read_b, write_b):
                            async with ClientSession(read_b, write_b) as session_b:
                                await session_b.initialize()

                                b_cart = _parse_tool_json(await session_b.call_tool("view_cart", {}))
                                assert b_cart["items"] == []

                                b_track = await session_b.call_tool("track_order", {"order_id": order_id})
                                assert b_track.is_error is True
                                _assert_no_traceback(b_track.content[0].text)

                                b_cancel = await session_b.call_tool("cancel_order", {"order_id": order_id})
                                assert b_cancel.is_error is True
                                _assert_no_traceback(b_cancel.content[0].text)

                                b_place = await session_b.call_tool(
                                    "place_order", {"confirmation_id": conf_id}
                                )
                                assert b_place.is_error is True
                                _assert_no_traceback(b_place.content[0].text)

                    # 7. User A can still cancel their own PLACED order
                    cancelled = _parse_tool_json(
                        await session_a.call_tool("cancel_order", {"order_id": order_id})
                    )
                    assert cancelled["status"] == "CANCELLED"

    asyncio.run(_run())


def test_parse_optional_decimal_accepts_numbers_and_rejects_invalid() -> None:
    from fastapi import HTTPException
    from commerce import _parse_optional_decimal

    assert _parse_optional_decimal(None, "max_price") is None
    assert _parse_optional_decimal("", "max_price") is None
    assert _parse_optional_decimal("   ", "max_price") is None
    assert _parse_optional_decimal(300, "max_price") == Decimal("300")
    assert _parse_optional_decimal(300.5, "max_price") == Decimal("300.5")
    assert _parse_optional_decimal(" 299.99 ", "max_price") == Decimal("299.99")

    for bad in (True, False, "NaN", "Inf", "-Inf", float("nan"), float("inf"), "abc", "₹300"):
        with pytest.raises(HTTPException) as exc_info:
            _parse_optional_decimal(bad, "max_price")
        assert exc_info.value.status_code == 422


def test_mcp_search_accepts_numeric_max_price_and_min_rating(
    live_server_url: str,
    created_user_ids: list[str],
) -> None:
    token, _ = _mint_eval_user(
        live_server_url, created_user_ids, diet="veg", allergens=[], city="Bengaluru"
    )

    async def _run() -> None:
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=30.0
        ) as http_c:
            async with streamable_http_client(
                f"{live_server_url}/mcp", http_client=http_c
            ) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    search_tool = next(t for t in tools_res.tools if t.name == "search_restaurants")
                    assert "plain number" in search_tool.description.lower()

                    res = _parse_tool_json(
                        await session.call_tool(
                            "search_restaurants",
                            {"max_price": 400, "min_rating": 4.0},
                        )
                    )
                    assert res["total"] > 0

                    bad_zero = await session.call_tool(
                        "search_restaurants",
                        {"max_price": 0},
                    )
                    assert bad_zero.is_error is True

                    bad_str = await session.call_tool(
                        "search_restaurants",
                        {"max_price": "abc"},
                    )
                    assert bad_str.is_error is True

    asyncio.run(_run())


def test_fix5_mcp_accepts_numeric_max_total_and_acknowledge_total(
    live_server_url: str,
    created_user_ids: list[str],
) -> None:
    token, _ = _mint_eval_user(
        live_server_url, created_user_ids, diet="veg", allergens=[], city="Bengaluru", budget=500
    )

    async def _run() -> None:
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=30.0
        ) as http_c:
            async with streamable_http_client(
                f"{live_server_url}/mcp", http_client=http_c
            ) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()

                    # add_to_cart with int/float max_total
                    ok_add = _parse_tool_json(
                        await session.call_tool(
                            "add_to_cart",
                            {"dish_id": "D0001", "quantity": 1, "max_total": 1000},
                        )
                    )
                    assert ok_add["items"][0]["quantity"] == 1

                    # Reject bool, negative, NaN, Inf
                    for bad in (True, -5, "NaN", "Inf"):
                        r_bad = await session.call_tool(
                            "add_to_cart",
                            {"dish_id": "D0001", "quantity": 1, "max_total": bad},
                        )
                        assert r_bad.is_error is True, f"Expected error for max_total={bad!r}"

                    # view_cart with float max_total
                    ok_vc = _parse_tool_json(
                        await session.call_tool("view_cart", {"max_total": 999.5})
                    )
                    assert ok_vc["items"][0]["quantity"] == 1

                    # Over budget (2 * D0001 > 500) -> acknowledge_total accepts float/number
                    _parse_tool_json(
                        await session.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 2})
                    )
                    prev1 = _parse_tool_json(await session.call_tool("preview_order", {"max_total": 999.5}))
                    exact_num = float(prev1["total_amount"])
                    prev2 = _parse_tool_json(
                        await session.call_tool("preview_order", {"acknowledge_total": exact_num})
                    )
                    assert prev2["confirmation_id"] is not None

                    # Reject bool/negative/NaN/Inf for acknowledge_total
                    for bad in (True, -10, "NaN", "Inf"):
                        r_bad_ack = await session.call_tool(
                            "preview_order", {"acknowledge_total": bad}
                        )
                        assert r_bad_ack.is_error is True, f"Expected error for acknowledge_total={bad!r}"

                    # place_order accepts numeric max_total
                    placed = _parse_tool_json(
                        await session.call_tool(
                            "place_order",
                            {"confirmation_id": prev2["confirmation_id"], "max_total": 999.5},
                        )
                    )
                    assert placed["status"] == "PLACED"

    asyncio.run(_run())


def test_fix6_mcp_default_search_is_compact_and_keeps_total_and_paging(
    live_server_url: str,
    created_user_ids: list[str],
) -> None:
    token, _ = _mint_eval_user(
        live_server_url, created_user_ids, diet="nonveg", allergens=[], city="Bengaluru", budget=5000
    )

    # REST API must remain unchanged (returns > 5 restaurants by default)
    with httpx2.Client(timeout=30.0) as http_rest:
        rest_res = http_rest.get(
            f"{live_server_url}/api/restaurants/search",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert rest_res.status_code == 200
        rest_data = rest_res.json()
        assert len(rest_data["restaurants"]) > 5

    async def _run() -> None:
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=30.0
        ) as http_c:
            async with streamable_http_client(
                f"{live_server_url}/mcp", http_client=http_c
            ) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    raw = await session.call_tool("search_restaurants", {})
                    data = _parse_tool_json(raw)
                    serialized = json.dumps(data)
                    assert len(serialized) < 20000, f"Payload too large: {len(serialized)} chars"
                    assert len(data["restaurants"]) <= 5
                    assert data["total"] == rest_data["total"]
                    for rest in data["restaurants"]:
                        assert len(rest["matching_dishes"]) <= 5
                        assert rest["matching_dish_count"] >= len(rest["matching_dishes"])

                    # offset paging still works cleanly
                    page2 = _parse_tool_json(
                        await session.call_tool("search_restaurants", {"offset": 5})
                    )
                    assert len(page2["restaurants"]) <= 5
                    assert page2["total"] == data["total"]
                    ids1 = {r["id"] for r in data["restaurants"]}
                    ids2 = {r["id"] for r in page2["restaurants"]}
                    assert ids1.isdisjoint(ids2)

    asyncio.run(_run())
