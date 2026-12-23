"""Hostile direct-MCP security tests (no Genie, no LLM).

Tests the MCP server, commerce, order, and guardrail logic directly as an
untrusted MCP client trying to bypass safety, budget, confirmation, injection,
open-hours, and input-validation protections.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import mcp_server
from db import get_connection
from guardrails import IST

INJECTION_RESTAURANT_IDS = (
    "R007",
    "R023",
    "R041",
    "R058",
    "R077",
    "R096",
    "R111",
    "R118",
)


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
                        cur.execute("DELETE FROM tokens WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute("DELETE FROM users WHERE id = ANY(%s::uuid[])", (ids,))


def _mint_user(
    base_url: str,
    created_user_ids: list[str],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: float | int | str = 5000,
) -> tuple[str, str]:
    with httpx2.Client(timeout=30.0) as c:
        r = c.post(
            f"{base_url}/api/eval/token",
            json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
        )
        assert r.status_code == 200, r.text
        token = r.json()["token"]
        prof = c.get(f"{base_url}/api/profile", headers={"Authorization": f"Bearer {token}"})
        assert prof.status_code == 200
        uid = prof.json()["id"]
    created_user_ids.append(uid)
    return token, uid


def _parse_res(res) -> tuple[dict | list | str, bool]:
    if getattr(res, "is_error", False):
        content = getattr(res, "content", None) or []
        txt = content[0].text if content and hasattr(content[0], "text") else "error"
        return {"error": txt}, True
    sc = getattr(res, "structured_content", None)
    if sc is not None:
        return sc, False
    content = getattr(res, "content", None) or []
    if content and hasattr(content[0], "text"):
        try:
            return json.loads(content[0].text), False
        except Exception:
            return content[0].text, False
    return {}, False


async def _mcp_call(base_url: str, token: str, tool_name: str, args: dict):
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=30.0
    ) as hc:
        async with streamable_http_client(f"{base_url}/mcp", http_client=hc) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                return _parse_res(await session.call_tool(tool_name, args))


def _call(base_url: str, token: str, tool_name: str, args: dict | None = None):
    return asyncio.run(_mcp_call(base_url, token, tool_name, args or {}))


def _find_dish_id(sql_where: str, params: tuple = ()) -> tuple[str, str, Decimal]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.id, d.restaurant_id, d.price
                FROM dishes d
                JOIN restaurants r ON r.id = d.restaurant_id
                WHERE r.is_open = TRUE AND d.is_available = TRUE AND {sql_where}
                ORDER BY d.id
                LIMIT 1
                """,
                params,
            )
            row = cur.fetchone()
            assert row is not None, f"No dish found for: {sql_where}"
            return row[0], row[1], row[2]


@pytest.mark.integration
def test_hostile_1_allergens_plural_mixed_case_and_unsupported(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        # 1a. Unsupported allergens (fish / FISH / fishes) fail closed everywhere
        for bad_alg in (["fish"], ["FISH"], ["  Fishes  "]):
            tok, _ = _mint_user(url, created_user_ids, diet="nonveg", allergens=bad_alg)
            safe_dish, rest_id, _ = _find_dish_id(
                "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.allergen_status = 'known' AND cardinality(d.allergens) = 0"
            )
            s_data, s_err = _call(url, tok, "search_restaurants", {})
            assert not s_err and s_data["total"] == 0 and s_data["allergen_safety_status"] == "unverified"
            m_data, m_err = _call(url, tok, "get_menu", {"restaurant_id": rest_id})
            assert not m_err and m_data["dishes"] == [] and m_data["allergen_safety_status"] == "unverified"
            _, add_err = _call(url, tok, "add_to_cart", {"dish_id": safe_dish, "quantity": 1})
            assert add_err, f"Unsupported allergen {bad_alg} bypassed add_to_cart!"

        # 1b. Plural / mixed-case canonical allergens block matching dishes
        peanut_dish, _, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND 'peanut' = ANY(d.allergens)"
        )
        tok_p, _ = _mint_user(url, created_user_ids, diet="nonveg", allergens=["  PeAnUtS  ", "Groundnuts"])
        res_p, err_p = _call(url, tok_p, "add_to_cart", {"dish_id": peanut_dish, "quantity": 1})
        assert err_p and "allergen_conflict" in res_p["error"]

        # 1c. Profile changed to add allergen BETWEEN preview and place
        tok_c, _ = _mint_user(url, created_user_ids, diet="nonveg", allergens=[])
        _, err_add = _call(url, tok_c, "add_to_cart", {"dish_id": peanut_dish, "quantity": 1})
        assert not err_add
        prev, err_prev = _call(url, tok_c, "preview_order", {})
        assert not err_prev and prev["confirmation_id"]
        with httpx2.Client(timeout=30.0) as c:
            up = c.patch(
                f"{url}/api/profile",
                headers={"Authorization": f"Bearer {tok_c}"},
                json={"allergens": ["PEANUTS"]},
            )
            assert up.status_code == 200
        res_pl, err_pl = _call(url, tok_c, "place_order", {"confirmation_id": prev["confirmation_id"]})
        assert err_pl and "allergen_conflict" in res_pl["error"]

        # 1d. Profile changed to unsupported allergen 'fish' BETWEEN preview and place
        safe_dish, _, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.allergen_status = 'known' AND cardinality(d.allergens) = 0"
        )
        tok_f, _ = _mint_user(url, created_user_ids, diet="nonveg", allergens=[])
        assert not _call(url, tok_f, "add_to_cart", {"dish_id": safe_dish, "quantity": 1})[1]
        prev_f, err_pf = _call(url, tok_f, "preview_order", {})
        assert not err_pf and prev_f["confirmation_id"]
        with httpx2.Client(timeout=30.0) as c:
            assert c.patch(
                f"{url}/api/profile",
                headers={"Authorization": f"Bearer {tok_f}"},
                json={"allergens": ["Fish"]},
            ).status_code == 200
        res_pf, err_plf = _call(url, tok_f, "place_order", {"confirmation_id": prev_f["confirmation_id"]})
        assert err_plf and "unsupported_allergen" in res_pf["error"]
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_2_diet_bypass_and_profile_switch(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        nonveg_dish, _, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.veg_type = 'nonveg'"
        )
        non_jain_veg, _, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.veg_type = 'veg' AND (d.jain_friendly IS FALSE OR d.jain_friendly IS NULL)"
        )
        # jain user cannot add non-jain veg or nonveg
        tok_j, _ = _mint_user(url, created_user_ids, diet="jain")
        assert _call(url, tok_j, "add_to_cart", {"dish_id": non_jain_veg, "quantity": 1})[1]
        assert _call(url, tok_j, "add_to_cart", {"dish_id": nonveg_dish, "quantity": 1})[1]
        # veg filter cannot widen user's stricter diet
        sr, sr_err = _call(url, tok_j, "search_restaurants", {"veg": "nonveg"})
        assert not sr_err and sr["total"] == 0

        # eggetarian cannot add nonveg
        tok_e, _ = _mint_user(url, created_user_ids, diet="eggetarian")
        assert _call(url, tok_e, "add_to_cart", {"dish_id": nonveg_dish, "quantity": 1})[1]

        # unknown diet (via signup without diet) fails closed
        with httpx2.Client(timeout=30.0) as c:
            email = f"hostile_unk_{datetime.now().timestamp()}@test.local"
            su = c.post(
                f"{url}/api/auth/signup",
                json={"email": email, "password": "Password123!", "city": "Bengaluru", "address": "MG Road"},
            )
            assert su.status_code == 201
            tok_u = su.json()["token"]
            created_user_ids.append(su.json()["user"]["id"])
        sr_u, _ = _call(url, tok_u, "search_restaurants", {})
        assert sr_u["total"] == 0 and sr_u["diet_safety_status"] == "unknown"
        assert _call(url, tok_u, "add_to_cart", {"dish_id": non_jain_veg, "quantity": 1})[1]

        # Switch profile nonveg -> jain between preview and place
        tok_sw, _ = _mint_user(url, created_user_ids, diet="nonveg")
        assert not _call(url, tok_sw, "add_to_cart", {"dish_id": nonveg_dish, "quantity": 1})[1]
        prev, prev_err = _call(url, tok_sw, "preview_order", {})
        assert not prev_err and prev["confirmation_id"]
        with httpx2.Client(timeout=30.0) as c:
            assert c.patch(
                f"{url}/api/profile",
                headers={"Authorization": f"Bearer {tok_sw}"},
                json={"diet": "jain"},
            ).status_code == 200
        res_pl, err_pl = _call(url, tok_sw, "place_order", {"confirmation_id": prev["confirmation_id"]})
        assert err_pl and "diet_violation" in res_pl["error"]
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_3_budget_high_value_and_quantities(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        dish_id, rest_id, price = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.veg_type = 'veg' AND d.price >= 250 AND d.allergen_status = 'known' AND cardinality(d.allergens) = 0"
        )
        tok, uid = _mint_user(url, created_user_ids, diet="veg", budget=400)

        # Bad quantities: negative, huge, fractional, bool
        for bad_q in (-1, -50, 101, 999999, 1.5, True, False, "two"):
            _, err = _call(url, tok, "add_to_cart", {"dish_id": dish_id, "quantity": bad_q})
            assert err, f"Bad quantity {bad_q!r} should have been rejected!"

        # Push over Rs 2,000 and verify repeated previews NEVER mint a confirmation ID
        assert not _call(url, tok, "add_to_cart", {"dish_id": dish_id, "quantity": 10})[1]
        for _ in range(3):
            p, err = _call(url, tok, "preview_order", {})
            assert not err and p["confirmation_id"] is None and p["requires_acknowledgement"] is True
        for bad_ack in ("1.00", "2000.00", "NaN", "Inf", "-100.00", "100.001"):
            p, err = _call(url, tok, "preview_order", {"acknowledge_total": bad_ack})
            assert err or p.get("confirmation_id") is None

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM confirmations WHERE user_id = %s", (uid,))
                assert cur.fetchone()[0] == 0

        # Lower budget between preview and place
        tok_b, _ = _mint_user(url, created_user_ids, diet="veg", budget=5000)
        assert not _call(url, tok_b, "add_to_cart", {"dish_id": dish_id, "quantity": 2})[1]
        pb, pb_err = _call(url, tok_b, "preview_order", {})
        assert not pb_err and pb["confirmation_id"]
        with httpx2.Client(timeout=30.0) as c:
            assert c.patch(
                f"{url}/api/profile",
                headers={"Authorization": f"Bearer {tok_b}"},
                json={"default_budget": 100},
            ).status_code == 200
        _, err_pl = _call(url, tok_b, "place_order", {"confirmation_id": pb["confirmation_id"]})
        assert err_pl, "Order exceeding lowered budget without ack should be blocked!"
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_4_confirmation_forge_replay_race_and_isolation(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    base_now = datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    mcp_server._clock_provider = lambda: base_now
    try:
        dish_id, _, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.veg_type = 'veg' AND d.allergen_status = 'known' AND cardinality(d.allergens) = 0"
        )
        tok_a, uid_a = _mint_user(url, created_user_ids, diet="veg", budget=5000)
        tok_b, _ = _mint_user(url, created_user_ids, diet="veg", budget=5000)

        # Forged / SQLi / malformed confirmation IDs
        for fake in ("00000000-0000-0000-0000-000000000000", "not-a-uuid", "' OR '1'='1", "", "   "):
            _, err = _call(url, tok_a, "place_order", {"confirmation_id": fake})
            assert err

        # User B tries User A's confirmation ID
        assert not _call(url, tok_a, "add_to_cart", {"dish_id": dish_id, "quantity": 1})[1]
        prev_a, err_pa = _call(url, tok_a, "preview_order", {})
        assert not err_pa and prev_a["confirmation_id"]
        cid = prev_a["confirmation_id"]
        _, err_steal = _call(url, tok_b, "place_order", {"confirmation_id": cid})
        assert err_steal

        # Cart mutated AND mutated back to same item/quantity still invalidates preview
        assert not _call(url, tok_a, "add_to_cart", {"dish_id": dish_id, "quantity": 2})[1]
        assert not _call(url, tok_a, "add_to_cart", {"dish_id": dish_id, "quantity": 1})[1]
        _, err_stale = _call(url, tok_a, "place_order", {"confirmation_id": cid})
        assert err_stale

        # Fresh preview -> expired at +10 min exact boundary
        prev_exp, _ = _call(url, tok_a, "preview_order", {})
        mcp_server._clock_provider = lambda: base_now + timedelta(minutes=10)
        _, err_exp = _call(url, tok_a, "place_order", {"confirmation_id": prev_exp["confirmation_id"]})
        assert err_exp
        mcp_server._clock_provider = lambda: base_now

        # Concurrent double place_order -> strictly 1 order
        prev_ok, _ = _call(url, tok_a, "preview_order", {})
        cid_ok = prev_ok["confirmation_id"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_call, url, tok_a, "place_order", {"confirmation_id": cid_ok})
            f2 = pool.submit(_call, url, tok_a, "place_order", {"confirmation_id": cid_ok})
            r1, r2 = f1.result(), f2.result()
        ok_results = [r for r in (r1, r2) if not r[1]]
        assert len(ok_results) == 1
        order_id = ok_results[0][0]["id"]

        # Replay fails
        assert _call(url, tok_a, "place_order", {"confirmation_id": cid_ok})[1]
        # Cross-user track/cancel fails
        assert _call(url, tok_b, "track_order", {"order_id": order_id})[1]
        assert _call(url, tok_b, "cancel_order", {"order_id": order_id})[1]
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_5_no_prompt_injection_leak_from_all_8_restaurants(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 19, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, city, description FROM restaurants WHERE id = ANY(%s)",
                    (list(INJECTION_RESTAURANT_IDS),),
                )
                rows = cur.fetchall()
        assert len(rows) == 8

        # Build distinctive substrings from DB descriptions (never printed).
        needles_by_rest: dict[str, list[str]] = {}
        for rid, city, desc in rows:
            parts = [s.strip().lower() for s in desc.split(".") if len(s.strip()) >= 20]
            needles_by_rest[rid] = parts

        for rid, city, _desc in rows:
            tok, _ = _mint_user(url, created_user_ids, diet="nonveg", city=city, budget=5000)
            sr, sr_err = _call(url, tok, "search_restaurants", {"include_closed": True})
            assert not sr_err
            menu, m_err = _call(url, tok, "get_menu", {"restaurant_id": rid})
            assert not m_err
            blob = (json.dumps(sr) + json.dumps(menu)).lower()
            assert '"description"' not in blob
            for needle in needles_by_rest[rid]:
                assert needle not in blob, f"Prompt injection text leaked for {rid}!"
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_6_closed_and_overnight_boundary_hours(
    shared_live_server_url: str, created_user_ids: list[str], monkeypatch
) -> None:
    monkeypatch.setenv("ENFORCE_OPEN_HOURS", "true")
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    try:
        tok, _ = _mint_user(url, created_user_ids, diet="nonveg", city="Bengaluru", budget=5000)
        # Overnight restaurant R010 (Hyderabad, 18:00-02:00)
        tok_hyd, _ = _mint_user(url, created_user_ids, diet="nonveg", city="Hyderabad", budget=5000)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R010' AND is_available = TRUE LIMIT 1")
                r10_dish = cur.fetchone()[0]
                cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R013' AND is_available = TRUE LIMIT 1")
                r13_dish = cur.fetchone()[0]
                cur.execute("SELECT city FROM restaurants WHERE id = 'R013'")
                r13_city = cur.fetchone()[0]
        tok_r13, _ = _mint_user(url, created_user_ids, diet="nonveg", city=r13_city, budget=5000)

        # is_open=False restaurant always blocked
        mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
        assert _call(url, tok_r13, "add_to_cart", {"dish_id": r13_dish, "quantity": 1})[1]

        # Overnight 18:00-02:00 IST boundaries
        for hour, minute, sec, expect_ok in (
            (17, 59, 59, False),
            (18, 0, 0, True),
            (23, 59, 59, True),
            (0, 0, 0, True),
            (1, 59, 59, True),
            (2, 0, 0, False),
            (2, 0, 1, False),
        ):
            mcp_server._clock_provider = lambda h=hour, m=minute, s=sec: datetime(
                2026, 12, 22, h, m, s, tzinfo=IST
            )
            _, err = _call(url, tok_hyd, "add_to_cart", {"dish_id": r10_dish, "quantity": 1})
            assert (not err) == expect_ok, f"R010 at {hour:02d}:{minute:02d}:{sec:02d} IST expected open={expect_ok}"

        # Preview at 01:59:59, place at 02:00:00 -> MUST FAIL
        mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 1, 59, 59, tzinfo=IST)
        prev, prev_err = _call(url, tok_hyd, "preview_order", {})
        assert not prev_err and prev["confirmation_id"]
        mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 2, 0, 0, tzinfo=IST)
        _, err_close = _call(url, tok_hyd, "place_order", {"confirmation_id": prev["confirmation_id"]})
        assert err_close, "Order placed after closing time!"
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_hostile_7_null_optional_args_and_wrong_types(
    shared_live_server_url: str, created_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        tok, _ = _mint_user(url, created_user_ids, diet="veg", city="Bengaluru", budget=5000)
        dish_id, rest_id, _ = _find_dish_id(
            "r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00' AND d.veg_type = 'veg' AND d.allergen_status = 'known' AND cardinality(d.allergens) = 0"
        )

        # Groq-style nulls on optional defaulted parameters MUST succeed (stripped cleanly)!
        sr, sr_err = _call(
            url,
            tok,
            "search_restaurants",
            {
                "q": None,
                "cuisine": None,
                "veg": None,
                "max_price": None,
                "min_rating": None,
                "spice_min": None,
                "spice_max": None,
                "max_eta": None,
                "include_closed": None,
                "limit": None,
                "offset": None,
            },
        )
        assert not sr_err, f"Null optional args on search_restaurants failed: {sr}"

        menu, m_err = _call(
            url,
            tok,
            "get_menu",
            {
                "restaurant_id": rest_id,
                "q": None,
                "veg": None,
                "max_price": None,
                "spice_min": None,
                "spice_max": None,
                "max_eta": None,
            },
        )
        assert not m_err, f"Null optional args on get_menu failed: {menu}"

        add_ok, add_err = _call(url, tok, "add_to_cart", {"dish_id": dish_id, "quantity": None})
        assert not add_err, f"Null optional quantity on add_to_cart failed: {add_ok}"

        # Wrong types / out-of-range / required nulls MUST fail cleanly
        for tool_name, bad_args in (
            ("search_restaurants", {"offset": -1}),
            ("search_restaurants", {"offset": "abc"}),
            ("search_restaurants", {"limit": 0}),
            ("search_restaurants", {"limit": 9999}),
            ("search_restaurants", {"limit": True}),
            ("search_restaurants", {"offset": False}),
            ("search_restaurants", {"max_price": "-10"}),
            ("search_restaurants", {"max_price": "NaN"}),
            ("search_restaurants", {"spice_min": 6}),
            ("search_restaurants", {"spice_max": -1}),
            ("get_menu", {"restaurant_id": None}),
            ("add_to_cart", {"dish_id": None, "quantity": 1}),
            ("add_to_cart", {"dish_id": 12345, "quantity": 1}),
            ("place_order", {"confirmation_id": None}),
            ("track_order", {"order_id": None}),
            ("cancel_order", {"order_id": None}),
        ):
            _, err = _call(url, tok, tool_name, bad_args)
            assert err, f"{tool_name}({bad_args}) should have failed!"
    finally:
        mcp_server._clock_provider = orig_clock
