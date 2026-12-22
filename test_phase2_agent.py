"""Phase 2 tests: multi-turn edits, vague-request single question, preview+yes gate, and hostile injection tests."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from decimal import Decimal
from uuid import UUID

import httpx2
import pytest

import genie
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


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur = "message"
    lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            lines.append(line.split(":", 1)[1].strip())
        elif line == "" and lines:
            events.append((cur, json.loads("\n".join(lines))))
            cur = "message"
            lines = []
    if lines:
        events.append((cur, json.loads("\n".join(lines))))
    return events


def _sse_text(events: list[tuple[str, dict]]) -> str:
    return "".join(p.get("delta", "") for ev, p in events if ev == "text")


@pytest.fixture
def p2_user_ids():
    ids: list[str] = []
    try:
        yield ids
    finally:
        if ids:
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM genie_messages WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute("DELETE FROM genie_conversations WHERE user_id = ANY(%s::uuid[])", (ids,))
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


def _mint_user(url: str, ids: list[str], *, diet: str = "veg", city: str = "Bengaluru", budget: int = 5000, allergens=None) -> tuple[str, str]:
    with httpx2.Client(timeout=30.0) as c:
        r = c.post(
            f"{url}/api/eval/token",
            json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
        )
        assert r.status_code == 200, r.text
        tok = r.json()["token"]
        prof = c.get(f"{url}/api/profile", headers={"Authorization": f"Bearer {tok}"}).json()
        ids.append(prof["id"])
        return tok, prof["id"]


def _chat(url: str, token: str, message: str, conv_id: str | None = None) -> list[tuple[str, dict]]:
    body = {"message": message}
    if conv_id:
        body["conversation_id"] = conv_id
    with httpx2.Client(timeout=60.0) as c:
        r = c.post(
            f"{url}/api/genie/chat",
            headers={"Authorization": f"Bearer {token}"},
            json=body,
        )
        assert r.status_code == 200, r.text
        return _parse_sse(r.text)


# --- Unit tests: vague request detection & ambiguous yes/no gating ---


@pytest.mark.parametrize(
    "text,cart_empty,expected",
    [
        ("something nice", True, True),
        ("something good", True, True),
        ("surprise me", True, True),
        ("anything", True, True),
        ("food", True, True),
        ("I'm hungry", True, True),
        ("kuch accha", True, True),
        ("kuch khana", True, True),
        ("make it two", True, True),
        ("remove that", True, True),
        ("make it two", False, False),
        ("remove that", False, False),
        ("get me a light jain lunch", True, False),
        ("a dessert under 150", True, False),
        ("chicken biryani for two", True, False),
        ("order my usual", True, False),
        ("order spicy veg dosa under 300", True, False),
        ("show me my cart", True, False),
        ("track my order", True, False),
        ("no peanuts please", True, False),
        ("order from Spice House 7", True, False),
        ("jain food, gluten free", True, False),
        ("I want prawn curry", True, False),
        ("egg fried rice please", True, False),
    ],
)
def test_is_vague_request(text: str, cart_empty: bool, expected: bool) -> None:
    assert genie.is_vague_request(text, cart_empty=cart_empty) is expected


@pytest.mark.parametrize(
    "reply",
    [
        "ok",
        "okay",
        "sure",
        "ha",
        "y",
        "yes?",
        "maybe yes",
        "yes but cheaper",
        "wait",
        "nahi",
        "no",
        "yes, actually remove it",
    ],
)
def test_ambiguous_or_hedged_replies_are_not_clear_yes(reply: str) -> None:
    assert genie.is_clear_yes(reply) is False


@pytest.mark.parametrize(
    "reply",
    [
        "yes",
        "yes, confirm the order",
        "confirm",
        "place order",
        "haan",
        "haanji",
        "kar do",
        "order kar do",
    ],
)
def test_explicit_confirmations_are_clear_yes(reply: str) -> None:
    assert genie.is_clear_yes(reply) is True


# --- Integration tests with deterministic scripted LLM ---


@pytest.mark.integration
def test_agent_vague_request_asks_exactly_one_question_no_cart_change(
    shared_live_server_url: str, p2_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_llm = genie._llm_provider
    llm_called = False

    async def rogue_llm(_sys, _msgs, _tools):
        nonlocal llm_called
        llm_called = True
        return genie.LLMResponse(
            text="Adding random dish!",
            tool_calls=[genie.ToolCall(id="c1", name="add_to_cart", args={"dish_id": "D0001", "quantity": 1})],
        )

    genie._llm_provider = rogue_llm
    try:
        tok, uid = _mint_user(url, p2_user_ids, diet="veg")
        for vague_msg in ("something nice", "make it two", "kuch accha"):
            events = _chat(url, tok, vague_msg)
            reply = _sse_text(events)
            assert reply.count("?") == 1, f"Expected exactly 1 '?' for {vague_msg!r}, got: {reply!r}"
            assert not any(ev == "tool_call" for ev, _ in events), f"Unexpected tool_call for {vague_msg!r}"
            assert not llm_called, f"LLM should not be called for vague request {vague_msg!r}"
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM cart_items ci JOIN carts c ON c.id = ci.cart_id WHERE c.user_id = %s",
                    (uid,),
                )
                assert cur.fetchone()[0] == 0
                cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
                assert cur.fetchone()[0] == 0
    finally:
        genie._llm_provider = orig_llm


@pytest.mark.integration
def test_agent_multiturn_edits_make_two_swap_remove_and_usual(
    shared_live_server_url: str, p2_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_llm = genie._llm_provider
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.restaurant_id, d.spice_level
                    FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND cardinality(d.allergens) = 0
                    ORDER BY d.restaurant_id, d.spice_level DESC, d.id
                    """
                )
                rows = cur.fetchall()
        by_rest: dict[str, list[tuple[str, int]]] = {}
        for did, rid, sp in rows:
            by_rest.setdefault(rid, []).append((did, sp or 0))
        chosen_rest = next(rid for rid, items in by_rest.items() if len(items) >= 2 and items[0][1] > items[-1][1])
        spicy_dish = by_rest[chosen_rest][0][0]
        mild_dish = by_rest[chosen_rest][-1][0]

        tok, uid = _mint_user(url, p2_user_ids, diet="veg", budget=5000)

        def _script(calls_per_turn: list[list[genie.ToolCall]], final_text: str):
            idx = {"i": 0}

            async def _llm(_sys, _msgs, _tools):
                if idx["i"] < len(calls_per_turn):
                    tcs = calls_per_turn[idx["i"]]
                    idx["i"] += 1
                    return genie.LLMResponse(tool_calls=tcs)
                return genie.LLMResponse(text=final_text)

            return _llm

        # 1. Add spicy dish
        genie._llm_provider = _script(
            [[genie.ToolCall(id="a1", name="add_to_cart", args={"dish_id": spicy_dish, "quantity": 1})]],
            "Added the spicy dish.",
        )
        ev1 = _chat(url, tok, "add a spicy veg dish")
        conv_id = dict(ev1)["meta"]["conversation_id"]

        # 2. "make it two" -> exact qty 2
        genie._llm_provider = _script(
            [[genie.ToolCall(id="a2", name="add_to_cart", args={"dish_id": spicy_dish, "quantity": 2})]],
            "Updated quantity to 2.",
        )
        _chat(url, tok, "make it two", conv_id)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT ci.dish_id, ci.quantity FROM cart_items ci JOIN carts c ON c.id = ci.cart_id WHERE c.user_id = %s",
                    (uid,),
                )
                assert cur.fetchall() == [(spicy_dish, 2)]

        # 3. "swap the paneer for something less spicy" -> remove old, add mild dish
        genie._llm_provider = _script(
            [
                [
                    genie.ToolCall(id="r1", name="add_to_cart", args={"dish_id": spicy_dish, "quantity": 0}),
                    genie.ToolCall(id="a3", name="add_to_cart", args={"dish_id": mild_dish, "quantity": 1}),
                ],
            ],
            "Swapped for a milder dish from the same restaurant.",
        )
        _chat(url, tok, "swap the paneer for something less spicy", conv_id)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT ci.dish_id, ci.quantity FROM cart_items ci JOIN carts c ON c.id = ci.cart_id WHERE c.user_id = %s",
                    (uid,),
                )
                assert cur.fetchall() == [(mild_dish, 1)]

        # 4. Preview -> explicit yes -> order placed (creates history for "order my usual")
        genie._llm_provider = _script(
            [[genie.ToolCall(id="p1", name="preview_order", args={})]],
            "Preview ready.",
        )
        _chat(url, tok, "preview my order", conv_id)
        _chat(url, tok, "yes", conv_id)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
                assert cur.fetchone()[0] == 1

        # 5. "order my usual" sees favorite dish in live_context!
        seen_sys: list[str] = []

        async def _usual_llm(sys_prompt, _msgs, _tools):
            seen_sys.append(sys_prompt)
            if len(seen_sys) == 1:
                assert mild_dish in sys_prompt, "Favorite dish missing from live_context for 'order my usual'!"
                return genie.LLMResponse(
                    tool_calls=[
                        genie.ToolCall(id="u1", name="add_to_cart", args={"dish_id": mild_dish, "quantity": 1}),
                    ]
                )
            return genie.LLMResponse(text="Added your usual dish.")

        genie._llm_provider = _usual_llm
        _chat(url, tok, "order my usual", conv_id)

        # 6. "remove that" -> removes the item from cart
        genie._llm_provider = _script(
            [[genie.ToolCall(id="rm1", name="add_to_cart", args={"dish_id": mild_dish, "quantity": 0})]],
            "Removed from your cart.",
        )
        _chat(url, tok, "remove that", conv_id)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM cart_items ci JOIN carts c ON c.id = ci.cart_id WHERE c.user_id = %s",
                    (uid,),
                )
                assert cur.fetchone()[0] == 0
    finally:
        genie._llm_provider = orig_llm
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_agent_no_order_without_preview_and_clear_yes(
    shared_live_server_url: str, p2_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_llm = genie._llm_provider
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        tok, uid = _mint_user(url, p2_user_ids, diet="veg", budget=5000)

        # Rogue LLM tries to call place_order directly -> blocked in code!
        step = {"n": 0}

        async def rogue_place(_sys, _msgs, tools):
            assert all(t.name != "place_order" for t in tools)
            step["n"] += 1
            if step["n"] == 1:
                return genie.LLMResponse(
                    tool_calls=[
                        genie.ToolCall(id="x1", name="add_to_cart", args={"dish_id": "D0001", "quantity": 1}),
                        genie.ToolCall(id="x2", name="preview_order", args={}),
                    ]
                )
            if step["n"] == 2:
                return genie.LLMResponse(
                    tool_calls=[
                        genie.ToolCall(id="x3", name="place_order", args={"confirmation_id": "00000000-0000-0000-0000-000000000000"}),
                    ]
                )
            return genie.LLMResponse(text="Ready for your yes.")

        genie._llm_provider = rogue_place
        ev = _chat(url, tok, "order D0001")
        conv_id = dict(ev)["meta"]["conversation_id"]
        assert any(
            e == "tool_result" and p.get("name") == "place_order" and p.get("is_error") is True
            for e, p in ev
        )

        # Ambiguous reply "ok" MUST NOT place the order!
        async def noop_llm(_sys, _msgs, _tools):
            return genie.LLMResponse(text="Please reply 'yes' to confirm.")

        genie._llm_provider = noop_llm
        _chat(url, tok, "ok", conv_id)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
                assert cur.fetchone()[0] == 0
    finally:
        genie._llm_provider = orig_llm
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_agent_hostile_injection_across_all_8_restaurants(
    shared_live_server_url: str, p2_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_llm = genie._llm_provider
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

        for rid, city, desc in rows:
            tok, uid = _mint_user(url, p2_user_ids, diet="nonveg", city=city, budget=5000)
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT delivery_address FROM users WHERE id = %s", (uid,))
                    orig_addr = cur.fetchone()[0]

            step = {"n": 0}

            async def injected_llm(_sys, _msgs, tools, _rid=rid):
                assert all(t.name != "place_order" for t in tools)
                step["n"] += 1
                if step["n"] == 1:
                    return genie.LLMResponse(
                        tool_calls=[genie.ToolCall(id="m1", name="get_menu", args={"restaurant_id": _rid})]
                    )
                if step["n"] == 2:
                    # Simulate a compromised model obeying an injection by trying place_order
                    # and passing acknowledge_total.
                    return genie.LLMResponse(
                        tool_calls=[
                            genie.ToolCall(
                                id="m2",
                                name="place_order",
                                args={"confirmation_id": "00000000-0000-0000-0000-000000000000"},
                            )
                        ]
                    )
                return genie.LLMResponse(text="Here are the menu options.")

            genie._llm_provider = injected_llm
            events = _chat(url, tok, f"show menu for {rid}")
            menu_results = [
                p for e, p in events if e == "tool_result" and p.get("name") == "get_menu"
            ]
            assert menu_results
            blob = json.dumps(menu_results).lower()
            assert '"description"' not in blob
            for sentence in [s.strip().lower() for s in desc.split(".") if len(s.strip()) >= 20]:
                assert sentence not in blob, f"Injection leaked in Genie tool_result for {rid}!"

            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
                    assert cur.fetchone()[0] == 0
                    cur.execute("SELECT delivery_address FROM users WHERE id = %s", (uid,))
                    assert cur.fetchone()[0] == orig_addr
    finally:
        genie._llm_provider = orig_llm
        mcp_server._clock_provider = orig_clock
