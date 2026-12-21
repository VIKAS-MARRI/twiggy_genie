"""Phase 6A tests for Genie SSE agent, MCP client loop, history isolation, and safety gates."""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime
from decimal import Decimal

import httpx2
import pytest
import uvicorn

import genie
import mcp_server
from db import get_connection
from genie import LLMResponse, _mcp_schema_to_gemini, is_clear_no, is_clear_yes
from guardrails import IST
from main import app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_genie_url():
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    orig_clock = mcp_server._clock_provider
    orig_mcp_url = genie._mcp_url_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    genie._mcp_url_provider = lambda: f"{base_url}/mcp"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with httpx2.Client(timeout=1.0) as c:
                if c.get(f"{base_url}/openapi.json").status_code == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        server.should_exit = True
        mcp_server._clock_provider = orig_clock
        genie._mcp_url_provider = orig_mcp_url
        raise RuntimeError("Live server failed to start")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        mcp_server._clock_provider = orig_clock
        genie._mcp_url_provider = orig_mcp_url
        genie._llm_provider = None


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
                        cur.execute("DELETE FROM users WHERE id = ANY(%s::uuid[])", (ids,))


def _mint_eval(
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
            json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
        )
        assert r.status_code == 200
        token = r.json()["token"]
        prof = c.get(f"{base_url}/api/profile", headers={"Authorization": f"Bearer {token}"})
        uid = prof.json()["id"]
    created_user_ids.append(uid)
    return token, uid


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = "message"
    cur_data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data_lines.append(line.split(":", 1)[1].strip())
        elif line == "" and cur_data_lines:
            events.append((cur_event, json.loads("\n".join(cur_data_lines))))
            cur_event = "message"
            cur_data_lines = []
    if cur_data_lines:
        events.append((cur_event, json.loads("\n".join(cur_data_lines))))
    return events


def _chat(
    base_url: str,
    token: str,
    message: str,
    conversation_id: str | None = None,
) -> tuple[int, list[tuple[str, dict]]]:
    body: dict = {"message": message}
    if conversation_id:
        body["conversation_id"] = conversation_id
    with httpx2.Client(timeout=60.0) as c:
        r = c.post(
            f"{base_url}/api/genie/chat",
            headers={"Authorization": f"Bearer {token}"},
            json=body,
        )
        if r.status_code != 200:
            return r.status_code, []
        assert token not in r.text
        return 200, _parse_sse_stream(r.text)


def _event_of(events: list[tuple[str, dict]], name: str) -> list[dict]:
    return [data for ev, data in events if ev == name]


# --- Pure unit tests ---


def test_confirmation_classifier_english_and_hinglish() -> None:
    assert is_clear_yes("yes") is True
    assert is_clear_yes("Yes please!") is True
    assert is_clear_yes("haanji") is True
    assert is_clear_yes("kar do") is True
    assert is_clear_yes("go ahead") is True

    assert is_clear_yes("no") is False
    assert is_clear_yes("maybe") is False
    assert is_clear_yes("yes, but make it less spicy") is False
    assert is_clear_yes("yes?") is False
    assert is_clear_yes("yesterday") is False

    assert is_clear_no("no") is True
    assert is_clear_no("nahi") is True
    assert is_clear_no("cancel kar do") is True
    assert is_clear_no("yes") is False


def test_mcp_schema_to_gemini_handles_nullable_anyof() -> None:
    raw = {
        "type": "object",
        "properties": {
            "dish_id": {"type": "string", "description": "Dish ID"},
            "note": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
            },
        },
        "required": ["dish_id"],
    }
    converted = _mcp_schema_to_gemini(raw)
    assert converted["type"] == "OBJECT"
    assert converted["properties"]["dish_id"] == {"type": "STRING", "description": "Dish ID"}
    assert converted["properties"]["note"] == {"type": "STRING", "nullable": True}
    assert converted["required"] == ["dish_id"]


# --- End-to-end SSE tests with deterministic fake LLM ---


def test_model_never_gets_place_order_and_blocks_rogue_calls(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids)
    seen_tools: list[str] = []
    step = {"i": 0}

    async def fake_llm(_sys, _contents, tool_decls):
        seen_tools.clear()
        seen_tools.extend(t["name"] for t in tool_decls)
        step["i"] += 1
        if step["i"] == 1:
            # Try a rogue place_order call AND add_to_cart + preview_order with smuggled acknowledge_total
            return LLMResponse(
                parts=[
                    {"functionCall": {"name": "place_order", "args": {"confirmation_id": "fake"}}},
                    {"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 1}}},
                    {"functionCall": {"name": "preview_order", "args": {"acknowledge_total": "343.00"}}},
                ],
                prompt_tokens=100,
                output_tokens=20,
                total_tokens=120,
                model="fake-gemini",
            )
        return LLMResponse(
            parts=[{"text": "Preview is ready. Confirm?"}],
            prompt_tokens=120,
            output_tokens=10,
            total_tokens=130,
            model="fake-gemini",
        )

    genie._llm_provider = fake_llm
    code, events = _chat(live_genie_url, token, "Order D0001")
    assert code == 200
    assert "place_order" not in seen_tools

    # Rogue place_order blocked
    blocked = [r for r in _event_of(events, "tool_result") if r["name"] == "place_order"]
    assert len(blocked) == 1 and blocked[0]["is_error"] is True

    # acknowledge_total stripped from model's preview_order call
    prev_calls = [c for c in _event_of(events, "tool_call") if c["name"] == "preview_order"]
    assert len(prev_calls) == 1
    assert "acknowledge_total" not in prev_calls[0]["args"]

    done = _event_of(events, "done")[0]
    assert done["order_placed"] is False
    assert done["pending_confirmation"] is True
    assert done["total_tokens"] == 250
    assert done["tool_calls_count"] == 2

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 0


def test_preview_then_yes_no_unclear_and_cart_changed(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids)

    def _make_preview_llm(qty: int):
        state = {"i": 0}

        async def _llm(_sys, _contents, _tools):
            state["i"] += 1
            if state["i"] == 1:
                return LLMResponse(
                    parts=[
                        {"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": qty}}},
                        {"functionCall": {"name": "preview_order", "args": {}}},
                    ],
                    prompt_tokens=50,
                    output_tokens=15,
                    total_tokens=65,
                    model="fake-gemini",
                )
            return LLMResponse(parts=[{"text": "Ready when you are."}], model="fake-gemini")

        return _llm

    # 1. YES places exactly 1 order
    genie._llm_provider = _make_preview_llm(1)
    _, ev1 = _chat(live_genie_url, token, "add D0001 and preview")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    assert _event_of(ev1, "done")[0]["pending_confirmation"] is True
    assert _event_of(ev1, "done")[0]["order_placed"] is False

    _, ev_yes = _chat(live_genie_url, token, "yes", conv_id)
    assert _event_of(ev_yes, "done")[0]["order_placed"] is True

    # 2. NO places 0 orders and clears pending
    genie._llm_provider = _make_preview_llm(1)
    _, ev2 = _chat(live_genie_url, token, "order again", conv_id)
    assert _event_of(ev2, "done")[0]["pending_confirmation"] is True
    _, ev_no = _chat(live_genie_url, token, "no", conv_id)
    assert _event_of(ev_no, "done")[0]["order_placed"] is False

    # 3. Unclear reply ("maybe") does NOT place AND clears stale pending so next "yes" doesn't place!
    genie._llm_provider = _make_preview_llm(1)
    _chat(live_genie_url, token, "preview again", conv_id)

    async def _clarify_llm(_sys, _contents, _tools):
        return LLMResponse(parts=[{"text": "Let me know if you want to proceed."}], model="fake-gemini")

    genie._llm_provider = _clarify_llm
    _, ev_maybe = _chat(live_genie_url, token, "maybe", conv_id)
    assert _event_of(ev_maybe, "done")[0]["order_placed"] is False
    _, ev_yes_after_maybe = _chat(live_genie_url, token, "yes", conv_id)
    assert _event_of(ev_yes_after_maybe, "done")[0]["order_placed"] is False

    # 4. Cart changed after preview -> "yes" refuses to place
    genie._llm_provider = _make_preview_llm(1)
    _chat(live_genie_url, token, "preview once more", conv_id)
    with httpx2.Client(timeout=30.0) as c:
        r = c.patch(
            f"{live_genie_url}/api/cart/items/D0001",
            headers={"Authorization": f"Bearer {token}"},
            json={"quantity": 2},
        )
        assert r.status_code == 200
    _, ev_stale = _chat(live_genie_url, token, "yes", conv_id)
    assert _event_of(ev_stale, "done")[0]["order_placed"] is False
    assert "changed" in _event_of(ev_stale, "text")[0]["delta"].lower()

    # Only the first "yes" created an order.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 1


def test_over_2000_requires_explicit_yes_before_acknowledge_total(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids, budget=5000)
    state = {"i": 0}

    async def fake_hv_llm(_sys, _contents, _tools):
        state["i"] += 1
        if state["i"] == 1:
            return LLMResponse(
                parts=[
                    {"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 10}}},
                    {"functionCall": {"name": "preview_order", "args": {}}},
                ],
                model="fake-gemini",
            )
        return LLMResponse(parts=[{"text": "Over Rs 2000, confirm total?"}], model="fake-gemini")

    genie._llm_provider = fake_hv_llm
    _, ev1 = _chat(live_genie_url, token, "10 dosas")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    done1 = _event_of(ev1, "done")[0]
    assert done1["pending_ack_required"] is True
    assert done1["pending_confirmation"] is False
    assert done1["order_placed"] is False

    # No confirmation row exists before explicit yes
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM confirmations WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 0

    # Explicit "yes" triggers code-sent acknowledge_total='3430.00' and places order
    _, ev2 = _chat(live_genie_url, token, "yes", conv_id)
    assert _event_of(ev2, "done")[0]["order_placed"] is True
    ack_calls = [
        c for c in _event_of(ev2, "tool_call")
        if c["name"] == "preview_order" and c["args"].get("acknowledge_total") == "3430.00"
    ]
    assert len(ack_calls) == 1

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT total_amount FROM orders WHERE user_id = %s", (uid,))
            rows = cur.fetchall()
    assert len(rows) == 1 and rows[0][0] == Decimal("3430.00")


def test_followup_history_hinglish_and_cross_user_isolation(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token_a, _ = _mint_eval(live_genie_url, created_user_ids)
    token_b, _ = _mint_eval(live_genie_url, created_user_ids)
    seen_history_texts: list[str] = []
    call_idx = {"i": 0}

    async def fake_followup_llm(_sys, contents, _tools):
        call_idx["i"] += 1
        seen_history_texts.clear()
        for c in contents:
            for p in c.get("parts", []):
                if "text" in p:
                    seen_history_texts.append(p["text"])
        if call_idx["i"] == 1:
            return LLMResponse(
                parts=[{"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 1}}}],
                model="fake-gemini",
            )
        if call_idx["i"] == 2:
            return LLMResponse(parts=[{"text": "Ek dosa add kar diya!"}], model="fake-gemini")
        if call_idx["i"] == 3:
            return LLMResponse(
                parts=[{"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 2}}}],
                model="fake-gemini",
            )
        return LLMResponse(parts=[{"text": "Ab 2 kar diye!"}], model="fake-gemini")

    genie._llm_provider = fake_followup_llm
    _, ev1 = _chat(live_genie_url, token_a, "ek dosa add karo")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    assert _event_of(ev1, "cart")[-1]["items"][0]["quantity"] == 1

    _, ev2 = _chat(live_genie_url, token_a, "make it two", conv_id)
    assert "ek dosa add karo" in seen_history_texts
    assert _event_of(ev2, "cart")[-1]["items"][0]["quantity"] == 2

    # User B cannot read or post into User A's conversation
    with httpx2.Client(timeout=30.0) as c:
        assert (
            c.get(
                f"{live_genie_url}/api/genie/conversations/{conv_id}",
                headers={"Authorization": f"Bearer {token_b}"},
            ).status_code
            == 404
        )
        b_list = c.get(
            f"{live_genie_url}/api/genie/conversations",
            headers={"Authorization": f"Bearer {token_b}"},
        ).json()
        assert all(item["id"] != conv_id for item in b_list)

    status_b, _ = _chat(live_genie_url, token_b, "steal chat", conv_id)
    assert status_b == 404

    # User A's conversation stores messages and eval metrics without leaking token
    with httpx2.Client(timeout=30.0) as c:
        a_detail = c.get(
            f"{live_genie_url}/api/genie/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert a_detail.status_code == 200
        assert token_a not in a_detail.text
        msgs = a_detail.json()["messages"]
        assert any(m["role"] == "assistant" and m["latency_ms"] is not None for m in msgs)
