"""Phase 6A tests for Genie provider layer, tool conversion, safety gates, and SSE agent."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx2
import pytest

import genie
from db import get_connection
from genie import (
    LLMResponse,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnMessage,
    is_clear_no,
    is_clear_yes,
    mcp_schema_to_gemini,
    mcp_schema_to_openai,
    messages_to_gemini_contents,
    messages_to_openai_messages,
    parse_gemini_response,
    parse_model_target,
    parse_openai_response,
)


@pytest.fixture(scope="module")
def live_genie_url(shared_live_server_url: str):
    orig_mono = genie._monotonic_fn
    # Keep fake-model integration tests immune to transient Neon latency spikes
    # hitting the 45s production turn cap (production TURN_TIMEOUT_SECONDS is unchanged).
    genie._monotonic_fn = lambda: 100.0
    try:
        yield shared_live_server_url
    finally:
        genie._llm_provider = None
        genie._monotonic_fn = orig_mono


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


def _ok_gemini_json(parts: list[dict], total_tokens: int = 42) -> dict:
    return {
        "candidates": [{"content": {"parts": parts}}],
        "usageMetadata": {
            "promptTokenCount": total_tokens - 10,
            "candidatesTokenCount": 10,
            "totalTokenCount": total_tokens,
        },
    }


def _ok_groq_json(
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    total_tokens: int = 55,
) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg}],
        "usage": {
            "prompt_tokens": total_tokens - 15,
            "completion_tokens": 15,
            "total_tokens": total_tokens,
        },
    }


# --- Pure unit tests (no DB, no real network) ---


def test_index_html_served_at_root_and_follows_security_rules() -> None:
    from fastapi.testclient import TestClient
    from main import app

    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    html = r.text
    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "new EventSource",
        "localStorage",
    ):
        assert forbidden not in html, f"Forbidden pattern found in index.html: {forbidden}"
    assert "sessionStorage" in html
    assert "textContent" in html
    assert "Authorization" in html
    assert 'sendMessage("yes")' in html
    assert "Ek veg dosa" in html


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


def test_tool_schema_conversion_gemini_and_openai() -> None:
    raw = {
        "type": "object",
        "properties": {
            "dish_id": {"type": "string", "description": "Dish ID"},
            "quantity": {"type": "integer"},
            "note": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
            },
        },
        "required": ["dish_id"],
    }
    gem = mcp_schema_to_gemini(raw)
    assert gem["type"] == "OBJECT"
    assert gem["properties"]["dish_id"] == {"type": "STRING", "description": "Dish ID"}
    assert gem["properties"]["quantity"] == {"type": "INTEGER"}
    assert gem["properties"]["note"] == {"type": "STRING", "nullable": True}
    assert gem["required"] == ["dish_id"]

    oai = mcp_schema_to_openai(raw)
    assert oai["type"] == "object"
    assert oai["properties"]["dish_id"] == {"type": "string", "description": "Dish ID"}
    assert oai["properties"]["quantity"] == {"type": "integer"}
    assert oai["properties"]["note"] == {"type": ["string", "null"]}
    assert oai["required"] == ["dish_id"]


def test_tool_call_and_result_conversion_both_ways() -> None:
    # 1. Gemini response -> canonical -> OpenAI/Groq request (cross-provider fallback)
    gem_raw = _ok_gemini_json(
        [
            {"functionCall": {"name": "search_restaurants", "args": {"q": "dosa", "veg": "veg"}}},
        ],
        total_tokens=40,
    )
    gem_parsed = parse_gemini_response(gem_raw, "gemini-3.5-flash-lite")
    assert gem_parsed.provider == "gemini"
    assert gem_parsed.model == "gemini-3.5-flash-lite"
    assert len(gem_parsed.tool_calls) == 1
    gem_tc = gem_parsed.tool_calls[0]
    assert gem_tc.name == "search_restaurants"
    assert gem_tc.args == {"q": "dosa", "veg": "veg"}

    history_from_gemini = [
        TurnMessage(role="user", text="Find dosa"),
        TurnMessage(
            role="assistant",
            text=gem_parsed.text or None,
            tool_calls=gem_parsed.tool_calls,
            raw_gemini_parts=gem_parsed.raw_gemini_parts,
        ),
        TurnMessage(
            role="tool",
            tool_results=[
                ToolResult(
                    call_id=gem_tc.id,
                    name="search_restaurants",
                    payload={"total": 2},
                    is_error=False,
                )
            ],
        ),
    ]
    oai_msgs = messages_to_openai_messages("sys", history_from_gemini)
    assert oai_msgs[0] == {"role": "system", "content": "sys"}
    assert oai_msgs[1] == {"role": "user", "content": "Find dosa"}
    assert oai_msgs[2]["role"] == "assistant"
    assert oai_msgs[2]["tool_calls"][0]["id"] == gem_tc.id
    assert oai_msgs[2]["tool_calls"][0]["function"]["name"] == "search_restaurants"
    assert json.loads(oai_msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"q": "dosa", "veg": "veg"}
    assert oai_msgs[3]["role"] == "tool"
    assert oai_msgs[3]["tool_call_id"] == gem_tc.id
    assert json.loads(oai_msgs[3]["content"]) == {"untrusted_data": {"total": 2}, "is_error": False}

    # 2. Groq/OpenAI response -> canonical -> Gemini request (reverse direction)
    groq_raw = _ok_groq_json(
        content=None,
        tool_calls=[
            {
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "add_to_cart", "arguments": '{"dish_id": "D2101", "quantity": 2}'},
            }
        ],
        total_tokens=60,
    )
    groq_parsed = parse_openai_response(groq_raw, "openai/gpt-oss-120b", provider="groq")
    assert groq_parsed.provider == "groq"
    assert groq_parsed.model == "openai/gpt-oss-120b"
    assert len(groq_parsed.tool_calls) == 1
    assert groq_parsed.tool_calls[0].id == "call_abc123"
    assert groq_parsed.tool_calls[0].args == {"dish_id": "D2101", "quantity": 2}

    history_from_groq = [
        TurnMessage(role="user", text="make it two"),
        TurnMessage(role="assistant", tool_calls=groq_parsed.tool_calls),
        TurnMessage(
            role="tool",
            tool_results=[
                ToolResult(
                    call_id="call_abc123",
                    name="add_to_cart",
                    payload={"version": 3, "subtotal": "544.00"},
                    is_error=False,
                )
            ],
        ),
    ]
    gem_contents = messages_to_gemini_contents(history_from_groq)
    assert gem_contents[0] == {"role": "user", "parts": [{"text": "make it two"}]}
    # Groq tool calls lack Gemini's thoughtSignature, so they must be flattened
    # to plain text + untrusted-data context to prevent HTTP 400 on Gemini fallback.
    assert "functionCall" not in json.dumps(gem_contents[1])
    assert gem_contents[1]["role"] == "model"
    assert "add_to_cart" in gem_contents[1]["parts"][0]["text"]
    assert '{"dish_id":"D2101","quantity":2}' in gem_contents[1]["parts"][0]["text"]
    assert "functionResponse" not in json.dumps(gem_contents[2])
    assert gem_contents[2]["role"] == "user"
    assert "untrusted JSON data" in gem_contents[2]["parts"][0]["text"]
    assert '"subtotal":"544.00"' in gem_contents[2]["parts"][0]["text"]

    # 3. Signed Gemini tool calls stay native functionCall + functionResponse.
    signed_part = {
        "functionCall": {"name": "search_restaurants", "args": {"veg": "veg"}},
        "thoughtSignature": "sig_abc123",
    }
    signed_history = [
        TurnMessage(role="user", text="find veg"),
        TurnMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="gemini_call_0",
                    name="search_restaurants",
                    args={"veg": "veg"},
                    raw_gemini_part=signed_part,
                )
            ],
            raw_gemini_parts=[signed_part],
        ),
        TurnMessage(
            role="tool",
            tool_results=[
                ToolResult(
                    call_id="gemini_call_0",
                    name="search_restaurants",
                    payload={"total": 1},
                    is_error=False,
                )
            ],
        ),
    ]
    native = messages_to_gemini_contents(signed_history)
    assert native[1] == {"role": "model", "parts": [signed_part]}
    assert "functionResponse" in native[2]["parts"][0]


def test_compact_tool_results_and_hard_char_cap() -> None:
    search_payload = {
        "city": "Bengaluru",
        "total": 20,
        "warnings": [],
        "restaurants": [
            {
                "id": f"R{i:03d}",
                "name": f"Spice House {i} " + ("Extra " * 4),
                "cuisine": "South Indian",
                "rating": "4.5",
                "open_hours": "09:00-23:00",
                "is_open": True,
                "is_open_now": True,
                "distance_km": 2.5,
                "travel_minutes": 10,
                "min_eta_minutes": 25,
                "min_matching_price": "180.00",
                "matching_dishes": [
                    {
                        "id": f"D{i:02d}{j:02d}",
                        "name": f"Masala Dosa Variant {j}",
                        "veg_type": "veg",
                        "jain_friendly": True,
                        "spice_level": 2,
                        "price": "180.00",
                        "prep_minutes": 15,
                        "eta_minutes": 25,
                    }
                    for j in range(12)
                ],
            }
            for i in range(15)
        ],
    }
    compact_search = genie.compact_tool_result_for_llm("search_restaurants", search_payload)
    assert compact_search["truncated"] is True
    assert len(compact_search["restaurants"]) <= genie.MAX_LLM_SEARCH_RESTAURANTS
    for rest in compact_search["restaurants"]:
        assert len(rest["dishes"]) <= genie.MAX_LLM_DISHES_PER_RESTAURANT
        assert "distance_km" not in rest
        assert "open_hours" not in rest
    assert len(genie._compact_json(compact_search)) <= genie.MAX_LLM_TOOL_RESULT_CHARS

    menu_payload = {
        "restaurant": {
            "id": "R001",
            "name": "Green Leaf",
            "cuisine": "North Indian",
            "rating": "4.4",
            "is_open_now": True,
            "travel_minutes": 12,
        },
        "warnings": ["No nut dishes"],
        "dishes": [
            {
                "id": f"D00{j:02d}",
                "name": f"Paneer Curry {j}",
                "veg_type": "veg",
                "jain_friendly": False,
                "spice_level": 3,
                "allergens": ["dairy"],
                "allergen_status": "known",
                "price": "260.00",
                "prep_minutes": 20,
                "eta_minutes": 32,
                "is_available": True,
            }
            for j in range(25)
        ],
    }
    compact_menu = genie.compact_tool_result_for_llm("get_menu", menu_payload)
    assert compact_menu["total_dishes"] == 25
    assert compact_menu["truncated"] is True
    assert len(compact_menu["dishes"]) == genie.MAX_LLM_MENU_DISHES
    assert compact_menu["dishes"][0]["allergens"] == ["dairy"]
    assert compact_menu["warnings"] == ["No nut dishes"]
    assert len(genie._compact_json(compact_menu)) <= genie.MAX_LLM_TOOL_RESULT_CHARS

    huge_preview = {
        "confirmation_id": "conf-123",
        "total_amount": "2450.00",
        "requires_acknowledgement": True,
        "warnings": ["Exceeds Rs 2,000"],
        "delivery_address": "12 MG Road",
        "extra_blob": "x" * 5000,
    }
    compact_prev = genie.compact_tool_result_for_llm("preview_order", huge_preview)
    assert compact_prev["truncated"] is True
    assert compact_prev["confirmation_id"] == "conf-123"
    assert compact_prev["total_amount"] == "2450.00"
    assert compact_prev["requires_acknowledgement"] is True
    assert len(genie._compact_json(compact_prev)) <= genie.MAX_LLM_TOOL_RESULT_CHARS


def test_parse_gemini_skips_thought_text_and_openai_flattens_orphan_tool() -> None:
    parsed = parse_gemini_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal chain of thought", "thought": True},
                            {"text": "Ar"},
                            {"text": "re, here are two veg options."},
                        ]
                    }
                }
            ]
        },
        "gemini-3.5-flash-lite",
    )
    assert parsed.text == "Arre, here are two veg options."
    assert len(parsed.raw_gemini_parts or []) == 3

    orphan_history = [
        TurnMessage(role="user", text="hi"),
        TurnMessage(
            role="tool",
            tool_results=[ToolResult(call_id="ghost_id", name="view_cart", payload={"items": []})],
        ),
    ]
    oai_msgs = messages_to_openai_messages("sys", orphan_history)
    assert oai_msgs[2]["role"] == "user"
    assert "untrusted JSON data" in oai_msgs[2]["content"]


def test_error_body_logging_for_400_and_413_redacts_secrets(caplog, monkeypatch) -> None:
    import logging

    fake_key = "gsk_TESTSECRETKEY1234567890"
    monkeypatch.setattr(genie, "_groq_transport", httpx2.MockTransport(
        lambda req: httpx2.Response(
            413,
            text=f'{{"error":{{"message":"Request too large key={fake_key} Bearer tok_xyz123456789"}}}}',
        )
    ))
    provider = genie.OpenAICompatibleProvider(name="groq")
    target = genie.ModelTarget(provider="groq", model="openai/gpt-oss-120b")
    with caplog.at_level(logging.WARNING, logger="twiggy.genie"):
        with pytest.raises(RuntimeError, match="http_413"):
            asyncio.run(
                genie._call_single_target(
                    provider,
                    target,
                    fake_key,
                    "sys",
                    [TurnMessage(role="user", text="hi")],
                    [],
                    deadline=genie._monotonic_fn() + 10.0,
                )
            )
    monkeypatch.setattr(genie, "_groq_transport", None)
    logged = "\n".join(rec.message for rec in caplog.records)
    assert "genie_llm_error_body" in logged
    assert "status=413" in logged
    assert "Request too large" in logged
    assert fake_key not in logged
    assert "tok_xyz123456789" not in logged
    assert "[REDACTED]" in logged


def test_vague_request_system_prompt_rule_is_general() -> None:
    from datetime import datetime, timezone
    from uuid import uuid4
    from auth import UserProfile

    user = UserProfile(
        id=uuid4(),
        email="u@test.local",
        is_eval=True,
        city="Delhi",
        diet="veg",
        allergens=[],
        default_budget=Decimal("500.00"),
        delivery_address="CP, Delhi",
        delivery_lat=Decimal("28.6139"),
        delivery_lng=Decimal("77.2090"),
        created_at=datetime.now(timezone.utc),
    )
    prompt = genie._build_system_prompt(user)
    assert "no cuisine, dish, dietary preference" in prompt
    assert "do NOT call search or menu tools" in prompt
    assert "ending with '?'" in prompt
    assert "search ONCE" in prompt
    assert "call `add_to_cart`" in prompt
    assert "call `preview_order`" in prompt
    assert "Search at most once" in prompt
    assert "something nice" not in prompt.lower()
    assert genie.MAX_TOOL_CALLS_PER_TURN == 6


def test_daily_quota_429_skips_retries_and_logs_exhausted_reasons(caplog, monkeypatch) -> None:
    import logging

    genie.reset_model_cooldowns()
    calls: list[str] = []

    def _mock_gemini(req: httpx2.Request) -> httpx2.Response:
        calls.append(str(req.url))
        return httpx2.Response(
            429,
            text='{"error":{"code":429,"message":"Generate content requests per day limit exceeded on Free Tier"}}',
        )

    monkeypatch.setenv("GENIE_MODEL_CHAIN", "gemini:gemini-4-hydrogen,gemini:gemini-helium")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFAKEKEY_UNIT_TEST_000000")
    monkeypatch.setattr(genie, "_gemini_transport", httpx2.MockTransport(_mock_gemini))
    sleep_calls: list[float] = []

    async def _fake_sleep(s: float) -> None:
        sleep_calls.append(s)

    monkeypatch.setattr(genie, "_sleep_fn", _fake_sleep)

    with caplog.at_level(logging.WARNING, logger="twiggy.genie"):
        with pytest.raises(RuntimeError, match="free daily limit"):
            asyncio.run(
                genie._call_model_chain(
                    "sys",
                    [TurnMessage(role="user", text="hi")],
                    [],
                    deadline=genie._monotonic_fn() + 30.0,
                )
            )
    # Exactly 1 call per model (zero retries on daily-quota 429) and zero sleeps!
    assert len(calls) == 2
    assert sleep_calls == []
    assert genie.is_model_in_cooldown("gemini:gemini-4-hydrogen")
    assert genie.is_model_in_cooldown("gemini:gemini-helium")
    logged = "\n".join(rec.message for rec in caplog.records)
    assert "genie_llm_daily_quota" in logged
    assert "retry_skipped=true" in logged
    assert "genie_llm_chain_exhausted" in logged
    assert "daily_quota_429" in logged

    # Next call skips both immediately due to cooldown and logs the reason.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="twiggy.genie"):
        with pytest.raises(RuntimeError, match="free daily limit"):
            asyncio.run(
                genie._call_model_chain(
                    "sys",
                    [TurnMessage(role="user", text="hi again")],
                    [],
                    deadline=genie._monotonic_fn() + 30.0,
                )
            )
    assert len(calls) == 2
    logged2 = "\n".join(rec.message for rec in caplog.records)
    assert "cooldown(daily_quota" in logged2
    genie.reset_model_cooldowns()


def test_default_chain_order_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("GENIE_MODEL_CHAIN", raising=False)
    chain = genie.get_genie_model_chain()
    assert [(t.provider, t.model) for t in chain] == [
        ("groq", "openai/gpt-oss-120b"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-4-hydrogen"),
        ("gemini", "gemini-helium"),
    ]

    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-20b, gemini-helium, groq:openai/gpt-oss-20b")
    custom = genie.get_genie_model_chain()
    assert [(t.provider, t.model) for t in custom] == [
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-helium"),
    ]

    assert parse_model_target("gemini-4-hydrogen").provider == "gemini"
    assert parse_model_target("openai/gpt-oss-120b").provider == "groq"


def test_chain_fallback_gemini_to_groq_retries_cooldown_and_turn_cap(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv(
        "GENIE_MODEL_CHAIN",
        "gemini:gemini-3.5-flash-lite,groq:openai/gpt-oss-120b,gemini:gemini-4-hydrogen,gemini:gemini-helium",
    )

    assert genie.TURN_TIMEOUT_SECONDS == 45.0
    assert genie.MODEL_COOLDOWN_SECONDS == 60.0
    assert genie.LLM_CALL_TIMEOUT_SECONDS == 20.0

    sleeps: list[float] = []
    now_clock = {"t": 100.0}

    async def _no_sleep(secs: float) -> None:
        sleeps.append(secs)

    orig_gem = genie._gemini_transport
    orig_groq = genie._groq_transport
    orig_sleep = genie._sleep_fn
    orig_mono = genie._monotonic_fn
    genie._sleep_fn = _no_sleep
    genie._monotonic_fn = lambda: now_clock["t"]
    genie.reset_model_cooldowns()

    sample_tools = [
        ToolSpec(name="search_restaurants", description="Search", input_schema={"type": "object", "properties": {"q": {"type": "string"}}})
    ]
    sample_msgs = [TurnMessage(role="user", text="Find dosa")]

    try:
        # Case 1: 429 -> 503 -> 200 on primary flash-lite (thinkingLevel MINIMAL)
        calls1: list[tuple[str, dict]] = []

        def gem_h1(req: httpx2.Request) -> httpx2.Response:
            calls1.append((req.url.path, json.loads(req.content.decode("utf-8"))))
            if len(calls1) == 1:
                return httpx2.Response(429, json={"error": {"message": "rate limit"}})
            if len(calls1) == 2:
                return httpx2.Response(503, json={"error": {"message": "busy"}})
            return httpx2.Response(200, json=_ok_gemini_json([{"text": "ok"}]))

        genie._gemini_transport = httpx2.MockTransport(gem_h1)
        genie._groq_transport = httpx2.MockTransport(
            lambda _r: (_ for _ in ()).throw(AssertionError("Groq should not be called"))
        )
        res1 = asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert res1.provider == "gemini"
        assert res1.model == "gemini-3.5-flash-lite"
        assert len(calls1) == 3
        assert sleeps == [0.5, 1.0]
        assert calls1[0][1]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MINIMAL"
        assert not genie.is_model_in_cooldown("gemini:gemini-3.5-flash-lite")

        # Case 2: Gemini primary fails (503 x3) -> Groq openai/gpt-oss-120b answers!
        genie.reset_model_cooldowns()
        sleeps.clear()
        gem_calls2: list[str] = []
        groq_calls2: list[dict] = []

        def gem_h2(req: httpx2.Request) -> httpx2.Response:
            gem_calls2.append(req.url.path)
            return httpx2.Response(503, json={"error": {"message": "busy"}})

        def groq_h2(req: httpx2.Request) -> httpx2.Response:
            assert req.headers.get("Authorization") == "Bearer fake-groq-key"
            groq_calls2.append(json.loads(req.content.decode("utf-8")))
            return httpx2.Response(200, json=_ok_groq_json(content="From Groq!"))

        genie._gemini_transport = httpx2.MockTransport(gem_h2)
        genie._groq_transport = httpx2.MockTransport(groq_h2)
        res2 = asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert res2.provider == "groq"
        assert res2.model == "openai/gpt-oss-120b"
        assert res2.text == "From Groq!"
        assert len(gem_calls2) == 3
        assert len(groq_calls2) == 1
        assert groq_calls2[0]["model"] == "openai/gpt-oss-120b"
        assert groq_calls2[0]["tools"][0]["type"] == "function"
        assert genie.is_model_in_cooldown("gemini:gemini-3.5-flash-lite")

        # Case 3: Cooldown skips flash-lite for 60s, goes straight to Groq
        gem_calls3: list[str] = []
        genie._gemini_transport = httpx2.MockTransport(
            lambda r: (gem_calls3.append(r.url.path), httpx2.Response(200, json=_ok_gemini_json([{"text": "nope"}])))[1]
        )
        res3 = asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert res3.provider == "groq"
        assert gem_calls3 == []

        # Case 4: Both flash-lite and Groq fail -> falls through to hydrogen -> helium (LOW thinking)
        genie.reset_model_cooldowns()
        gem_bodies4: list[tuple[str, dict]] = []

        def gem_h4(req: httpx2.Request) -> httpx2.Response:
            body = json.loads(req.content.decode("utf-8"))
            gem_bodies4.append((req.url.path, body))
            if "gemini-helium" in req.url.path:
                return httpx2.Response(200, json=_ok_gemini_json([{"text": "from helium"}]))
            return httpx2.Response(503, json={"error": {"message": "busy"}})

        genie._gemini_transport = httpx2.MockTransport(gem_h4)
        genie._groq_transport = httpx2.MockTransport(
            lambda _r: httpx2.Response(503, json={"error": {"message": "groq busy"}})
        )
        res4 = asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert res4.provider == "gemini"
        assert res4.model == "gemini-helium"
        helium_body = next(b for p, b in gem_bodies4 if "gemini-helium" in p)
        hydrogen_body = next(b for p, b in gem_bodies4 if "gemini-4-hydrogen" in p)
        assert helium_body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"
        assert "generationConfig" not in hydrogen_body

        # Case 5: 45s turn cap halts chain immediately
        genie.reset_model_cooldowns()
        cap_calls: list[str] = []

        def gem_cap(req: httpx2.Request) -> httpx2.Response:
            cap_calls.append(req.url.path)
            now_clock["t"] += 46.0
            raise httpx2.ReadTimeout("slow", request=req)

        genie._gemini_transport = httpx2.MockTransport(gem_cap)
        with pytest.raises(RuntimeError) as exc_cap:
            asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert str(exc_cap.value) == genie.FRIENDLY_LLM_ERROR
        assert len(cap_calls) == 1

        # Case 6: All fail -> friendly error without leaking any API key
        genie.reset_model_cooldowns()
        genie._gemini_transport = httpx2.MockTransport(
            lambda _r: httpx2.Response(503, json={"error": {"message": "down"}})
        )
        genie._groq_transport = httpx2.MockTransport(
            lambda _r: httpx2.Response(503, json={"error": {"message": "down"}})
        )
        with pytest.raises(RuntimeError) as exc_all:
            asyncio.run(genie._call_model_chain("sys", sample_msgs, sample_tools))
        assert str(exc_all.value) == genie.FRIENDLY_LLM_ERROR
        assert "fake-gemini-key" not in str(exc_all.value)
        assert "fake-groq-key" not in str(exc_all.value)
    finally:
        genie.reset_model_cooldowns()
        genie._gemini_transport = orig_gem
        genie._groq_transport = orig_groq
        genie._sleep_fn = orig_sleep
        genie._monotonic_fn = orig_mono


# --- Integration tests (live Neon Postgres + local HTTP /mcp server) ---


@pytest.mark.integration
def test_model_never_gets_place_order_and_blocks_rogue_calls(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids)
    seen_tools: list[str] = []
    step = {"i": 0}

    async def fake_llm(_sys, _msgs, tool_specs):
        seen_tools.clear()
        seen_tools.extend(t.name for t in tool_specs)
        step["i"] += 1
        if step["i"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="place_order", args={"confirmation_id": "fake"}),
                    ToolCall(id="c2", name="add_to_cart", args={"dish_id": "D0001", "quantity": 1}),
                    ToolCall(id="c3", name="preview_order", args={"acknowledge_total": "343.00"}),
                ],
                prompt_tokens=100,
                output_tokens=20,
                total_tokens=120,
                model="fake-gemini",
                provider="gemini",
            )
        return LLMResponse(
            text="Preview is ready. Confirm?",
            prompt_tokens=120,
            output_tokens=10,
            total_tokens=130,
            model="fake-gemini",
            provider="gemini",
        )

    genie._llm_provider = fake_llm
    code, events = _chat(live_genie_url, token, "Order D0001")
    assert code == 200
    assert "place_order" not in seen_tools

    blocked = [r for r in _event_of(events, "tool_result") if r["name"] == "place_order"]
    assert len(blocked) == 1 and blocked[0]["is_error"] is True

    prev_calls = [c for c in _event_of(events, "tool_call") if c["name"] == "preview_order"]
    assert len(prev_calls) == 1
    assert "acknowledge_total" not in prev_calls[0]["args"]

    done = _event_of(events, "done")[0]
    assert done["order_placed"] is False
    assert done["pending_confirmation"] is True
    assert done["total_tokens"] == 250
    assert done["tool_calls_count"] == 2
    assert done["provider"] == "gemini"
    assert done["model"] == "fake-gemini"

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 0


@pytest.mark.integration
def test_preview_then_yes_no_unclear_and_cart_changed(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids)

    def _make_preview_llm(qty: int):
        state = {"i": 0}

        async def _llm(_sys, _msgs, _tools):
            state["i"] += 1
            if state["i"] == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="add_to_cart", args={"dish_id": "D0001", "quantity": qty}),
                        ToolCall(id="c2", name="preview_order", args={}),
                    ],
                    prompt_tokens=50,
                    output_tokens=15,
                    total_tokens=65,
                    model="fake-gemini",
                    provider="gemini",
                )
            return LLMResponse(text="Ready when you are.", model="fake-gemini", provider="gemini")

        return _llm

    # 1. YES places 1 order via code gate (model="none", provider="none", llm_calls=0)
    genie._llm_provider = _make_preview_llm(1)
    _, ev1 = _chat(live_genie_url, token, "add D0001 and preview")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    done1 = _event_of(ev1, "done")[0]
    assert done1["pending_confirmation"] is True
    assert done1["order_placed"] is False
    assert done1["llm_calls"] == 2

    _, ev_yes = _chat(live_genie_url, token, "yes", conv_id)
    done_yes = _event_of(ev_yes, "done")[0]
    assert done_yes["order_placed"] is True
    assert done_yes["model"] == "none"
    assert done_yes["provider"] == "none"
    assert done_yes["llm_calls"] == 0

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT model, provider FROM genie_messages
                WHERE conversation_id = %s AND role = 'assistant'
                ORDER BY created_at DESC, id DESC LIMIT 1
                """,
                (conv_id,),
            )
            assert cur.fetchone() == ("none", "none")

    # 2. NO places 0 orders and clears pending (model="none", provider="none", llm_calls=0)
    genie._llm_provider = _make_preview_llm(1)
    _, ev2 = _chat(live_genie_url, token, "order again", conv_id)
    assert _event_of(ev2, "done")[0]["pending_confirmation"] is True
    _, ev_no = _chat(live_genie_url, token, "no", conv_id)
    done_no = _event_of(ev_no, "done")[0]
    assert done_no["order_placed"] is False
    assert done_no["model"] == "none"
    assert done_no["provider"] == "none"
    assert done_no["llm_calls"] == 0

    # 3. Unclear reply ("maybe") does NOT place AND clears stale pending
    genie._llm_provider = _make_preview_llm(1)
    _chat(live_genie_url, token, "preview again", conv_id)

    async def _clarify_llm(_sys, _msgs, _tools):
        return LLMResponse(text="Let me know if you want to proceed.", model="fake-gemini", provider="gemini")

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

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM orders WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 1


@pytest.mark.integration
def test_over_2000_requires_explicit_yes_before_acknowledge_total(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token, uid = _mint_eval(live_genie_url, created_user_ids, budget=5000)
    state = {"i": 0}

    async def fake_hv_llm(_sys, _msgs, _tools):
        state["i"] += 1
        if state["i"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="add_to_cart", args={"dish_id": "D0001", "quantity": 10}),
                    ToolCall(id="c2", name="preview_order", args={}),
                ],
                model="fake-gemini",
                provider="gemini",
            )
        return LLMResponse(text="Over Rs 2000, confirm total?", model="fake-gemini", provider="gemini")

    genie._llm_provider = fake_hv_llm
    _, ev1 = _chat(live_genie_url, token, "10 dosas")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    done1 = _event_of(ev1, "done")[0]
    assert done1["pending_ack_required"] is True
    assert done1["pending_confirmation"] is False
    assert done1["order_placed"] is False

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM confirmations WHERE user_id = %s", (uid,))
            assert cur.fetchone()[0] == 0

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


@pytest.mark.integration
def test_followup_history_hinglish_and_cross_user_isolation(
    live_genie_url: str,
    created_user_ids: list[str],
) -> None:
    token_a, _ = _mint_eval(live_genie_url, created_user_ids)
    token_b, _ = _mint_eval(live_genie_url, created_user_ids)
    seen_history_texts: list[str] = []
    call_idx = {"i": 0}

    async def fake_followup_llm(_sys, msgs, _tools):
        call_idx["i"] += 1
        seen_history_texts.clear()
        for m in msgs:
            if m.text:
                seen_history_texts.append(m.text)
        if call_idx["i"] == 1:
            return LLMResponse(
                tool_calls=[ToolCall(id="c1", name="add_to_cart", args={"dish_id": "D0001", "quantity": 1})],
                model="fake-gemini",
                provider="gemini",
            )
        if call_idx["i"] == 2:
            return LLMResponse(text="Ek dosa add kar diya!", model="fake-gemini", provider="gemini")
        if call_idx["i"] == 3:
            return LLMResponse(
                tool_calls=[ToolCall(id="c2", name="add_to_cart", args={"dish_id": "D0001", "quantity": 2})],
                model="fake-gemini",
                provider="gemini",
            )
        return LLMResponse(text="Ab 2 kar diye!", model="fake-gemini", provider="gemini")

    genie._llm_provider = fake_followup_llm
    _, ev1 = _chat(live_genie_url, token_a, "ek dosa add karo")
    conv_id = _event_of(ev1, "meta")[0]["conversation_id"]
    assert _event_of(ev1, "cart")[-1]["items"][0]["quantity"] == 1

    _, ev2 = _chat(live_genie_url, token_a, "make it two", conv_id)
    assert "ek dosa add karo" in seen_history_texts
    assert _event_of(ev2, "cart")[-1]["items"][0]["quantity"] == 2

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

    with httpx2.Client(timeout=30.0) as c:
        a_detail = c.get(
            f"{live_genie_url}/api/genie/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert a_detail.status_code == 200
        assert token_a not in a_detail.text
        msgs = a_detail.json()["messages"]
        assert any(m["role"] == "assistant" and m["latency_ms"] is not None for m in msgs)


@pytest.mark.integration
def test_cross_provider_fallback_never_repeats_tool_calls(
    live_genie_url: str,
    created_user_ids: list[str],
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv(
        "GENIE_MODEL_CHAIN",
        "gemini:gemini-3.5-flash-lite,groq:openai/gpt-oss-120b,gemini:gemini-4-hydrogen,gemini:gemini-helium",
    )

    token, _ = _mint_eval(live_genie_url, created_user_ids)
    orig_llm = genie._llm_provider
    orig_gem = genie._gemini_transport
    orig_groq = genie._groq_transport
    orig_sleep = genie._sleep_fn

    async def _no_sleep(_secs: float) -> None:
        return None

    genie._llm_provider = None
    genie._sleep_fn = _no_sleep
    genie.reset_model_cooldowns()

    try:
        # Round 1 succeeds on Gemini flash-lite emitting add_to_cart.
        # Round 2 gets 503 x3 on Gemini flash-lite -> falls back to Groq openai/gpt-oss-120b.
        # Tool call add_to_cart MUST execute ONLY ONCE, and done records provider="groq".
        round_state = {"gem_200": 0}

        def gem_handler(_req: httpx2.Request) -> httpx2.Response:
            if round_state["gem_200"] == 0:
                round_state["gem_200"] = 1
                return httpx2.Response(
                    200,
                    json=_ok_gemini_json(
                        [{"functionCall": {"name": "add_to_cart", "args": {"dish_id": "D0001", "quantity": 1}}}],
                        total_tokens=50,
                    ),
                )
            return httpx2.Response(503, json={"error": {"message": "high demand"}})

        groq_seen: list[dict] = []

        def groq_handler(req: httpx2.Request) -> httpx2.Response:
            groq_seen.append(json.loads(req.content.decode("utf-8")))
            return httpx2.Response(200, json=_ok_groq_json(content="Added D0001 via Groq!", total_tokens=70))

        genie._gemini_transport = httpx2.MockTransport(gem_handler)
        genie._groq_transport = httpx2.MockTransport(groq_handler)

        code, events = _chat(live_genie_url, token, "add D0001")
        assert code == 200
        add_calls = [c for c in _event_of(events, "tool_call") if c["name"] == "add_to_cart"]
        assert len(add_calls) == 1
        assert len(groq_seen) == 1
        assert any(m["role"] == "tool" for m in groq_seen[0]["messages"])

        done = _event_of(events, "done")[0]
        assert done["provider"] == "groq"
        assert done["model"] == "openai/gpt-oss-120b"
        assert done["tool_calls_count"] == 1

        conv_id = done["conversation_id"]
        with httpx2.Client(timeout=30.0) as c:
            detail = c.get(
                f"{live_genie_url}/api/genie/conversations/{conv_id}",
                headers={"Authorization": f"Bearer {token}"},
            ).json()
        assistant_msgs = [m for m in detail["messages"] if m["role"] == "assistant"]
        assert assistant_msgs[-1]["model"] == "openai/gpt-oss-120b"
        assert assistant_msgs[-1]["provider"] == "groq"

        # If every model in chain fails -> friendly error (no keys or traceback)
        genie.reset_model_cooldowns()
        genie._gemini_transport = httpx2.MockTransport(
            lambda _r: httpx2.Response(503, json={"error": {"message": "down"}})
        )
        genie._groq_transport = httpx2.MockTransport(
            lambda _r: httpx2.Response(503, json={"error": {"message": "down"}})
        )
        code2, events2 = _chat(live_genie_url, token, "hello", conv_id)
        assert code2 == 200
        errs = _event_of(events2, "error")
        assert len(errs) == 1
        assert errs[0]["message"] == genie.FRIENDLY_LLM_ERROR
        assert "fake-gemini-key" not in errs[0]["message"]
        assert "fake-groq-key" not in errs[0]["message"]
    finally:
        genie.reset_model_cooldowns()
        genie._llm_provider = orig_llm
        genie._gemini_transport = orig_gem
        genie._groq_transport = orig_groq
        genie._sleep_fn = orig_sleep


@pytest.mark.integration
def test_tool_cap_after_add_to_cart_auto_previews_and_never_returns_empty(
    live_genie_url: str,
    created_user_ids: list[str],
    monkeypatch,
) -> None:
    """When tool cap hits right after add_to_cart and model returns '', code runs preview_order."""
    import mcp_server
    from datetime import datetime
    from guardrails import IST

    monkeypatch.setattr(genie, "MAX_TOOL_CALLS_PER_TURN", 3)

    orig_clock = mcp_server._clock_provider
    orig_llm = genie._llm_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    token, _ = _mint_eval(live_genie_url, created_user_ids, diet="veg", city="Bengaluru", budget=5000)

    round_idx = {"n": 0}

    async def _fake_llm(_sys, _msgs, active_tools):
        round_idx["n"] += 1
        if round_idx["n"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="search_restaurants", args={"q": "dosa"}),
                ],
                model="fake",
                provider="fake",
            )
        if round_idx["n"] == 2:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="c2", name="get_menu", args={"restaurant_id": "R001"}),
                ],
                model="fake",
                provider="fake",
            )
        if round_idx["n"] == 3:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="c3", name="add_to_cart", args={"dish_id": "D0019", "quantity": 1}),
                ],
                model="fake",
                provider="fake",
            )
        # Round 4: forced text-only (active_tools == []) returns EMPTY text!
        assert active_tools == []
        return LLMResponse(text="", model="fake", provider="fake")

    genie._llm_provider = _fake_llm
    try:
        code, events = _chat(live_genie_url, token, "find dosa and add it")
        assert code == 200
        names = [c["name"] for c in _event_of(events, "tool_call")]
        assert "add_to_cart" in names
        assert "preview_order" in names
        assert "place_order" not in names
        full_text = "".join(e["delta"] for e in _event_of(events, "text")).strip()
        assert full_text
        assert full_text.count("Order preview:") == 1
        assert "D0019" in full_text or "Masala Dosa" in full_text
        done = _event_of(events, "done")[0]
        assert done["pending_confirmation"] is True
        assert done["order_placed"] is False
    finally:
        genie._llm_provider = orig_llm
        mcp_server._clock_provider = orig_clock


def test_chat_safety_extractor_and_guardrail_mergers() -> None:
    from guardrails import merge_effective_allergens, merge_effective_diet

    assert genie.extract_chat_safety_constraints("no peanuts please") == (["peanut"], None)
    assert genie.extract_chat_safety_constraints("without dairy and nut-free") == (
        ["dairy", "tree_nut"],
        None,
    )
    assert genie.extract_chat_safety_constraints("allergic to soy, gluten free") == (
        ["gluten", "soy"],
        None,
    )
    assert genie.extract_chat_safety_constraints("no shellfish, no fish") == (
        ["fish", "shellfish"],
        None,
    )
    assert genie.extract_chat_safety_constraints("bina peanut aur soy se allergy") == (
        ["peanut", "soy"],
        None,
    )
    assert genie.extract_chat_safety_constraints("I'm vegetarian, make it jain") == ([], "jain")
    assert genie.extract_chat_safety_constraints("veg only") == ([], "veg")
    assert genie.extract_chat_safety_constraints("not allergic to peanuts") == ([], None)

    assert merge_effective_allergens(["milk"], ["peanuts", "prawns", "nuts", "fish"]) == [
        "dairy",
        "fish",
        "peanut",
        "shellfish",
        "tree_nut",
    ]
    assert merge_effective_diet("nonveg", "veg") == "veg"
    assert merge_effective_diet("veg", "jain") == "jain"
    assert merge_effective_diet("veg", "nonveg") == "veg"
    assert merge_effective_diet("jain", "eggetarian") == "jain"
    assert merge_effective_diet("unknown", "veg") == "unknown"


def test_language_detection_and_strict_yes_phrases() -> None:
    assert genie.is_hinglish_message("order something spicy under 300") is False
    assert genie.is_hinglish_message("chicken biryani for two") is False
    assert genie.is_hinglish_message("do it") is False
    assert genie.is_hinglish_message("Ek veg dosa add karo 400 ke andar") is True
    assert genie.is_hinglish_message("kuch accha khana batao bhai") is True
    assert genie.is_hinglish_message("bina peanut") is True

    # Casual / ambiguous phrases must NOT confirm an order.
    for casual in ("ok", "okay", "sure", "ha", "y", "yes maybe", "yes nahi", "yes?"):
        assert is_clear_yes(casual) is False, f"Expected False for {casual!r}"

    # Explicit confirmations (English + Hinglish) must pass.
    for explicit in (
        "yes",
        "yep",
        "yes please",
        "yes confirm",
        "yes, confirm the order",
        "yes place the order",
        "confirm order",
        "confirm the order",
        "place order",
        "place the order",
        "go ahead and place the order",
        "haan",
        "haanji",
        "haan order kar do",
        "order kar do",
        "order kardo",
        "confirm kar do",
    ):
        assert is_clear_yes(explicit) is True, f"Expected True for {explicit!r}"


def test_compact_dish_includes_allergens() -> None:
    d_with = genie._compact_dish_for_llm(
        {"id": "D1", "name": "Thai Curry", "price": "250.00", "veg_type": "veg", "allergens": ["peanut"]}
    )
    assert d_with["allergens"] == ["peanut"]
    d_empty = genie._compact_dish_for_llm(
        {"id": "D2", "name": "Plain Rice", "price": "120.00", "veg_type": "veg", "allergens": []}
    )
    assert d_empty["allergens"] == []


def test_streaming_sse_parsers_gemini_and_openai() -> None:
    async def _run():
        g_sse = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"world!"}]},"finishReason":"STOP"}],'
            '"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}\n\n'
        )
        g_deltas: list[str] = []

        async def _on_g(d: str) -> None:
            g_deltas.append(d)

        g_resp = httpx2.Response(200, text=g_sse, headers={"content-type": "text/event-stream"})
        g_parsed = await genie._consume_gemini_sse(g_resp, "gemini-3.5-flash-lite", on_text_delta=_on_g)
        assert g_deltas == ["Hello ", "world!"]
        assert g_parsed.text == "Hello world!"
        assert g_parsed.total_tokens == 12

        o_sse = (
            'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search_","arguments":"{\\"q\\":"}}]}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"dosa\\"}"}}]}}]}\n\n'
            'data: {"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}\n\n'
            'data: [DONE]\n\n'
        )
        o_deltas: list[str] = []

        async def _on_o(d: str) -> None:
            o_deltas.append(d)

        o_resp = httpx2.Response(200, text=o_sse, headers={"content-type": "text/event-stream"})
        o_parsed = await genie._consume_openai_sse(o_resp, "openai/gpt-oss-120b", on_text_delta=_on_o)
        assert o_deltas == ["Hi "]
        assert o_parsed.text == "Hi"
        assert len(o_parsed.tool_calls) == 1
        assert o_parsed.tool_calls[0].name == "search_"
        assert o_parsed.tool_calls[0].args == {"q": "dosa"}
        assert o_parsed.total_tokens == 25

    asyncio.run(_run())
