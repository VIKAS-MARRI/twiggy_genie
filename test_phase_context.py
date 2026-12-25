"""TDD tests for sticky conversation model, active constraints, chips, SSE, and last_shown_items.

Includes a multi-turn replay scenario covering budget persistence, dairy-free + non-veg
constraints, category switching, wrong-script model switching, and ordinal/name references
('the second one', 'jalebi is fine').
"""

from __future__ import annotations

import asyncio
import json
import logging
from decimal import Decimal
from uuid import uuid4

import httpx2
import pytest

import genie
from auth import UserProfile
from datetime import datetime
from guardrails import IST


def _user(diet: str = "nonveg", allergens=None, budget="500.00") -> UserProfile:
    return UserProfile(
        id=uuid4(),
        email=None,
        is_eval=True,
        diet=diet,
        allergens=list(allergens or []),
        city="Bengaluru",
        default_budget=Decimal(budget) if budget else None,
        delivery_address="Bengaluru City Centre",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime(2026, 12, 23, 12, 0, tzinfo=IST),
    )


# --- 1. One model per conversation & logged switching ---


def test_order_chain_pins_conversation_model_first() -> None:
    chain = [
        genie.ModelTarget("groq", "openai/gpt-oss-120b"),
        genie.ModelTarget("gemini", "gemini-3.5-flash-lite"),
        genie.ModelTarget("gemini", "gemini-4-hydrogen"),
    ]
    ordered = genie.order_chain_for_pinned(chain, "gemini", "gemini-3.5-flash-lite")
    assert [t.key for t in ordered] == [
        "gemini:gemini-3.5-flash-lite",
        "groq:openai/gpt-oss-120b",
        "gemini:gemini-4-hydrogen",
    ]
    # Unknown/missing pin leaves chain untouched.
    assert genie.order_chain_for_pinned(chain, None, None) == chain


def test_model_switch_on_wrong_script_keeps_prompt_and_logs(caplog, monkeypatch) -> None:
    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    genie.reset_model_cooldowns()

    seen_payloads: list[tuple[str, str]] = []

    def groq_handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(("groq", json.dumps(body["messages"])))
        # Wrong script: user wrote English, model replied in Hinglish!
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Yeh lo bhai aapka dessert!"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            },
        )

    def gemini_handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(("gemini", json.dumps(body["systemInstruction"]) + json.dumps(body["contents"])))
        return httpx2.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Here is Jalebi for Rs 90."}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 7, "totalTokenCount": 19},
            },
        )

    orig_gt, orig_gem = genie._groq_transport, genie._gemini_transport
    genie._groq_transport = httpx2.MockTransport(groq_handler)
    genie._gemini_transport = httpx2.MockTransport(gemini_handler)
    try:
        sys_prompt = "ACTIVE_CONSTRAINTS: Up to Rs 350, Dairy-free, dessert"
        msgs = [genie.TurnMessage(role="user", text="Show me a dairy-free dessert under 350")]
        with caplog.at_level(logging.WARNING, logger="twiggy.genie"):
            res = asyncio.run(
                genie._call_model_chain(
                    sys_prompt,
                    msgs,
                    [],
                    user_message="Show me a dairy-free dessert under 350",
                    preferred_target=genie.ModelTarget("groq", "openai/gpt-oss-120b"),
                )
            )
        assert res.provider == "gemini"
        assert res.model == "gemini-3.5-flash-lite"
        # Both models received the exact same active constraints in system prompt!
        assert "Up to Rs 350" in seen_payloads[0][1]
        assert "Up to Rs 350" in seen_payloads[1][1]
        assert "Dairy-free" in seen_payloads[1][1]
        assert any("genie_model_switch" in r.message for r in caplog.records)
        assert any("wrong_script" in r.message for r in caplog.records)
    finally:
        genie._groq_transport = orig_gt
        genie._gemini_transport = orig_gem
        genie.reset_model_cooldowns()


# --- 2 & 3. Active constraints, chips, clearing, and no inferred limits ---


def test_format_constraint_chips_and_prompt_block() -> None:
    chips = genie.format_constraint_chips(
        max_total=Decimal("350.00"),
        max_eta=30,
        session_allergens=["dairy"],
        session_diet="nonveg",
        category="dessert",
    )
    labels = [c["label"] for c in chips]
    assert "Up to Rs 350" in labels
    assert "Within 30 min" in labels
    assert "Dairy-free" in labels
    assert "Non-veg" in labels
    assert "Dessert" in labels

    block = genie.build_active_constraints_block(
        max_total=Decimal("350.00"),
        max_eta=None,
        session_allergens=["dairy"],
        session_diet=None,
        category="dessert",
    )
    assert "data" in block.lower()
    assert "Rs 350" in block
    assert "dairy" in block.lower()
    assert "dessert" in block.lower()
    assert "eta" not in block.lower() or "not set" in block.lower()

    # Never infer limits the user didn't state.
    empty_chips = genie.format_constraint_chips(
        max_total=None,
        max_eta=None,
        session_allergens=[],
        session_diet=None,
        category=None,
    )
    assert empty_chips == []
    empty_block = genie.build_active_constraints_block(
        max_total=None,
        max_eta=None,
        session_allergens=[],
        session_diet=None,
        category=None,
    )
    assert "do not infer" in empty_block.lower() or "do not invent" in empty_block.lower()


def test_extract_category_and_clear_constraint_key() -> None:
    assert genie.extract_chat_category("show me a dessert under 350") == "dessert"
    assert genie.extract_chat_category("something sweet") == "dessert"
    assert genie.extract_chat_category("chicken biryani") == "biryani"
    assert genie.extract_chat_category("make it two") is None
    assert genie.extract_chat_category("jalebi is fine") is None

    # Unrelated new request detection.
    assert genie.is_unrelated_new_request("forget dessert, show me biryani", "dessert") is True
    assert genie.is_unrelated_new_request("jalebi is fine", "dessert") is False
    assert genie.is_unrelated_new_request("the second one", "dessert") is False

    # Clear single chip without touching others.
    state = {
        "session_max_total": Decimal("350.00"),
        "session_max_eta": 30,
        "session_allergens": ["dairy", "peanut"],
        "session_diet": "veg",
        "session_category": "dessert",
    }
    after = genie.clear_constraint_field(state, "allergen:dairy")
    assert after["session_allergens"] == ["peanut"]
    assert after["session_max_total"] == Decimal("350.00")
    after2 = genie.clear_constraint_field(after, "max_total")
    assert after2["session_max_total"] is None
    after3 = genie.clear_constraint_field(after2, "category")
    assert after3["session_category"] is None


# --- 5. Last shown items & follow-up references ('the second one', 'jalebi is fine') ---


def test_extract_shown_items_and_ordinal_resolution() -> None:
    search_payload = {
        "restaurants": [
            {
                "id": "R007",
                "name": "Dosa Junction 7",
                "matching_dishes": [
                    {
                        "id": "D0101",
                        "name": "Gulab Jamun",
                        "price": "120.00",
                        "veg_type": "veg",
                        "jain_friendly": True,
                        "spice_level": 0,
                        "allergens": ["dairy"],
                    },
                    {
                        "id": "D0102",
                        "name": "Jalebi",
                        "price": "90.00",
                        "veg_type": "veg",
                        "jain_friendly": True,
                        "spice_level": 0,
                        "allergens": [],
                    },
                ],
            }
        ]
    }
    shown = genie.extract_shown_items("search_restaurants", search_payload)
    assert len(shown) == 2
    assert shown[0]["index"] == 1 and shown[0]["id"] == "D0101"
    assert shown[1]["index"] == 2 and shown[1]["id"] == "D0102" and shown[1]["name"] == "Jalebi"

    picked_ord = genie.resolve_shown_item_reference("the second one", shown)
    assert picked_ord is not None and picked_ord["id"] == "D0102"

    picked_name = genie.resolve_shown_item_reference("jalebi is fine", shown)
    assert picked_name is not None and picked_name["id"] == "D0102"

    assert genie.resolve_shown_item_reference("fifth one", shown) is None


# --- Replay test covering multi-turn transcript constraints, sticky budget, ordinal & name refs ---


def test_multi_turn_transcript_replay_context_stability() -> None:
    # Turn 1: User states dairy-free dessert under Rs 350 (no ETA stated!)
    t1_msg = "Show me a dairy-free dessert under ₹350"
    t1_alg, t1_diet = genie.extract_chat_safety_constraints(t1_msg)
    t1_total, t1_eta = genie.extract_chat_limits(t1_msg)
    t1_cat = genie.extract_chat_category(t1_msg)
    assert t1_alg == ["dairy"]
    assert t1_diet is None
    assert t1_total == Decimal("350.00")
    assert t1_eta is None
    assert t1_cat == "dessert"

    # Search returned Gulab Jamun (contains dairy) and Jalebi (safe).
    shown = genie.extract_shown_items(
        "search_restaurants",
        {
            "restaurants": [
                {
                    "id": "R007",
                    "name": "Dosa Junction 7",
                    "matching_dishes": [
                        {"id": "D0201", "name": "Kesar Rasmalai", "price": "180.00", "veg_type": "veg", "jain_friendly": True, "spice_level": 0, "allergens": []},
                        {"id": "D0202", "name": "Jalebi", "price": "140.00", "veg_type": "veg", "jain_friendly": True, "spice_level": 0, "allergens": []},
                    ],
                }
            ]
        },
    )

    # Turn 2: "jalebi is fine" — MUST preserve Rs 350 budget, dairy-free, dessert, and resolve D0202!
    t2_msg = "jalebi is fine"
    assert genie.is_unrelated_new_request(t2_msg, t1_cat) is False
    assert genie.extract_chat_limits(t2_msg) == (None, None)
    assert genie.extract_chat_category(t2_msg) is None
    resolved_t2 = genie.resolve_shown_item_reference(t2_msg, shown)
    assert resolved_t2 is not None and resolved_t2["id"] == "D0202"

    # Turn 3: "the second one" — resolves identically from persisted last_shown_items.
    resolved_t3 = genie.resolve_shown_item_reference("the second one", shown)
    assert resolved_t3 is not None and resolved_t3["id"] == "D0202"

    # Turn 4: Prompt includes active constraints as data & last shown items.
    live_ctx = genie.format_last_shown_items_context(shown)
    sys_prompt = genie._build_system_prompt(
        _user(diet="nonveg", budget="500.00"),
        effective_allergens=["dairy"],
        effective_diet="nonveg",
        live_context=live_ctx,
        active_constraints_block=genie.build_active_constraints_block(
            max_total=t1_total,
            max_eta=t1_eta,
            session_allergens=t1_alg,
            session_diet=None,
            category=t1_cat,
        ),
    )
    assert "Rs 350" in sys_prompt
    assert "dairy" in sys_prompt.lower()
    assert "dessert" in sys_prompt.lower()
    assert "D0202" in sys_prompt
    assert "Jalebi" in sys_prompt

    # Chips rendered for UI match exact requested phrasing.
    chips = genie.format_constraint_chips(
        max_total=t1_total,
        max_eta=t1_eta,
        session_allergens=t1_alg,
        session_diet="nonveg",
        category=t1_cat,
    )
    labels = [c["label"] for c in chips]
    assert "Up to Rs 350" in labels
    assert "Dairy-free" in labels
    assert "Non-veg" in labels
    assert "Dessert" in labels


def test_index_html_renders_constraint_chips_and_handles_sse() -> None:
    from fastapi.testclient import TestClient
    from main import app

    html = TestClient(app).get("/").text
    assert 'id="constraint-chips"' in html
    assert 'eventName === "constraints"' in html
    assert "/constraints/" in html
    assert "innerHTML" not in html


def test_streaming_model_switch_on_wrong_script_never_leaks_wrong_script_deltas(monkeypatch) -> None:
    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    genie.reset_model_cooldowns()

    def groq_sse(_req: httpx2.Request) -> httpx2.Response:
        sse = (
            'data: {"choices":[{"delta":{"content":"Yeh lo bhai "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"aapka dessert!"}}]}\n\n'
            'data: {"usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18}}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    def gemini_sse(_req: httpx2.Request) -> httpx2.Response:
        sse = (
            'data: {"candidates":[{"content":{"parts":[{"text":"Here is "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"parts":[{"text":"Jalebi for Rs 90."}]}}],'
            '"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":6,"totalTokenCount":18}}\n\n'
        )
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    orig_gt, orig_gem = genie._groq_transport, genie._gemini_transport
    genie._groq_transport = httpx2.MockTransport(groq_sse)
    genie._gemini_transport = httpx2.MockTransport(gemini_sse)
    emitted: list[str] = []

    async def _on_delta(chunk: str) -> None:
        emitted.append(chunk)

    try:
        res = asyncio.run(
            genie._call_model_chain(
                "ACTIVE_CONSTRAINTS: Up to Rs 350, Dairy-free",
                [genie.TurnMessage(role="user", text="Show me a dairy-free dessert under 350")],
                [],
                on_text_delta=_on_delta,
                user_message="Show me a dairy-free dessert under 350",
            )
        )
        assert res.provider == "gemini"
        joined = "".join(emitted)
        assert "bhai" not in joined.lower()
        assert "aapka" not in joined.lower()
        assert "Jalebi for Rs 90." in joined
    finally:
        genie._groq_transport = orig_gt
        genie._gemini_transport = orig_gem
        genie.reset_model_cooldowns()


@pytest.mark.integration
def test_fix3_delete_chip_clears_cart_and_new_chat_shows_cart_chips(
    shared_live_server_url: str,
) -> None:
    import json as _j
    from commerce import persist_cart_constraints
    from db import get_connection

    base = shared_live_server_url.rstrip("/")
    uid = None
    try:
        with httpx2.Client(timeout=20.0) as c:
            tok = c.post(
                f"{base}/api/eval/token",
                json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 5000},
            ).json()["token"]
            hdr = {"Authorization": f"Bearer {tok}"}
            uid = c.get(f"{base}/api/profile", headers=hdr).json()["id"]

            # Seed cart-level constraints directly (simulating prior chat / MCP call).
            persist_cart_constraints(
                uid,
                exclude_allergens=["peanut"],
                max_total=Decimal("300.00"),
                max_eta=35,
            )

            # Start a brand new conversation via vague chat turn -> must emit cart chips!
            r_chat = c.post(f"{base}/api/genie/chat", headers=hdr, json={"message": "I am hungry"})
            assert r_chat.status_code == 200
            conv_id = None
            chip_keys: set[str] = set()
            cur_ev = None
            for line in r_chat.text.splitlines():
                if line.startswith("event:"):
                    cur_ev = line.split(":", 1)[1].strip()
                elif line.startswith("data:") and cur_ev == "constraints":
                    pl = _j.loads(line.split(":", 1)[1].strip())
                    conv_id = pl["conversation_id"]
                    chip_keys = {ch["key"] for ch in (pl.get("chips") or [])}
            assert conv_id is not None
            assert {"max_total", "max_eta", "allergen:peanut"}.issubset(chip_keys), chip_keys

            # GET /conversations/{id} must also include those cart chips.
            detail = c.get(f"{base}/api/genie/conversations/{conv_id}", headers=hdr).json()
            assert {"max_total", "max_eta", "allergen:peanut"}.issubset(
                {ch["key"] for ch in detail.get("chips", [])}
            )

            # DELETE max_total chip -> clears BOTH conversation and carts.max_total!
            d1 = c.delete(f"{base}/api/genie/conversations/{conv_id}/constraints/max_total", headers=hdr)
            assert d1.status_code == 200
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT max_total, max_eta, extra_allergens FROM carts WHERE user_id = %s::uuid",
                        (uid,),
                    )
                    mt, me, ea = cur.fetchone()
                    assert mt is None
                    assert me == 35
                    assert "peanut" in list(ea or [])

            # DELETE allergen:peanut chip -> clears carts.extra_allergens too!
            d2 = c.delete(f"{base}/api/genie/conversations/{conv_id}/constraints/allergen:peanut", headers=hdr)
            assert d2.status_code == 200
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT extra_allergens FROM carts WHERE user_id = %s::uuid",
                        (uid,),
                    )
                    assert "peanut" not in list(cur.fetchone()[0] or [])
    finally:
        if uid:
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM genie_messages WHERE user_id = %s::uuid", (uid,))
                        cur.execute("DELETE FROM genie_conversations WHERE user_id = %s::uuid", (uid,))
                        cur.execute("DELETE FROM carts WHERE user_id = %s::uuid", (uid,))
                        cur.execute("DELETE FROM tokens WHERE user_id = %s::uuid", (uid,))
                        cur.execute("DELETE FROM users WHERE id = %s::uuid", (uid,))
