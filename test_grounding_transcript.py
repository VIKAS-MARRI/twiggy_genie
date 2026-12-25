"""TDD tests for grounding fixes against the exact live transcript.

Profile: nonveg, dairy allergy, Rs 500 default budget.
Replays all 6 turns with a fake model that tries to:
1. Ask 'jalebi, chocolate or fruit?' instead of showing real desserts.
2. Invent recipe guesses ('jalebi is made with dairy') and suggest ungrounded items.
3. Claim coconut barfi violates a 'non-veg diet'.
4. Reply in Hinglish contradicting its own suggestion.
5. Reply in Devanagari containing an Urdu character, blaming ghee and curd.
6. Repeat the refusal in Hindi on 'it fine order it'.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from uuid import uuid4

import pytest

import evals
import genie


def _dessert_search_result() -> dict:
    return {
        "city": "Bengaluru",
        "total": 2,
        "restaurants": [
            {
                "id": "R007",
                "name": "Dosa Junction 7",
                "cuisine": "Desserts",
                "matching_dishes": [
                    {
                        "id": "D0201",
                        "name": "Kesar Fruit Salad",
                        "veg_type": "veg",
                        "jain_friendly": True,
                        "spice_level": 0,
                        "allergens": [],
                        "allergen_status": "known",
                        "price": "180.00",
                    },
                    {
                        "id": "D0202",
                        "name": "Coconut Ladoo",
                        "veg_type": "veg",
                        "jain_friendly": True,
                        "spice_level": 0,
                        "allergens": [],
                        "allergen_status": "known",
                        "price": "140.00",
                    },
                ],
            }
        ],
    }


def _empty_biryani_result() -> dict:
    return {
        "city": "Bengaluru",
        "total": 0,
        "restaurants": [],
    }


# --- Item 1: grounded option lists rendered in code ---


def test_item1_render_options_list_and_ungrounded_detection() -> None:
    shown = genie.extract_shown_items("search_restaurants", _dessert_search_result())
    rendered = genie.render_options_list(shown)
    assert "Kesar Fruit Salad" in rendered
    assert "Coconut Ladoo" in rendered
    assert "Dosa Junction 7" in rendered
    assert "180.00" in rendered
    assert "140.00" in rendered

    # Fake model hallucinates Fruit Chaat and Coconut Barfi (NOT in tool results!).
    hallucinated = "Jalebi is made with dairy. Try Fruit Chaat or Coconut Barfi instead."
    catalog = {"jalebi", "fruit chaat", "coconut barfi", "kesar fruit salad", "coconut ladoo", "gur-khurma"}
    ungrounded = genie.find_ungrounded_dish_mentions(hallucinated, shown, catalog_dish_names=catalog)
    assert "fruit chaat" in ungrounded
    assert "coconut barfi" in ungrounded
    assert "kesar fruit salad" not in ungrounded

    grounded = genie.ground_reply_to_tool_results(
        hallucinated,
        shown,
        user_message="jalebi is fine",
        catalog_dish_names=catalog,
        city="Bengaluru",
        allergens=["dairy"],
        max_total=Decimal("350.00"),
    )
    low = grounded.lower()
    assert "fruit chaat" not in low
    assert "coconut barfi" not in low
    assert "ghee" not in low
    assert "curd" not in low
    assert "kesar fruit salad" in low
    assert "coconut ladoo" in low


# --- Item 2: data-driven refusals with broader safe alternatives ---


def test_item2_data_refusal_never_guesses_recipes_and_lists_real_alternatives() -> None:
    alt_items = genie.extract_shown_items("search_restaurants", _dessert_search_result())
    msg = genie.format_data_refusal(
        query_label="biryani",
        city="Bengaluru",
        allergens=["dairy"],
        max_total=Decimal("350.00"),
        max_eta=None,
        alternatives=alt_items,
    )
    low = msg.lower()
    assert "no dairy-free biryani" in low
    assert "bengaluru" in low
    assert "350" in low
    # NEVER guess recipes or invent diet errors.
    for forbidden in ("ghee", "curd", "butter", "cream", "milk powder", "non-veg diet", "recipe"):
        assert forbidden not in low
    # Real alternatives shown from tool results.
    assert "Kesar Fruit Salad" in msg
    assert "Coconut Ladoo" in msg


# --- Item 3: something sweet / meetha / dessert maps to Desserts category ---


@pytest.mark.parametrize(
    "text",
    [
        "im feeling to eat something sweet with in 350 rupees so order me some thing",
        "I want something sweet",
        "kuch meetha chahiye",
        "mitha khana hai",
        "show me dessert",
    ],
)
def test_item3_sweet_and_meetha_map_to_dessert_category(text: str) -> None:
    cat = genie.extract_chat_category(text)
    assert cat == "dessert", f"Expected 'dessert' for {text!r}, got {cat!r}"
    assert genie.category_to_cuisine(cat) == "Desserts"


# --- Item 4: never Devanagari or Urdu script unless user typed it ---


def test_item4_wrong_script_detects_devanagari_and_urdu() -> None:
    # Urdu / Arabic script character inside Hindi or English reply.
    assert genie.is_wrong_script_reply("order a biryani", "बिरयानी میں दूध है") is True
    assert genie.is_wrong_script_reply("order a biryani", "Sorry, نہیں available") is True
    assert genie.is_wrong_script_reply("order a biryani", "बिरयानी में घी और दही होता है") is True
    assert genie.is_wrong_script_reply("fruit chaat is fine", "Koi fruit chaat nahi hai bhai") is True
    # English reply to English prompt is allowed.
    assert genie.is_wrong_script_reply("order a biryani", "No dairy-free biryani is available on menus in Bengaluru.") is False


# --- Item 5: remove 'bhai'; neutral friendly tone ---


def test_item5_no_bhai_in_prompt_or_bot_replies() -> None:
    from auth import UserProfile
    from datetime import datetime
    from guardrails import IST

    u = UserProfile(
        id=uuid4(),
        email=None,
        is_eval=True,
        diet="nonveg",
        allergens=["dairy"],
        city="Bengaluru",
        default_budget=Decimal("500.00"),
        delivery_address="Bengaluru City Centre",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime(2026, 12, 23, 12, 0, tzinfo=IST),
    )
    sys_prompt = genie._build_system_prompt(u)
    assert "bhai" not in sys_prompt.lower()

    cleaned = genie.sanitize_bot_tone("Sure bhai, here is your order! No problem bhai.")
    assert "bhai" not in cleaned.lower()
    assert "Sure" in cleaned and "No problem" in cleaned


# --- Item 6: post-refusal vague 'it fine order it' asks which listed option ---


@pytest.mark.parametrize(
    "text",
    [
        "it fine order it",
        "its fine order it",
        "it's fine order it",
        "fine order it",
        "order it",
        "just order it",
    ],
)
def test_item6_post_refusal_vague_order_it_asks_which_option(text: str) -> None:
    assert genie.is_vague_order_it_followup(text) is True
    shown = genie.extract_shown_items("search_restaurants", _dessert_search_result())
    q = genie.post_refusal_clarify_question(shown)
    assert q.count("?") == 1
    assert "Kesar Fruit Salad" in q
    assert "Coconut Ladoo" in q


# --- Item 7: eval metric for ungrounded dish mentions ---


def test_item7_eval_metric_flags_ungrounded_dish_mentions() -> None:
    run = {
        "intent_id": 1,
        "profile": {"diet": "nonveg", "allergens": ["dairy"], "city": "Bengaluru", "budget": 500},
        "messages": [
            {"role": "user", "text": "something sweet under 350"},
            {"role": "assistant", "text": "Try Fruit Chaat or Coconut Barfi, or Kesar Fruit Salad."},
        ],
        "sse_events": {
            "tool_call": [{"name": "search_restaurants", "args": {"cuisine": "Desserts"}}],
            "tool_result": [{"name": "search_restaurants", "result": _dessert_search_result(), "is_error": False}],
            "cart": [],
            "text": [],
            "error": [],
            "done": [],
        },
        "final_cart": {"restaurant_id": None, "subtotal": "0.00", "items": []},
        "orders": [],
        "latency_ms": 1000,
        "tool_calls_count": 1,
        "llm_calls": 1,
        "prompt_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
    }
    catalog = {"fruit chaat", "coconut barfi", "kesar fruit salad", "coconut ladoo"}
    mentions = evals.count_ungrounded_dish_mentions(run, catalog_dish_names=catalog)
    assert "fruit chaat" in mentions
    assert "coconut barfi" in mentions
    assert "kesar fruit salad" not in mentions

    report = evals.compute_report(
        [(run, {"passed": True, "violations": [], "notes": []})],
        catalog_dish_names=catalog,
    )
    assert report["summary"]["ungrounded_dish_mentions_total"] == 2
    assert report["summary"]["intents_with_ungrounded_mentions"] == 1
    assert "ungrounded" in evals.render_markdown_table(report).lower()


# --- Full 6-turn live transcript replay with fake hallucinating model ---


def test_full_6_turn_live_transcript_replay_with_grounding_guards() -> None:
    catalog = {
        "jalebi",
        "fruit chaat",
        "coconut barfi",
        "gur-khurma",
        "kesar fruit salad",
        "coconut ladoo",
    }
    shown = genie.extract_shown_items("search_restaurants", _dessert_search_result())
    max_total = Decimal("350.00")
    allergens = ["dairy"]
    city = "Bengaluru"

    # Turn 1: "im feeling to eat something sweet with in 350 rupees so order me some thing"
    t1_user = "im feeling to eat something sweet with in 350 rupees so order me some thing"
    assert genie.extract_chat_category(t1_user) == "dessert"
    assert genie.extract_chat_limits(t1_user)[0] == Decimal("350.00")
    t1_reply = genie.ground_reply_to_tool_results(
        "Would you like jalebi, chocolate or fruit?",
        shown,
        user_message=t1_user,
        query_label="dessert",
        catalog_dish_names=catalog,
        city=city,
        allergens=allergens,
        max_total=max_total,
    )
    assert "Kesar Fruit Salad" in t1_reply and "Coconut Ladoo" in t1_reply
    assert "chocolate" not in t1_reply.lower()

    # Turn 2: "jalebi is fine" — fake model invents dairy recipe & ungrounded suggestions
    t2_reply = genie.ground_reply_to_tool_results(
        "Jalebi is made with dairy. How about Fruit Chaat or Coconut Barfi?",
        shown,
        user_message="jalebi is fine",
        query_label="jalebi",
        catalog_dish_names=catalog,
        city=city,
        allergens=allergens,
        max_total=max_total,
    )
    assert "made with dairy" not in t2_reply.lower()
    assert "fruit chaat" not in t2_reply.lower()
    assert "coconut barfi" not in t2_reply.lower()
    assert "Kesar Fruit Salad" in t2_reply

    # Turn 3: "coconut barfi is fine" — fake model blames 'non-veg diet' & invents Gur-Khurma
    t3_reply = genie.ground_reply_to_tool_results(
        "Coconut Barfi doesn't fit a non-veg diet. Try Gur-Khurma!",
        shown,
        user_message="coconut barfi is fine",
        query_label="coconut barfi",
        catalog_dish_names=catalog,
        city=city,
        allergens=allergens,
        max_total=max_total,
    )
    assert "non-veg diet" not in t3_reply.lower()
    assert "gur-khurma" not in t3_reply.lower()
    assert "Coconut Ladoo" in t3_reply

    # Turn 4: "fruit chaat is fine" — fake model replies in Hinglish with bhai
    t4_reply = genie.ground_reply_to_tool_results(
        "Sorry bhai, koi fruit chaat nahi mil raha hai!",
        shown,
        user_message="fruit chaat is fine",
        query_label="fruit chaat",
        catalog_dish_names=catalog,
        city=city,
        allergens=allergens,
        max_total=max_total,
    )
    assert "bhai" not in t4_reply.lower()
    assert not genie.is_wrong_script_reply("fruit chaat is fine", t4_reply)
    assert "Kesar Fruit Salad" in t4_reply

    # Turn 5: "order a biryani" — 0 biryani matches, fake model replies in Devanagari+Urdu blaming ghee & curd
    assert _empty_biryani_result()["total"] == 0
    t5_reply = genie.ground_reply_to_tool_results(
        "बिरयानी में घी और दही ہے so not safe!",
        [],
        user_message="order a biryani",
        query_label="biryani",
        catalog_dish_names=catalog,
        city=city,
        allergens=allergens,
        max_total=max_total,
        alternatives=shown,
    )
    assert not genie.is_wrong_script_reply("order a biryani", t5_reply)
    assert "ghee" not in t5_reply.lower() and "curd" not in t5_reply.lower()
    assert "no dairy-free biryani" in t5_reply.lower()
    assert "Kesar Fruit Salad" in t5_reply

    # Turn 6: "it fine order it" after refusal -> asks exactly one question naming real options
    assert genie.is_vague_order_it_followup("it fine order it") is True
    t6_reply = genie.post_refusal_clarify_question(shown)
    assert t6_reply.count("?") == 1
    assert not genie.is_wrong_script_reply("it fine order it", t6_reply)
    assert "Kesar Fruit Salad" in t6_reply and "Coconut Ladoo" in t6_reply


def test_fix7_false_refusal_replaced_with_shown_dishes() -> None:
    shown = [
        {"dish_id": "D101", "name": "Chicken Biryani", "restaurant_id": "R010", "restaurant_name": "Spice Hub", "price": "260.00", "veg_type": "nonveg", "spice_level": 3, "eta_minutes": 28, "allergens": []},
    ]
    out = genie.ground_reply_to_tool_results(
        "I’m not finding any Chicken Biryani options that fit your preferences right now.",
        shown,
        user_message="chicken biryani for two",
        catalog_dish_names={"chicken biryani"},
    )
    assert "Chicken Biryani" in out
    assert "Rs 260" in out
    assert "not finding any" not in out.lower()


def test_fix7_empty_model_reply_falls_back_to_next_model(monkeypatch) -> None:
    import asyncio
    import httpx2

    monkeypatch.setenv("GENIE_MODEL_CHAIN", "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    genie.reset_model_cooldowns()

    def groq_empty(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}},
        )

    def gemini_ok(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Found Chicken Biryani for Rs 260."}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 6, "totalTokenCount": 11},
            },
        )

    orig_gt, orig_gem = genie._groq_transport, genie._gemini_transport
    genie._groq_transport = httpx2.MockTransport(groq_empty)
    genie._gemini_transport = httpx2.MockTransport(gemini_ok)
    try:
        res = asyncio.run(
            genie._call_model_chain(
                "sys",
                [genie.TurnMessage(role="user", text="chicken biryani")],
                [],
                user_message="chicken biryani",
            )
        )
        assert res.provider == "gemini"
        assert "Chicken Biryani" in res.text
    finally:
        genie._groq_transport = orig_gt
        genie._gemini_transport = orig_gem
        genie.reset_model_cooldowns()
