"""Phase 1 TDD tests: allergen extraction, cart-persisted constraints, limits, and MCP elicitation."""

from __future__ import annotations

import asyncio
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import mcp.types as types
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.elicitation import AcceptedElicitation, CancelledElicitation, DeclinedElicitation
from mcp.server.mcpserver.exceptions import ToolError

from pydantic import BaseModel

import genie
import guardrails
import mcp_server
import orders
from db import get_connection
from guardrails import IST, check_allergens
from seed import normalize_user_allergens

# --- 1. Table-driven allergen extraction test (45+ phrasings incl. negations) ---

ALLERGEN_CASES: list[tuple[str, list[str], bool]] = [
    # Standard English forms
    ("no peanuts please", ["peanut"], True),
    ("no peanut butter", ["peanut"], True),
    ("without dairy", ["dairy"], True),
    ("avoid shellfish", ["shellfish"], True),
    ("skip egg", ["egg"], True),
    ("exclude gluten", ["gluten"], True),
    ("I'm allergic to soy", ["soy"], True),
    ("allergic to peanuts", ["peanut"], True),
    ("I have a peanut allergy", ["peanut"], True),
    ("allergy to dairy", ["dairy"], True),
    ("intolerant to lactose", ["dairy"], True),
    ("lactose intolerance", ["dairy"], True),
    ("gluten free meal", ["gluten"], True),
    ("dairy-free options", ["dairy"], True),
    ("nut-free dessert", ["tree_nut"], True),
    ("tree nut free", ["tree_nut"], True),
    # "I can't eat X" / "I cannot eat X" / "cannot have X"
    ("I can't eat peanuts", ["peanut"], True),
    ("i cant eat dairy", ["dairy"], True),
    ("I cannot eat shellfish", ["shellfish"], True),
    ("I can't have egg", ["egg"], True),
    ("can't eat soy or gluten", ["gluten", "soy"], True),
    # "X makes me sick"
    ("peanuts make me sick", ["peanut"], True),
    ("dairy makes me sick", ["dairy"], True),
    ("shellfish makes me sick", ["shellfish"], True),
    ("soy makes me sick", ["soy"], True),
    ("prawns make me sick", ["shellfish"], True),
    ("egg makes me sick", ["egg"], True),
    # "allergic to X and Y" + comma lists
    ("allergic to peanuts and soy", ["peanut", "soy"], True),
    ("allergic to dairy and gluten", ["dairy", "gluten"], True),
    ("allergic to peanuts, dairy, and soy", ["dairy", "peanut", "soy"], True),
    ("no peanuts, egg or shellfish", ["egg", "peanut", "shellfish"], True),
    ("without milk, wheat, and soya", ["dairy", "gluten", "soy"], True),
    ("I can't eat eggs, prawns, or peanuts", ["egg", "peanut", "shellfish"], True),
    # Tree nut aliases: cashew, almond, walnut -> tree_nut
    ("allergic to cashews", ["tree_nut"], True),
    ("no almond please", ["tree_nut"], True),
    ("I can't eat walnuts", ["tree_nut"], True),
    ("cashew makes me sick", ["tree_nut"], True),
    ("allergic to cashew, almond and walnut", ["tree_nut"], True),
    ("no kaju or badam", ["tree_nut"], True),
    # Hinglish
    ("moongfali mat daalna", ["peanut"], True),
    ("mungfali mat dalna", ["peanut"], True),
    ("kaju mat daalna", ["tree_nut"], True),
    ("bina peanut aur soy se allergy", ["peanut", "soy"], True),
    ("doodh mat dalna, allergy hai", ["dairy"], True),
    ("anda nahi khaa sakta", ["egg"], True),
    ("bina moongfali ke", ["peanut"], True),
    ("moongfali se allergy hai", ["peanut"], True),
    # Unrecognised allergens: explicit allergy phrasing stays fail-closed
    ("allergic to fish", ["fish"], False),
    ("I can't eat sesame", ["sesame"], False),
    ("mustard makes me sick", ["mustard"], False),
    ("allergic to kiwi and celery", ["celery", "kiwi"], False),
    ("I'm allergic to sesame", ["sesame"], False),
    ("I'm allergic to kiwi", ["kiwi"], False),
    ("kiwi se allergy hai", ["kiwi"], False),
    ("no sesame please", ["sesame"], False),
    ("fish-free meal", ["fish"], False),
    ("mustard mat daalna", ["mustard"], False),
    ("allergic to peanuts and sesame", ["peanut", "sesame"], False),
    # FIX 1: Ordinary food-preference phrasing must NOT become untracked allergens
    ("no onion please", [], True),
    ("no onion no garlic", [], True),
    ("sugar free", [], True),
    ("without ice", [], True),
    ("no coriander", [], True),
    ("skip the drinks", [], True),
    ("no lupin please", [], True),
    ("saffron mat daalna", [], True),
    # Negations MUST NOT add allergens
    ("I am not allergic to peanuts", [], True),
    ("not allergic to dairy or soy", [], True),
    ("never allergic to eggs", [], True),
    ("no longer allergic to gluten", [], True),
    ("I don't have a peanut allergy", [], True),
    ("I do not have any shellfish allergy", [], True),
    ("order a spicy veg dosa", [], True),
    ("make it two", [], True),
]


def test_allergen_table_has_at_least_40_cases() -> None:
    assert len(ALLERGEN_CASES) >= 40


@pytest.mark.parametrize("phrase,expected,expect_verifiable", ALLERGEN_CASES)
def test_allergen_extraction_and_fail_closed(
    phrase: str, expected: list[str], expect_verifiable: bool
) -> None:
    got_allergens, _got_diet = genie.extract_chat_safety_constraints(phrase)
    assert got_allergens == sorted(expected), f"Phrase {phrase!r}: got {got_allergens}, expected {sorted(expected)}"
    safety = check_allergens(got_allergens, [], "known")
    assert safety.allowed is expect_verifiable, (
        f"Phrase {phrase!r}: allergens={got_allergens}, expected verifiable={expect_verifiable}, got={safety}"
    )
    if not expect_verifiable:
        assert safety.code == "unsupported_allergen"


def test_seed_aliases_map_cashew_almond_walnut_to_tree_nut() -> None:
    assert normalize_user_allergens(["cashew", "cashews", "almond", "almonds", "walnut", "walnuts"]) == ["tree_nut"]
    assert normalize_user_allergens(["moongfali", "mungfali"]) == ["peanut"]
    assert normalize_user_allergens(["kaju", "badam", "akhrot"]) == ["tree_nut"]


# --- 2. Tightening-only helpers for cart constraints ---


def test_tighten_max_limit_never_loosens() -> None:
    assert guardrails.tighten_max_decimal(None, Decimal("300.00")) == Decimal("300.00")
    assert guardrails.tighten_max_decimal(Decimal("300.00"), None) == Decimal("300.00")
    assert guardrails.tighten_max_decimal(Decimal("300.00"), Decimal("500.00")) == Decimal("300.00")
    assert guardrails.tighten_max_decimal(Decimal("300.00"), Decimal("200.00")) == Decimal("200.00")

    assert guardrails.tighten_max_int(None, 30) == 30
    assert guardrails.tighten_max_int(30, None) == 30
    assert guardrails.tighten_max_int(30, 60) == 30
    assert guardrails.tighten_max_int(30, 20) == 20


# --- 3. Extract max_total and max_eta from chat text in code ---


@pytest.mark.parametrize(
    "text,expected_total,expected_eta",
    [
        ("order something under ₹300", Decimal("300.00"), None),
        ("under Rs 300 please", Decimal("300.00"), None),
        ("under Rs. 250.50", Decimal("250.50"), None),
        ("below ₹500", Decimal("500.00"), None),
        ("max ₹400", Decimal("400.00"), None),
        ("at most 350", Decimal("350.00"), None),
        ("less than ₹1,200", Decimal("1200.00"), None),
        ("300 ke andar veg dosa", Decimal("300.00"), None),
        ("₹450 ke niche", Decimal("450.00"), None),
        ("within 30 minutes", None, 30),
        ("within 25 min", None, 25),
        ("in 20 mins", None, 20),
        ("under 30 minutes", None, 30),
        ("less than 45 minute", None, 45),
        ("at most 40 mins", None, 40),
        ("30 minute ke andar", None, 30),
        ("order something spicy under ₹300 and within 30 minutes", Decimal("300.00"), 30),
        ("veg biryani under 300 in 25 min, no peanuts", Decimal("300.00"), 25),
        ("₹400 ke andar, 20 min ke andar", Decimal("400.00"), 20),
        ("make it two", None, None),
        ("order 10 masala dosas", None, None),
        # FIX 4: Ignore km/items/people and bare values < 20
        ("within 5 km", None, None),
        ("within 50 km", None, None),
        ("max 3", None, None),
        ("max 3 items", None, None),
        ("for at most 4 people", None, None),
        ("under 25 items", None, None),
        ("within 30 people", None, None),
        ("under 19", None, None),
        ("under 300", Decimal("300.00"), None),
        ("under Rs 300", Decimal("300.00"), None),
    ],
)
def test_extract_chat_limits(
    text: str, expected_total: Decimal | None, expected_eta: int | None
) -> None:
    got_total, got_eta = genie.extract_chat_limits(text)
    assert got_total == expected_total, f"Text {text!r}: total={got_total}, expected={expected_total}"
    assert got_eta == expected_eta, f"Text {text!r}: eta={got_eta}, expected={expected_eta}"


# --- 4. MCP elicitation unit tests for high-value preview_order ---


def _fake_high_value_preview(*, ack_total=None, requires_ack=True, total="2500.00"):
    total_dec = Decimal(total)
    ack_dec = Decimal(str(ack_total)).quantize(Decimal("0.01")) if ack_total is not None else None
    acknowledged = requires_ack and ack_dec == total_dec
    return orders.OrderPreviewResponse(
        confirmation_id=uuid4() if (not requires_ack or acknowledged) else None,
        expires_at=datetime(2026, 12, 22, 12, 10, tzinfo=IST) if (not requires_ack or acknowledged) else None,
        cart_id=uuid4(),
        cart_version=2,
        restaurant_id="R001",
        restaurant_name="Test Rest",
        items=[],
        subtotal=total_dec,
        delivery_fee=Decimal("0.00"),
        total_amount=total_dec,
        eta_minutes=20,
        delivery_address="Bengaluru City Centre",
        requires_acknowledgement=requires_ack,
        acknowledged=acknowledged,
        warnings=["Order total exceeds Rs 2000.00"] if requires_ack else [],
    )


def _make_fake_ctx(*, supports_elicitation: bool, elicit_result=None):
    elicit_calls: list[str] = []

    class FakeSession:
        def check_client_capability(self, cap: types.ClientCapabilities) -> bool:
            if cap.elicitation is not None:
                return supports_elicitation
            return False

    class FakeCtx:
        request_context = SimpleNamespace(session=FakeSession())

        async def elicit(self, message: str, schema):
            elicit_calls.append(message)
            return elicit_result

    return FakeCtx(), elicit_calls


class _ConfirmPayload(BaseModel):
    confirm: bool


def test_mcp_preview_elicitation_accept_overrides_model_ack(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_preview(user, **kwargs):
        calls.append(kwargs)
        return _fake_high_value_preview(ack_total=kwargs.get("acknowledge_total"))

    monkeypatch.setattr(mcp_server, "preview_order_for_user", fake_preview)
    dummy_user = SimpleNamespace(id=uuid4())
    token = mcp_server._current_user_var.set(dummy_user)
    try:
        ctx, elicit_calls = _make_fake_ctx(
            supports_elicitation=True,
            elicit_result=AcceptedElicitation(data=_ConfirmPayload(confirm=True)),
        )
        res = asyncio.run(mcp_server.preview_order(acknowledge_total="2500.00", ctx=ctx))
        # Must STILL ask the human via elicitation even though caller passed acknowledge_total!
        assert len(elicit_calls) == 1
        assert "2500.00" in elicit_calls[0]
        assert res.confirmation_id is not None
        assert res.acknowledged is True
        # First DB call must NOT trust caller's acknowledge_total.
        assert calls[0].get("acknowledge_total") is None
        assert calls[1].get("acknowledge_total") == "2500.00"
    finally:
        mcp_server._current_user_var.reset(token)


@pytest.mark.parametrize(
    "elicit_result",
    [
        DeclinedElicitation(),
        CancelledElicitation(),
        AcceptedElicitation(data=_ConfirmPayload(confirm=False)),
    ],
)
def test_mcp_preview_elicitation_decline_or_cancel_blocks_order(monkeypatch, elicit_result) -> None:
    calls: list[dict] = []

    def fake_preview(user, **kwargs):
        calls.append(kwargs)
        return _fake_high_value_preview(ack_total=kwargs.get("acknowledge_total"))

    monkeypatch.setattr(mcp_server, "preview_order_for_user", fake_preview)
    dummy_user = SimpleNamespace(id=uuid4())
    token = mcp_server._current_user_var.set(dummy_user)
    try:
        ctx, elicit_calls = _make_fake_ctx(
            supports_elicitation=True,
            elicit_result=elicit_result,
        )
        with pytest.raises(ToolError) as exc_info:
            asyncio.run(mcp_server.preview_order(acknowledge_total="2500.00", ctx=ctx))
        assert "declined" in str(exc_info.value).lower() or "cancel" in str(exc_info.value).lower()
        assert len(elicit_calls) == 1
        # Must NEVER mint a confirmed preview when declined!
        assert len(calls) == 1
        assert calls[0].get("acknowledge_total") is None
    finally:
        mcp_server._current_user_var.reset(token)


def test_mcp_preview_fallback_two_step_without_elicitation(monkeypatch) -> None:
    def fake_preview(user, **kwargs):
        return _fake_high_value_preview(ack_total=kwargs.get("acknowledge_total"))

    monkeypatch.setattr(mcp_server, "preview_order_for_user", fake_preview)
    dummy_user = SimpleNamespace(id=uuid4())
    token = mcp_server._current_user_var.set(dummy_user)
    try:
        ctx, elicit_calls = _make_fake_ctx(supports_elicitation=False)
        first = asyncio.run(mcp_server.preview_order(ctx=ctx))
        assert elicit_calls == []
        assert first.confirmation_id is None
        assert first.requires_acknowledgement is True

        second = asyncio.run(mcp_server.preview_order(acknowledge_total="2500.00", ctx=ctx))
        assert second.confirmation_id is not None
        assert second.acknowledged is True
    finally:
        mcp_server._current_user_var.reset(token)


# --- 5. Live DB/MCP integration tests for cart persistence, limits & elicitation ---


@pytest.fixture
def p1_user_ids():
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


def _mint_p1_user(
    url: str,
    ids: list[str],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int = 5000,
) -> tuple[str, str]:
    with httpx2.Client(timeout=30.0) as c:
        r = c.post(
            f"{url}/api/eval/token",
            json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
        )
        assert r.status_code == 200, r.text
        token = r.json()["token"]
        prof = c.get(f"{url}/api/profile", headers={"Authorization": f"Bearer {token}"})
        assert prof.status_code == 200
        ids.append(prof.json()["id"])
        return token, prof.json()["id"]


async def _p1_mcp_call(url: str, token: str, tool: str, args: dict, elicitation_cb=None):
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=30.0
    ) as hc:
        async with streamable_http_client(f"{url}/mcp", http_client=hc) as (r, w):
            session_kwargs = {}
            if elicitation_cb is not None:
                session_kwargs["elicitation_callback"] = elicitation_cb
                session_kwargs["elicitation_capabilities"] = types.ElicitationCapability(
                    form=types.FormElicitationCapability()
                )
            async with ClientSession(r, w, **session_kwargs) as session:
                await session.initialize()
                return await session.call_tool(tool, args)


@pytest.mark.integration
def test_cart_persists_extra_allergens_and_tightens_only(
    shared_live_server_url: str, p1_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.restaurant_id FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND 'peanut' = ANY(d.allergens)
                    ORDER BY d.id LIMIT 1
                    """
                )
                peanut_dish, rest_id = cur.fetchone()
                cur.execute(
                    """
                    SELECT id FROM dishes
                    WHERE restaurant_id = %s AND is_available = TRUE
                      AND veg_type = 'veg' AND allergen_status = 'known'
                      AND NOT ('peanut' = ANY(allergens))
                    ORDER BY id LIMIT 1
                    """,
                    (rest_id,),
                )
                safe_dish = cur.fetchone()[0]

        tok, _ = _mint_p1_user(url, p1_user_ids, diet="veg", allergens=[], budget=5000)

        # 1. Add safe dish WITH exclude_allergens=["peanuts"] -> persisted on cart
        r1 = asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": safe_dish, "quantity": 1, "exclude_allergens": ["peanuts"]})
        )
        assert not r1.is_error, r1.content

        # 2. Subsequent add of peanut dish WITHOUT passing exclude_allergens MUST still be blocked!
        r2 = asyncio.run(_p1_mcp_call(url, tok, "add_to_cart", {"dish_id": peanut_dish, "quantity": 1}))
        assert r2.is_error and "allergen_conflict" in r2.content[0].text

        # 3. Trying to loosen with exclude_allergens=[] MUST NOT drop peanut exclusion!
        r3 = asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": peanut_dish, "quantity": 1, "exclude_allergens": []})
        )
        assert r3.is_error and "allergen_conflict" in r3.content[0].text

        # 4. Separate user adds peanut dish first, previews, then tightens via place_order/preview_order -> blocked!
        tok2, _ = _mint_p1_user(url, p1_user_ids, diet="veg", allergens=[], budget=5000)
        assert not asyncio.run(_p1_mcp_call(url, tok2, "add_to_cart", {"dish_id": peanut_dish, "quantity": 1})).is_error
        prev = asyncio.run(_p1_mcp_call(url, tok2, "preview_order", {}))
        assert not prev.is_error
        cid = prev.structured_content["confirmation_id"]
        assert cid
        blocked_place = asyncio.run(
            _p1_mcp_call(url, tok2, "place_order", {"confirmation_id": cid, "exclude_allergens": ["peanuts"]})
        )
        assert blocked_place.is_error and "allergen_conflict" in blocked_place.content[0].text
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_fix1_unknown_exclude_allergen_blocks_request_but_not_saved_on_cart(
    shared_live_server_url: str, p1_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.is_open = TRUE
                      AND d.is_available = TRUE AND d.veg_type = 'veg'
                      AND d.allergen_status = 'known'
                    ORDER BY d.id LIMIT 1
                    """
                )
                safe_dish = cur.fetchone()[0]

        tok, uid = _mint_p1_user(url, p1_user_ids, diet="veg", allergens=[], budget=5000)

        # 1. Unknown non-UNTRACKED_ALLERGENS value blocks THIS request
        r_kiwi = asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": safe_dish, "quantity": 1, "exclude_allergens": ["kiwi"]})
        )
        assert r_kiwi.is_error and "unsupported_allergen" in r_kiwi.content[0].text

        # 2. It MUST NOT be saved on carts.extra_allergens
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT extra_allergens FROM carts WHERE user_id = %s::uuid", (uid,))
                row = cur.fetchone()
                assert row is None or "kiwi" not in list(row[0] or [])

        # 3. Subsequent normal add_to_cart succeeds!
        r_ok = asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": safe_dish, "quantity": 1})
        )
        assert not r_ok.is_error, r_ok.content

        # 4. UNTRACKED_ALLERGENS (sesame) MUST block AND persist on the cart
        tok2, uid2 = _mint_p1_user(url, p1_user_ids, diet="veg", allergens=[], budget=5000)
        r_ses = asyncio.run(
            _p1_mcp_call(url, tok2, "add_to_cart", {"dish_id": safe_dish, "quantity": 1, "exclude_allergens": ["sesame"]})
        )
        assert r_ses.is_error and "unsupported_allergen" in r_ses.content[0].text
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT extra_allergens FROM carts WHERE user_id = %s::uuid", (uid2,))
                assert "sesame" in list(cur.fetchone()[0] or [])

        # 5. Ordinary chat phrasing "no onion no garlic" extracts [] -> normal add_to_cart succeeds
        extracted, _ = genie.extract_chat_safety_constraints("no onion no garlic")
        assert extracted == []
        r_after = asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": safe_dish, "quantity": 2, "exclude_allergens": extracted})
        )
        assert not r_after.is_error, r_after.content
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_fix2_limits_clear_on_order_and_empty_and_expire_after_30_min(
    shared_live_server_url: str, p1_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.price FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND cardinality(d.allergens) = 0 AND d.price <= 280
                    ORDER BY d.price ASC, d.id ASC LIMIT 1
                    """
                )
                cheap_dish, cheap_price = cur.fetchone()
                cur.execute(
                    """
                    SELECT d.id, d.price FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND cardinality(d.allergens) = 0 AND d.price > 300
                    ORDER BY d.price ASC, d.id ASC LIMIT 1
                    """
                )
                expensive_dish, _exp_price = cur.fetchone()

        tok, uid = _mint_p1_user(url, p1_user_ids, diet="veg", allergens=[], budget=5000)

        # 1. Order cheap dish with max_total=300 and real allergen peanut
        assert not asyncio.run(
            _p1_mcp_call(
                url,
                tok,
                "add_to_cart",
                {"dish_id": cheap_dish, "quantity": 1, "max_total": "300.00", "max_eta": 50, "exclude_allergens": ["peanut"]},
            )
        ).is_error
        prev = asyncio.run(_p1_mcp_call(url, tok, "preview_order", {}))
        assert not prev.is_error, prev.content
        cid = prev.structured_content["confirmation_id"]
        placed = asyncio.run(_p1_mcp_call(url, tok, "place_order", {"confirmation_id": cid}))
        assert not placed.is_error, placed.content

        # After order: limits MUST be cleared, real allergen peanut MUST remain saved!
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT extra_allergens, max_total, max_eta, limits_set_at FROM carts WHERE user_id = %s::uuid",
                    (uid,),
                )
                ea, mt, me, lsa = cur.fetchone()
                assert "peanut" in list(ea or [])
                assert mt is None and me is None and lsa is None

        # Adding dish > 300 and previewing MUST now succeed!
        r_exp = asyncio.run(_p1_mcp_call(url, tok, "add_to_cart", {"dish_id": expensive_dish, "quantity": 1}))
        assert not r_exp.is_error, r_exp.content
        prev_exp = asyncio.run(_p1_mcp_call(url, tok, "preview_order", {}))
        assert not prev_exp.is_error, prev_exp.content

        # 2. Emptying cart clears max_total/max_eta/limits_set_at
        assert not asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": expensive_dish, "quantity": 1, "max_total": "900.00"})
        ).is_error
        assert not asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": expensive_dish, "quantity": 0})
        ).is_error
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT max_total, max_eta, limits_set_at FROM carts WHERE user_id = %s::uuid",
                    (uid,),
                )
                mt2, me2, lsa2 = cur.fetchone()
                assert mt2 is None and me2 is None and lsa2 is None

        # 3. Unused limits expire after 30 minutes
        assert not asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": cheap_dish, "quantity": 1, "max_total": "300.00", "max_eta": 45})
        ).is_error
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE carts SET limits_set_at = now() - interval '31 minutes' WHERE user_id = %s::uuid",
                        (uid,),
                    )
        # Re-read via view_cart -> expired limits cleared, expensive dish allowed!
        vc = asyncio.run(_p1_mcp_call(url, tok, "view_cart", {}))
        assert not vc.is_error
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT extra_allergens, max_total, max_eta, limits_set_at FROM carts WHERE user_id = %s::uuid",
                    (uid,),
                )
                ea3, mt3, me3, lsa3 = cur.fetchone()
                assert "peanut" in list(ea3 or [])
                assert mt3 is None and me3 is None and lsa3 is None
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_cart_persists_max_total_and_max_eta_and_enforces_at_preview_and_place(
    shared_live_server_url: str, p1_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.price FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND cardinality(d.allergens) = 0 AND d.price >= 150
                    ORDER BY d.id LIMIT 1
                    """
                )
                dish_id, price = cur.fetchone()

        tok, _ = _mint_p1_user(url, p1_user_ids, diet="veg", budget=5000)
        assert not asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": dish_id, "quantity": 2})
        ).is_error

        # Tighten max_total below cart subtotal -> preview_order blocked
        low_limit = str((price * 2 - Decimal("1.00")).quantize(Decimal("0.01")))
        prev_blk = asyncio.run(_p1_mcp_call(url, tok, "preview_order", {"max_total": low_limit}))
        assert prev_blk.is_error and "max_total_exceeded" in prev_blk.content[0].text

        # Attempting to loosen max_total to 5000 MUST STILL stay blocked!
        prev_still = asyncio.run(_p1_mcp_call(url, tok, "preview_order", {"max_total": "5000.00"}))
        assert prev_still.is_error and "max_total_exceeded" in prev_still.content[0].text

        # max_eta enforced at preview & place
        tok2, _ = _mint_p1_user(url, p1_user_ids, diet="veg", budget=5000)
        assert not asyncio.run(
            _p1_mcp_call(url, tok2, "add_to_cart", {"dish_id": dish_id, "quantity": 1})
        ).is_error
        prev_ok = asyncio.run(_p1_mcp_call(url, tok2, "preview_order", {}))
        assert not prev_ok.is_error
        cid = prev_ok.structured_content["confirmation_id"]
        place_eta_blk = asyncio.run(
            _p1_mcp_call(url, tok2, "place_order", {"confirmation_id": cid, "max_eta": 1})
        )
        assert place_eta_blk.is_error and "max_eta_exceeded" in place_eta_blk.content[0].text
    finally:
        mcp_server._clock_provider = orig_clock


@pytest.mark.integration
def test_mcp_real_elicitation_decline_and_accept(
    shared_live_server_url: str, p1_user_ids: list[str]
) -> None:
    url = shared_live_server_url
    orig_clock = mcp_server._clock_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 22, 13, 0, tzinfo=IST)
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.price FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE r.city = 'Bengaluru' AND r.open_hours = '10:00-23:00'
                      AND r.is_open = TRUE AND d.is_available = TRUE
                      AND d.veg_type = 'veg' AND d.allergen_status = 'known'
                      AND cardinality(d.allergens) = 0 AND d.price >= 250
                    ORDER BY d.id LIMIT 1
                    """
                )
                dish_id, price = cur.fetchone()
        exact_total = str((price * 10).quantize(Decimal("0.01")))

        tok, uid = _mint_p1_user(url, p1_user_ids, diet="veg", budget=5000)
        assert not asyncio.run(
            _p1_mcp_call(url, tok, "add_to_cart", {"dish_id": dish_id, "quantity": 10})
        ).is_error

        seen_messages: list[str] = []

        async def decline_cb(_context, params):
            seen_messages.append(params.message)
            return types.ElicitResult(action="decline")

        declined = asyncio.run(
            _p1_mcp_call(
                url,
                tok,
                "preview_order",
                {"acknowledge_total": exact_total},
                elicitation_cb=decline_cb,
            )
        )
        assert declined.is_error and "declined" in declined.content[0].text.lower()
        assert len(seen_messages) == 1
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM confirmations WHERE user_id = %s", (uid,))
                assert cur.fetchone()[0] == 0

        async def accept_cb(_context, params):
            seen_messages.append(params.message)
            return types.ElicitResult(action="accept", content={"confirm": True})

        accepted = asyncio.run(
            _p1_mcp_call(url, tok, "preview_order", {}, elicitation_cb=accept_cb)
        )
        assert not accepted.is_error, accepted.content
        assert accepted.structured_content["confirmation_id"] is not None
        assert accepted.structured_content["acknowledged"] is True
        assert len(seen_messages) == 2
    finally:
        mcp_server._clock_provider = orig_clock
