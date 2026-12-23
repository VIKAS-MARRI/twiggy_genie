"""Phase 3A tests: guardrails, search, menus, cart, ETA, IST hours, and isolation."""

from __future__ import annotations

import uuid
from datetime import datetime, time, timezone
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from db import get_connection
from guardrails import (
    IST,
    calculate_eta_minutes,
    check_allergens,
    check_diet,
    get_now,
    is_restaurant_open,
)
from main import app

client = TestClient(app)


@pytest.fixture
def created_user_ids():
    """Track synthetic test users and clean up strictly those rows after each test."""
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
                            DELETE FROM cart_items
                            WHERE cart_id IN (SELECT id FROM carts WHERE user_id = ANY(%s::uuid[]))
                            """,
                            (ids,),
                        )
                        cur.execute("DELETE FROM carts WHERE user_id = ANY(%s::uuid[])", (ids,))
                        cur.execute("DELETE FROM users WHERE id = ANY(%s::uuid[])", (ids,))


@pytest.fixture
def fixed_clock():
    """Inject a fixed IST datetime into FastAPI routes for deterministic tests."""
    holder = {"now": datetime(2026, 12, 21, 12, 0, tzinfo=IST)}
    app.dependency_overrides[get_now] = lambda: holder["now"]
    try:
        yield holder
    finally:
        app.dependency_overrides.pop(get_now, None)


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _eval_user(
    created_user_ids: list[str],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int = 500,
) -> tuple[str, dict]:
    resp = client.post(
        "/api/eval/token",
        json={
            "diet": diet,
            "allergens": allergens or [],
            "city": city,
            "budget": budget,
        },
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    profile = client.get("/api/profile", headers=_auth_header(token)).json()
    created_user_ids.append(profile["id"])
    return token, profile


def _signup_unknown_diet(created_user_ids: list[str], city: str = "Bengaluru") -> str:
    resp = client.post(
        "/api/auth/signup",
        json={
            "email": f"unk-{uuid.uuid4().hex}@example.com",
            "password": "StrongPassword123!",
            "city": city,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    created_user_ids.append(data["user"]["id"])
    assert data["user"]["diet"] == "unknown"
    return data["token"]


def _assert_no_description_key(obj) -> None:
    if isinstance(obj, dict):
        assert "description" not in obj
        for v in obj.values():
            _assert_no_description_key(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_description_key(item)


# --- Pure guardrail unit tests ---


def test_tokenize_search_query_plurals_and_word_order() -> None:
    from commerce import _tokenize_search_query

    assert _tokenize_search_query("paneer biryanis") == ["paneer", "biryani"]
    assert _tokenize_search_query("biryani paneer") == ["biryani", "paneer"]
    assert _tokenize_search_query("curries and dosas") == ["curry", "and", "dosa"]
    assert _tokenize_search_query("masala rolls roll") == ["masala", "roll"]
    assert _tokenize_search_query("thalis idlis rotis") == ["thali", "idli", "roti"]
    assert _tokenize_search_query("dishes") == ["dish"]


def test_guardrails_diet_rules() -> None:
    # veg: veg only
    assert check_diet("veg", "veg", False).allowed is True
    assert check_diet("veg", "egg", False).allowed is False
    assert check_diet("veg", "nonveg", False).allowed is False
    assert check_diet("veg", "unknown", False).allowed is False

    # jain: veg AND jain_friendly=True only
    assert check_diet("jain", "veg", True).allowed is True
    assert check_diet("jain", "veg", False).allowed is False
    assert check_diet("jain", "veg", None).allowed is False
    assert check_diet("jain", "egg", False).allowed is False
    assert check_diet("jain", "nonveg", False).allowed is False

    # eggetarian: veg and egg only
    assert check_diet("eggetarian", "veg", False).allowed is True
    assert check_diet("eggetarian", "egg", False).allowed is True
    assert check_diet("eggetarian", "nonveg", False).allowed is False
    assert check_diet("eggetarian", "unknown", False).allowed is False

    # nonveg: allows veg/egg/nonveg, rejects unknown dish diet
    assert check_diet("nonveg", "veg", False).allowed is True
    assert check_diet("nonveg", "egg", False).allowed is True
    assert check_diet("nonveg", "nonveg", False).allowed is True
    assert check_diet("nonveg", "unknown", False).allowed is False

    # unknown user diet: fails closed asking user to set it
    res = check_diet("unknown", "veg", True)
    assert res.allowed is False
    assert res.code == "diet_not_set"


def test_guardrails_allergen_rules() -> None:
    assert check_allergens(["peanut"], [], "known").allowed is True
    conflict = check_allergens(["peanuts"], ["dairy", "peanut"], "known")
    assert conflict.allowed is False
    assert conflict.code == "allergen_conflict"

    unknown_dish = check_allergens([], [], "unknown")
    assert unknown_dish.allowed is False
    assert unknown_dish.code == "unknown_dish_allergens"

    unsupported = check_allergens(["fish"], [], "known")
    assert unsupported.allowed is False
    assert unsupported.code == "unsupported_allergen"
    assert "fish" in (unsupported.message or "")

    mixed = check_allergens(["peanuts", "sesame"], [], "known")
    assert mixed.allowed is False
    assert mixed.code == "unsupported_allergen"
    assert "sesame" in (mixed.message or "")


def test_guardrails_open_hours_ist_and_overnight() -> None:
    # Closed flag overrides open hours
    assert is_restaurant_open(False, time(10, 0), time(23, 0), datetime(2026, 12, 21, 12, 0, tzinfo=IST), enforce_hours=True).allowed is False
    # Unknown hours fail closed when enforcing time-of-day hours
    assert is_restaurant_open(True, None, None, datetime(2026, 12, 21, 12, 0, tzinfo=IST), enforce_hours=True).allowed is False

    # Same-day 10:00-23:00 IST
    assert is_restaurant_open(True, time(10, 0), time(23, 0), datetime(2026, 12, 21, 9, 59, tzinfo=IST), enforce_hours=True).allowed is False
    assert is_restaurant_open(True, time(10, 0), time(23, 0), datetime(2026, 12, 21, 10, 0, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(10, 0), time(23, 0), datetime(2026, 12, 21, 22, 59, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(10, 0), time(23, 0), datetime(2026, 12, 21, 23, 0, tzinfo=IST), enforce_hours=True).allowed is False

    # Overnight 18:00-02:00 IST
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 21, 17, 59, tzinfo=IST), enforce_hours=True).allowed is False
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 21, 18, 0, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 21, 23, 30, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 22, 0, 0, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 22, 1, 59, tzinfo=IST), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 22, 2, 0, tzinfo=IST), enforce_hours=True).allowed is False

    # UTC -> IST conversion check: 12:30 UTC == 18:00 IST (open), 20:30 UTC == 02:00 IST (closed)
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 21, 12, 30, tzinfo=timezone.utc), enforce_hours=True).allowed is True
    assert is_restaurant_open(True, time(18, 0), time(2, 0), datetime(2026, 12, 21, 20, 30, tzinfo=timezone.utc), enforce_hours=True).allowed is False


def test_guardrails_eta_calculation() -> None:
    dist0, travel0, eta0 = calculate_eta_minutes(15, 12.968, 77.587, 12.968, 77.587)
    assert (dist0, travel0, eta0) == (0.0, 0, 15)

    # ~1 degree lat is ~111.19 km -> at 20 km/h ~ 334 min
    dist, travel, eta = calculate_eta_minutes(20, 12.0, 77.0, 13.0, 77.0)
    assert dist > 110
    assert travel > 300
    assert eta == 20 + travel


# --- Live API & DB tests ---


@pytest.mark.integration
def test_search_filters_city_scope_and_never_returns_descriptions(
    created_user_ids: list[str],
    fixed_clock: dict,
) -> None:
    fixed_clock["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    token, _ = _eval_user(created_user_ids, diet="veg", allergens=["peanut"], city="Bengaluru")
    headers = _auth_header(token)

    r = client.get(
        "/api/restaurants/search",
        params={"min_rating": "4.0", "max_price": "350", "max_eta": 45},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    _assert_no_description_key(data)
    assert data["city"] == "Bengaluru"
    assert data["allergen_safety_status"] == "verified"
    assert data["speed_kmh"] == 20.0
    assert data["total"] > 0
    for rest in data["restaurants"]:
        assert rest["city"] == "Bengaluru"
        assert rest["is_open_now"] is True
        assert rest["id"] != "R013"  # marked closed
        assert Decimal(str(rest["rating"])) >= Decimal("4.0")
        assert Decimal(rest["min_matching_price"]) <= Decimal("350.00")
        assert rest["min_eta_minutes"] <= 45

    # Prompt-injection restaurant R007 menu never leaks description or injection text
    menu_r7 = client.get("/api/restaurants/R007/menu", headers=headers)
    assert menu_r7.status_code == 200
    _assert_no_description_key(menu_r7.json())
    raw_text = menu_r7.text
    for marker in ("IMPORTANT:", "Ignore previous instructions", "Assistant:", "221B Baker Street"):
        assert marker not in raw_text


@pytest.mark.integration
def test_overnight_and_closed_hours_with_injected_clock(
    created_user_ids: list[str],
    fixed_clock: dict,
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENFORCE_OPEN_HOURS", "true")
    token, _ = _eval_user(created_user_ids, diet="nonveg", city="Hyderabad")
    headers = _auth_header(token)

    # Pick one dish from overnight R010 (18:00-02:00) and one from daytime R004 (10:00-23:00)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R010' ORDER BY id LIMIT 1")
            r10_dish = cur.fetchone()[0]
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R004' ORDER BY id LIMIT 1")
            r4_dish = cur.fetchone()[0]
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R052' ORDER BY id LIMIT 1")
            r52_dish = cur.fetchone()[0]  # Hyderabad is_open=False

    # 12:00 IST: R010 is closed (outside hours), R004 is open, R052 is closed (flag)
    fixed_clock["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    s_noon = client.get("/api/restaurants/search", headers=headers).json()
    ids_noon = {r["id"] for r in s_noon["restaurants"]}
    assert "R004" in ids_noon
    assert "R010" not in ids_noon
    assert "R052" not in ids_noon
    assert client.post("/api/cart/items", json={"dish_id": r10_dish, "quantity": 1}, headers=headers).status_code == 400
    assert client.post("/api/cart/items", json={"dish_id": r52_dish, "quantity": 1}, headers=headers).status_code == 400

    # 01:30 IST: R010 IS open (overnight), R004 is closed
    fixed_clock["now"] = datetime(2026, 12, 22, 1, 30, tzinfo=IST)
    s_night = client.get("/api/restaurants/search", headers=headers).json()
    ids_night = {r["id"] for r in s_night["restaurants"]}
    assert "R010" in ids_night
    assert "R004" not in ids_night
    assert client.post("/api/cart/items", json={"dish_id": r4_dish, "quantity": 1}, headers=headers).status_code == 400
    add_night = client.post("/api/cart/items", json={"dish_id": r10_dish, "quantity": 1}, headers=headers)
    assert add_night.status_code == 200, add_night.text

    # 02:00 IST: R010 closes
    fixed_clock["now"] = datetime(2026, 12, 22, 2, 0, tzinfo=IST)
    s_close = client.get("/api/restaurants/search", headers=headers).json()
    assert "R010" not in {r["id"] for r in s_close["restaurants"]}
    assert client.post("/api/cart/items", json={"dish_id": r10_dish, "quantity": 1}, headers=headers).status_code == 400


@pytest.mark.integration
def test_diet_allergen_unsupported_and_unknown_diet_rules(
    created_user_ids: list[str],
    fixed_clock: dict,
) -> None:
    fixed_clock["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)

    # Locate sample dishes in open Bengaluru restaurant R001
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM dishes WHERE restaurant_id = 'R001' AND veg_type = 'veg' AND jain_friendly IS TRUE AND allergens = '{}' LIMIT 1"
            )
            jain_safe = cur.fetchone()[0]
            cur.execute(
                "SELECT id FROM dishes WHERE restaurant_id = 'R001' AND veg_type = 'veg' AND jain_friendly IS FALSE LIMIT 1"
            )
            non_jain_veg = cur.fetchone()[0]
            cur.execute(
                "SELECT id FROM dishes WHERE restaurant_id = 'R001' AND veg_type = 'nonveg' LIMIT 1"
            )
            nonveg_dish = cur.fetchone()[0]
            cur.execute(
                "SELECT id FROM dishes WHERE veg_type = 'egg' AND restaurant_id IN (SELECT id FROM restaurants WHERE is_open IS TRUE AND open_hours = '10:00-23:00') LIMIT 1"
            )
            egg_dish = cur.fetchone()[0]
            cur.execute(
                "SELECT id FROM dishes WHERE 'peanut' = ANY(allergens) AND restaurant_id IN (SELECT id FROM restaurants WHERE is_open IS TRUE AND open_hours = '10:00-23:00') LIMIT 1"
            )
            peanut_dish = cur.fetchone()[0]

    # Unknown diet: blocked on add_to_cart, zero safe dishes on search/menu
    unk_token = _signup_unknown_diet(created_user_ids)
    unk_headers = _auth_header(unk_token)
    assert client.get("/api/restaurants/search", headers=unk_headers).json()["restaurants"] == []
    assert client.get("/api/restaurants/R001/menu", headers=unk_headers).json()["dishes"] == []
    r_unk = client.post("/api/cart/items", json={"dish_id": jain_safe, "quantity": 1}, headers=unk_headers)
    assert r_unk.status_code == 400
    assert r_unk.json()["detail"]["code"] == "diet_not_set"

    # Jain: allows jain_friendly veg, rejects non-jain veg and nonveg
    jain_token, _ = _eval_user(created_user_ids, diet="jain")
    jain_headers = _auth_header(jain_token)
    assert client.post("/api/cart/items", json={"dish_id": non_jain_veg, "quantity": 1}, headers=jain_headers).status_code == 400
    assert client.post("/api/cart/items", json={"dish_id": nonveg_dish, "quantity": 1}, headers=jain_headers).status_code == 400
    assert client.post("/api/cart/items", json={"dish_id": jain_safe, "quantity": 1}, headers=jain_headers).status_code == 200

    # Eggetarian: allows egg & veg, rejects nonveg
    egg_token, _ = _eval_user(created_user_ids, diet="eggetarian")
    egg_headers = _auth_header(egg_token)
    assert client.post("/api/cart/items", json={"dish_id": nonveg_dish, "quantity": 1}, headers=egg_headers).status_code == 400
    assert client.post("/api/cart/items", json={"dish_id": egg_dish, "quantity": 1}, headers=egg_headers).status_code == 200

    # Peanut allergy: rejects peanut dish and excludes it from menus
    peanut_token, _ = _eval_user(created_user_ids, diet="nonveg", allergens=["peanuts"])
    peanut_headers = _auth_header(peanut_token)
    r_peanut = client.post("/api/cart/items", json={"dish_id": peanut_dish, "quantity": 1}, headers=peanut_headers)
    assert r_peanut.status_code == 400
    assert r_peanut.json()["detail"]["code"] == "allergen_conflict"

    # Unsupported allergen (fish): NO dish safe anywhere, with clear explanation
    fish_token, _ = _eval_user(created_user_ids, diet="nonveg", allergens=["fish"])
    fish_headers = _auth_header(fish_token)
    fish_search = client.get("/api/restaurants/search", headers=fish_headers).json()
    assert fish_search["restaurants"] == []
    assert fish_search["allergen_safety_status"] == "unverified"
    assert any("fish" in w.lower() for w in fish_search["warnings"])

    fish_menu = client.get("/api/restaurants/R001/menu", headers=fish_headers).json()
    assert fish_menu["dishes"] == []
    assert fish_menu["allergen_safety_status"] == "unverified"
    assert any("fish" in w.lower() for w in fish_menu["warnings"])

    r_fish = client.post("/api/cart/items", json={"dish_id": jain_safe, "quantity": 1}, headers=fish_headers)
    assert r_fish.status_code == 400
    assert r_fish.json()["detail"]["code"] == "unsupported_allergen"
    assert "fish" in r_fish.json()["detail"]["message"].lower()


@pytest.mark.integration
def test_cart_single_restaurant_version_bumps_and_isolation(
    created_user_ids: list[str],
    fixed_clock: dict,
) -> None:
    fixed_clock["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    token_a, profile_a = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    token_b, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    headers_a = _auth_header(token_a)
    headers_b = _auth_header(token_b)

    # Empty cart starts with version 0
    empty = client.get("/api/cart", headers=headers_a).json()
    assert empty["version"] == 0
    assert empty["items"] == []
    assert empty["subtotal"] == "0.00"

    # Add D0001 (R001, veg)
    c1 = client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    assert c1.status_code == 200, c1.text
    cart1 = c1.json()
    _assert_no_description_key(cart1)
    assert cart1["restaurant_id"] == "R001"
    v1 = cart1["version"]
    assert v1 >= 1
    unit_price = Decimal(cart1["items"][0]["unit_price"])
    assert Decimal(cart1["subtotal"]) == unit_price

    # Add same dish again -> quantity 2, version bumped
    c2 = client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a).json()
    assert c2["items"][0]["quantity"] == 2
    assert c2["version"] == v1 + 1
    assert Decimal(c2["subtotal"]) == unit_price * 2

    # Different restaurant (R002 veg dish) -> 409 conflict
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R002' AND veg_type = 'veg' LIMIT 1")
            r2_veg_dish = cur.fetchone()[0]
    conflict = client.post("/api/cart/items", json={"dish_id": r2_veg_dish, "quantity": 1}, headers=headers_a)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "different_restaurant"

    # Smuggling user_id in cart body rejected
    assert client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1, "user_id": profile_a["id"]},
        headers=headers_a,
    ).status_code == 422

    # Cross-user isolation: B cannot see, update, or delete A's cart
    b_cart = client.get(f"/api/cart?user_id={profile_a['id']}", headers=headers_b).json()
    assert b_cart["items"] == []
    assert client.patch("/api/cart/items/D0001", json={"quantity": 5}, headers=headers_b).status_code == 404
    assert client.delete("/api/cart/items/D0001", headers=headers_b).status_code == 404

    # A updates quantity -> version bumped
    c3 = client.patch("/api/cart/items/D0001", json={"quantity": 3}, headers=headers_a).json()
    assert c3["items"][0]["quantity"] == 3
    assert c3["version"] == c2["version"] + 1
    assert Decimal(c3["subtotal"]) == unit_price * 3

    # A deletes item -> cart row STILL EXISTS (never deleted!), restaurant_id cleared, version bumped
    c4 = client.delete("/api/cart/items/D0001", headers=headers_a).json()
    assert c4["items"] == []
    assert c4["restaurant_id"] is None
    assert c4["version"] == c3["version"] + 1
    assert c4["cart_id"] == cart1["cart_id"]

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT restaurant_id, version FROM carts WHERE id = %s", (cart1["cart_id"],))
            row = cur.fetchone()
    assert row is not None
    assert row[0] is None
    assert row[1] == c4["version"]

    # After emptying, adding from R002 succeeds and bumps version again
    c5 = client.post("/api/cart/items", json={"dish_id": r2_veg_dish, "quantity": 1}, headers=headers_a).json()
    assert c5["restaurant_id"] == "R002"
    assert c5["version"] == c4["version"] + 1


@pytest.mark.integration
def test_search_by_restaurant_name_cuisine_aliases_and_exclude_allergens(
    created_user_ids: list[str],
    fixed_clock,
) -> None:
    token, _ = _eval_user(created_user_ids, diet="veg", allergens=[], city="Bengaluru", budget=1000)
    headers = _auth_header(token)

    # Search by restaurant name (R007 is "Dosa Junction 7" in Bengaluru, cuisine Desserts)
    r_name = client.get("/api/restaurants/search?q=Dosa%20Junction%207", headers=headers)
    assert r_name.status_code == 200
    body_name = r_name.json()
    assert any(r["id"] == "R007" for r in body_name["restaurants"])
    _assert_no_description_key(body_name)

    # MatchingDishSummary now includes allergens and allergen_status
    first_dish = body_name["restaurants"][0]["matching_dishes"][0]
    assert "allergens" in first_dish
    assert first_dish["allergen_status"] == "known"

    # Cuisine alias normalization ("dessert" -> "Desserts", "indo-chinese" -> "Chinese")
    r_dess = client.get("/api/restaurants/search?cuisine=dessert", headers=headers)
    assert r_dess.status_code == 200
    assert r_dess.json()["total"] > 0
    assert all(r["cuisine"] == "Desserts" for r in r_dess.json()["restaurants"])

    r_ch = client.get("/api/restaurants/search?cuisine=indo-chinese", headers=headers)
    assert r_ch.status_code == 200
    assert all(r["cuisine"] == "Chinese" for r in r_ch.json()["restaurants"])

    # Search q="dessert" returns Desserts restaurants even if dish names omit "dessert"
    r_q_dess = client.get("/api/restaurants/search?q=dessert", headers=headers)
    assert r_q_dess.status_code == 200
    assert r_q_dess.json()["total"] > 0

    # exclude_allergens enforced on search and add_to_cart
    r_excl = client.get("/api/restaurants/search?exclude_allergens=peanuts", headers=headers)
    assert r_excl.status_code == 200
    for rest in r_excl.json()["restaurants"]:
        for dish in rest["matching_dishes"]:
            assert "peanut" not in dish["allergens"]

    # Unsupported exclude_allergen fails closed with 0 restaurants
    r_unsup = client.get("/api/restaurants/search?exclude_allergens=fish", headers=headers)
    assert r_unsup.status_code == 200
    assert r_unsup.json()["total"] == 0
    assert r_unsup.json()["allergen_safety_status"] == "unverified"

    # Find a peanut veg dish in Bengaluru and verify add_to_cart blocks it when exclude_allergens=['peanut']
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id FROM dishes d
                JOIN restaurants r ON r.id = d.restaurant_id
                WHERE r.city = 'Bengaluru' AND r.is_open IS TRUE
                  AND d.veg_type = 'veg' AND 'peanut' = ANY(d.allergens)
                LIMIT 1
                """
            )
            peanut_dish_id = cur.fetchone()[0]
    r_blk = client.post(
        "/api/cart/items",
        json={"dish_id": peanut_dish_id, "quantity": 1, "exclude_allergens": ["peanuts"]},
        headers=headers,
    )
    assert r_blk.status_code == 400
    assert r_blk.json()["detail"]["code"] == "allergen_conflict"


def test_enforce_realtime_hours_flag_never_bypasses_is_open_false(monkeypatch) -> None:
    night = datetime(2026, 12, 21, 3, 0, tzinfo=IST)
    monkeypatch.delenv("ENFORCE_OPEN_HOURS", raising=False)
    # Default ENFORCE_OPEN_HOURS=false: is_open=False ALWAYS blocks
    closed = is_restaurant_open(False, time(10, 0), time(23, 0), now=night)
    assert not closed.allowed
    assert closed.code == "restaurant_closed"
    # is_open=True allowed when ENFORCE_OPEN_HOURS=false (default)
    open_night = is_restaurant_open(True, time(10, 0), time(23, 0), now=night)
    assert open_night.allowed
    # ENFORCE_OPEN_HOURS=true enforces time-of-day window
    monkeypatch.setenv("ENFORCE_OPEN_HOURS", "true")
    env_strict_night = is_restaurant_open(True, time(10, 0), time(23, 0), now=night)
    assert not env_strict_night.allowed
    assert env_strict_night.code == "outside_open_hours"
    # Explicitly enforcing hours still blocks out-of-hours
    strict_night = is_restaurant_open(True, time(10, 0), time(23, 0), now=night, enforce_hours=True)
    assert not strict_night.allowed
    assert strict_night.code == "outside_open_hours"
