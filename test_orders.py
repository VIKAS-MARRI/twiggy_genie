"""Phase 3B tests: spice/dish search, order preview/place/track/cancel, and simulator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from db import get_connection
from guardrails import IST, get_now
from main import app
from orders import compute_order_status, get_order_speedup

client = TestClient(app)


@pytest.fixture
def created_user_ids():
    """Remove only synthetic rows created by these tests (in FK-safe order)."""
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


@pytest.fixture
def clock_and_speedup():
    holder = {
        "now": datetime(2026, 12, 21, 12, 0, tzinfo=IST),
        "speedup": 1.0,
    }
    app.dependency_overrides[get_now] = lambda: holder["now"]
    app.dependency_overrides[get_order_speedup] = lambda: holder["speedup"]
    try:
        yield holder
    finally:
        app.dependency_overrides.pop(get_now, None)
        app.dependency_overrides.pop(get_order_speedup, None)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _eval_user(
    created_user_ids: list[str],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int = 5000,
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
    profile = client.get("/api/profile", headers=_auth(token)).json()
    created_user_ids.append(profile["id"])
    return token, profile


def _assert_no_description(obj) -> None:
    if isinstance(obj, dict):
        assert "description" not in obj
        for v in obj.values():
            _assert_no_description(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_description(item)


# --- Unit tests for status simulator ---


def test_compute_order_status_every_step_and_speedup() -> None:
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    assert compute_order_status(t0, "PLACED", t0, speedup=1.0)[0] == "PLACED"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=119), speedup=1.0)[0] == "PLACED"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=120), speedup=1.0)[0] == "ACCEPTED"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=300), speedup=1.0)[0] == "PREPARING"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=900), speedup=1.0)[0] == "OUT_FOR_DELIVERY"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=1800), speedup=1.0)[0] == "DELIVERED"

    # With 10x speedup, 180 real seconds = 1800 effective seconds -> DELIVERED
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=12), speedup=10.0)[0] == "ACCEPTED"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=30), speedup=10.0)[0] == "PREPARING"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=90), speedup=10.0)[0] == "OUT_FOR_DELIVERY"
    assert compute_order_status(t0, "PLACED", t0 + timedelta(seconds=180), speedup=10.0)[0] == "DELIVERED"

    # Cancelled stays CANCELLED regardless of elapsed time
    assert compute_order_status(t0, "CANCELLED", t0 + timedelta(hours=5), speedup=10.0)[0] == "CANCELLED"


# --- Search & menu spice / dish name filters ---


@pytest.mark.integration
def test_search_and_menu_filter_by_spice_and_dish_name(
    created_user_ids: list[str],
    clock_and_speedup: dict,
) -> None:
    clock_and_speedup["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    token, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    headers = _auth(token)

    r = client.get(
        "/api/restaurants/search",
        params={"q": "dosa", "spice_min": 4, "spice_max": 5, "max_price": "400"},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    _assert_no_description(data)
    assert data["total"] > 0
    for rest in data["restaurants"]:
        assert rest["matching_dishes"], "search must return matching dish IDs and prices"
        for d in rest["matching_dishes"]:
            assert "dosa" in d["name"].lower()
            assert d["spice_level"] in (4, 5)
            assert d["id"].startswith("D")
            assert Decimal(d["price"]) <= Decimal("400.00")

    m = client.get(
        "/api/restaurants/R001/menu",
        params={"q": "dosa", "spice_min": 4},
        headers=headers,
    )
    assert m.status_code == 200, m.text
    menu = m.json()
    _assert_no_description(menu)
    assert len(menu["dishes"]) > 0
    for d in menu["dishes"]:
        assert "dosa" in d["name"].lower()
        assert d["spice_level"] >= 4
        assert d["id"].startswith("D")
        assert Decimal(d["price"]) > 0


# --- Confirmation security & order placement ---


@pytest.mark.integration
def test_fake_expired_reused_other_user_and_cart_changed_confirmations(
    created_user_ids: list[str],
    clock_and_speedup: dict,
) -> None:
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    clock_and_speedup["now"] = t0
    token_a, profile_a = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    token_b, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    headers_a = _auth(token_a)
    headers_b = _auth(token_b)

    # Fake & random UUIDs rejected
    assert client.post("/api/orders", json={"confirmation_id": "not-a-uuid"}, headers=headers_a).status_code == 400
    assert (
        client.post(
            "/api/orders",
            json={"confirmation_id": "00000000-0000-0000-0000-000000000000"},
            headers=headers_a,
        ).status_code
        == 404
    )

    # Add D0001 and preview
    cart_resp = client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    assert cart_resp.status_code == 200
    cart_id = cart_resp.json()["cart_id"]

    preview = client.post("/api/orders/preview", json={}, headers=headers_a)
    assert preview.status_code == 200, preview.text
    p = preview.json()
    _assert_no_description(p)
    conf_id = p["confirmation_id"]
    assert conf_id is not None
    assert p["delivery_address"] == profile_a["delivery_address"]
    assert p["eta_minutes"] is not None
    assert p["requires_acknowledgement"] is False

    # Other user cannot use A's confirmation ID
    r_other = client.post("/api/orders", json={"confirmation_id": conf_id}, headers=headers_b)
    assert r_other.status_code == 404

    # Expired confirmation ID (+10 min) rejected
    clock_and_speedup["now"] = t0 + timedelta(minutes=10)
    r_exp = client.post("/api/orders", json={"confirmation_id": conf_id}, headers=headers_a)
    assert r_exp.status_code == 400
    assert r_exp.json()["detail"]["code"] == "confirmation_expired"

    # Fresh preview at t0, then mutate cart -> old confirmation rejected
    clock_and_speedup["now"] = t0
    conf_stale = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    client.patch("/api/cart/items/D0001", json={"quantity": 2}, headers=headers_a)
    r_stale = client.post("/api/orders", json={"confirmation_id": conf_stale}, headers=headers_a)
    assert r_stale.status_code == 409
    assert r_stale.json()["detail"]["code"] == "cart_changed"

    # Fresh preview & place succeeds, empties cart_items, KEEPS carts row
    conf_ok = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    placed = client.post("/api/orders", json={"confirmation_id": conf_ok}, headers=headers_a)
    assert placed.status_code == 201, placed.text
    order = placed.json()
    _assert_no_description(order)
    assert order["status"] == "PLACED"

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT restaurant_id FROM carts WHERE id = %s", (cart_id,))
            cart_row = cur.fetchone()
            cur.execute("SELECT COUNT(*) FROM cart_items WHERE cart_id = %s", (cart_id,))
            item_cnt = cur.fetchone()[0]
    assert cart_row is not None and cart_row[0] is None
    assert item_cnt == 0

    # Reusing the same confirmation ID fails (409)
    r_reuse = client.post("/api/orders", json={"confirmation_id": conf_ok}, headers=headers_a)
    assert r_reuse.status_code == 409
    assert r_reuse.json()["detail"]["code"] == "confirmation_already_used"


@pytest.mark.integration
def test_two_simultaneous_places_create_one_order(
    created_user_ids: list[str],
    clock_and_speedup: dict,
) -> None:
    clock_and_speedup["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    token, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    headers = _auth(token)

    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    conf_id = client.post("/api/orders/preview", json={}, headers=headers).json()["confirmation_id"]

    def _attempt_place(_i: int) -> int:
        # Do not re-enter app lifespan concurrently (MCP session_manager runs once per process).
        c = TestClient(app)
        try:
            return c.post("/api/orders", json={"confirmation_id": conf_id}, headers=headers).status_code
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = sorted(pool.map(_attempt_place, (1, 2)))

    assert statuses == [201, 409], f"Expected exactly one 201 and one 409, got {statuses}"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM orders WHERE confirmation_id = %s", (conf_id,))
            assert cur.fetchone()[0] == 1


@pytest.mark.integration
def test_rechecks_closed_restaurant_and_guardrails_at_place(
    created_user_ids: list[str],
    clock_and_speedup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENFORCE_OPEN_HOURS", "true")
    # Overnight R010 (18:00-02:00 IST)
    token, _ = _eval_user(created_user_ids, diet="nonveg", city="Hyderabad")
    headers = _auth(token)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R010' ORDER BY id LIMIT 1")
            r10_dish = cur.fetchone()[0]
            cur.execute("SELECT id FROM dishes WHERE restaurant_id = 'R001' AND veg_type = 'nonveg' LIMIT 1")
            nonveg_dish = cur.fetchone()[0]

    clock_and_speedup["now"] = datetime(2026, 12, 22, 1, 55, tzinfo=IST)
    client.post("/api/cart/items", json={"dish_id": r10_dish, "quantity": 1}, headers=headers)
    conf_id = client.post("/api/orders/preview", json={}, headers=headers).json()["confirmation_id"]
    assert conf_id is not None

    # Restaurant closes at 02:00 IST before place -> blocked!
    clock_and_speedup["now"] = datetime(2026, 12, 22, 2, 0, tzinfo=IST)
    r_closed = client.post("/api/orders", json={"confirmation_id": conf_id}, headers=headers)
    assert r_closed.status_code == 400
    assert r_closed.json()["detail"]["code"] == "outside_open_hours"

    # Diet change between preview and place -> blocked!
    token2, _ = _eval_user(created_user_ids, diet="nonveg", city="Bengaluru")
    headers2 = _auth(token2)
    clock_and_speedup["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    client.post("/api/cart/items", json={"dish_id": nonveg_dish, "quantity": 1}, headers=headers2)
    conf2 = client.post("/api/orders/preview", json={}, headers=headers2).json()["confirmation_id"]
    client.patch("/api/profile", json={"diet": "veg"}, headers=headers2)
    r_diet = client.post("/api/orders", json={"confirmation_id": conf2}, headers=headers2)
    assert r_diet.status_code == 400
    assert r_diet.json()["detail"]["code"] == "diet_violation"


@pytest.mark.integration
def test_high_value_above_2000_and_over_budget_acknowledgement(
    created_user_ids: list[str],
    clock_and_speedup: dict,
) -> None:
    clock_and_speedup["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)

    # Case 1: Total > Rs 2,000 (10 * D0001 = 3430.00)
    token_hv, profile_hv = _eval_user(created_user_ids, diet="veg", city="Bengaluru", budget=5000)
    headers_hv = _auth(token_hv)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 10}, headers=headers_hv)

    p1 = client.post("/api/orders/preview", json={}, headers=headers_hv).json()
    assert Decimal(p1["total_amount"]) == Decimal("3430.00")
    assert p1["confirmation_id"] is None
    assert p1["requires_acknowledgement"] is True
    assert p1["acknowledged"] is False
    assert any("2000" in w for w in p1["warnings"])

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM confirmations WHERE user_id = %s", (profile_hv["id"],))
            assert cur.fetchone()[0] == 0

    # Wrong acknowledged total still gives no ID
    p_wrong = client.post(
        "/api/orders/preview", json={"acknowledge_total": "3429.99"}, headers=headers_hv
    ).json()
    assert p_wrong["confirmation_id"] is None

    # Exact total acknowledged mints ID and places order
    p2 = client.post(
        "/api/orders/preview", json={"acknowledge_total": "3430.00"}, headers=headers_hv
    ).json()
    assert p2["confirmation_id"] is not None
    assert p2["acknowledged"] is True
    assert client.post("/api/orders", json={"confirmation_id": p2["confirmation_id"]}, headers=headers_hv).status_code == 201

    # Case 2: Over default budget (343.00 > 300.00, under 2000)
    token_b, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru", budget=300)
    headers_b = _auth(token_b)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_b)

    pb1 = client.post("/api/orders/preview", json={}, headers=headers_b).json()
    assert pb1["confirmation_id"] is None
    assert pb1["requires_acknowledgement"] is True
    assert any("budget" in w.lower() for w in pb1["warnings"])

    pb2 = client.post(
        "/api/orders/preview", json={"acknowledge_total": "343.00"}, headers=headers_b
    ).json()
    assert pb2["confirmation_id"] is not None
    assert pb2["acknowledged"] is True
    assert client.post("/api/orders", json={"confirmation_id": pb2["confirmation_id"]}, headers=headers_b).status_code == 201


@pytest.mark.integration
def test_order_lifecycle_tracking_cancel_rules_and_isolation(
    created_user_ids: list[str],
    clock_and_speedup: dict,
) -> None:
    t0 = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    clock_and_speedup["now"] = t0
    clock_and_speedup["speedup"] = 1.0
    token_a, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    token_b, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru")
    headers_a = _auth(token_a)
    headers_b = _auth(token_b)

    # Order 1: step through all 5 statuses
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    c1 = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    o1 = client.post("/api/orders", json={"confirmation_id": c1}, headers=headers_a).json()
    o1_id = o1["id"]
    assert o1["status"] == "PLACED"

    # Cross-user isolation
    assert client.get(f"/api/orders/{o1_id}", headers=headers_b).status_code == 404
    assert client.post(f"/api/orders/{o1_id}/cancel", headers=headers_b).status_code == 404

    for elapsed, expected_status, can_cancel in (
        (0, "PLACED", True),
        (120, "ACCEPTED", True),
        (300, "PREPARING", False),
        (900, "OUT_FOR_DELIVERY", False),
        (1800, "DELIVERED", False),
    ):
        clock_and_speedup["now"] = t0 + timedelta(seconds=elapsed)
        tracked = client.get(f"/api/orders/{o1_id}", headers=headers_a).json()
        assert tracked["status"] == expected_status
        assert tracked["can_cancel"] is can_cancel

    # Cannot cancel once DELIVERED (or PREPARING — check below on order 2)
    assert client.post(f"/api/orders/{o1_id}/cancel", headers=headers_a).status_code == 409

    # Order 2: cannot cancel at PREPARING
    clock_and_speedup["now"] = t0
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    c2 = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    o2_id = client.post("/api/orders", json={"confirmation_id": c2}, headers=headers_a).json()["id"]
    clock_and_speedup["now"] = t0 + timedelta(seconds=300)
    r_prep_cancel = client.post(f"/api/orders/{o2_id}/cancel", headers=headers_a)
    assert r_prep_cancel.status_code == 409
    assert r_prep_cancel.json()["detail"]["code"] == "order_not_cancellable"

    # Order 3: cancel succeeds while ACCEPTED and stays CANCELLED
    clock_and_speedup["now"] = t0
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    c3 = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    o3_id = client.post("/api/orders", json={"confirmation_id": c3}, headers=headers_a).json()["id"]
    clock_and_speedup["now"] = t0 + timedelta(seconds=120)
    cancelled = client.post(f"/api/orders/{o3_id}/cancel", headers=headers_a)
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"
    clock_and_speedup["now"] = t0 + timedelta(hours=2)
    assert client.get(f"/api/orders/{o3_id}", headers=headers_a).json()["status"] == "CANCELLED"

    # Order 4: cancel succeeds while PLACED with speedup=10.0 check
    clock_and_speedup["now"] = t0
    clock_and_speedup["speedup"] = 10.0
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a)
    c4 = client.post("/api/orders/preview", json={}, headers=headers_a).json()["confirmation_id"]
    o4_id = client.post("/api/orders", json={"confirmation_id": c4}, headers=headers_a).json()["id"]
    assert client.post(f"/api/orders/{o4_id}/cancel", headers=headers_a).status_code == 200


@pytest.mark.integration
def test_preview_warning_no_acknowledge_total_leak_and_order_sse_stream(
    created_user_ids: list[str],
    clock_and_speedup,
) -> None:
    token, _ = _eval_user(created_user_ids, diet="veg", city="Bengaluru", budget=200)
    headers = _auth(token)
    clock_and_speedup["now"] = datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    clock_and_speedup["speedup"] = 1.0

    # D0001 is 343 -> over budget (200). 10x = 3430 -> over both budget and 2000.
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 10}, headers=headers)
    prev = client.post("/api/orders/preview", json={}, headers=headers)
    assert prev.status_code == 200
    body = prev.json()
    assert body["confirmation_id"] is None
    assert body["requires_acknowledgement"] is True
    joined_warnings = " ".join(body["warnings"]).lower()
    assert "acknowledge_total" in joined_warnings
    assert "preview_order" in joined_warnings
    assert "explicit" in joined_warnings
    assert str(body["total_amount"]) in joined_warnings

    # Ack with exact total and place order, then verify SSE /stream on terminal CANCELLED order.
    prev2 = client.post(
        "/api/orders/preview",
        json={"acknowledge_total": body["total_amount"]},
        headers=headers,
    ).json()
    assert prev2["confirmation_id"] is not None
    order = client.post(
        "/api/orders",
        json={"confirmation_id": prev2["confirmation_id"]},
        headers=headers,
    ).json()
    assert client.post(f"/api/orders/{order['id']}/cancel", headers=headers).status_code == 200

    with client.stream("GET", f"/api/orders/{order['id']}/stream", headers=headers) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        raw = "".join(resp.iter_text())
    assert "event: status" in raw
    assert "CANCELLED" in raw
    assert "event: done" in raw
