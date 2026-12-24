"""Tests for Bonus features: Group Orders (shared link), Time/Weather suggestions, and Hinglish."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import httpx2
import pytest

import genie_safety
import group_orders
import smart_features
from auth import UserProfile
from db import get_connection
from guardrails import IST

pytestmark = pytest.mark.integration


def _cleanup_users(user_ids: list[str]) -> None:
    if not user_ids:
        return
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM group_order_items WHERE group_order_id IN (SELECT id FROM group_orders WHERE host_user_id = ANY(%s::uuid[]))",
                    (user_ids,),
                )
                cur.execute("DELETE FROM group_orders WHERE host_user_id = ANY(%s::uuid[])", (user_ids,))
                cur.execute(
                    "DELETE FROM order_items WHERE order_id IN (SELECT id FROM orders WHERE user_id = ANY(%s::uuid[]))",
                    (user_ids,),
                )
                cur.execute("DELETE FROM orders WHERE user_id = ANY(%s::uuid[])", (user_ids,))
                cur.execute("DELETE FROM confirmations WHERE user_id = ANY(%s::uuid[])", (user_ids,))
                cur.execute(
                    "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = ANY(%s::uuid[]))",
                    (user_ids,),
                )
                cur.execute("DELETE FROM carts WHERE user_id = ANY(%s::uuid[])", (user_ids,))
                cur.execute("DELETE FROM tokens WHERE user_id = ANY(%s::uuid[])", (user_ids,))
                cur.execute("DELETE FROM users WHERE id = ANY(%s::uuid[])", (user_ids,))


def _mint_user(base: str, user_ids: list[str], *, diet: str = "nonveg", allergens: list[str] | None = None, city: str = "Bengaluru", budget: int = 5000) -> tuple[str, str]:
    with httpx2.Client(timeout=20.0) as c:
        r = c.post(
            f"{base}/api/eval/token",
            json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
        )
        assert r.status_code == 200, r.text
        tok = r.json()["token"]
        pr = c.get(f"{base}/api/profile", headers={"Authorization": f"Bearer {tok}"})
        assert pr.status_code == 200
        uid = pr.json()["id"]
    user_ids.append(uid)
    return tok, uid


def _assert_no_description_or_host_pii(obj) -> None:
    if isinstance(obj, dict):
        assert "description" not in obj
        assert "host_user_id" not in obj
        assert "password_hash" not in obj
        for v in obj.values():
            _assert_no_description_or_host_pii(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_description_or_host_pii(item)


def test_group_order_full_lifecycle_guardrails_and_isolation(shared_live_server_url: str) -> None:
    group_orders.ensure_group_order_tables()
    base = shared_live_server_url.rstrip("/")
    created_ids: list[str] = []

    try:
        host_tok, _host_id = _mint_user(base, created_ids, diet="veg", allergens=[], city="Bengaluru")
        other_tok, _other_id = _mint_user(base, created_ids, diet="veg", allergens=[], city="Bengaluru")
        host_h = {"Authorization": f"Bearer {host_tok}"}
        other_h = {"Authorization": f"Bearer {other_tok}"}

        # Find a closed restaurant and an open restaurant with veg + peanut dish (if any)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM restaurants WHERE is_open IS FALSE LIMIT 1")
                closed_rid = cur.fetchone()[0]
                cur.execute(
                    """
                    SELECT id, name, price FROM dishes
                    WHERE restaurant_id = 'R001' AND is_available IS TRUE
                      AND veg_type = 'veg' AND allergen_status = 'known'
                    ORDER BY price ASC LIMIT 2
                    """
                )
                r1_dishes = cur.fetchall()
                cur.execute(
                    """
                    SELECT id FROM dishes
                    WHERE restaurant_id = 'R001' AND is_available IS TRUE
                      AND allergen_status = 'known' AND 'peanut' = ANY(allergens)
                    LIMIT 1
                    """
                )
                peanut_row = cur.fetchone()
                cur.execute(
                    """
                    SELECT id FROM dishes
                    WHERE restaurant_id = 'R001' AND is_available IS TRUE
                      AND veg_type = 'nonveg'
                    LIMIT 1
                    """
                )
                nonveg_row = cur.fetchone()

        d1_id, _d1_name, d1_price = r1_dishes[0]
        d2_id, _d2_name, d2_price = r1_dishes[1]

        with httpx2.Client(timeout=20.0) as c:
            # 1. Closed restaurant cannot start a group order.
            rc = c.post(f"{base}/api/group-orders", headers=host_h, json={"restaurant_id": closed_rid})
            assert rc.status_code == 400

            # 2. Host creates group order for open restaurant R001.
            rg = c.post(
                f"{base}/api/group-orders",
                headers=host_h,
                json={"restaurant_id": "R001", "title": "Friday Lunch"},
            )
            assert rg.status_code == 201, rg.text
            gdata = rg.json()
            token = gdata["share_token"]
            assert "/?group=" in gdata["share_url"]
            _assert_no_description_or_host_pii(gdata)

            # 3. Public GET exposes restaurant + menu with no description or host PII.
            pub = c.get(f"{base}/api/group-orders/{token}")
            assert pub.status_code == 200
            _assert_no_description_or_host_pii(pub.json())

            # 4. Unsupported allergen fails closed.
            bad_all = c.post(
                f"{base}/api/group-orders/{token}/items",
                json={"participant_name": "Sam", "dish_id": d1_id, "quantity": 1, "exclude_allergens": ["fish"]},
            )
            assert bad_all.status_code == 400
            assert "unsupported_allergen" in bad_all.text

            # 5. Peanut dish blocked when friend states peanut allergen.
            if peanut_row:
                bad_p = c.post(
                    f"{base}/api/group-orders/{token}/items",
                    json={"participant_name": "Aarav", "dish_id": peanut_row[0], "quantity": 1, "exclude_allergens": ["peanut"]},
                )
                assert bad_p.status_code == 400
                assert "allergen_conflict" in bad_p.text

            # 6. Non-veg dish blocked when friend states veg diet.
            if nonveg_row:
                bad_nv = c.post(
                    f"{base}/api/group-orders/{token}/items",
                    json={"participant_name": "Meera", "dish_id": nonveg_row[0], "quantity": 1, "diet": "veg"},
                )
                assert bad_nv.status_code == 400
                assert "diet_violation" in bad_nv.text

            # 7. Two friends add valid items; verify itemized split subtotal.
            a1 = c.post(
                f"{base}/api/group-orders/{token}/items",
                json={"participant_name": "Aarav", "dish_id": d1_id, "quantity": 2},
            )
            assert a1.status_code == 200, a1.text
            a2 = c.post(
                f"{base}/api/group-orders/{token}/items",
                json={"participant_name": "Meera", "dish_id": d2_id, "quantity": 1},
            )
            assert a2.status_code == 200, a2.text
            expected_total = (Decimal(str(d1_price)) * 2 + Decimal(str(d2_price))).quantize(Decimal("0.01"))
            assert Decimal(a2.json()["subtotal"]) == expected_total
            splits = {s["participant_name"]: Decimal(s["subtotal"]) for s in a2.json()["split_by_participant"]}
            assert splits["Aarav"] == (Decimal(str(d1_price)) * 2).quantize(Decimal("0.01"))
            assert splits["Meera"] == Decimal(str(d2_price)).quantize(Decimal("0.01"))

            # 8. Non-host cannot check out (403).
            forb = c.post(f"{base}/api/group-orders/{token}/checkout", headers=other_h, json={})
            assert forb.status_code == 403

            # 9. Host previews checkout -> gets confirmation_id (not auto-placed).
            prev = c.post(f"{base}/api/group-orders/{token}/checkout", headers=host_h, json={})
            assert prev.status_code == 200, prev.text
            pdata = prev.json()
            conf_id = pdata["confirmation_id"]
            assert conf_id is not None

            # 10. Host confirms explicitly -> order PLACED and group marked 'ordered'.
            conf = c.post(
                f"{base}/api/group-orders/{token}/confirm",
                headers=host_h,
                json={"confirmation_id": conf_id},
            )
            assert conf.status_code == 200, conf.text
            assert conf.json()["status"] == "PLACED"

            after = c.get(f"{base}/api/group-orders/{token}")
            assert after.status_code == 200
            assert after.json()["status"] == "ordered"
            assert after.json()["order_id"] == conf.json()["id"]
    finally:
        _cleanup_users(created_ids)


@pytest.mark.unit
def test_contextual_suggestions_time_and_weather_override(monkeypatch) -> None:
    from types import SimpleNamespace

    # Stub search_restaurants_for_user so this runs purely as a unit test.
    def _fake_search(user, **kwargs):
        return SimpleNamespace(
            warnings=[],
            restaurants=[
                SimpleNamespace(
                    id="R001",
                    name="Tiffin House",
                    matching_dishes=[
                        SimpleNamespace(
                            id="D0001",
                            name="Masala Dosa",
                            price=Decimal("180.00"),
                            veg_type="veg",
                            eta_minutes=28,
                        )
                    ],
                )
            ],
        )

    import commerce

    monkeypatch.setattr(commerce, "search_restaurants_for_user", _fake_search)
    user = UserProfile(
        id="00000000-0000-0000-0000-000000000001",
        email="u@test.local",
        is_eval=True,
        city="Bengaluru",
        diet="veg",
        allergens=[],
        default_budget=Decimal("500.00"),
        delivery_address="MG Rd",
        delivery_lat=Decimal("12.97"),
        delivery_lng=Decimal("77.59"),
        created_at=datetime.now(IST),
    )

    rainy = smart_features.get_contextual_suggestions(
        user,
        now=datetime(2026, 12, 24, 17, 30, tzinfo=IST),
        weather_override={"city": "Bengaluru", "temp_c": 22.0, "weather_code": 61, "condition": "rainy"},
    )
    assert rainy["meal_slot"] == "snack"
    assert "rainy" in rainy["chip_text"].lower()
    assert rainy["suggestions"][0]["dish_name"] == "Masala Dosa"

    hot = smart_features.get_contextual_suggestions(
        user,
        now=datetime(2026, 12, 24, 13, 0, tzinfo=IST),
        weather_override={"city": "Bengaluru", "temp_c": 34.5, "weather_code": 0, "condition": "hot"},
    )
    assert hot["meal_slot"] == "lunch"
    assert "warm" in hot["chip_text"].lower()


@pytest.mark.unit
def test_hinglish_confirmation_and_no_english_bleed() -> None:
    assert genie_safety.is_hinglish_message("kuch accha khana batao") is True
    assert genie_safety.is_hinglish_message("Order a veg dosa under 300") is False
    assert genie_safety.is_clear_yes("haan, order kar do") is True
    assert genie_safety.is_clear_no("nahi, cancel kar do") is True
    assert genie_safety.is_wrong_script_reply("Order a veg dosa", "Aapka order ready hai, batao") is True
    assert genie_safety.is_wrong_script_reply("Order a veg dosa", "Your order preview is ready.") is False
