"""Unit tests for Twiggy Genie Smart Features:
1. Prompt-Based Order Scheduling (NLP parser, cadence/next-run, past rejection, closed-hours check).
2. History-First Recommendations (meal-slot boundaries, ranking, graceful empty fallback).
3. Diet & Body-Weight Meal Planner (macro ranges, kg/lbs conversion, bounds, full-day & single-meal plans).
4. REST endpoints & UI markers in index.html.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import smart_features as sf
from auth import UserProfile


def _user() -> UserProfile:
    return UserProfile(
        id=uuid4(),
        email="smart@example.com",
        is_eval=False,
        diet="veg",
        allergens=["peanut"],
        city="Bengaluru",
        default_budget=Decimal("500.00"),
        delivery_address="1 MG Road",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime.now(timezone.utc),
    )


# --- Feature 1: Scheduling Engine ---


def test_parse_schedule_prompts_one_time_daily_and_weekly_custom() -> None:
    # Fixed reference: Wednesday 2026-12-23 10:00 IST (04:30 UTC)
    ref = datetime(2026, 12, 23, 4, 30, tzinfo=timezone.utc)

    p1 = sf.parse_schedule_prompt("Schedule dinner for Saturday at 8 PM", "Asia/Kolkata", now=ref)
    assert p1["is_schedule_intent"] is True
    assert p1["cadence"] == "one_time"
    assert p1["delivery_time"] == "20:00"
    assert p1["meal_slot"] == "dinner"
    assert p1["target_date"] == "2026-12-26"
    assert p1["is_past"] is False

    p2 = sf.parse_schedule_prompt("Deliver my lunch daily at 1:00 PM", "Asia/Kolkata", now=ref)
    assert p2["is_schedule_intent"] is True
    assert p2["cadence"] == "daily"
    assert p2["delivery_time"] == "13:00"
    assert p2["meal_slot"] == "lunch"
    assert "items" in p2["missing_slots"]

    p3 = sf.parse_schedule_prompt(
        "Send breakfast every Monday, Wednesday, and Friday at 8:30 AM",
        "Asia/Kolkata",
        now=ref,
    )
    assert p3["is_schedule_intent"] is True
    assert p3["cadence"] == "weekly_custom"
    assert p3["days_of_week"] == [0, 2, 4]
    assert p3["delivery_time"] == "08:30"
    assert p3["meal_slot"] == "breakfast"

    p4 = sf.parse_schedule_prompt("Schedule my lunch", "Asia/Kolkata", now=ref)
    assert "delivery_time" in p4["missing_slots"]
    assert "items" in p4["missing_slots"]


def test_compute_next_run_rejects_past_and_handles_skip_dates() -> None:
    ref = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)  # 15:30 IST Wed

    with pytest.raises(ValueError, match="future"):
        sf.compute_next_run_at(
            "one_time",
            "12:00",
            "Asia/Kolkata",
            scheduled_date="2026-12-23",
            now=ref,
        )

    # Daily at 13:00 IST from 15:30 IST Wed -> Thu 24 Dec 13:00 IST (07:30 UTC)
    nxt = sf.compute_next_run_at("daily", "13:00", "Asia/Kolkata", now=ref)
    assert nxt == datetime(2026, 12, 24, 7, 30, tzinfo=timezone.utc)

    # Skipping 2026-12-24 moves to Fri 25 Dec 13:00 IST
    nxt_skip = sf.compute_next_run_at(
        "daily",
        "13:00",
        "Asia/Kolkata",
        skipped_dates=[date(2026, 12, 24)],
        now=ref,
    )
    assert nxt_skip == datetime(2026, 12, 25, 7, 30, tzinfo=timezone.utc)

    # Weekly custom Mon/Wed/Fri at 08:30 IST from Wed 15:30 IST -> Fri 25 Dec 08:30 IST (03:00 UTC)
    wk = sf.compute_next_run_at(
        "weekly_custom",
        "08:30",
        "Asia/Kolkata",
        days_of_week=[0, 2, 4],
        now=ref,
    )
    assert wk == datetime(2026, 12, 25, 3, 0, tzinfo=timezone.utc)


def test_restaurant_open_at_time_handles_overnight_and_closed() -> None:
    ok, warn = sf.check_restaurant_open_at_time("10:00-22:00", True, "13:00")
    assert ok is True and warn is None

    ok_no, warn_no = sf.check_restaurant_open_at_time("10:00-22:00", True, "08:00")
    assert ok_no is False and "08:00" in (warn_no or "")

    # Overnight window 18:00-02:00
    assert sf.check_restaurant_open_at_time("18:00-02:00", True, "23:30")[0] is True
    assert sf.check_restaurant_open_at_time("18:00-02:00", True, "01:15")[0] is True
    assert sf.check_restaurant_open_at_time("18:00-02:00", True, "12:00")[0] is False

    # Explicitly closed restaurant always warns
    assert sf.check_restaurant_open_at_time("00:00-23:59", False, "12:00")[0] is False


# --- Feature 2: History-First Recommendations ---


@pytest.mark.parametrize(
    "hhmm,expected",
    [
        ("06:00", "breakfast"),
        ("09:30", "breakfast"),
        ("11:00", "lunch"),
        ("14:45", "lunch"),
        ("16:00", "snack"),
        ("18:30", "snack"),
        ("19:00", "dinner"),
        ("23:15", "dinner"),
        ("01:30", "dinner"),
    ],
)
def test_classify_meal_slot_boundaries(hhmm: str, expected: str) -> None:
    assert sf.classify_meal_slot(hhmm=hhmm) == expected


def test_classify_meal_slot_from_text() -> None:
    assert sf.classify_meal_slot(text="Schedule breakfast tomorrow") == "breakfast"
    assert sf.classify_meal_slot(text="I want lunch now") == "lunch"
    assert sf.classify_meal_slot(text="evening snacks please") == "snack"
    assert sf.classify_meal_slot(text="raat ka dinner") == "dinner"


def test_history_first_empty_fallback_uses_safe_popular_picks(monkeypatch) -> None:
    class _EmptyCur:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def execute(self, *_a): pass
        def fetchall(self): return []

    class _FakeConn:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def cursor(self): return _EmptyCur()

    monkeypatch.setattr(sf, "get_connection", lambda: _FakeConn())
    monkeypatch.setattr(
        sf,
        "_fetch_safe_city_dishes",
        lambda _u, only_open=True: [
            {
                "item_id": "D1",
                "name": "Masala Dosa",
                "restaurant_id": "R1",
                "restaurant_name": "Udupi Kitchen",
                "is_open": True,
                "open_hours": "07:00-22:00",
                "price": "140.00",
            }
        ],
    )
    res = sf.get_history_first_recommendations(_user(), target_meal_slot="breakfast")
    assert res["has_history"] is False
    assert res["source"] == "popular_fallback"
    assert len(res["recommendations"]) == 1
    assert res["recommendations"][0]["restaurant_name"] == "Udupi Kitchen"


# --- Feature 3: Diet & Body-Weight Meal Planner ---


def test_calculate_macros_from_weight_ranges_units_and_bounds() -> None:
    wl = sf.calculate_macros_from_weight(75, "weight_loss", "kg")
    assert wl["protein_g_min"] == 120 and wl["protein_g_max"] == 150
    assert wl["carbs_g_min"] == 150 and wl["carbs_g_max"] == 188
    assert "not medical advice" in wl["disclaimer"].lower()

    mt = sf.calculate_macros_from_weight(70, "maintenance", "kg")
    assert mt["protein_g_min"] == 84 and mt["protein_g_max"] == 112
    assert mt["carbs_g_min"] == 210 and mt["carbs_g_max"] == 245

    mg = sf.calculate_macros_from_weight(80, "muscle_gain", "kg")
    assert mg["protein_g_min"] == 144 and mg["protein_g_max"] == 176
    assert mg["carbs_g_min"] == 320 and mg["carbs_g_max"] == 400

    # lbs -> kg conversion (165.35 lbs ≈ 75 kg)
    lbs_res = sf.calculate_macros_from_weight(165.35, "weight_loss", "lbs")
    assert abs(lbs_res["weight_kg"] - 75.0) < 0.1

    with pytest.raises(ValueError, match="30 kg"):
        sf.calculate_macros_from_weight(20, "maintenance", "kg")
    with pytest.raises(ValueError, match="250 kg"):
        sf.calculate_macros_from_weight(300, "maintenance", "kg")


def test_compose_full_day_and_single_meal_plans() -> None:
    sample_dishes = [
        {
            "item_id": "D1", "name": "Idli Sambar", "restaurant_id": "R1", "restaurant_name": "South Hub",
            "price": "120.00",
            "nutrition": sf.estimate_dish_nutrition("D1", "Idli Sambar", "veg", "South Indian", 120),
        },
        {
            "item_id": "D2", "name": "Paneer Protein Bowl", "restaurant_id": "R2", "restaurant_name": "Green Kitchen",
            "price": "260.00",
            "nutrition": sf.estimate_dish_nutrition("D2", "Paneer Protein Bowl", "veg", "Healthy", 260),
        },
        {
            "item_id": "D3", "name": "Dal Khichdi Salad", "restaurant_id": "R3", "restaurant_name": "Homely Meals",
            "price": "210.00",
            "nutrition": sf.estimate_dish_nutrition("D3", "Dal Khichdi Salad", "veg", "Healthy", 210),
        },
    ]
    full = sf._compose_meal_plan_from_dishes(sample_dishes, 60, 120, plan_type="full_day")
    assert full["plan_type"] == "full_day"
    assert [m["meal_slot"] for m in full["meals"]] == ["breakfast", "lunch", "dinner"]
    assert "protein_pct" in full["variance"]
    assert "within_10_pct" in full["variance"]

    single = sf._compose_meal_plan_from_dishes(sample_dishes, 22, 36, plan_type="single_meal")
    assert single["plan_type"] == "single_meal"
    assert len(single["single_options"]) == 3


def test_smart_api_validation_and_index_html_markers() -> None:
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(sf.register_smart_routes(lambda: _user()))

    with TestClient(app) as c:
        r_bad_w = c.post("/api/smart/diet/calculate", json={"weight": 15, "unit": "kg", "goal": "weight_loss"})
        assert r_bad_w.status_code == 422

        r_ok_w = c.post("/api/smart/diet/calculate", json={"weight": 75, "unit": "kg", "goal": "weight_loss"})
        assert r_ok_w.status_code == 200
        assert r_ok_w.json()["protein_g_min"] == 120

        r_bad_m = c.post("/api/smart/diet/match", json={"target_protein_g": -10, "target_carbs_g": 100})
        assert r_bad_m.status_code == 422

        r_parse = c.post("/api/smart/schedule/parse", json={"message": "Deliver my lunch daily at 1:00 PM"})
        assert r_parse.status_code == 200
        assert r_parse.json()["cadence"] == "daily"

    html = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="route-scheduled"',
        'id="route-diet"',
        'data-route="scheduled"',
        'data-route="diet"',
        'id="schedule-modal"',
        "/api/smart/assist",
        "/api/smart/schedules",
        "/api/smart/diet/calculate",
        "/api/smart/diet/match",
        "Use for This Schedule",
        "Order Again",
        "Pre-dispatch confirmation check",
        "Convert plan to recurring schedule",
        "Macro estimates are general nutritional guidelines, not medical advice.",
    ):
        assert marker in html, f"Missing UI marker in index.html: {marker}"
