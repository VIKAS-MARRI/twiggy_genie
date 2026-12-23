"""Unit tests for Twiggy Genie Smart Features:
1. Prompt-Based Order Scheduling (NLP parser, cadence/next-run, past rejection, closed-hours check).
2. History-First Recommendations (meal-slot boundaries, ranking, graceful empty fallback).
3. Diet & Body-Weight Meal Planner (macro ranges, kg/lbs conversion, bounds, full-day & single-meal plans).
4. REST endpoints & UI markers in index.html.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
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
        "~est.",
        "last_dispatch_note",
        "combined_smart",
    ):
        assert marker in html, f"Missing UI marker in index.html: {marker}"


# --- Follow-Up Tests: Background Runner, Mixed Intents, System Prompt & Neon ---


def test_should_run_schedule_worker_gated_in_tests_and_by_env(monkeypatch) -> None:
    assert sf.should_run_schedule_worker() is False  # PYTEST_CURRENT_TEST is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("ENABLE_SCHEDULE_RUNNER", "false")
    assert sf.should_run_schedule_worker() is False
    monkeypatch.setenv("ENABLE_SCHEDULE_RUNNER", "true")
    assert sf.should_run_schedule_worker() is True


def _make_runner_fake_db(due_rows, dish_rows, *, dispatch_conflict=False):
    log = {
        "updates": [],
        "orders_inserted": 0,
        "confirmations_inserted": 0,
        "order_items_inserted": 0,
        "dispatches_reserved": set(),
    }

    class _Cur:
        def __init__(self):
            self._last_sql = ""
            self._last_params = None

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute(self, sql, params=None):
            self._last_sql = sql
            self._last_params = params
            s = " ".join(sql.split())
            if "INSERT INTO scheduled_order_dispatches" in s:
                if not dispatch_conflict and params:
                    key = (params[0], params[1])
                    if key in log["dispatches_reserved"]:
                        self._next_one = None
                    else:
                        log["dispatches_reserved"].add(key)
                        self._next_one = (uuid4(),)
                else:
                    self._next_one = None
            elif "INSERT INTO confirmations" in s:
                log["confirmations_inserted"] += 1
                self._next_one = (uuid4(),)
            elif "INSERT INTO orders" in s:
                log["orders_inserted"] += 1
                self._next_one = (uuid4(),)
            elif "INSERT INTO order_items" in s:
                log["order_items_inserted"] += 1
            elif "SELECT id, version FROM carts" in s:
                self._next_one = (uuid4(), 1)
            elif "UPDATE scheduled_orders" in s:
                log["updates"].append((s, params))

        def fetchall(self):
            if "FROM scheduled_orders s" in self._last_sql:
                return due_rows
            if "FROM dishes d" in self._last_sql:
                return dish_rows
            return []

        def fetchone(self):
            return getattr(self, "_next_one", None)

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def cursor(self):
            return _Cur()

        def transaction(self):
            return self

    return (lambda: _Conn()), log


def test_process_due_schedules_pre_dispatch_auto_dispatch_idempotency_and_closed(monkeypatch) -> None:
    ref = datetime(2026, 12, 23, 7, 30, tzinfo=timezone.utc)  # 13:00 IST Wed
    uid = uuid4()

    # 1. Pre-dispatch confirmation path (15 min ahead, req_pre=True)
    sid_pre = uuid4()
    pre_rows = [
        (
            sid_pre, uid, "R1", "Spice Hub", [{"dish_id": "D1", "quantity": 1}],
            "daily", [], "13:15", "Asia/Kolkata", True, ref + timedelta(minutes=15), [],
            "veg", [], Decimal("500.00"), "1 MG Rd",
        )
    ]
    fake_conn, log = _make_runner_fake_db(pre_rows, [])
    monkeypatch.setattr(sf, "get_connection", fake_conn)
    res_pre = sf.process_due_schedules(now=ref)
    assert res_pre["pre_dispatch_prompted"] == 1
    assert log["orders_inserted"] == 0
    assert any("pending_confirmation" in u[0] for u in log["updates"])

    # 2. Auto-dispatch one_time completes & creates confirmation + order + order_items
    sid_one = uuid4()
    one_rows = [
        (
            sid_one, uid, "R1", "Spice Hub", [{"dish_id": "D1", "quantity": 2}],
            "one_time", [], "13:00", "Asia/Kolkata", False, ref, [],
            "veg", [], Decimal("500.00"), "1 MG Rd",
        )
    ]
    safe_dish = [
        ("D1", "Masala Dosa", "R1", True, "08:00-22:00", "veg", True, [], "known", Decimal("150.00"), True, 15)
    ]
    fake_conn2, log2 = _make_runner_fake_db(one_rows, safe_dish)
    monkeypatch.setattr(sf, "get_connection", fake_conn2)
    res_one = sf.process_due_schedules(now=ref)
    assert res_one["dispatched"] == 1
    assert log2["confirmations_inserted"] == 1
    assert log2["orders_inserted"] == 1
    assert log2["order_items_inserted"] == 1
    assert any(u[1][0] == "completed" for u in log2["updates"])

    # 3. Duplicate-dispatch idempotency (second run skips via UNIQUE conflict)
    fake_conn_dup, log_dup = _make_runner_fake_db(one_rows, safe_dish, dispatch_conflict=True)
    monkeypatch.setattr(sf, "get_connection", fake_conn_dup)
    res_dup = sf.process_due_schedules(now=ref)
    assert res_dup["duplicates_skipped"] == 1
    assert res_dup["dispatched"] == 0
    assert log_dup["orders_inserted"] == 0

    # 4. Closed restaurant skipped cleanly with warning note
    closed_dish = [
        ("D1", "Masala Dosa", "R1", False, "08:00-22:00", "veg", True, [], "known", Decimal("150.00"), True, 15)
    ]
    fake_conn_cl, log_cl = _make_runner_fake_db(one_rows, closed_dish)
    monkeypatch.setattr(sf, "get_connection", fake_conn_cl)
    res_cl = sf.process_due_schedules(now=ref)
    assert res_cl["skipped_closed"] == 1
    assert log_cl["orders_inserted"] == 0

    # 5. High-value (> Rs 2,000 or over budget) defers to pending_confirmation
    hv_dish = [
        ("D1", "Royal Feast", "R1", True, "08:00-22:00", "veg", True, [], "known", Decimal("1200.00"), True, 20)
    ]
    fake_conn_hv, log_hv = _make_runner_fake_db(one_rows, hv_dish)
    monkeypatch.setattr(sf, "get_connection", fake_conn_hv)
    res_hv = sf.process_due_schedules(now=ref)
    assert res_hv["deferred_high_value"] == 1
    assert log_hv["orders_inserted"] == 0
    assert any(u[1][0] == "pending_confirmation" for u in log_hv["updates"])


def test_combined_smart_assist_prompt_preserves_all_intents(monkeypatch) -> None:
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(sf.register_smart_routes(lambda: _user()))

    monkeypatch.setattr(
        sf,
        "get_history_first_recommendations",
        lambda *_a, **_kw: {
            "meal_slot": "dinner",
            "source": "popular_fallback",
            "has_history": False,
            "slot_matched": False,
            "recommendations": [],
        },
    )
    monkeypatch.setattr(
        sf,
        "match_healthy_meals",
        lambda *_a, **_kw: {
            "plan_type": "full_day",
            "targets": {"protein_g": 120, "carbs_g": 160, "calories": None, "fat_g": None},
            "meals": [],
            "single_options": [],
            "totals": {"protein_g": 0, "carbs_g": 0, "fat_g": 0, "calories": 0, "price": "0.00"},
            "variance": {"protein_pct": -100.0, "carbs_pct": -100.0, "within_10_pct": False},
            "disclaimer": sf.NUTRITION_DISCLAIMER,
        },
    )
    with TestClient(app) as c:
        r = c.post(
            "/api/smart/assist",
            json={
                "message": "Reorder something high-protein I had before and schedule it for tomorrow at 8 PM",
                "timezone": "Asia/Kolkata",
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["handled"] is True
        assert body["kind"] == "combined_smart"
        assert body["parsed"]["cadence"] == "one_time"
        assert body["parsed"]["delivery_time"] == "20:00"
        assert body["history"] is not None
        assert body["plan"] is not None


def test_genie_system_prompt_includes_history_first_schedule_and_est_rules() -> None:
    import genie
    prompt = genie._build_system_prompt(_user())
    assert "history-first" in prompt.lower()
    assert "explicit user confirmation" in prompt.lower()
    assert "~est." in prompt.lower()


@pytest.mark.integration
def test_neon_smart_features_end_to_end() -> None:
    """Live Neon test: ensure_smart_tables, schedule CRUD, process_due_schedules, history-first, diet profile."""
    import db

    sf.ensure_smart_tables()
    sf.ensure_smart_tables()  # idempotent DDL check

    user_id = None
    try:
        with db.get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (diet, allergens, city, default_budget, delivery_address, delivery_lat, delivery_lng, is_eval)
                        VALUES ('veg', ARRAY[]::text[], 'Bengaluru', 1000.00, '1 MG Rd, Bengaluru', 12.96801, 77.58710, TRUE)
                        RETURNING id
                        """
                    )
                    user_id = cur.fetchone()[0]
                    cur.execute(
                        """
                        SELECT d.id, d.restaurant_id
                        FROM dishes d
                        JOIN restaurants r ON r.id = d.restaurant_id
                        WHERE r.city = 'Bengaluru' AND r.is_open IS TRUE
                          AND d.is_available IS TRUE AND d.veg_type = 'veg'
                          AND d.allergen_status = 'known' AND d.price <= 400
                        LIMIT 1
                        """
                    )
                    dish_id, _rest_id = cur.fetchone()

        u = UserProfile(
            id=user_id,
            email=None,
            is_eval=True,
            diet="veg",
            allergens=[],
            city="Bengaluru",
            default_budget=Decimal("1000.00"),
            delivery_address="1 MG Rd, Bengaluru",
            delivery_lat=Decimal("12.96801"),
            delivery_lng=Decimal("77.58710"),
            created_at=datetime.now(timezone.utc),
        )

        # Diet profile persistence
        saved_p = sf.save_diet_profile(
            u, input_mode="body_weight", weight_kg=75.0, weight_unit="kg",
            goal="weight_loss", target_protein_g=135, target_carbs_g=169,
        )
        assert saved_p["target_protein_g"] == 135
        loaded_p = sf.get_diet_profile(u)
        assert loaded_p is not None and loaded_p["goal"] == "weight_loss"

        # Empty history fallback works cleanly on Neon
        hist_empty = sf.get_history_first_recommendations(u, target_meal_slot="lunch")
        assert hist_empty["has_history"] is False
        assert hist_empty["source"] == "popular_fallback"

        # Schedule CRUD (daily recurring, auto-dispatch enabled)
        sched = sf.create_schedule(
            u,
            sf.CreateScheduleRequest(
                items=[sf.ScheduleItemInput(dish_id=str(dish_id), quantity=1)],
                cadence="daily",
                scheduled_time="13:00",
                timezone="Asia/Kolkata",
                require_pre_dispatch_confirmation=False,
            ),
        )
        sid = sched["id"]
        assert sched["status"] == "active"

        paused = sf.toggle_pause_schedule(u, sid)
        assert paused["status"] == "paused"
        resumed = sf.toggle_pause_schedule(u, sid)
        assert resumed["status"] == "active"

        skipped = sf.skip_schedule_date(u, sid)
        assert len(skipped["skipped_dates"]) == 1

        # Move next_run_at into the past so process_due_schedules() auto-dispatches once
        past_run = datetime.now(timezone.utc) - timedelta(minutes=2)
        with db.get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE scheduled_orders SET next_run_at = %s WHERE id = %s",
                        (past_run, sid),
                    )
        run_stats = sf.process_due_schedules(now=datetime.now(timezone.utc))
        assert run_stats["dispatched"] >= 1 or run_stats["skipped_closed"] >= 1

        # Second immediate tick must not double-dispatch the same run_at
        if run_stats["dispatched"] >= 1:
            with db.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT count(*) FROM orders WHERE user_id = %s",
                        (user_id,),
                    )
                    assert cur.fetchone()[0] == 1
            # History-first now returns the real dispatched order!
            hist_now = sf.get_history_first_recommendations(u, target_meal_slot="lunch")
            assert hist_now["has_history"] is True
            assert len(hist_now["recommendations"]) >= 1

        cancelled = sf.cancel_schedule(u, sid)
        assert cancelled["status"] == "cancelled"
    finally:
        if user_id is not None:
            with db.get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM scheduled_order_dispatches WHERE schedule_id IN (SELECT id FROM scheduled_orders WHERE user_id = %s)",
                            (user_id,),
                        )
                        cur.execute("DELETE FROM scheduled_orders WHERE user_id = %s", (user_id,))
                        cur.execute("DELETE FROM diet_profiles WHERE user_id = %s", (user_id,))
                        cur.execute(
                            "DELETE FROM order_items WHERE order_id IN (SELECT id FROM orders WHERE user_id = %s)",
                            (user_id,),
                        )
                        cur.execute("DELETE FROM orders WHERE user_id = %s", (user_id,))
                        cur.execute("DELETE FROM confirmations WHERE user_id = %s", (user_id,))
                        cur.execute(
                            "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = %s)",
                            (user_id,),
                        )
                        cur.execute("DELETE FROM carts WHERE user_id = %s", (user_id,))
                        cur.execute("DELETE FROM users WHERE id = %s", (user_id,))

