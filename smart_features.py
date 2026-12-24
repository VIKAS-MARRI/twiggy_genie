"""Twiggy Genie Smart Features:
1. Prompt-Based Order Scheduling (NLP parser, cadence & next-run engine, pre-dispatch check, CRUD).
2. History-First Recommendations (time-slot matched reorder ranking with graceful fallback).
3. Diet & Body-Weight Meal Planner (macro calculator, deterministic dish nutrition, single/full-day plans).

All dish recommendations and scheduled orders enforce existing diet & allergen guardrails
via guardrails.check_dish_safety(). Never weakens or alters the 8 core MCP tools.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from datetime import date, datetime, time as dt_time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auth import UserProfile
from db import get_connection
from guardrails import check_dish_safety, get_now

_WEATHER_CACHE_TTL_SECONDS = 900.0
_weather_cache: dict[str, tuple[float, dict[str, Any]]] = {}

# Open-Meteo WMO weather codes -> simple condition buckets.
_WMO_RAIN_CODES = frozenset({51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99})
_CITY_COORDS: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Pune": (18.5204, 73.8567),
}


def _fetch_city_weather(city: str | None) -> dict[str, Any] | None:
    """Best-effort Open-Meteo current weather lookup (no API key, 15-min TTL cache)."""
    import time as _t

    if not city or city not in _CITY_COORDS:
        return None
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    if os.getenv("ENABLE_WEATHER_LOOKUP", "true").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    now_mono = _t.monotonic()
    cached = _weather_cache.get(city)
    if cached and (now_mono - cached[0]) < _WEATHER_CACHE_TTL_SECONDS:
        return cached[1]
    lat, lng = _CITY_COORDS[city]
    try:
        import httpx2

        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lng}&current=temperature_2m,weather_code&timezone=Asia%2FKolkata"
        )
        with httpx2.Client(timeout=2.0) as client:
            resp = client.get(url)
        if resp.status_code != 200:
            return None
        cur = (resp.json() or {}).get("current") or {}
        temp = cur.get("temperature_2m")
        code = cur.get("weather_code")
        if temp is None or code is None:
            return None
        temp_f = float(temp)
        code_i = int(code)
        if code_i in _WMO_RAIN_CODES:
            condition = "rainy"
        elif temp_f >= 31.0:
            condition = "hot"
        elif temp_f <= 20.0:
            condition = "cool"
        else:
            condition = "pleasant"
        result = {"city": city, "temp_c": round(temp_f, 1), "weather_code": code_i, "condition": condition}
        _weather_cache[city] = (now_mono, result)
        return result
    except Exception:
        return None


def _ist_context_slot(now_ist: datetime) -> tuple[str, str]:
    """Return (slot_key, label) for current IST hour."""
    h = now_ist.hour
    if 6 <= h < 11:
        return "breakfast", "Breakfast"
    if 11 <= h < 16:
        return "lunch", "Lunch"
    if 16 <= h < 19:
        return "snack", "Evening Snacks"
    if 19 <= h < 23:
        return "dinner", "Dinner"
    return "late_night", "Late Night"


def get_contextual_suggestions(
    user: UserProfile,
    *,
    now: datetime | None = None,
    weather_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return time-of-day + weather-aware suggestion chip & guardrail-safe dishes."""
    from commerce import search_restaurants_for_user
    from guardrails import to_ist

    now_ist = to_ist(now or get_now())
    slot, slot_label = _ist_context_slot(now_ist)
    city = user.city or "Bengaluru"
    weather = weather_override if weather_override is not None else _fetch_city_weather(city)
    condition = (weather or {}).get("condition")
    temp_c = (weather or {}).get("temp_c")

    # Determine search query & friendly prompt chip based on weather + IST meal slot.
    if condition == "rainy":
        query_hint = "dosa"
        prompt = f"Warm comfort {slot_label.lower()} for rainy weather"
        headline = f"Rainy {slot_label.lower()} in {city} — try something hot and comforting"
    elif condition == "hot":
        query_hint = "salad"
        prompt = f"Light refreshing {slot_label.lower()} for hot weather"
        headline = f"Warm {slot_label.lower()} in {city} ({temp_c:.0f}°C) — cool, light picks" if temp_c is not None else f"Warm {slot_label.lower()} in {city} — light picks"
    elif condition == "cool":
        query_hint = "biryani"
        prompt = f"Hearty warm {slot_label.lower()} for cool weather"
        headline = f"Cool {slot_label.lower()} in {city} ({temp_c:.0f}°C) — cozy warm dishes" if temp_c is not None else f"Cool {slot_label.lower()} in {city} — cozy warm dishes"
    elif slot == "breakfast":
        query_hint = "idli"
        prompt = "Breakfast favorites under my budget"
        headline = f"{slot_label} in {city} — fresh safe picks"
    elif slot == "lunch":
        query_hint = "paneer"
        prompt = "Lunch favorites under my budget"
        headline = f"{slot_label} in {city} — quick safe picks"
    elif slot == "snack":
        query_hint = "dosa"
        prompt = "Evening snack favorites under my budget"
        headline = f"{slot_label} in {city} — crispy evening picks"
    elif slot == "dinner":
        query_hint = "biryani"
        prompt = "Dinner favorites under my budget"
        headline = f"{slot_label} in {city} — top-rated safe picks"
    else:
        query_hint = "dosa"
        prompt = "Late-night safe bites under my budget"
        headline = f"{slot_label} in {city} — open safe picks"

    max_price = str(user.default_budget) if user.default_budget is not None else None
    suggestions: list[dict[str, Any]] = []
    warnings: list[str] = []
    if user.city:
        try:
            search_res = search_restaurants_for_user(
                user,
                now=now_ist,
                q=query_hint,
                max_price=max_price,
                limit=3,
            )
            warnings.extend(search_res.warnings)
            for rest in search_res.restaurants:
                if rest.matching_dishes:
                    d = rest.matching_dishes[0]
                    suggestions.append(
                        {
                            "restaurant_id": rest.id,
                            "restaurant_name": rest.name,
                            "dish_id": d.id,
                            "dish_name": d.name,
                            "price": str(d.price),
                            "veg_type": d.veg_type,
                            "eta_minutes": d.eta_minutes,
                        }
                    )
                if len(suggestions) >= 3:
                    break
            if not suggestions:
                fallback = search_restaurants_for_user(
                    user,
                    now=now_ist,
                    max_price=max_price,
                    limit=3,
                )
                for rest in fallback.restaurants:
                    if rest.matching_dishes:
                        d = rest.matching_dishes[0]
                        suggestions.append(
                            {
                                "restaurant_id": rest.id,
                                "restaurant_name": rest.name,
                                "dish_id": d.id,
                                "dish_name": d.name,
                                "price": str(d.price),
                                "veg_type": d.veg_type,
                                "eta_minutes": d.eta_minutes,
                            }
                        )
                    if len(suggestions) >= 3:
                        break
        except Exception:
            pass

    chip_text = headline
    if suggestions:
        chip_text = f"{headline}: {suggestions[0]['dish_name']}"

    return {
        "city": city,
        "meal_slot": slot,
        "meal_slot_label": slot_label,
        "ist_time": now_ist.strftime("%H:%M IST"),
        "weather": weather,
        "chip_text": chip_text,
        "prompt": prompt,
        "suggestions": suggestions,
        "warnings": warnings,
    }

logger = logging.getLogger("twiggy.smart")

DEFAULT_TIMEZONE = "Asia/Kolkata"
PRE_DISPATCH_WINDOW_MINUTES = 30
SCHEDULE_HIGH_VALUE_LIMIT = Decimal("2000.00")
SCHEDULE_RUNNER_INTERVAL_SECONDS = 60.0
NUTRITION_DISCLAIMER = (
    "Macro estimates are general nutritional guidelines, not medical advice."
)

SMART_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS scheduled_orders (
    id                               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                          UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id                    TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    restaurant_name                  TEXT NOT NULL,
    items                            JSONB NOT NULL,
    cadence                          TEXT NOT NULL CHECK (cadence IN ('one_time', 'daily', 'weekly_custom')),
    days_of_week                     SMALLINT[] NOT NULL DEFAULT '{}',
    scheduled_time                   TEXT NOT NULL,
    scheduled_date                   DATE,
    meal_slot                        TEXT NOT NULL CHECK (meal_slot IN ('breakfast', 'lunch', 'snack', 'dinner')),
    timezone                         TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    require_pre_dispatch_confirmation BOOLEAN NOT NULL DEFAULT TRUE,
    status                           TEXT NOT NULL DEFAULT 'active'
                                     CHECK (status IN ('active', 'paused', 'pending_confirmation', 'cancelled', 'completed')),
    estimated_total                  NUMERIC(10, 2) NOT NULL CHECK (estimated_total >= 0),
    next_run_at                      TIMESTAMPTZ,
    skipped_dates                    DATE[] NOT NULL DEFAULT '{}',
    last_dispatched_at               TIMESTAMPTZ,
    last_dispatch_note               TEXT,
    created_at                       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                       TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE scheduled_orders ADD COLUMN IF NOT EXISTS last_dispatched_at TIMESTAMPTZ;
ALTER TABLE scheduled_orders ADD COLUMN IF NOT EXISTS last_dispatch_note TEXT;

CREATE INDEX IF NOT EXISTS idx_scheduled_orders_user_status
    ON scheduled_orders (user_id, status, next_run_at ASC);

CREATE TABLE IF NOT EXISTS scheduled_order_dispatches (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    schedule_id  UUID NOT NULL REFERENCES scheduled_orders(id) ON DELETE RESTRICT,
    run_at       TIMESTAMPTZ NOT NULL,
    order_id     UUID REFERENCES orders(id) ON DELETE RESTRICT,
    outcome      TEXT NOT NULL CHECK (outcome IN (
        'dispatched', 'skipped_closed', 'blocked_safety', 'deferred_high_value', 'error'
    )),
    note         TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT scheduled_order_dispatches_unique UNIQUE (schedule_id, run_at)
);

CREATE TABLE IF NOT EXISTS diet_profiles (
    user_id          UUID PRIMARY KEY REFERENCES users(id) ON DELETE RESTRICT,
    input_mode       TEXT NOT NULL CHECK (input_mode IN ('macros', 'body_weight')),
    weight_kg        NUMERIC(5, 2) CHECK (weight_kg IS NULL OR (weight_kg >= 30 AND weight_kg <= 250)),
    weight_unit      TEXT NOT NULL DEFAULT 'kg' CHECK (weight_unit IN ('kg', 'lbs')),
    goal             TEXT NOT NULL DEFAULT 'maintenance' CHECK (goal IN ('weight_loss', 'maintenance', 'muscle_gain')),
    target_protein_g INTEGER NOT NULL CHECK (target_protein_g > 0),
    target_carbs_g   INTEGER NOT NULL CHECK (target_carbs_g > 0),
    target_calories  INTEGER CHECK (target_calories IS NULL OR target_calories > 0),
    target_fat_g     INTEGER CHECK (target_fat_g IS NULL OR target_fat_g > 0),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def ensure_smart_tables() -> None:
    """Create scheduled_orders and diet_profiles tables idempotently."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(SMART_TABLES_SQL)


# ---------------------------------------------------------------------------
# Timezone & meal-slot helpers
# ---------------------------------------------------------------------------

def _safe_tz(tz_name: str | None) -> ZoneInfo:
    if tz_name:
        try:
            return ZoneInfo(tz_name.strip())
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return ZoneInfo(DEFAULT_TIMEZONE)


def _quant2(val: Decimal | float | int | str) -> Decimal:
    return Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

_MEAL_SLOT_DEFAULT_TIMES: dict[str, str] = {
    "breakfast": "08:30",
    "lunch": "13:00",
    "snack": "17:00",
    "dinner": "20:00",
}

_MEAL_SLOT_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("breakfast", re.compile(r"\b(breakfast|brunch|nashta|morning|subah|idli|dosa|poha|upma|paratha)\b", re.I)),
    ("lunch", re.compile(r"\b(lunch|afternoon|dopahar|thali)\b", re.I)),
    ("snack", re.compile(r"\b(snacks?|evening|shaam|chai|tea|coffee|chaat|samosa|pakora)\b", re.I)),
    ("dinner", re.compile(r"\b(dinner|night|raat|supper)\b", re.I)),
)


def classify_meal_slot(
    dt: datetime | None = None,
    *,
    hhmm: str | None = None,
    text: str | None = None,
    tz_name: str = DEFAULT_TIMEZONE,
) -> Literal["breakfast", "lunch", "snack", "dinner"]:
    """Classify meal slot from explicit text, HH:MM time, or timestamp in user timezone.

    - 06:00–11:00 -> breakfast
    - 11:00–16:00 -> lunch
    - 16:00–19:00 -> snack
    - 19:00–02:00 (and overnight 02:00–06:00 fallback) -> dinner
    """
    if text:
        for slot, pat in _MEAL_SLOT_KEYWORDS:
            if pat.search(text):
                return slot  # type: ignore[return-value]

    hour: int | None = None
    if hhmm:
        m = re.match(r"^(\d{1,2}):(\d{2})$", hhmm.strip())
        if m:
            hour = int(m.group(1))
    if hour is None and dt is not None:
        tz = _safe_tz(tz_name)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        hour = dt.astimezone(tz).hour
    if hour is None:
        tz = _safe_tz(tz_name)
        hour = get_now().astimezone(tz).hour

    if 6 <= hour < 11:
        return "breakfast"
    if 11 <= hour < 16:
        return "lunch"
    if 16 <= hour < 19:
        return "snack"
    return "dinner"


def _parse_hhmm(hhmm: str) -> dt_time:
    m = re.match(r"^(\d{2}):(\d{2})$", hhmm.strip())
    if not m:
        raise ValueError("scheduled_time must be in HH:MM (24-hour) format.")
    h, mn = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mn <= 59):
        raise ValueError("scheduled_time must be a valid 24-hour time.")
    return dt_time(hour=h, minute=mn)


def check_restaurant_open_at_time(
    open_hours: str | None,
    is_open: bool | None,
    scheduled_time: str,
) -> tuple[bool, str | None]:
    """Check whether a restaurant is expected to be open at scheduled_time (HH:MM)."""
    if is_open is False:
        return False, "Restaurant is currently marked closed."
    if not open_hours or "-" not in open_hours:
        return True, None
    try:
        target = _parse_hhmm(scheduled_time)
    except ValueError:
        return True, None
    parts = open_hours.strip().split("-", 1)
    m_open = re.match(r"^(\d{1,2}):(\d{2})$", parts[0].strip())
    m_close = re.match(r"^(\d{1,2}):(\d{2})$", parts[1].strip())
    if not m_open or not m_close:
        return True, None
    opens = dt_time(int(m_open.group(1)) % 24, int(m_open.group(2)))
    closes = dt_time(int(m_close.group(1)) % 24, int(m_close.group(2)))
    if opens == closes:
        return True, None
    if opens < closes:
        ok = opens <= target <= closes
    else:
        # Overnight window (e.g. 18:00-02:00)
        ok = target >= opens or target <= closes
    if not ok:
        return False, f"Restaurant hours ({open_hours}) do not cover {scheduled_time}."
    return True, None


# ---------------------------------------------------------------------------
# Feature 1: Prompt-Based Order Scheduling (NLP parser + cadence calculator)
# ---------------------------------------------------------------------------

_SCHED_TRIGGER_RE = re.compile(
    r"\b(schedule|deliver\b.*\b(daily|every|at|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"send\b.*\b(daily|every|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"recurring|every\s+(day|morning|afternoon|evening|night|mon|tue|wed|thu|fri|sat|sun|weekday|weekend)|"
    r"daily\s+at|set\s+up\s+a?\s*schedule)\b",
    re.I,
)

_TIME_RE = re.compile(
    r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b|\bat\s+(\d{1,2}):(\d{2})\b",
    re.I,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

_WEEKDAY_SCAN_RE = re.compile(
    r"\b(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri|saturday|sat|sunday|sun)s?\b",
    re.I,
)


def is_schedule_prompt(message: str) -> bool:
    return bool(_SCHED_TRIGGER_RE.search(message or ""))


def parse_schedule_prompt(
    message: str,
    tz_name: str = DEFAULT_TIMEZONE,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Parse natural-language scheduling request into structured slots."""
    raw = (message or "").strip()
    tz = _safe_tz(tz_name)
    ref_utc = now or get_now()
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    local_now = ref_utc.astimezone(tz)

    lower = raw.lower()
    cadence: Literal["one_time", "daily", "weekly_custom"] = "one_time"
    days_of_week: list[int] = []
    target_date: str | None = None
    delivery_time: str | None = None

    # Cadence detection
    is_every = bool(re.search(r"\bevery\b", lower))
    weekday_hits = [_WEEKDAY_MAP[m.group(1).lower()] for m in _WEEKDAY_SCAN_RE.finditer(lower)]
    uniq_days = sorted(set(weekday_hits))

    if re.search(r"\b(daily|every\s+day|every\s+morning|every\s+afternoon|every\s+evening|every\s+night|everyday)\b", lower):
        cadence = "daily"
    elif re.search(r"\b(every\s+weekdays?|on\s+weekdays?)\b", lower):
        cadence = "weekly_custom"
        days_of_week = [0, 1, 2, 3, 4]
    elif re.search(r"\b(every\s+weekends?|on\s+weekends?)\b", lower):
        cadence = "weekly_custom"
        days_of_week = [5, 6]
    elif uniq_days and (is_every or len(uniq_days) > 1 or re.search(r"\b(mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays)\b", lower)):
        cadence = "weekly_custom"
        days_of_week = uniq_days

    # Time extraction
    tm = _TIME_RE.search(raw)
    if tm:
        if tm.group(1) is not None:
            h = int(tm.group(1))
            mn = int(tm.group(2) or "00")
            mer = tm.group(3).lower().replace(".", "")
            if mer == "pm" and h < 12:
                h += 12
            elif mer == "am" and h == 12:
                h = 0
            if 0 <= h <= 23 and 0 <= mn <= 59:
                delivery_time = f"{h:02d}:{mn:02d}"
        else:
            h = int(tm.group(4))
            mn = int(tm.group(5))
            if 0 <= h <= 23 and 0 <= mn <= 59:
                delivery_time = f"{h:02d}:{mn:02d}"

    # Date extraction for one_time
    if cadence == "one_time":
        dm = _ISO_DATE_RE.search(raw)
        if dm:
            try:
                parsed_d = date(int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
                target_date = parsed_d.isoformat()
            except ValueError:
                target_date = None
        elif re.search(r"\btomorrow\b", lower):
            target_date = (local_now.date() + timedelta(days=1)).isoformat()
        elif re.search(r"\btoday|tonight\b", lower):
            target_date = local_now.date().isoformat()
        elif uniq_days:
            want_wd = uniq_days[0]
            delta = (want_wd - local_now.weekday()) % 7
            cand_date = local_now.date() + timedelta(days=delta)
            if delta == 0 and delivery_time:
                t_obj = _parse_hhmm(delivery_time)
                if datetime.combine(cand_date, t_obj, tzinfo=tz) <= local_now:
                    cand_date += timedelta(days=7)
            target_date = cand_date.isoformat()
        elif delivery_time:
            t_obj = _parse_hhmm(delivery_time)
            cand_date = local_now.date()
            if datetime.combine(cand_date, t_obj, tzinfo=tz) <= local_now:
                cand_date += timedelta(days=1)
            target_date = cand_date.isoformat()

    # Meal slot extraction
    meal_slot = classify_meal_slot(hhmm=delivery_time, text=raw, tz_name=tz_name, dt=ref_utc)

    # Extract optional food item hint (strip scheduling phrases)
    cleaned_hint = raw
    for pat in (
        r"\b(please|can you|could you|i want to|i'd like to|set up)\b",
        r"\b(schedule|deliver|send|order|repeat)\b",
        r"\b(my|the|a|an|for|on|at|every|daily|everyday|tomorrow|today|tonight|from|in)\b",
        _TIME_RE.pattern,
        _ISO_DATE_RE.pattern,
        _WEEKDAY_SCAN_RE.pattern,
        r"\b(and|with|weekday|weekdays|weekend|weekends|recurring)\b",
    ):
        cleaned_hint = re.sub(pat, " ", cleaned_hint, flags=re.I)
    cleaned_hint = re.sub(r"[,.;:!?]+", " ", cleaned_hint)
    cleaned_hint = re.sub(r"\s+", " ", cleaned_hint).strip()
    generic_only = cleaned_hint.lower() in ("", "breakfast", "lunch", "dinner", "snack", "snacks", "meal", "meals", "food")
    items_hint = None if generic_only else cleaned_hint

    # Identify missing required slots
    missing_slots: list[str] = []
    if not delivery_time:
        missing_slots.append("delivery_time")
    if cadence == "one_time" and not target_date:
        missing_slots.append("target_date")
    if cadence == "weekly_custom" and not days_of_week:
        missing_slots.append("days_of_week")
    if not items_hint:
        missing_slots.append("items")

    # Reject past one-time schedule clearly
    is_past = False
    if cadence == "one_time" and target_date and delivery_time:
        try:
            d_obj = date.fromisoformat(target_date)
            t_obj = _parse_hhmm(delivery_time)
            if datetime.combine(d_obj, t_obj, tzinfo=tz) <= local_now:
                is_past = True
        except ValueError:
            pass

    return {
        "is_schedule_intent": is_schedule_prompt(raw),
        "cadence": cadence,
        "days_of_week": days_of_week,
        "target_date": target_date,
        "delivery_time": delivery_time,
        "suggested_time": delivery_time or _MEAL_SLOT_DEFAULT_TIMES.get(meal_slot, "13:00"),
        "meal_slot": meal_slot,
        "items_hint": items_hint,
        "timezone": tz.key,
        "missing_slots": missing_slots,
        "is_past": is_past,
    }


def compute_next_run_at(
    cadence: str,
    scheduled_time: str,
    tz_name: str = DEFAULT_TIMEZONE,
    *,
    scheduled_date: date | str | None = None,
    days_of_week: list[int] | None = None,
    skipped_dates: list[date] | None = None,
    now: datetime | None = None,
) -> datetime:
    """Compute the next UTC dispatch timestamp for a schedule.

    Raises ValueError if a one_time schedule is in the past or inputs are invalid.
    """
    tz = _safe_tz(tz_name)
    t_obj = _parse_hhmm(scheduled_time)
    ref_utc = now or get_now()
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    local_now = ref_utc.astimezone(tz)
    skip_set = set(skipped_dates or [])

    if cadence == "one_time":
        if scheduled_date is None:
            raise ValueError("scheduled_date is required for one_time schedules.")
        d_obj = date.fromisoformat(scheduled_date) if isinstance(scheduled_date, str) else scheduled_date
        local_dt = datetime.combine(d_obj, t_obj, tzinfo=tz)
        if local_dt <= local_now:
            raise ValueError("Scheduled date and time must be in the future. Please pick a future time.")
        return local_dt.astimezone(timezone.utc)

    if cadence == "daily":
        for offset in range(0, 366):
            cand_date = local_now.date() + timedelta(days=offset)
            if cand_date in skip_set:
                continue
            local_dt = datetime.combine(cand_date, t_obj, tzinfo=tz)
            if local_dt > local_now:
                return local_dt.astimezone(timezone.utc)
        raise ValueError("Could not compute next run date.")

    if cadence == "weekly_custom":
        valid_days = sorted({int(d) for d in (days_of_week or []) if 0 <= int(d) <= 6})
        if not valid_days:
            raise ValueError("At least one weekday (0=Mon..6=Sun) is required for weekly_custom.")
        for offset in range(0, 366):
            cand_date = local_now.date() + timedelta(days=offset)
            if cand_date.weekday() not in valid_days or cand_date in skip_set:
                continue
            local_dt = datetime.combine(cand_date, t_obj, tzinfo=tz)
            if local_dt > local_now:
                return local_dt.astimezone(timezone.utc)
        raise ValueError("Could not compute next run date for selected weekdays.")

    raise ValueError(f"Unsupported cadence: {cadence}")


def format_cadence_label(
    cadence: str,
    scheduled_time: str,
    scheduled_date: str | None = None,
    days_of_week: list[int] | None = None,
) -> str:
    if cadence == "daily":
        return f"Daily at {scheduled_time}"
    if cadence == "weekly_custom":
        names = [_WEEKDAY_NAMES[d] for d in sorted(set(days_of_week or [])) if 0 <= d <= 6]
        return f"Every {', '.join(names)} at {scheduled_time}"
    return f"Once on {scheduled_date or 'upcoming date'} at {scheduled_time}"


# ---------------------------------------------------------------------------
# Feature 3: Diet & Body-Weight Meal Planner
# ---------------------------------------------------------------------------

_MACRO_RATIOS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "weight_loss": ((1.6, 2.0), (2.0, 2.5)),
    "maintenance": ((1.2, 1.6), (3.0, 3.5)),
    "muscle_gain": ((1.8, 2.2), (4.0, 5.0)),
}


def calculate_macros_from_weight(
    weight: float,
    goal: str = "maintenance",
    unit: str = "kg",
) -> dict[str, Any]:
    """Compute balanced daily protein & carb target ranges from body weight (kg or lbs)."""
    unit_norm = (unit or "kg").strip().lower()
    if unit_norm not in ("kg", "lbs", "lb"):
        raise ValueError("Weight unit must be 'kg' or 'lbs'.")
    try:
        w = float(weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("Body weight must be a valid number.") from exc
    if not math.isfinite(w) or w <= 0:
        raise ValueError("Body weight must be greater than zero.")

    weight_kg = w * 0.45359237 if unit_norm in ("lbs", "lb") else w
    if weight_kg < 30.0 or weight_kg > 250.0:
        raise ValueError("Body weight must be between 30 kg and 250 kg (66–551 lbs).")

    goal_norm = (goal or "maintenance").strip().lower().replace(" ", "_")
    if goal_norm not in _MACRO_RATIOS:
        raise ValueError("Goal must be 'weight_loss', 'maintenance', or 'muscle_gain'.")

    (p_lo, p_hi), (c_lo, c_hi) = _MACRO_RATIOS[goal_norm]
    prot_min = round(weight_kg * p_lo)
    prot_max = round(weight_kg * p_hi)
    carb_min = round(weight_kg * c_lo)
    carb_max = round(weight_kg * c_hi)
    prot_mid = round((prot_min + prot_max) / 2)
    carb_mid = round((carb_min + carb_max) / 2)
    # Balanced moderate fat baseline (~0.7-0.8 g/kg depending on goal)
    fat_factor = 0.65 if goal_norm == "weight_loss" else (0.85 if goal_norm == "muscle_gain" else 0.75)
    fat_g = max(25, round(weight_kg * fat_factor))
    calories = prot_mid * 4 + carb_mid * 4 + fat_g * 9

    return {
        "input_weight": round(w, 2),
        "input_unit": "lbs" if unit_norm in ("lbs", "lb") else "kg",
        "weight_kg": round(weight_kg, 2),
        "goal": goal_norm,
        "protein_g_min": prot_min,
        "protein_g_max": prot_max,
        "target_protein_g": prot_mid,
        "carbs_g_min": carb_min,
        "carbs_g_max": carb_max,
        "target_carbs_g": carb_mid,
        "target_fat_g": fat_g,
        "estimated_calories": calories,
        "disclaimer": NUTRITION_DISCLAIMER,
    }


def _stable_jitter(dish_id: str, mod: int = 5) -> int:
    digest = hashlib.blake2b(dish_id.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "big") % mod


def estimate_dish_nutrition(
    dish_id: str,
    dish_name: str,
    veg_type: str | None,
    cuisine: str | None,
    price: Decimal | float,
    *,
    jain_friendly: bool | None = None,
    spice_level: int | None = None,
) -> dict[str, Any]:
    """Deterministically estimate nutrition metadata (MenuItemNutrition) for any catalog dish."""
    name_l = (dish_name or "").lower()
    cuis_l = (cuisine or "").lower()
    vt = (veg_type or "unknown").lower()
    jit = _stable_jitter(dish_id, 5)

    # Base macro template by dish type keywords
    if any(k in name_l for k in ("chicken", "tikka", "kebab", "fish", "prawn", "salmon", "mutton", "egg", "omelette", "bhurji", "grilled")):
        protein = 28 + jit * 2
        carbs = 22 + jit * 2
        fat = 10 + jit
    elif any(k in name_l for k in ("paneer", "tofu", "dal", "chana", "rajma", "chole", "sprout", "salad", "bowl", "quinoa", "protein", "khichdi")):
        protein = 20 + jit * 2
        carbs = 34 + jit * 3
        fat = 11 + jit
    elif any(k in name_l for k in ("dosa", "idli", "uttapam", "upma", "poha", "appam", "vada")):
        protein = 9 + jit
        carbs = 44 + jit * 3
        fat = 8 + jit
    elif any(k in name_l for k in ("biryani", "pulao", "rice", "noodle", "fried rice", "pasta", "roti", "naan", "paratha", "wrap", "roll", "sandwich")):
        protein = 14 + jit * 2 if vt in ("nonveg", "eggetarian") else 10 + jit
        carbs = 52 + jit * 4
        fat = 12 + jit
    elif any(k in name_l for k in ("cake", "jalebi", "barfi", "halwa", "gulab", "ice cream", "dessert", "sweet", "kheer", "payasam", "brownie")):
        protein = 4 + (jit % 3)
        carbs = 54 + jit * 4
        fat = 14 + jit
    elif any(k in name_l for k in ("soup", "chaat", "bhel", "tikki", "samosa", "pakora", "momos")):
        protein = 7 + jit
        carbs = 30 + jit * 3
        fat = 9 + jit
    else:
        protein = 12 + jit * 2 if vt in ("nonveg", "eggetarian") else 10 + jit
        carbs = 38 + jit * 3
        fat = 11 + jit

    # Boost protein slightly on high-protein veg markers
    if "soya" in name_l or "whey" in name_l or "grilled" in name_l:
        protein += 8
    if "butter" in name_l or "cream" in name_l or "malai" in name_l or "cheese" in name_l:
        fat += 6
    if "low carb" in name_l or "salad" in name_l or "keto" in name_l:
        carbs = max(8, carbs - 22)

    calories = protein * 4 + carbs * 4 + fat * 9

    # Meal slot mapping
    meal_slots: list[str] = []
    if any(k in name_l for k in ("idli", "dosa", "poha", "upma", "paratha", "egg", "omelette", "uttapam", "appam", "salad", "bowl", "smoothie", "oats")) or "south indian" in cuis_l:
        meal_slots.append("breakfast")
    if any(k in name_l for k in ("thali", "dal", "rice", "biryani", "bowl", "curry", "paneer", "chicken", "fish", "pulao", "roti", "chole", "rajma", "noodle", "wrap", "salad")):
        meal_slots.extend(["lunch", "dinner"])
    if any(k in name_l for k in ("chaat", "samosa", "pakora", "momos", "vada", "tikki", "sandwich", "fruit", "salad", "soup", "roll", "chai", "lassi")):
        meal_slots.append("snack")
    if not meal_slots:
        meal_slots = ["lunch", "dinner"]
    meal_slots = list(dict.fromkeys(meal_slots))

    tags: list[str] = []
    if protein >= 20:
        tags.append("high-protein")
    if carbs <= 28:
        tags.append("low-carb")
    if any(k in name_l for k in ("whole", "millet", "oats", "quinoa", "ragi", "brown rice", "roti", "dal", "sprout")):
        tags.append("whole-grain")
    if 300 <= calories <= 600 and protein >= 14 and fat <= 18:
        tags.append("balanced")
    if jain_friendly:
        tags.append("jain-friendly")
    if "healthy" in cuis_l or "salad" in name_l or "bowl" in name_l or "grilled" in name_l:
        if "balanced" not in tags:
            tags.append("balanced")

    is_healthy = (
        ("high-protein" in tags or "low-carb" in tags or "balanced" in tags or "whole-grain" in tags)
        and not any(k in name_l for k in ("jalebi", "gulab", "cake", "ice cream", "brownie", "samosa", "pakora"))
    )

    return {
        "protein_g": int(protein),
        "carbs_g": int(carbs),
        "fat_g": int(fat),
        "calories": int(calories),
        "meal_slots": meal_slots,
        "is_healthy": bool(is_healthy),
        "tags": tags,
        "estimated": True,
    }


def is_diet_plan_prompt(message: str) -> bool:
    return bool(
        re.search(
            r"\b(meal\s+plan|plan\s+(my\s+)?meals?|high[\s-]protein|low[\s-]carb|"
            r"\d+\s*g\s*(protein|carbs?)|weigh\s+\d+|lose\s+(fat|weight)|"
            r"muscle\s+gain|bulk|macro|diet\s+plan|calorie)\b",
            message or "",
            re.I,
        )
    )


def parse_diet_prompt(message: str) -> dict[str, Any]:
    """Extract direct macro targets or body weight + fitness goal from chat text."""
    raw = message or ""
    p_m = re.search(r"(\d{2,3})\s*g?\s*(?:of\s+)?protein", raw, re.I)
    c_m = re.search(r"(\d{2,3})\s*g?\s*(?:of\s+)?carbs?(?:ohydrates?)?", raw, re.I)
    w_m = re.search(r"(?:weigh|weight\s*(?:is|:)?)\s*(\d{2,3}(?:\.\d+)?)\s*(kg|kgs|lbs?|pounds?)?", raw, re.I)
    goal = "maintenance"
    if re.search(r"\b(lose\s+(fat|weight)|fat\s+loss|cut|slim|weight\s+loss)\b", raw, re.I):
        goal = "weight_loss"
    elif re.search(r"\b(gain\s+muscle|muscle\s+gain|bulk|build\s+muscle)\b", raw, re.I):
        goal = "muscle_gain"

    if w_m and not (p_m and c_m):
        raw_unit = (w_m.group(2) or "kg").lower()
        unit = "lbs" if raw_unit.startswith(("lb", "pound")) else "kg"
        return {
            "input_mode": "body_weight",
            "weight": float(w_m.group(1)),
            "unit": unit,
            "goal": goal,
        }
    if p_m or c_m:
        prot = int(p_m.group(1)) if p_m else 110
        carbs = int(c_m.group(1)) if c_m else 160
        return {
            "input_mode": "macros",
            "target_protein_g": max(20, prot),
            "target_carbs_g": max(20, carbs),
            "goal": goal,
        }
    return {
        "input_mode": "macros",
        "target_protein_g": 120,
        "target_carbs_g": 160,
        "goal": goal,
    }


def _macro_distance(
    prot: float,
    carbs: float,
    target_p: float,
    target_c: float,
) -> float:
    dp = abs(prot - target_p) / max(target_p, 1.0)
    dc = abs(carbs - target_c) / max(target_c, 1.0)
    return dp + dc


def _compose_meal_plan_from_dishes(
    safe_dishes: list[dict[str, Any]],
    target_protein_g: int,
    target_carbs_g: int,
    plan_type: str = "full_day",
    *,
    target_calories: int | None = None,
    target_fat_g: int | None = None,
) -> dict[str, Any]:
    """Compose either single_meal ranked options or a full_day B/L/D plan within ±10%."""
    if not safe_dishes:
        return {
            "plan_type": plan_type,
            "targets": {
                "protein_g": target_protein_g,
                "carbs_g": target_carbs_g,
                "calories": target_calories,
                "fat_g": target_fat_g,
            },
            "meals": [],
            "single_options": [],
            "totals": {"protein_g": 0, "carbs_g": 0, "fat_g": 0, "calories": 0, "price": "0.00"},
            "variance": {"protein_pct": -100.0, "carbs_pct": -100.0, "within_10_pct": False},
            "disclaimer": NUTRITION_DISCLAIMER,
        }

    # Prefer healthy-tagged items first, fall back to full safe pool if needed
    pool_healthy = [d for d in safe_dishes if d["nutrition"]["is_healthy"]]
    pool = pool_healthy if len(pool_healthy) >= 3 else safe_dishes

    if plan_type == "single_meal":
        per_p = float(target_protein_g)
        per_c = float(target_carbs_g)
        ranked = sorted(
            pool,
            key=lambda d: (
                0 if d["nutrition"]["is_healthy"] else 1,
                _macro_distance(d["nutrition"]["protein_g"], d["nutrition"]["carbs_g"], per_p, per_c),
                -d["nutrition"]["protein_g"],
            ),
        )
        top = ranked[:8]
        best = top[0]
        bp, bc = best["nutrition"]["protein_g"], best["nutrition"]["carbs_g"]
        p_pct = round((bp - per_p) / max(per_p, 1.0) * 100.0, 1)
        c_pct = round((bc - per_c) / max(per_c, 1.0) * 100.0, 1)
        return {
            "plan_type": "single_meal",
            "targets": {
                "protein_g": target_protein_g,
                "carbs_g": target_carbs_g,
                "calories": target_calories,
                "fat_g": target_fat_g,
            },
            "meals": [],
            "single_options": top,
            "totals": {
                "protein_g": bp,
                "carbs_g": bc,
                "fat_g": best["nutrition"]["fat_g"],
                "calories": best["nutrition"]["calories"],
                "price": str(best["price"]),
            },
            "variance": {
                "protein_pct": p_pct,
                "carbs_pct": c_pct,
                "within_10_pct": abs(p_pct) <= 10.0 and abs(c_pct) <= 10.0,
            },
            "disclaimer": NUTRITION_DISCLAIMER,
        }

    # Full-day plan split: Breakfast 25%, Lunch 40%, Dinner 35%
    slot_splits = (
        ("breakfast", 0.25),
        ("lunch", 0.40),
        ("dinner", 0.35),
    )
    chosen_ids: set[str] = set()
    meals: list[dict[str, Any]] = []

    for slot, share in slot_splits:
        want_p = target_protein_g * share
        want_c = target_carbs_g * share
        slot_cands = [d for d in pool if slot in d["nutrition"]["meal_slots"]]
        if not slot_cands:
            slot_cands = pool
        ranked = sorted(
            slot_cands,
            key=lambda d: (
                0 if d["item_id"] not in chosen_ids else 1,
                0 if d["nutrition"]["is_healthy"] else 1,
                _macro_distance(d["nutrition"]["protein_g"], d["nutrition"]["carbs_g"], want_p, want_c),
            ),
        )
        primary = ranked[0]
        chosen_ids.add(primary["item_id"])
        qty = 1
        # Allow qty=2 when a single item is less than 65% of the meal's protein AND carb target
        if (
            primary["nutrition"]["protein_g"] * 2 <= want_p * 1.25
            and primary["nutrition"]["carbs_g"] * 2 <= want_c * 1.25
            and (primary["nutrition"]["protein_g"] < want_p * 0.65 and primary["nutrition"]["carbs_g"] < want_c * 0.65)
        ):
            qty = 2
        alts = [d for d in ranked[1:6]]
        meals.append({
            "meal_slot": slot,
            "quantity": qty,
            "item": primary,
            "alternatives": alts,
            "subtotal_protein_g": primary["nutrition"]["protein_g"] * qty,
            "subtotal_carbs_g": primary["nutrition"]["carbs_g"] * qty,
            "subtotal_fat_g": primary["nutrition"]["fat_g"] * qty,
            "subtotal_calories": primary["nutrition"]["calories"] * qty,
            "subtotal_price": str(_quant2(Decimal(str(primary["price"])) * qty)),
        })

    # Greedy quantity tweak (up to qty 3 per meal) to pull totals inside ±10% of daily target
    for _ in range(4):
        cur_p = sum(m["subtotal_protein_g"] for m in meals)
        cur_c = sum(m["subtotal_carbs_g"] for m in meals)
        cur_dist = _macro_distance(cur_p, cur_c, target_protein_g, target_carbs_g)
        if abs(cur_p - target_protein_g) <= target_protein_g * 0.10 and abs(cur_c - target_carbs_g) <= target_carbs_g * 0.10:
            break
        improved = False
        best_idx = -1
        best_dist = cur_dist
        for idx, m in enumerate(meals):
            if m["quantity"] >= 3:
                continue
            np = cur_p + m["item"]["nutrition"]["protein_g"]
            nc = cur_c + m["item"]["nutrition"]["carbs_g"]
            nd = _macro_distance(np, nc, target_protein_g, target_carbs_g)
            if nd < best_dist - 0.02:
                best_dist = nd
                best_idx = idx
        if best_idx >= 0:
            m = meals[best_idx]
            m["quantity"] += 1
            q = m["quantity"]
            m["subtotal_protein_g"] = m["item"]["nutrition"]["protein_g"] * q
            m["subtotal_carbs_g"] = m["item"]["nutrition"]["carbs_g"] * q
            m["subtotal_fat_g"] = m["item"]["nutrition"]["fat_g"] * q
            m["subtotal_calories"] = m["item"]["nutrition"]["calories"] * q
            m["subtotal_price"] = str(_quant2(Decimal(str(m["item"]["price"])) * q))
            improved = True
        if not improved:
            break

    tot_p = sum(m["subtotal_protein_g"] for m in meals)
    tot_c = sum(m["subtotal_carbs_g"] for m in meals)
    tot_f = sum(m["subtotal_fat_g"] for m in meals)
    tot_cal = sum(m["subtotal_calories"] for m in meals)
    tot_price = _quant2(sum(Decimal(m["subtotal_price"]) for m in meals))
    p_pct = round((tot_p - target_protein_g) / max(target_protein_g, 1) * 100.0, 1)
    c_pct = round((tot_c - target_carbs_g) / max(target_carbs_g, 1) * 100.0, 1)

    return {
        "plan_type": "full_day",
        "targets": {
            "protein_g": target_protein_g,
            "carbs_g": target_carbs_g,
            "calories": target_calories,
            "fat_g": target_fat_g,
        },
        "meals": meals,
        "single_options": [],
        "totals": {
            "protein_g": tot_p,
            "carbs_g": tot_c,
            "fat_g": tot_f,
            "calories": tot_cal,
            "price": str(tot_price),
        },
        "variance": {
            "protein_pct": p_pct,
            "carbs_pct": c_pct,
            "within_10_pct": abs(p_pct) <= 10.0 and abs(c_pct) <= 10.0,
        },
        "disclaimer": NUTRITION_DISCLAIMER,
    }


def _fetch_safe_city_dishes(user: UserProfile, *, only_open: bool = False) -> list[dict[str, Any]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, d.name, d.restaurant_id, r.name, r.cuisine, r.is_open, r.open_hours,
                       d.veg_type, d.jain_friendly, d.spice_level, d.allergens, d.allergen_status,
                       d.price, d.prep_minutes, d.rating, d.is_available
                FROM dishes d
                JOIN restaurants r ON r.id = d.restaurant_id
                WHERE d.is_available IS TRUE
                  AND (%s::text IS NULL OR lower(r.city) = lower(%s::text))
                  AND (%s::boolean IS FALSE OR r.is_open IS TRUE)
                ORDER BY r.is_open DESC, d.rating DESC NULLS LAST, d.name ASC
                """,
                (user.city, user.city, only_open),
            )
            rows = cur.fetchall()

    safe: list[dict[str, Any]] = []
    for r in rows:
        (
            did, dname, rid, rname, cuisine, is_open, open_hours,
            veg_type, jain_friendly, spice_level, allergens, allergen_status,
            price, prep_minutes, rating, _avail,
        ) = r
        safety = check_dish_safety(
            user.diet,
            user.allergens,
            veg_type,
            jain_friendly,
            list(allergens or []),
            allergen_status,
        )
        if not safety.allowed:
            continue
        nut = estimate_dish_nutrition(
            str(did),
            str(dname),
            veg_type,
            cuisine,
            price,
            jain_friendly=jain_friendly,
            spice_level=spice_level,
        )
        safe.append({
            "item_id": str(did),
            "name": str(dname),
            "restaurant_id": str(rid),
            "restaurant_name": str(rname),
            "cuisine": str(cuisine),
            "is_open": bool(is_open),
            "open_hours": open_hours,
            "veg_type": veg_type,
            "jain_friendly": jain_friendly,
            "spice_level": spice_level,
            "allergens": list(allergens or []),
            "price": str(_quant2(price)),
            "prep_minutes": int(prep_minutes) if prep_minutes is not None else None,
            "rating": str(rating) if rating is not None else None,
            "nutrition": nut,
        })
    return safe


def match_healthy_meals(
    user: UserProfile,
    target_protein_g: int,
    target_carbs_g: int,
    plan_type: str = "full_day",
    *,
    target_calories: int | None = None,
    target_fat_g: int | None = None,
) -> dict[str, Any]:
    if target_protein_g <= 0 or target_carbs_g <= 0:
        raise ValueError("Protein and carb targets must be positive integers.")
    if plan_type not in ("single_meal", "full_day"):
        raise ValueError("plan_type must be 'single_meal' or 'full_day'.")
    safe_dishes = _fetch_safe_city_dishes(user, only_open=False)
    return _compose_meal_plan_from_dishes(
        safe_dishes,
        int(target_protein_g),
        int(target_carbs_g),
        plan_type=plan_type,
        target_calories=target_calories,
        target_fat_g=target_fat_g,
    )


# ---------------------------------------------------------------------------
# Feature 2: History-First Recommendations
# ---------------------------------------------------------------------------

def get_history_first_recommendations(
    user: UserProfile,
    target_meal_slot: str | None = None,
    *,
    now: datetime | None = None,
    limit: int = 5,
    tz_name: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    """Return past orders ranked by (meal_slot match, open now, frequency, recency).

    Falls back to most frequent overall orders when no slot match exists, and to
    safe popular catalog dishes when the user has zero order history.
    """
    ref_utc = now or get_now()
    slot = (
        target_meal_slot.lower().strip()
        if target_meal_slot and target_meal_slot.lower().strip() in ("breakfast", "lunch", "snack", "dinner")
        else classify_meal_slot(dt=ref_utc, tz_name=tz_name)
    )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.id, o.restaurant_id, r.name, r.cuisine, r.is_open, r.open_hours,
                       o.total_amount, o.created_at,
                       oi.dish_id, oi.dish_name, oi.unit_price, oi.quantity
                FROM orders o
                JOIN restaurants r ON r.id = o.restaurant_id
                JOIN order_items oi ON oi.order_id = o.id
                WHERE o.user_id = %s AND o.status <> 'CANCELLED'
                ORDER BY o.created_at DESC
                LIMIT 100
                """,
                (user.id,),
            )
            rows = cur.fetchall()

    if not rows:
        # Graceful empty-history fallback: safe popular picks from user's city
        safe = _fetch_safe_city_dishes(user, only_open=True)[: max(1, min(limit, 5))]
        return {
            "meal_slot": slot,
            "source": "popular_fallback",
            "has_history": False,
            "slot_matched": False,
            "recommendations": [
                {
                    "order_id": None,
                    "restaurant_id": d["restaurant_id"],
                    "restaurant_name": d["restaurant_name"],
                    "is_open": d["is_open"],
                    "open_hours": d["open_hours"],
                    "meal_slot": slot,
                    "slot_matched": False,
                    "order_count": 0,
                    "ordered_at": None,
                    "estimated_total": d["price"],
                    "items": [
                        {
                            "dish_id": d["item_id"],
                            "dish_name": d["name"],
                            "unit_price": d["price"],
                            "quantity": 1,
                        }
                    ],
                }
                for d in safe
            ],
        }

    # Group order rows by order_id
    orders_by_id: dict[str, dict[str, Any]] = {}
    for oid, rid, rname, cuisine, is_open, open_hours, total, created_at, did, dname, uprice, qty in rows:
        oid_s = str(oid)
        if oid_s not in orders_by_id:
            o_slot = classify_meal_slot(dt=created_at, tz_name=tz_name)
            orders_by_id[oid_s] = {
                "order_id": oid_s,
                "restaurant_id": str(rid),
                "restaurant_name": str(rname),
                "cuisine": str(cuisine),
                "is_open": bool(is_open),
                "open_hours": open_hours,
                "meal_slot": o_slot,
                "ordered_at": created_at,
                "estimated_total": str(_quant2(total)),
                "items": [],
            }
        orders_by_id[oid_s]["items"].append({
            "dish_id": str(did),
            "dish_name": str(dname),
            "unit_price": str(_quant2(uprice)),
            "quantity": int(qty),
        })

    # Aggregate identical (restaurant_id, items signature) to count frequency
    grouped: dict[tuple[str, tuple[tuple[str, int], ...]], dict[str, Any]] = {}
    for o in orders_by_id.values():
        sig = (
            o["restaurant_id"],
            tuple(sorted((it["dish_id"], it["quantity"]) for it in o["items"])),
        )
        if sig not in grouped:
            grouped[sig] = {
                **o,
                "order_count": 1,
                "has_slot_match": o["meal_slot"] == slot,
            }
        else:
            grouped[sig]["order_count"] += 1
            if o["ordered_at"] > grouped[sig]["ordered_at"]:
                grouped[sig]["ordered_at"] = o["ordered_at"]
            if o["meal_slot"] == slot:
                grouped[sig]["has_slot_match"] = True

    any_slot_match = any(g["has_slot_match"] for g in grouped.values())
    ranked = sorted(
        grouped.values(),
        key=lambda g: (
            1 if g["has_slot_match"] else 0,
            1 if g["is_open"] else 0,
            g["order_count"],
            g["ordered_at"].timestamp() if g["ordered_at"] else 0.0,
        ),
        reverse=True,
    )[: max(1, min(limit, 5))]

    return {
        "meal_slot": slot,
        "source": "history_slot_match" if any_slot_match else "history_overall",
        "has_history": True,
        "slot_matched": any_slot_match,
        "recommendations": [
            {
                "order_id": g["order_id"],
                "restaurant_id": g["restaurant_id"],
                "restaurant_name": g["restaurant_name"],
                "is_open": g["is_open"],
                "open_hours": g["open_hours"],
                "meal_slot": g["meal_slot"],
                "slot_matched": bool(g["has_slot_match"]),
                "order_count": g["order_count"],
                "ordered_at": g["ordered_at"].isoformat() if g["ordered_at"] else None,
                "estimated_total": g["estimated_total"],
                "items": g["items"],
            }
            for g in ranked
        ],
    }


# ---------------------------------------------------------------------------
# Schedule DB CRUD helpers (strictly user-scoped & guardrail-checked)
# ---------------------------------------------------------------------------

def _serialize_schedule_row(row: Any) -> dict[str, Any]:
    (
        sid, uid, rid, rname, items, cadence, days_of_week,
        sched_time, sched_date, meal_slot, tz_name, req_pre,
        st, est_total, next_run_at, skipped_dates,
        last_dispatched_at, last_dispatch_note, created_at, updated_at,
    ) = row
    items_list = items if isinstance(items, list) else json.loads(items or "[]")
    dow_list = [int(d) for d in (days_of_week or [])]
    date_str = sched_date.isoformat() if sched_date else None
    return {
        "id": str(sid),
        "user_id": str(uid),
        "restaurant_id": str(rid),
        "restaurant_name": str(rname),
        "items": items_list,
        "cadence": cadence,
        "cadence_label": format_cadence_label(cadence, sched_time, date_str, dow_list),
        "days_of_week": dow_list,
        "scheduled_time": sched_time,
        "scheduled_date": date_str,
        "meal_slot": meal_slot,
        "timezone": tz_name,
        "require_pre_dispatch_confirmation": bool(req_pre),
        "status": st,
        "estimated_total": str(_quant2(est_total)),
        "next_run_at": next_run_at.isoformat() if next_run_at else None,
        "skipped_dates": [d.isoformat() for d in (skipped_dates or [])],
        "last_dispatched_at": last_dispatched_at.isoformat() if last_dispatched_at else None,
        "last_dispatch_note": last_dispatch_note,
        "created_at": created_at.isoformat() if created_at else None,
        "updated_at": updated_at.isoformat() if updated_at else None,
    }


_SCHEDULE_SELECT_COLS = """
    id, user_id, restaurant_id, restaurant_name, items, cadence, days_of_week,
    scheduled_time, scheduled_date, meal_slot, timezone, require_pre_dispatch_confirmation,
    status, estimated_total, next_run_at, skipped_dates,
    last_dispatched_at, last_dispatch_note, created_at, updated_at
"""


def _resolve_and_validate_schedule_items(
    user: UserProfile,
    items_in: list[dict[str, Any]],
    scheduled_time: str,
) -> tuple[str, str, list[dict[str, Any]], Decimal, str | None]:
    if not items_in:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please include at least one dish to schedule.",
        )
    dish_ids = [str(it.get("dish_id") or "").strip() for it in items_in]
    if any(not d for d in dish_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Every scheduled item must include a valid dish_id.",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, d.name, d.restaurant_id, r.name, r.is_open, r.open_hours,
                       d.veg_type, d.jain_friendly, d.allergens, d.allergen_status, d.price
                FROM dishes d
                JOIN restaurants r ON r.id = d.restaurant_id
                WHERE d.id = ANY(%s::text[])
                """,
                (dish_ids,),
            )
            found = {str(r[0]): r for r in cur.fetchall()}

    resolved: list[dict[str, Any]] = []
    rest_id: str | None = None
    rest_name: str = ""
    rest_is_open: bool | None = None
    rest_hours: str | None = None
    total = Decimal("0.00")

    for req_it in items_in:
        did = str(req_it["dish_id"]).strip()
        qty = int(req_it.get("quantity") or 1)
        if qty < 1 or qty > 20:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Item quantity must be between 1 and 20.",
            )
        row = found.get(did)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dish {did} not found.",
            )
        _, dname, rid, rname, is_open, open_hours, vt, jf, algs, alg_st, price = row
        if rest_id is None:
            rest_id, rest_name, rest_is_open, rest_hours = str(rid), str(rname), bool(is_open), open_hours
        safety = check_dish_safety(user.diet, user.allergens, vt, jf, list(algs or []), alg_st)
        if not safety.allowed:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Safety guardrail blocked {dname}: {safety.message}",
            )
        up = _quant2(price)
        lt = _quant2(up * qty)
        total += lt
        resolved.append({
            "dish_id": did,
            "dish_name": str(dname),
            "restaurant_id": str(rid),
            "restaurant_name": str(rname),
            "unit_price": str(up),
            "quantity": qty,
            "line_total": str(lt),
        })

    assert rest_id is not None
    open_ok, warn_msg = check_restaurant_open_at_time(rest_hours, rest_is_open, scheduled_time)
    warning = warn_msg if not open_ok else None
    return rest_id, rest_name, resolved, _quant2(total), warning


def get_schedules(user: UserProfile, status_filter: str | None = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            if status_filter == "active":
                cur.execute(
                    f"""
                    SELECT {_SCHEDULE_SELECT_COLS}
                    FROM scheduled_orders
                    WHERE user_id = %s AND status IN ('active', 'pending_confirmation')
                    ORDER BY next_run_at ASC NULLS LAST, created_at DESC
                    """,
                    (user.id,),
                )
            elif status_filter == "paused":
                cur.execute(
                    f"""
                    SELECT {_SCHEDULE_SELECT_COLS}
                    FROM scheduled_orders
                    WHERE user_id = %s AND status = 'paused'
                    ORDER BY updated_at DESC
                    """,
                    (user.id,),
                )
            elif status_filter == "history":
                cur.execute(
                    f"""
                    SELECT {_SCHEDULE_SELECT_COLS}
                    FROM scheduled_orders
                    WHERE user_id = %s AND status IN ('cancelled', 'completed')
                    ORDER BY updated_at DESC
                    """,
                    (user.id,),
                )
            else:
                cur.execute(
                    f"""
                    SELECT {_SCHEDULE_SELECT_COLS}
                    FROM scheduled_orders
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    """,
                    (user.id,),
                )
            rows = cur.fetchall()
    return [_serialize_schedule_row(r) for r in rows]


def _get_schedule_row_for_user(cur: Any, user_id: UUID, schedule_id: str) -> Any:
    try:
        sid = UUID(schedule_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found.") from None
    cur.execute(
        f"SELECT {_SCHEDULE_SELECT_COLS} FROM scheduled_orders WHERE id = %s AND user_id = %s",
        (sid, user_id),
    )
    row = cur.fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found.")
    return row


def create_schedule(user: UserProfile, payload: "CreateScheduleRequest") -> dict[str, Any]:
    rest_id, rest_name, resolved_items, est_total, warning = _resolve_and_validate_schedule_items(
        user,
        [it.model_dump() for it in payload.items],
        payload.scheduled_time,
    )
    sched_date_obj: date | None = None
    if payload.scheduled_date:
        try:
            sched_date_obj = date.fromisoformat(payload.scheduled_date)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="scheduled_date must be YYYY-MM-DD.",
            ) from exc
    try:
        next_run = compute_next_run_at(
            payload.cadence,
            payload.scheduled_time,
            payload.timezone,
            scheduled_date=sched_date_obj,
            days_of_week=payload.days_of_week,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    meal_slot = payload.meal_slot or classify_meal_slot(hhmm=payload.scheduled_time, tz_name=payload.timezone)
    initial_status = "pending_confirmation" if (payload.require_pre_dispatch_confirmation and payload.start_pending) else "active"

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO scheduled_orders (
                        user_id, restaurant_id, restaurant_name, items, cadence, days_of_week,
                        scheduled_time, scheduled_date, meal_slot, timezone,
                        require_pre_dispatch_confirmation, status, estimated_total, next_run_at
                    ) VALUES (
                        %s, %s, %s, %s::jsonb, %s, %s::smallint[], %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (
                        user.id, rest_id, rest_name, json.dumps(resolved_items),
                        payload.cadence, sorted(set(payload.days_of_week)),
                        payload.scheduled_time, sched_date_obj, meal_slot, payload.timezone,
                        payload.require_pre_dispatch_confirmation, initial_status,
                        est_total, next_run,
                    ),
                )
                row = cur.fetchone()
    res = _serialize_schedule_row(row)
    if warning:
        res["warning"] = warning
    return res


def update_schedule(user: UserProfile, schedule_id: str, payload: "UpdateScheduleRequest") -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                existing = _get_schedule_row_for_user(cur, user.id, schedule_id)
                cur_data = _serialize_schedule_row(existing)
                if cur_data["status"] in ("cancelled", "completed"):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail="Cannot edit a cancelled or completed schedule.",
                    )
                cadence = payload.cadence or cur_data["cadence"]
                days = payload.days_of_week if payload.days_of_week is not None else cur_data["days_of_week"]
                sched_time = payload.scheduled_time or cur_data["scheduled_time"]
                sched_date_str = payload.scheduled_date if payload.scheduled_date is not None else cur_data["scheduled_date"]
                tz_name = payload.timezone or cur_data["timezone"]
                req_pre = (
                    payload.require_pre_dispatch_confirmation
                    if payload.require_pre_dispatch_confirmation is not None
                    else cur_data["require_pre_dispatch_confirmation"]
                )

                rest_id = cur_data["restaurant_id"]
                rest_name = cur_data["restaurant_name"]
                items_json = cur_data["items"]
                est_total = Decimal(cur_data["estimated_total"])
                warning = None

                if payload.items is not None:
                    rest_id, rest_name, items_json, est_total, warning = _resolve_and_validate_schedule_items(
                        user,
                        [it.model_dump() for it in payload.items],
                        sched_time,
                    )

                try:
                    next_run = compute_next_run_at(
                        cadence,
                        sched_time,
                        tz_name,
                        scheduled_date=sched_date_str if cadence == "one_time" else None,
                        days_of_week=days,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

                meal_slot = classify_meal_slot(hhmm=sched_time, tz_name=tz_name)
                cur.execute(
                    f"""
                    UPDATE scheduled_orders
                    SET restaurant_id = %s,
                        restaurant_name = %s,
                        items = %s::jsonb,
                        cadence = %s,
                        days_of_week = %s::smallint[],
                        scheduled_time = %s,
                        scheduled_date = %s,
                        meal_slot = %s,
                        timezone = %s,
                        require_pre_dispatch_confirmation = %s,
                        estimated_total = %s,
                        next_run_at = %s,
                        updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (
                        rest_id, rest_name, json.dumps(items_json),
                        cadence, sorted(set(days)), sched_time,
                        date.fromisoformat(sched_date_str) if (cadence == "one_time" and sched_date_str) else None,
                        meal_slot, tz_name, req_pre, est_total, next_run,
                        UUID(schedule_id), user.id,
                    ),
                )
                updated = cur.fetchone()
    res = _serialize_schedule_row(updated)
    if warning:
        res["warning"] = warning
    return res


def toggle_pause_schedule(user: UserProfile, schedule_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                row = _get_schedule_row_for_user(cur, user.id, schedule_id)
                cur_data = _serialize_schedule_row(row)
                if cur_data["status"] in ("cancelled", "completed"):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail="Cannot pause or resume a cancelled or completed schedule.",
                    )
                new_status = "active" if cur_data["status"] == "paused" else "paused"
                cur.execute(
                    f"""
                    UPDATE scheduled_orders
                    SET status = %s, updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (new_status, UUID(schedule_id), user.id),
                )
                updated = cur.fetchone()
    return _serialize_schedule_row(updated)


def skip_schedule_date(user: UserProfile, schedule_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                row = _get_schedule_row_for_user(cur, user.id, schedule_id)
                cur_data = _serialize_schedule_row(row)
                if cur_data["cadence"] == "one_time":
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail="Use cancel for a one-time schedule.",
                    )
                next_dt = datetime.fromisoformat(cur_data["next_run_at"]) if cur_data["next_run_at"] else get_now()
                tz = _safe_tz(cur_data["timezone"])
                skip_day = next_dt.astimezone(tz).date()
                existing_skips = [date.fromisoformat(d) for d in cur_data["skipped_dates"]]
                if skip_day not in existing_skips:
                    existing_skips.append(skip_day)
                new_next = compute_next_run_at(
                    cur_data["cadence"],
                    cur_data["scheduled_time"],
                    cur_data["timezone"],
                    days_of_week=cur_data["days_of_week"],
                    skipped_dates=existing_skips,
                )
                cur.execute(
                    f"""
                    UPDATE scheduled_orders
                    SET skipped_dates = %s::date[],
                        next_run_at = %s,
                        status = 'active',
                        updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (existing_skips, new_next, UUID(schedule_id), user.id),
                )
                updated = cur.fetchone()
    return _serialize_schedule_row(updated)


def confirm_schedule_dispatch(user: UserProfile, schedule_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                row = _get_schedule_row_for_user(cur, user.id, schedule_id)
                cur_data = _serialize_schedule_row(row)
                if cur_data["status"] in ("cancelled", "completed"):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail="Schedule is already cancelled or completed.",
                    )
                cur.execute(
                    f"""
                    UPDATE scheduled_orders
                    SET status = 'active',
                        last_dispatch_note = 'Confirmed by user.',
                        updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (UUID(schedule_id), user.id),
                )
                updated = cur.fetchone()
    return _serialize_schedule_row(updated)


def _as_utc(dt: datetime | None) -> datetime:
    ref = dt or get_now()
    if ref.tzinfo is None:
        return ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(timezone.utc)


def should_run_schedule_worker() -> bool:
    """Gate background worker so unit tests never spawn stray loops."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    raw = os.getenv("ENABLE_SCHEDULE_RUNNER", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _advance_schedule_after_attempt(
    cur: Any,
    schedule_id: UUID,
    cadence: str,
    sched_time: str,
    tz_name: str,
    days_of_week: list[int],
    skipped_dates: list[date],
    run_at: datetime,
    ref_utc: datetime,
    *,
    dispatched: bool,
    outcome_status: str | None = None,
    note: str | None = None,
) -> None:
    if cadence == "one_time":
        new_status = outcome_status or ("completed" if dispatched else "pending_confirmation")
        new_next = None if new_status in ("completed", "cancelled") else run_at
    else:
        base_now = max(ref_utc, run_at)
        new_status = outcome_status or "active"
        new_next = compute_next_run_at(
            cadence,
            sched_time,
            tz_name,
            days_of_week=days_of_week,
            skipped_dates=skipped_dates,
            now=base_now,
        )
    if dispatched:
        cur.execute(
            """
            UPDATE scheduled_orders
            SET status = %s,
                next_run_at = %s,
                last_dispatched_at = %s,
                last_dispatch_note = %s,
                updated_at = now()
            WHERE id = %s
            """,
            (new_status, new_next, ref_utc, note, schedule_id),
        )
    else:
        cur.execute(
            """
            UPDATE scheduled_orders
            SET status = %s,
                next_run_at = %s,
                last_dispatch_note = %s,
                updated_at = now()
            WHERE id = %s
            """,
            (new_status, new_next, note, schedule_id),
        )


def process_due_schedules(
    now: datetime | None = None,
    *,
    pre_dispatch_minutes: int = PRE_DISPATCH_WINDOW_MINUTES,
) -> dict[str, Any]:
    """Deterministically process due scheduled_orders in Postgres (idempotent).

    - When require_pre_dispatch_confirmation IS TRUE and next_run_at <= now + pre_dispatch_window:
      transitions active -> pending_confirmation.
    - When require_pre_dispatch_confirmation IS FALSE and next_run_at <= now:
      re-checks current user diet/allergens via check_dish_safety and restaurant open hours,
      defers high-value / over-budget orders to pending_confirmation, otherwise atomically
      creates confirmation + order + order_items guarded by UNIQUE (schedule_id, run_at).
    """
    ref_utc = _as_utc(now)
    pre_cutoff = ref_utc + timedelta(minutes=max(1, int(pre_dispatch_minutes)))
    stats: dict[str, Any] = {
        "pre_dispatch_prompted": 0,
        "dispatched": 0,
        "duplicates_skipped": 0,
        "skipped_closed": 0,
        "blocked_safety": 0,
        "deferred_high_value": 0,
        "order_ids": [],
    }

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT s.id, s.user_id, s.restaurant_id, s.restaurant_name, s.items,
                           s.cadence, s.days_of_week, s.scheduled_time, s.timezone,
                           s.require_pre_dispatch_confirmation, s.next_run_at, s.skipped_dates,
                           u.diet, u.allergens, u.default_budget, u.delivery_address
                    FROM scheduled_orders s
                    JOIN users u ON u.id = s.user_id
                    WHERE s.status = 'active'
                      AND s.next_run_at IS NOT NULL
                      AND s.next_run_at <= %s
                    ORDER BY s.next_run_at ASC
                    FOR UPDATE OF s SKIP LOCKED
                    """,
                    (pre_cutoff,),
                )
                due_rows = cur.fetchall()

                for row in due_rows:
                    (
                        sid, uid, rid, _rname, items_raw, cadence, dow_raw,
                        sched_time, tz_name, req_pre, run_at_raw, skips_raw,
                        u_diet, u_allergens, u_budget, u_addr,
                    ) = row
                    run_at = _as_utc(run_at_raw)
                    dow_list = [int(d) for d in (dow_raw or [])]
                    skip_list = list(skips_raw or [])

                    # 1. Pre-dispatch confirmation path (within window before dispatch)
                    if req_pre:
                        cur.execute(
                            """
                            UPDATE scheduled_orders
                            SET status = 'pending_confirmation',
                                last_dispatch_note = 'Ready for pre-dispatch confirmation.',
                                updated_at = now()
                            WHERE id = %s AND status = 'active'
                            """,
                            (sid,),
                        )
                        stats["pre_dispatch_prompted"] += 1
                        continue

                    # 2. Auto-dispatch path only once next_run_at <= now
                    if run_at > ref_utc:
                        continue

                    # Reserve idempotency slot atomically for (schedule_id, run_at)
                    cur.execute(
                        """
                        INSERT INTO scheduled_order_dispatches (schedule_id, run_at, outcome, note)
                        VALUES (%s, %s, 'dispatched', 'reserved')
                        ON CONFLICT (schedule_id, run_at) DO NOTHING
                        RETURNING id
                        """,
                        (sid, run_at),
                    )
                    dispatch_row = cur.fetchone()
                    if dispatch_row is None:
                        stats["duplicates_skipped"] += 1
                        continue
                    dispatch_id = dispatch_row[0]

                    items_list = items_raw if isinstance(items_raw, list) else json.loads(items_raw or "[]")
                    dish_ids = [str(it.get("dish_id") or "").strip() for it in items_list if it.get("dish_id")]
                    if not dish_ids:
                        note = "Skipped: schedule has no valid dishes."
                        cur.execute(
                            "UPDATE scheduled_order_dispatches SET outcome = 'blocked_safety', note = %s WHERE id = %s",
                            (note, dispatch_id),
                        )
                        _advance_schedule_after_attempt(
                            cur, sid, cadence, sched_time, tz_name, dow_list, skip_list, run_at, ref_utc,
                            dispatched=False, outcome_status="paused", note=note,
                        )
                        stats["blocked_safety"] += 1
                        continue

                    cur.execute(
                        """
                        SELECT d.id, d.name, d.restaurant_id, r.is_open, r.open_hours,
                               d.veg_type, d.jain_friendly, d.allergens, d.allergen_status,
                               d.price, d.is_available, d.prep_minutes
                        FROM dishes d
                        JOIN restaurants r ON r.id = d.restaurant_id
                        WHERE d.id = ANY(%s::text[])
                        """,
                        (dish_ids,),
                    )
                    dish_map = {str(d[0]): d for d in cur.fetchall()}

                    # Re-validate safety & open hours against current DB state
                    blocked_note: str | None = None
                    closed_note: str | None = None
                    order_items_resolved: list[tuple[str, str, Decimal, int, Decimal]] = []
                    subtotal = Decimal("0.00")
                    max_prep = 20

                    for req_it in items_list:
                        did = str(req_it.get("dish_id") or "").strip()
                        qty = max(1, int(req_it.get("quantity") or 1))
                        drow = dish_map.get(did)
                        if drow is None or not drow[10]:
                            blocked_note = f"Dish {did} is unavailable."
                            break
                        _, dname, d_rid, r_is_open, r_hours, vt, jf, d_algs, d_alg_st, d_price, _avail, prep_m = drow
                        safety = check_dish_safety(
                            u_diet,
                            list(u_allergens or []),
                            vt,
                            jf,
                            list(d_algs or []),
                            d_alg_st,
                        )
                        if not safety.allowed:
                            blocked_note = f"Safety guardrail blocked {dname}: {safety.message}"
                            break
                        open_ok, open_warn = check_restaurant_open_at_time(r_hours, bool(r_is_open), sched_time)
                        if not open_ok:
                            closed_note = open_warn or "Restaurant closed at scheduled time."
                            break
                        up = _quant2(d_price)
                        lt = _quant2(up * qty)
                        subtotal += lt
                        max_prep = max(max_prep, int(prep_m or 20))
                        order_items_resolved.append((did, str(dname), up, qty, lt))

                    if blocked_note:
                        cur.execute(
                            "UPDATE scheduled_order_dispatches SET outcome = 'blocked_safety', note = %s WHERE id = %s",
                            (blocked_note, dispatch_id),
                        )
                        _advance_schedule_after_attempt(
                            cur, sid, cadence, sched_time, tz_name, dow_list, skip_list, run_at, ref_utc,
                            dispatched=False, outcome_status="pending_confirmation", note=blocked_note,
                        )
                        stats["blocked_safety"] += 1
                        continue

                    if closed_note:
                        cur.execute(
                            "UPDATE scheduled_order_dispatches SET outcome = 'skipped_closed', note = %s WHERE id = %s",
                            (closed_note, dispatch_id),
                        )
                        _advance_schedule_after_attempt(
                            cur, sid, cadence, sched_time, tz_name, dow_list, skip_list, run_at, ref_utc,
                            dispatched=False,
                            outcome_status="pending_confirmation" if cadence == "one_time" else "active",
                            note=closed_note,
                        )
                        stats["skipped_closed"] += 1
                        continue

                    total_amount = _quant2(subtotal)
                    over_budget = u_budget is not None and total_amount > Decimal(str(u_budget))
                    if total_amount > SCHEDULE_HIGH_VALUE_LIMIT or over_budget:
                        hv_note = (
                            f"Order total Rs {total_amount} exceeds limit "
                            f"(Rs {SCHEDULE_HIGH_VALUE_LIMIT} or budget); explicit confirmation required."
                        )
                        cur.execute(
                            "UPDATE scheduled_order_dispatches SET outcome = 'deferred_high_value', note = %s WHERE id = %s",
                            (hv_note, dispatch_id),
                        )
                        _advance_schedule_after_attempt(
                            cur, sid, cadence, sched_time, tz_name, dow_list, skip_list, run_at, ref_utc,
                            dispatched=False, outcome_status="pending_confirmation", note=hv_note,
                        )
                        stats["deferred_high_value"] += 1
                        continue

                    # Ensure user has a carts row (never wipes active cart_items!)
                    cur.execute(
                        """
                        INSERT INTO carts (user_id, restaurant_id, version)
                        VALUES (%s, %s, 1)
                        ON CONFLICT (user_id) DO NOTHING
                        """,
                        (uid, rid),
                    )
                    cur.execute("SELECT id, version FROM carts WHERE user_id = %s", (uid,))
                    cart_id, cart_version = cur.fetchone()

                    snapshot_items = [
                        {
                            "dish_id": did,
                            "dish_name": dname,
                            "unit_price": str(up),
                            "quantity": qty,
                            "line_total": str(lt),
                        }
                        for did, dname, up, qty, lt in order_items_resolved
                    ]
                    cur.execute(
                        """
                        INSERT INTO confirmations (
                            user_id, cart_id, cart_version, restaurant_id,
                            items_snapshot, subtotal, delivery_fee, total_amount,
                            requires_high_value_ack, high_value_confirmed,
                            delivery_address, eta_minutes, expires_at, used_at
                        ) VALUES (
                            %s, %s, %s, %s,
                            %s::jsonb, %s, 0.00, %s,
                            FALSE, FALSE,
                            %s, %s, %s, %s
                        )
                        RETURNING id
                        """,
                        (
                            uid, cart_id, max(1, int(cart_version)), rid,
                            json.dumps(snapshot_items), total_amount, total_amount,
                            u_addr, max_prep + 10, ref_utc + timedelta(minutes=15), ref_utc,
                        ),
                    )
                    conf_id = cur.fetchone()[0]

                    cur.execute(
                        """
                        INSERT INTO orders (
                            user_id, restaurant_id, confirmation_id, status,
                            subtotal, delivery_fee, total_amount, delivery_address, eta_minutes
                        ) VALUES (%s, %s, %s, 'PLACED', %s, 0.00, %s, %s, %s)
                        RETURNING id
                        """,
                        (uid, rid, conf_id, total_amount, total_amount, u_addr, max_prep + 10),
                    )
                    order_id = cur.fetchone()[0]

                    for did, dname, up, qty, lt in order_items_resolved:
                        cur.execute(
                            """
                            INSERT INTO order_items (order_id, dish_id, dish_name, unit_price, quantity, line_total)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            """,
                            (order_id, did, dname, up, qty, lt),
                        )

                    done_note = f"Auto-dispatched order {str(order_id)[:8]} (Rs {total_amount})."
                    cur.execute(
                        """
                        UPDATE scheduled_order_dispatches
                        SET order_id = %s, outcome = 'dispatched', note = %s
                        WHERE id = %s
                        """,
                        (order_id, done_note, dispatch_id),
                    )
                    _advance_schedule_after_attempt(
                        cur, sid, cadence, sched_time, tz_name, dow_list, skip_list, run_at, ref_utc,
                        dispatched=True, note=done_note,
                    )
                    stats["dispatched"] += 1
                    stats["order_ids"].append(str(order_id))

    if any(stats[k] for k in ("pre_dispatch_prompted", "dispatched", "skipped_closed", "blocked_safety", "deferred_high_value")):
        logger.info("schedule_runner_tick stats=%s", stats)
    return stats


def cancel_schedule(user: UserProfile, schedule_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                _get_schedule_row_for_user(cur, user.id, schedule_id)
                cur.execute(
                    f"""
                    UPDATE scheduled_orders
                    SET status = 'cancelled', next_run_at = NULL, updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING {_SCHEDULE_SELECT_COLS}
                    """,
                    (UUID(schedule_id), user.id),
                )
                updated = cur.fetchone()
    return _serialize_schedule_row(updated)


# ---------------------------------------------------------------------------
# Diet profile persistence
# ---------------------------------------------------------------------------

def save_diet_profile(
    user: UserProfile,
    *,
    input_mode: str,
    weight_kg: float | None,
    weight_unit: str,
    goal: str,
    target_protein_g: int,
    target_carbs_g: int,
    target_calories: int | None = None,
    target_fat_g: int | None = None,
) -> dict[str, Any]:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO diet_profiles (
                        user_id, input_mode, weight_kg, weight_unit, goal,
                        target_protein_g, target_carbs_g, target_calories, target_fat_g, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (user_id) DO UPDATE SET
                        input_mode = EXCLUDED.input_mode,
                        weight_kg = EXCLUDED.weight_kg,
                        weight_unit = EXCLUDED.weight_unit,
                        goal = EXCLUDED.goal,
                        target_protein_g = EXCLUDED.target_protein_g,
                        target_carbs_g = EXCLUDED.target_carbs_g,
                        target_calories = EXCLUDED.target_calories,
                        target_fat_g = EXCLUDED.target_fat_g,
                        updated_at = now()
                    RETURNING user_id, input_mode, weight_kg, weight_unit, goal,
                              target_protein_g, target_carbs_g, target_calories, target_fat_g, updated_at
                    """,
                    (
                        user.id, input_mode,
                        round(weight_kg, 2) if weight_kg is not None else None,
                        weight_unit, goal,
                        target_protein_g, target_carbs_g, target_calories, target_fat_g,
                    ),
                )
                r = cur.fetchone()
    return {
        "user_id": str(r[0]),
        "input_mode": r[1],
        "weight_kg": float(r[2]) if r[2] is not None else None,
        "weight_unit": r[3],
        "goal": r[4],
        "target_protein_g": int(r[5]),
        "target_carbs_g": int(r[6]),
        "target_calories": int(r[7]) if r[7] is not None else None,
        "target_fat_g": int(r[8]) if r[8] is not None else None,
        "updated_at": r[9].isoformat() if r[9] else None,
    }


def get_diet_profile(user: UserProfile) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id, input_mode, weight_kg, weight_unit, goal,
                       target_protein_g, target_carbs_g, target_calories, target_fat_g, updated_at
                FROM diet_profiles
                WHERE user_id = %s
                """,
                (user.id,),
            )
            r = cur.fetchone()
    if r is None:
        return None
    return {
        "user_id": str(r[0]),
        "input_mode": r[1],
        "weight_kg": float(r[2]) if r[2] is not None else None,
        "weight_unit": r[3],
        "goal": r[4],
        "target_protein_g": int(r[5]),
        "target_carbs_g": int(r[6]),
        "target_calories": int(r[7]) if r[7] is not None else None,
        "target_fat_g": int(r[8]) if r[8] is not None else None,
        "updated_at": r[9].isoformat() if r[9] else None,
    }


# ---------------------------------------------------------------------------
# FastAPI Request Models & Route Registration
# ---------------------------------------------------------------------------

class ScheduleItemInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dish_id: str = Field(min_length=1, max_length=32)
    quantity: int = Field(default=1, ge=1, le=20)


class ParseScheduleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1000)
    timezone: str = DEFAULT_TIMEZONE


class CreateScheduleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ScheduleItemInput]
    cadence: Literal["one_time", "daily", "weekly_custom"]
    days_of_week: list[int] = Field(default_factory=list)
    scheduled_time: str
    scheduled_date: str | None = None
    meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] | None = None
    timezone: str = DEFAULT_TIMEZONE
    require_pre_dispatch_confirmation: bool = True
    start_pending: bool = False

    @field_validator("days_of_week")
    @classmethod
    def _val_days(cls, v: list[int]) -> list[int]:
        for d in v:
            if d < 0 or d > 6:
                raise ValueError("days_of_week entries must be 0 (Mon) through 6 (Sun).")
        return sorted(set(v))


class UpdateScheduleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ScheduleItemInput] | None = None
    cadence: Literal["one_time", "daily", "weekly_custom"] | None = None
    days_of_week: list[int] | None = None
    scheduled_time: str | None = None
    scheduled_date: str | None = None
    timezone: str | None = None
    require_pre_dispatch_confirmation: bool | None = None


class DietCalculateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weight: float
    unit: Literal["kg", "lbs"] = "kg"
    goal: Literal["weight_loss", "maintenance", "muscle_gain"] = "maintenance"


class DietMatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_protein_g: int = Field(gt=0, le=500)
    target_carbs_g: int = Field(gt=0, le=1000)
    target_calories: int | None = Field(default=None, gt=0, le=10000)
    target_fat_g: int | None = Field(default=None, gt=0, le=400)
    plan_type: Literal["single_meal", "full_day"] = "full_day"
    save_profile: bool = True
    input_mode: Literal["macros", "body_weight"] = "macros"
    weight_kg: float | None = Field(default=None, ge=30, le=250)
    weight_unit: Literal["kg", "lbs"] = "kg"
    goal: Literal["weight_loss", "maintenance", "muscle_gain"] = "maintenance"


class SmartAssistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=2000)
    timezone: str = DEFAULT_TIMEZONE


def _is_history_first_trigger(message: str) -> bool:
    return bool(
        re.search(
            r"\b(i'?m\s+hungry|hungry|reorder|my\s+usual|order\s+again|"
            r"order\s+(some\s+|my\s+)?(breakfast|lunch|dinner|snacks?)|"
            r"want\s+(some\s+|my\s+)?(breakfast|lunch|dinner|snacks?))\b",
            message or "",
            re.I,
        )
    )


def register_smart_routes(get_current_user_dep: Any) -> APIRouter:
    router = APIRouter(prefix="/api/smart", tags=["smart"])

    @router.post("/schedule/parse")
    def api_parse_schedule(
        payload: ParseScheduleRequest,
        _current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return parse_schedule_prompt(payload.message, payload.timezone)

    @router.get("/schedules")
    def api_list_schedules(
        status_filter: str | None = Query(default=None, alias="status"),
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return {"schedules": get_schedules(current_user, status_filter=status_filter)}

    @router.post("/schedules", status_code=status.HTTP_201_CREATED)
    def api_create_schedule(
        payload: CreateScheduleRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return create_schedule(current_user, payload)

    @router.patch("/schedules/{schedule_id}")
    def api_update_schedule(
        schedule_id: str,
        payload: UpdateScheduleRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return update_schedule(current_user, schedule_id, payload)

    @router.post("/schedules/{schedule_id}/toggle-pause")
    def api_toggle_pause(
        schedule_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return toggle_pause_schedule(current_user, schedule_id)

    @router.post("/schedules/{schedule_id}/skip")
    def api_skip_schedule(
        schedule_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return skip_schedule_date(current_user, schedule_id)

    @router.post("/schedules/{schedule_id}/confirm")
    def api_confirm_schedule(
        schedule_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return confirm_schedule_dispatch(current_user, schedule_id)

    @router.delete("/schedules/{schedule_id}")
    def api_cancel_schedule(
        schedule_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return cancel_schedule(current_user, schedule_id)

    @router.get("/recommendations/history-first")
    def api_history_first(
        meal_slot: str | None = Query(default=None),
        timezone: str = Query(default=DEFAULT_TIMEZONE),
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return get_history_first_recommendations(
            current_user,
            target_meal_slot=meal_slot,
            tz_name=timezone,
        )

    @router.get("/contextual-suggestions")
    def api_contextual_suggestions(
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return get_contextual_suggestions(current_user)

    @router.post("/diet/calculate")
    def api_diet_calculate(
        payload: DietCalculateRequest,
        _current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        try:
            return calculate_macros_from_weight(payload.weight, payload.goal, payload.unit)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @router.get("/diet/profile")
    def api_get_diet_profile(
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        return {"profile": get_diet_profile(current_user)}

    @router.post("/diet/match")
    def api_diet_match(
        payload: DietMatchRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        try:
            plan = match_healthy_meals(
                current_user,
                payload.target_protein_g,
                payload.target_carbs_g,
                plan_type=payload.plan_type,
                target_calories=payload.target_calories,
                target_fat_g=payload.target_fat_g,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        if payload.save_profile:
            save_diet_profile(
                current_user,
                input_mode=payload.input_mode,
                weight_kg=payload.weight_kg,
                weight_unit=payload.weight_unit,
                goal=payload.goal,
                target_protein_g=payload.target_protein_g,
                target_carbs_g=payload.target_carbs_g,
                target_calories=payload.target_calories,
                target_fat_g=payload.target_fat_g,
            )
        return plan

    @router.post("/assist")
    def api_smart_assist(
        payload: SmartAssistRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        """Deterministic smart-feature router supporting single AND combined intents."""
        msg = payload.message.strip()
        want_diet = is_diet_plan_prompt(msg)
        want_sched = is_schedule_prompt(msg)
        want_hist = _is_history_first_trigger(msg)

        if not (want_diet or want_sched or want_hist):
            return {"handled": False, "kind": "none"}

        macro_calc: dict[str, Any] | None = None
        diet_plan: dict[str, Any] | None = None
        if want_diet:
            d_parsed = parse_diet_prompt(msg)
            if d_parsed["input_mode"] == "body_weight":
                try:
                    macro_calc = calculate_macros_from_weight(
                        d_parsed["weight"], d_parsed["goal"], d_parsed["unit"]
                    )
                except ValueError as exc:
                    if not want_sched and not want_hist:
                        return {"handled": True, "kind": "diet_error", "reply": str(exc)}
                else:
                    target_p = macro_calc["target_protein_g"]
                    target_c = macro_calc["target_carbs_g"]
                    diet_plan = match_healthy_meals(current_user, target_p, target_c, plan_type="full_day")
            else:
                target_p = d_parsed["target_protein_g"]
                target_c = d_parsed["target_carbs_g"]
                diet_plan = match_healthy_meals(current_user, target_p, target_c, plan_type="full_day")

        parsed_sched = parse_schedule_prompt(msg, payload.timezone) if want_sched else None
        target_slot = (
            parsed_sched["meal_slot"]
            if parsed_sched is not None
            else classify_meal_slot(text=msg, tz_name=payload.timezone)
        )
        history = (
            get_history_first_recommendations(
                current_user,
                target_meal_slot=target_slot,
                tz_name=payload.timezone,
            )
            if (want_sched or want_hist)
            else None
        )

        # Combined intent (e.g., "Reorder something high-protein I had before and schedule it for tomorrow at 8 PM")
        if want_sched and want_diet:
            cad_label = format_cadence_label(
                parsed_sched["cadence"],
                parsed_sched["suggested_time"],
                parsed_sched["target_date"],
                parsed_sched["days_of_week"],
            )
            if parsed_sched["is_past"]:
                reply = (
                    "That date/time is in the past. Please pick a future time — "
                    "meanwhile, here are your past orders and estimated high-protein meal options."
                )
            else:
                reply = (
                    f"I matched your past {target_slot} orders first, prepared an estimated high-protein meal plan "
                    f"(~est. values), and drafted a schedule for {cad_label}. "
                    "Pick a meal and confirm the schedule card before activating."
                )
            return {
                "handled": True,
                "kind": "combined_smart",
                "reply": reply,
                "parsed": parsed_sched,
                "history": history,
                "macro_calc": macro_calc,
                "plan": diet_plan,
            }

        if want_diet and want_hist:
            reply = (
                f"Here are your past {target_slot} orders first alongside an estimated (~est.) "
                "high-protein meal plan. Want me to schedule these meals daily or on specific days?"
            )
            return {
                "handled": True,
                "kind": "combined_smart",
                "reply": reply,
                "history": history,
                "macro_calc": macro_calc,
                "plan": diet_plan,
            }

        if want_diet and diet_plan is not None:
            tp = diet_plan["targets"]["protein_g"]
            tc = diet_plan["targets"]["carbs_g"]
            reply = (
                f"Here is a full-day meal plan targeting ~{tp}g protein and ~{tc}g carbs "
                "(~est. macros, filtered for your safety profile). "
                "Want me to schedule these meals daily or on specific days?"
            )
            return {
                "handled": True,
                "kind": "diet_plan",
                "reply": reply,
                "macro_calc": macro_calc,
                "plan": diet_plan,
            }

        if want_sched and parsed_sched is not None:
            if parsed_sched["is_past"]:
                reply = "That date/time is in the past. Please pick a future time to schedule."
            elif "delivery_time" in parsed_sched["missing_slots"]:
                reply = (
                    f"Sure! What time would you like your {parsed_sched['meal_slot']} delivered? "
                    "Meanwhile, here are your matching past orders for quick selection."
                )
            elif "items" in parsed_sched["missing_slots"]:
                reply = (
                    f"Got it ({format_cadence_label(parsed_sched['cadence'], parsed_sched['suggested_time'], parsed_sched['target_date'], parsed_sched['days_of_week'])}). "
                    "Pick a past order below or browse new options to confirm this schedule."
                )
            else:
                reply = (
                    f"I drafted a {parsed_sched['cadence'].replace('_', ' ')} schedule for "
                    f"{format_cadence_label(parsed_sched['cadence'], parsed_sched['suggested_time'], parsed_sched['target_date'], parsed_sched['days_of_week'])}. "
                    "Pick an item below and review the confirmation card before activating."
                )
            return {
                "handled": True,
                "kind": "schedule_draft",
                "reply": reply,
                "parsed": parsed_sched,
                "history": history,
            }

        if history is not None:
            if history["has_history"]:
                reply = (
                    f"Here are your top past {target_slot} orders first — tap Order Again, "
                    "Use for This Schedule, or browse new options."
                )
            else:
                reply = f"You don't have past orders yet, so here are popular safe picks for {target_slot}:"
            return {
                "handled": True,
                "kind": "history_first",
                "reply": reply,
                "history": history,
            }

        return {"handled": False, "kind": "none"}

    return router
