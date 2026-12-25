"""Single source of truth for Twiggy Genie safety & availability guardrails.

Enforces:
- Diet rules: veg, jain, eggetarian, nonveg, and fail-closed unknown diet.
- Allergen rules: exclude conflicting allergens; fail closed when dish allergen
  status is unknown OR when a user has an unsupported/untracked allergen (e.g.
  'fish'), calling NO dish safe.
- Open-restaurant rules: is_open=TRUE AND current IST time within open_hours,
  including overnight windows (e.g. 18:00-02:00). Clock is injectable.
- Delivery ETA: prep_minutes + travel_minutes using Haversine distance at a
  documented average urban speed of 20 km/h (3 min/km).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

from seed import CANONICAL_ALLERGENS, normalize_user_allergens

# Known real food allergens that are NOT tracked in dishes.allergens, so they
# fail closed and are allowed to persist on carts.extra_allergens.
UNTRACKED_ALLERGENS: frozenset[str] = frozenset({"fish", "sesame", "mustard"})
PERSISTABLE_ALLERGENS: frozenset[str] = CANONICAL_ALLERGENS | UNTRACKED_ALLERGENS

IST = ZoneInfo("Asia/Kolkata")

# Documented average urban delivery speed (20 km/h = 3 minutes per km).
AVG_DELIVERY_SPEED_KMH = 20.0
EARTH_RADIUS_KM = 6371.0

# Diet strictness ordering (higher = stricter). 'unknown' always fails closed.
_DIET_STRICTNESS: dict[str, int] = {
    "nonveg": 0,
    "eggetarian": 1,
    "veg": 2,
    "jain": 3,
}
_DIET_ALIASES: dict[str, str] = {
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
    "non veg": "nonveg",
    "eggetarian": "eggetarian",
    "egg": "eggetarian",
    "veg": "veg",
    "vegetarian": "veg",
    "jain": "jain",
}


def should_enforce_realtime_hours() -> bool:
    """Read ENFORCE_OPEN_HOURS env flag (default false).

    The dataset's restaurants.is_open flag is the authority. Time-of-day IST
    open_hours windows are enforced only when ENFORCE_OPEN_HOURS=true.
    restaurants.is_open=False ALWAYS blocks ordering regardless of this flag.
    """
    raw = os.getenv("ENFORCE_OPEN_HOURS", "false")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    code: str | None = None
    message: str | None = None


def get_now() -> datetime:
    """Default clock dependency (IST). Override in tests via FastAPI dependency_overrides."""
    return datetime.now(IST)


def to_ist(now: datetime | None) -> datetime:
    if now is None:
        return get_now()
    if now.tzinfo is None:
        return now.replace(tzinfo=IST)
    return now.astimezone(IST)


def merge_effective_allergens(
    profile_allergens: list[str] | tuple[str, ...] | set[str] | None,
    extra_allergens: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[str]:
    """Merge saved profile allergens with session/request exclusions.

    Normalizes known aliases via seed.normalize_user_allergens() and preserves
    unsupported allergens (e.g. 'fish', 'sesame') so guardrails fail closed.
    """
    combined: list[str] = []
    if profile_allergens:
        combined.extend(str(a) for a in profile_allergens if isinstance(a, str))
    if extra_allergens:
        combined.extend(str(a) for a in extra_allergens if isinstance(a, str))
    return normalize_user_allergens(combined)


def merge_effective_diet(
    profile_diet: str | None,
    requested_diet: str | None = None,
) -> str:
    """Tighten diet for a session/request without ever widening past profile_diet."""
    base = _DIET_ALIASES.get((profile_diet or "").strip().lower())
    if base is None:
        return "unknown"
    if not requested_diet or not isinstance(requested_diet, str):
        return base
    req = _DIET_ALIASES.get(requested_diet.strip().lower())
    if req is None:
        return base
    if _DIET_STRICTNESS[req] > _DIET_STRICTNESS[base]:
        return req
    return base


def tighten_max_decimal(
    existing: Decimal | None,
    requested: Decimal | None,
) -> Decimal | None:
    """Return the stricter (lower) max monetary limit; never loosen."""
    if existing is None:
        return requested
    if requested is None:
        return existing
    return min(existing, requested)


def tighten_max_int(
    existing: int | None,
    requested: int | None,
) -> int | None:
    """Return the stricter (lower) max integer limit (e.g. ETA minutes); never loosen."""
    if existing is None:
        return requested
    if requested is None:
        return existing
    return min(existing, requested)


def unsupported_user_allergens(user_allergens: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Return sorted allergens from the user profile that are not tracked in menu data."""
    normalized = normalize_user_allergens(list(user_allergens))
    return sorted(set(normalized) - CANONICAL_ALLERGENS)


def check_user_can_verify_allergens(
    user_allergens: list[str] | tuple[str, ...] | set[str],
) -> GuardrailResult:
    unsupported = unsupported_user_allergens(user_allergens)
    if unsupported:
        names = ", ".join(unsupported)
        return GuardrailResult(
            allowed=False,
            code="unsupported_allergen",
            message=(
                f"No dish can be verified safe because your allergen(s) [{names}] "
                "are not tracked in the menu dataset."
            ),
        )
    return GuardrailResult(allowed=True)


def check_diet(
    user_diet: str | None,
    dish_veg_type: str | None,
    dish_jain_friendly: bool | None,
) -> GuardrailResult:
    """Validate a dish against the user's diet preference (fail closed)."""
    if not user_diet or user_diet == "unknown":
        return GuardrailResult(
            allowed=False,
            code="diet_not_set",
            message=(
                "Please set your diet preference (veg, jain, eggetarian, or nonveg) "
                "in your profile before adding items to your cart."
            ),
        )

    if dish_veg_type not in ("veg", "egg", "nonveg"):
        return GuardrailResult(
            allowed=False,
            code="unknown_dish_diet",
            message="Dish dietary information is unknown and cannot be verified safe.",
        )

    if user_diet == "veg":
        if dish_veg_type != "veg":
            return GuardrailResult(
                allowed=False,
                code="diet_violation",
                message=f"Dish is '{dish_veg_type}', which violates your 'veg' diet.",
            )
        return GuardrailResult(allowed=True)

    if user_diet == "jain":
        if dish_veg_type != "veg" or dish_jain_friendly is not True:
            return GuardrailResult(
                allowed=False,
                code="diet_violation",
                message="Dish is not verified Jain-friendly, which violates your 'jain' diet.",
            )
        return GuardrailResult(allowed=True)

    if user_diet == "eggetarian":
        if dish_veg_type not in ("veg", "egg"):
            return GuardrailResult(
                allowed=False,
                code="diet_violation",
                message=f"Dish is '{dish_veg_type}', which violates your 'eggetarian' diet.",
            )
        return GuardrailResult(allowed=True)

    if user_diet == "nonveg":
        return GuardrailResult(allowed=True)

    return GuardrailResult(
        allowed=False,
        code="diet_not_set",
        message="Your diet preference is invalid. Please update it in your profile.",
    )


def check_allergens(
    user_allergens: list[str] | tuple[str, ...] | set[str],
    dish_allergens: list[str] | tuple[str, ...] | set[str] | None,
    dish_allergen_status: str | None,
) -> GuardrailResult:
    """Validate a dish against the user's allergens (fail closed)."""
    user_check = check_user_can_verify_allergens(user_allergens)
    if not user_check.allowed:
        return user_check

    if dish_allergen_status != "known" or dish_allergens is None:
        return GuardrailResult(
            allowed=False,
            code="unknown_dish_allergens",
            message="Dish allergen information is unknown and cannot be verified safe.",
        )

    norm_user = set(normalize_user_allergens(list(user_allergens)))
    norm_dish = set(dish_allergens)
    conflicts = sorted(norm_user & norm_dish)
    if conflicts:
        names = ", ".join(conflicts)
        return GuardrailResult(
            allowed=False,
            code="allergen_conflict",
            message=f"Dish contains allergen(s) you avoid: {names}.",
        )
    return GuardrailResult(allowed=True)


def check_dish_safety(
    user_diet: str | None,
    user_allergens: list[str] | tuple[str, ...] | set[str],
    dish_veg_type: str | None,
    dish_jain_friendly: bool | None,
    dish_allergens: list[str] | tuple[str, ...] | set[str] | None,
    dish_allergen_status: str | None,
) -> GuardrailResult:
    """Run both allergen and diet guardrails; return the first failing rule or allowed."""
    allergen_res = check_allergens(user_allergens, dish_allergens, dish_allergen_status)
    if not allergen_res.allowed:
        return allergen_res
    return check_diet(user_diet, dish_veg_type, dish_jain_friendly)


def check_veg_filter(
    veg_filter: str | None,
    dish_veg_type: str | None,
    dish_jain_friendly: bool | None,
) -> bool:
    """Optional narrowing filter for search/menu (never widens past user diet)."""
    if not veg_filter:
        return True
    token = veg_filter.strip().lower()
    if token == "veg":
        return dish_veg_type == "veg"
    if token == "jain":
        return dish_veg_type == "veg" and dish_jain_friendly is True
    if token == "egg":
        return dish_veg_type == "egg"
    if token == "eggetarian":
        return dish_veg_type in ("veg", "egg")
    if token == "nonveg":
        return dish_veg_type == "nonveg"
    return False


def is_restaurant_open(
    is_open: bool | None,
    opens_at: time | None,
    closes_at: time | None,
    now: datetime | None = None,
    *,
    enforce_hours: bool | None = None,
) -> GuardrailResult:
    """Return whether a restaurant is open right now in IST (handles overnight hours).

    is_open=False ALWAYS blocks ordering regardless of ENFORCE_OPEN_HOURS.
    """
    if is_open is not True:
        return GuardrailResult(
            allowed=False,
            code="restaurant_closed",
            message="Restaurant is currently closed.",
        )

    check_hours = should_enforce_realtime_hours() if enforce_hours is None else enforce_hours
    if not check_hours:
        return GuardrailResult(allowed=True)

    if opens_at is None or closes_at is None:
        return GuardrailResult(
            allowed=False,
            code="opening_hours_unknown",
            message="Restaurant opening hours are unknown; cannot accept orders.",
        )

    local_time = to_ist(now).time()
    if opens_at == closes_at:
        return GuardrailResult(allowed=True)

    if opens_at < closes_at:
        in_hours = opens_at <= local_time < closes_at
    else:
        # Overnight window (e.g. 18:00-02:00 crosses midnight).
        in_hours = local_time >= opens_at or local_time < closes_at

    if not in_hours:
        return GuardrailResult(
            allowed=False,
            code="outside_open_hours",
            message=(
                f"Restaurant is outside its open hours "
                f"({opens_at.strftime('%H:%M')}-{closes_at.strftime('%H:%M')} IST)."
            ),
        )
    return GuardrailResult(allowed=True)


def haversine_km(
    lat1: float | Decimal,
    lng1: float | Decimal,
    lat2: float | Decimal,
    lng2: float | Decimal,
) -> float:
    """Great-circle distance between two lat/lng points in kilometres."""
    r_lat1 = math.radians(float(lat1))
    r_lng1 = math.radians(float(lng1))
    r_lat2 = math.radians(float(lat2))
    r_lng2 = math.radians(float(lng2))
    dlat = r_lat2 - r_lat1
    dlng = r_lng2 - r_lng1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(dlng / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return EARTH_RADIUS_KM * c


def calculate_travel_minutes(
    rest_lat: float | Decimal,
    rest_lng: float | Decimal,
    user_lat: float | Decimal,
    user_lng: float | Decimal,
    speed_kmh: float = AVG_DELIVERY_SPEED_KMH,
) -> tuple[float, int]:
    """Return (distance_km rounded to 2dp, travel_minutes ceiling integer)."""
    dist = haversine_km(rest_lat, rest_lng, user_lat, user_lng)
    if dist == 0:
        return 0.0, 0
    minutes = max(1, math.ceil((dist / speed_kmh) * 60))
    return round(dist, 2), minutes


def calculate_eta_minutes(
    prep_minutes: int,
    rest_lat: float | Decimal,
    rest_lng: float | Decimal,
    user_lat: float | Decimal,
    user_lng: float | Decimal,
    speed_kmh: float = AVG_DELIVERY_SPEED_KMH,
) -> tuple[float, int, int]:
    """Return (distance_km, travel_minutes, total_eta_minutes)."""
    dist_km, travel_min = calculate_travel_minutes(
        rest_lat, rest_lng, user_lat, user_lng, speed_kmh=speed_kmh
    )
    return dist_km, travel_min, prep_minutes + travel_min
