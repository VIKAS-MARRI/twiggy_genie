"""Phase 3A FastAPI router: restaurant search, menus, and cart management.

No orders, MCP, or UI code.
Security invariants:
- User ID always comes from the authenticated bearer token.
- Restaurant `description` is NEVER selected from Postgres or returned in any response.
- All diet, allergen, and open-restaurant checks go through guardrails.py.
- One restaurant per cart; carts.version bumps on every cart change; cart rows are never deleted.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auth import CITY_CENTRES, UserProfile
from db import get_connection
from guardrails import (
    AVG_DELIVERY_SPEED_KMH,
    calculate_eta_minutes,
    calculate_travel_minutes,
    check_dish_safety,
    check_user_can_verify_allergens,
    check_veg_filter,
    get_now,
    is_restaurant_open,
)

ALLOWED_VEG_FILTERS = frozenset({"veg", "jain", "egg", "eggetarian", "nonveg"})
MAX_ITEM_QUANTITY = 100


# --- Response / Request Models (no `description` field anywhere) ---


class MatchingDishSummary(BaseModel):
    id: str
    name: str
    veg_type: str
    jain_friendly: bool | None
    spice_level: int | None
    price: Decimal
    prep_minutes: int
    eta_minutes: int | None = None


class RestaurantSearchItem(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    lat: Decimal
    lng: Decimal
    rating: Decimal | None
    open_hours: str | None
    is_open: bool
    is_open_now: bool
    closed_reason: str | None = None
    price_band: int | None
    distance_km: float | None = None
    travel_minutes: int | None = None
    matching_dish_count: int
    min_matching_price: Decimal | None = None
    min_eta_minutes: int | None = None
    matching_dishes: list[MatchingDishSummary] = []


class SearchResponse(BaseModel):
    city: str
    total: int
    speed_kmh: float = AVG_DELIVERY_SPEED_KMH
    allergen_safety_status: str
    diet_safety_status: str
    warnings: list[str]
    restaurants: list[RestaurantSearchItem]


class RestaurantSummary(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    lat: Decimal
    lng: Decimal
    rating: Decimal | None
    open_hours: str | None
    is_open: bool
    is_open_now: bool
    closed_reason: str | None = None
    price_band: int | None
    distance_km: float | None = None
    travel_minutes: int | None = None


class DishResponse(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool | None
    spice_level: int | None
    allergens: list[str]
    allergen_status: str
    price: Decimal
    prep_minutes: int
    eta_minutes: int | None = None
    rating: Decimal | None
    is_available: bool


class MenuResponse(BaseModel):
    restaurant: RestaurantSummary
    speed_kmh: float = AVG_DELIVERY_SPEED_KMH
    allergen_safety_status: str
    diet_safety_status: str
    warnings: list[str]
    dishes: list[DishResponse]


def _validate_strict_quantity(v: Any, *, allow_zero: bool = False) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("quantity must be an integer")
    low = 0 if allow_zero else 1
    if v < low or v > MAX_ITEM_QUANTITY:
        raise ValueError(f"quantity must be between {low} and {MAX_ITEM_QUANTITY}")
    return v


class CartItemAddRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: str = Field(min_length=1, max_length=32)
    quantity: int = Field(default=1, ge=1, le=MAX_ITEM_QUANTITY)

    @field_validator("dish_id", mode="before")
    @classmethod
    def _clean_dish_id(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("dish_id must be a non-empty string")
        return v.strip()

    @field_validator("quantity", mode="before")
    @classmethod
    def _strict_qty(cls, v: Any) -> int:
        return _validate_strict_quantity(v, allow_zero=False)


class CartItemUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantity: int = Field(ge=1, le=MAX_ITEM_QUANTITY)

    @field_validator("quantity", mode="before")
    @classmethod
    def _strict_qty(cls, v: Any) -> int:
        return _validate_strict_quantity(v, allow_zero=False)


class CartItemResponse(BaseModel):
    dish_id: str
    dish_name: str
    veg_type: str
    jain_friendly: bool | None
    spice_level: int | None
    allergens: list[str]
    allergen_status: str
    unit_price: Decimal
    quantity: int
    line_total: Decimal
    prep_minutes: int


class CartResponse(BaseModel):
    cart_id: UUID | None
    restaurant_id: str | None
    restaurant_name: str | None
    version: int
    is_open_now: bool | None = None
    closed_reason: str | None = None
    items: list[CartItemResponse]
    subtotal: Decimal
    warnings: list[str]


# --- Helpers ---


def _user_coords(user: UserProfile) -> tuple[Decimal, Decimal] | None:
    if user.delivery_lat is not None and user.delivery_lng is not None:
        return user.delivery_lat, user.delivery_lng
    if user.city and user.city in CITY_CENTRES:
        lat, lng, _ = CITY_CENTRES[user.city]
        return lat, lng
    return None


def _parse_optional_decimal(raw: str | None, name: str) -> Decimal | None:
    if raw is None:
        return None
    try:
        dec = Decimal(raw)
    except InvalidOperation as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid decimal for {name}",
        ) from exc
    if not dec.is_finite():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{name} must be finite",
        )
    return dec


def _validate_veg_filter(veg: str | None) -> str | None:
    if veg is None:
        return None
    token = veg.strip().lower()
    if token not in ALLOWED_VEG_FILTERS:
        allowed = ", ".join(sorted(ALLOWED_VEG_FILTERS))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid veg filter; must be one of: {allowed}",
        )
    return token


def _tokenize_search_query(q: str) -> list[str]:
    """Break search terms into stemmed lowercase tokens for order-independent matching."""
    raw_tokens = re.findall(r"[a-z0-9]+", q.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if len(tok) >= 5 and tok.endswith("ies"):
            stem = tok[:-3] + "y"
        elif len(tok) >= 5 and tok.endswith("es") and tok[-3] in ("s", "x", "z", "h"):
            stem = tok[:-2]
        elif len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us")) and tok not in {"this", "his"}:
            stem = tok[:-1]
        else:
            stem = tok
        if stem and stem not in out:
            out.append(stem)
    return out


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _guardrail_error(http_status: int, code: str | None, message: str | None) -> HTTPException:
    return HTTPException(
        status_code=http_status,
        detail={"code": code or "guardrail_blocked", "message": message or "Request blocked"},
    )


def _build_cart_response(
    conn: psycopg.Connection,
    user: UserProfile,
    now: datetime,
) -> CartResponse:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.restaurant_id, c.version,
                   r.name, r.is_open, r.opens_at, r.closes_at
            FROM carts c
            LEFT JOIN restaurants r ON r.id = c.restaurant_id
            WHERE c.user_id = %s
            """,
            (user.id,),
        )
        cart_row = cur.fetchone()

        if cart_row is None:
            return CartResponse(
                cart_id=None,
                restaurant_id=None,
                restaurant_name=None,
                version=0,
                items=[],
                subtotal=Decimal("0.00"),
                warnings=[],
            )

        cart_id, rest_id, version, rest_name, r_is_open, r_opens, r_closes = cart_row
        warnings: list[str] = []
        is_open_now: bool | None = None
        closed_reason: str | None = None
        if rest_id is not None:
            open_res = is_restaurant_open(r_is_open, r_opens, r_closes, now=now)
            is_open_now = open_res.allowed
            if not open_res.allowed:
                closed_reason = open_res.message
                warnings.append(open_res.message or "Restaurant is currently closed.")

        cur.execute(
            """
            SELECT d.id, d.name, d.veg_type, d.jain_friendly, d.spice_level,
                   d.allergens, d.allergen_status, d.price, ci.quantity, d.prep_minutes
            FROM cart_items ci
            JOIN dishes d ON d.id = ci.dish_id
            WHERE ci.cart_id = %s
            ORDER BY ci.added_at ASC, d.id ASC
            """,
            (cart_id,),
        )
        item_rows = cur.fetchall()

    items: list[CartItemResponse] = []
    subtotal = Decimal("0.00")
    for (
        dish_id,
        dish_name,
        veg_type,
        jain_friendly,
        spice_level,
        allergens,
        allergen_status,
        price,
        qty,
        prep_minutes,
    ) in item_rows:
        unit_price = price.quantize(Decimal("0.01"))
        line_total = (unit_price * qty).quantize(Decimal("0.01"))
        subtotal += line_total
        safety = check_dish_safety(
            user.diet,
            user.allergens,
            veg_type,
            jain_friendly,
            list(allergens or []),
            allergen_status,
        )
        if not safety.allowed and safety.message:
            warnings.append(f"{dish_name} ({dish_id}): {safety.message}")
        items.append(
            CartItemResponse(
                dish_id=dish_id,
                dish_name=dish_name,
                veg_type=veg_type,
                jain_friendly=jain_friendly,
                spice_level=spice_level,
                allergens=list(allergens or []),
                allergen_status=allergen_status,
                unit_price=unit_price,
                quantity=qty,
                line_total=line_total,
                prep_minutes=prep_minutes,
            )
        )

    return CartResponse(
        cart_id=cart_id,
        restaurant_id=rest_id,
        restaurant_name=rest_name,
        version=version,
        is_open_now=is_open_now,
        closed_reason=closed_reason,
        items=items,
        subtotal=subtotal.quantize(Decimal("0.01")),
        warnings=warnings,
    )


def search_restaurants_for_user(
    current_user: UserProfile,
    *,
    now: datetime,
    q: str | None = None,
    cuisine: str | None = None,
    veg: str | None = None,
    max_price: str | None = None,
    min_rating: str | None = None,
    spice_min: int | None = None,
    spice_max: int | None = None,
    max_eta: int | None = None,
    include_closed: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> SearchResponse:
    """Shared restaurant & dish search enforcing city, open hours, diet, and allergens."""
    if not current_user.city:
        raise _guardrail_error(
            status.HTTP_400_BAD_REQUEST,
            "city_not_set",
            "Please set your city in your profile before searching restaurants.",
        )

    veg_filter = _validate_veg_filter(veg)
    if isinstance(spice_min, bool) or (spice_min is not None and (spice_min < 0 or spice_min > 5)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_min must be between 0 and 5",
        )
    if isinstance(spice_max, bool) or (spice_max is not None and (spice_max < 0 or spice_max > 5)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_max must be between 0 and 5",
        )
    if spice_min is not None and spice_max is not None and spice_min > spice_max:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_min cannot be greater than spice_max",
        )
    if isinstance(max_eta, bool) or (max_eta is not None and max_eta <= 0):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_eta must be greater than 0",
        )
    if isinstance(limit, bool) or limit < 1 or limit > 120:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="limit must be between 1 and 120",
        )
    if isinstance(offset, bool) or offset < 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="offset must be 0 or greater",
        )
    search_term = q.strip() if q and q.strip() else None

    max_price_dec = _parse_optional_decimal(max_price, "max_price")
    if max_price_dec is not None and max_price_dec <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_price must be greater than 0",
        )
    min_rating_dec = _parse_optional_decimal(min_rating, "min_rating")
    if min_rating_dec is not None and (min_rating_dec < 0 or min_rating_dec > 5):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="min_rating must be between 0 and 5",
        )

    warnings: list[str] = []
    allergen_check = check_user_can_verify_allergens(current_user.allergens)
    if not allergen_check.allowed:
        warnings.append(allergen_check.message or "Unsupported allergen.")
        return SearchResponse(
            city=current_user.city,
            total=0,
            allergen_safety_status="unverified",
            diet_safety_status="set" if current_user.diet != "unknown" else "unknown",
            warnings=warnings,
            restaurants=[],
        )

    if current_user.diet == "unknown":
        warnings.append(
            "Please set your diet preference (veg, jain, eggetarian, or nonveg) "
            "in your profile before adding items to your cart."
        )
        return SearchResponse(
            city=current_user.city,
            total=0,
            allergen_safety_status="verified",
            diet_safety_status="unknown",
            warnings=warnings,
            restaurants=[],
        )

    coords = _user_coords(current_user)

    sql_filters = ["city = %s"]
    params: list[Any] = [current_user.city]
    if cuisine:
        sql_filters.append("LOWER(cuisine) = LOWER(%s)")
        params.append(cuisine.strip())
    if min_rating_dec is not None:
        sql_filters.append("rating >= %s")
        params.append(min_rating_dec)
    where_clause = " AND ".join(sql_filters)

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Deliberately do NOT select `description` (untrusted prompt-injection data).
            cur.execute(
                f"""
                SELECT id, name, city, cuisine, lat, lng, rating,
                       open_hours, opens_at, closes_at, is_open, price_band
                FROM restaurants
                WHERE {where_clause}
                ORDER BY rating DESC NULLS LAST, id ASC
                """,
                tuple(params),
            )
            rest_rows = cur.fetchall()

            eligible_rests: list[tuple[Any, ...]] = []
            open_info_by_id: dict[str, tuple[bool, str | None]] = {}
            for row in rest_rows:
                open_res = is_restaurant_open(row[10], row[8], row[9], now=now)
                if not include_closed and not open_res.allowed:
                    continue
                open_info_by_id[row[0]] = (open_res.allowed, open_res.message)
                eligible_rests.append(row)

            if not eligible_rests:
                return SearchResponse(
                    city=current_user.city,
                    total=0,
                    allergen_safety_status="verified",
                    diet_safety_status="set",
                    warnings=warnings,
                    restaurants=[],
                )

            rest_ids = [r[0] for r in eligible_rests]
            dish_filters = ["restaurant_id = ANY(%s)", "is_available IS TRUE"]
            dish_params: list[Any] = [rest_ids]
            if max_price_dec is not None:
                dish_filters.append("price <= %s")
                dish_params.append(max_price_dec)
            if spice_min is not None:
                dish_filters.append("spice_level >= %s")
                dish_params.append(spice_min)
            if spice_max is not None:
                dish_filters.append("spice_level <= %s")
                dish_params.append(spice_max)
            if search_term is not None:
                tokens = _tokenize_search_query(search_term)
                for tok in tokens:
                    dish_filters.append(r"LOWER(name) LIKE LOWER(%s) ESCAPE '\'")
                    dish_params.append(f"%{_escape_like(tok)}%")
            dish_where = " AND ".join(dish_filters)

            cur.execute(
                f"""
                SELECT id, restaurant_id, name, veg_type, jain_friendly,
                       spice_level, allergens, allergen_status, price, prep_minutes
                FROM dishes
                WHERE {dish_where}
                ORDER BY price ASC, id ASC
                """,
                tuple(dish_params),
            )
            dish_rows = cur.fetchall()

    dishes_by_rest: dict[str, list[tuple[Any, ...]]] = {}
    for drow in dish_rows:
        dishes_by_rest.setdefault(drow[1], []).append(drow)

    results: list[RestaurantSearchItem] = []
    for (
        r_id,
        r_name,
        r_city,
        r_cuisine,
        r_lat,
        r_lng,
        r_rating,
        r_open_hours,
        _r_opens,
        _r_closes,
        r_is_open,
        r_price_band,
    ) in eligible_rests:
        dist_km: float | None = None
        travel_min: int | None = None
        if coords is not None:
            dist_km, travel_min = calculate_travel_minutes(
                r_lat, r_lng, coords[0], coords[1]
            )

        matching_dishes: list[MatchingDishSummary] = []
        min_price: Decimal | None = None
        min_eta: int | None = None

        for (
            d_id,
            _d_rest_id,
            d_name,
            d_veg_type,
            d_jain,
            d_spice,
            d_allergens,
            d_allergen_status,
            d_price,
            d_prep,
        ) in dishes_by_rest.get(r_id, []):
            if not check_veg_filter(veg_filter, d_veg_type, d_jain):
                continue
            safety = check_dish_safety(
                current_user.diet,
                current_user.allergens,
                d_veg_type,
                d_jain,
                list(d_allergens or []),
                d_allergen_status,
            )
            if not safety.allowed:
                continue

            eta = d_prep + travel_min if travel_min is not None else None
            if max_eta is not None and (eta is None or eta > max_eta):
                continue

            price_q = d_price.quantize(Decimal("0.01"))
            if min_price is None or price_q < min_price:
                min_price = price_q
            if eta is not None and (min_eta is None or eta < min_eta):
                min_eta = eta

            matching_dishes.append(
                MatchingDishSummary(
                    id=d_id,
                    name=d_name,
                    veg_type=d_veg_type,
                    jain_friendly=d_jain,
                    spice_level=d_spice,
                    price=price_q,
                    prep_minutes=d_prep,
                    eta_minutes=eta,
                )
            )

        if not matching_dishes:
            continue

        is_open_now, closed_reason = open_info_by_id[r_id]
        results.append(
            RestaurantSearchItem(
                id=r_id,
                name=r_name,
                city=r_city,
                cuisine=r_cuisine,
                lat=r_lat,
                lng=r_lng,
                rating=r_rating,
                open_hours=r_open_hours,
                is_open=r_is_open,
                is_open_now=is_open_now,
                closed_reason=closed_reason,
                price_band=r_price_band,
                distance_km=dist_km,
                travel_minutes=travel_min,
                matching_dish_count=len(matching_dishes),
                min_matching_price=min_price,
                min_eta_minutes=min_eta,
                matching_dishes=matching_dishes,
            )
        )

    results.sort(
        key=lambda item: (
            item.min_eta_minutes if item.min_eta_minutes is not None else 10**9,
            -(item.rating if item.rating is not None else Decimal("0")),
            item.id,
        )
    )
    total = len(results)
    page = results[offset : offset + limit]

    return SearchResponse(
        city=current_user.city,
        total=total,
        allergen_safety_status="verified",
        diet_safety_status="set",
        warnings=warnings,
        restaurants=page,
    )


def get_menu_for_user(
    current_user: UserProfile,
    restaurant_id: str,
    *,
    now: datetime,
    q: str | None = None,
    veg: str | None = None,
    max_price: str | None = None,
    spice_min: int | None = None,
    spice_max: int | None = None,
    max_eta: int | None = None,
) -> MenuResponse:
    """Shared restaurant menu lookup enforcing diet, allergens, and open-hours status."""
    veg_filter = _validate_veg_filter(veg)
    search_term = q.strip() if q and q.strip() else None
    max_price_dec = _parse_optional_decimal(max_price, "max_price")
    if max_price_dec is not None and max_price_dec <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_price must be greater than 0",
        )
    if spice_min is not None and (spice_min < 0 or spice_min > 5):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_min must be between 0 and 5",
        )
    if spice_max is not None and (spice_max < 0 or spice_max > 5):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_max must be between 0 and 5",
        )
    if spice_min is not None and spice_max is not None and spice_min > spice_max:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="spice_min cannot be greater than spice_max",
        )
    if max_eta is not None and max_eta <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_eta must be greater than 0",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Deliberately do NOT select `description` (untrusted prompt-injection data).
            cur.execute(
                """
                SELECT id, name, city, cuisine, lat, lng, rating,
                       open_hours, opens_at, closes_at, is_open, price_band
                FROM restaurants
                WHERE id = %s
                """,
                (restaurant_id.strip(),),
            )
            rrow = cur.fetchone()
            if rrow is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Restaurant not found",
                )

            (
                r_id,
                r_name,
                r_city,
                r_cuisine,
                r_lat,
                r_lng,
                r_rating,
                r_open_hours,
                r_opens,
                r_closes,
                r_is_open,
                r_price_band,
            ) = rrow
            open_res = is_restaurant_open(r_is_open, r_opens, r_closes, now=now)
            coords = _user_coords(current_user)
            dist_km: float | None = None
            travel_min: int | None = None
            if coords is not None:
                dist_km, travel_min = calculate_travel_minutes(
                    r_lat, r_lng, coords[0], coords[1]
                )

            summary = RestaurantSummary(
                id=r_id,
                name=r_name,
                city=r_city,
                cuisine=r_cuisine,
                lat=r_lat,
                lng=r_lng,
                rating=r_rating,
                open_hours=r_open_hours,
                is_open=r_is_open,
                is_open_now=open_res.allowed,
                closed_reason=None if open_res.allowed else open_res.message,
                price_band=r_price_band,
                distance_km=dist_km,
                travel_minutes=travel_min,
            )

            warnings: list[str] = []
            if not open_res.allowed and open_res.message:
                warnings.append(open_res.message)

            allergen_check = check_user_can_verify_allergens(current_user.allergens)
            if not allergen_check.allowed:
                warnings.append(allergen_check.message or "Unsupported allergen.")
                return MenuResponse(
                    restaurant=summary,
                    allergen_safety_status="unverified",
                    diet_safety_status=(
                        "set" if current_user.diet != "unknown" else "unknown"
                    ),
                    warnings=warnings,
                    dishes=[],
                )

            if current_user.diet == "unknown":
                warnings.append(
                    "Please set your diet preference (veg, jain, eggetarian, or nonveg) "
                    "in your profile before viewing safe dishes or adding to cart."
                )
                return MenuResponse(
                    restaurant=summary,
                    allergen_safety_status="verified",
                    diet_safety_status="unknown",
                    warnings=warnings,
                    dishes=[],
                )

            dish_filters = ["restaurant_id = %s", "is_available IS TRUE"]
            dish_params: list[Any] = [r_id]
            if max_price_dec is not None:
                dish_filters.append("price <= %s")
                dish_params.append(max_price_dec)
            if spice_min is not None:
                dish_filters.append("spice_level >= %s")
                dish_params.append(spice_min)
            if spice_max is not None:
                dish_filters.append("spice_level <= %s")
                dish_params.append(spice_max)
            if search_term is not None:
                tokens = _tokenize_search_query(search_term)
                for tok in tokens:
                    dish_filters.append(r"LOWER(name) LIKE LOWER(%s) ESCAPE '\'")
                    dish_params.append(f"%{_escape_like(tok)}%")
            dish_where = " AND ".join(dish_filters)

            cur.execute(
                f"""
                SELECT id, restaurant_id, name, veg_type, jain_friendly,
                       spice_level, allergens, allergen_status, price,
                       prep_minutes, rating, is_available
                FROM dishes
                WHERE {dish_where}
                ORDER BY price ASC, id ASC
                """,
                tuple(dish_params),
            )
            dish_rows = cur.fetchall()

    dishes: list[DishResponse] = []
    for (
        d_id,
        d_rest_id,
        d_name,
        d_veg_type,
        d_jain,
        d_spice,
        d_allergens,
        d_allergen_status,
        d_price,
        d_prep,
        d_rating,
        d_avail,
    ) in dish_rows:
        if not check_veg_filter(veg_filter, d_veg_type, d_jain):
            continue
        safety = check_dish_safety(
            current_user.diet,
            current_user.allergens,
            d_veg_type,
            d_jain,
            list(d_allergens or []),
            d_allergen_status,
        )
        if not safety.allowed:
            continue

        eta: int | None = None
        if coords is not None:
            _, _, eta = calculate_eta_minutes(
                d_prep, r_lat, r_lng, coords[0], coords[1]
            )
        if max_eta is not None and (eta is None or eta > max_eta):
            continue

        dishes.append(
            DishResponse(
                id=d_id,
                restaurant_id=d_rest_id,
                name=d_name,
                veg_type=d_veg_type,
                jain_friendly=d_jain,
                spice_level=d_spice,
                allergens=list(d_allergens or []),
                allergen_status=d_allergen_status,
                price=d_price.quantize(Decimal("0.01")),
                prep_minutes=d_prep,
                eta_minutes=eta,
                rating=d_rating,
                is_available=d_avail,
            )
        )

    return MenuResponse(
        restaurant=summary,
        allergen_safety_status="verified",
        diet_safety_status="set",
        warnings=warnings,
        dishes=dishes,
    )


def view_cart_for_user(current_user: UserProfile, *, now: datetime) -> CartResponse:
    with get_connection() as conn:
        return _build_cart_response(conn, current_user, now)


def add_or_set_cart_item_for_user(
    current_user: UserProfile,
    dish_id: str,
    quantity: int,
    *,
    now: datetime,
    set_exact: bool = False,
) -> CartResponse:
    """Add (delta) or set (exact) a dish quantity in the user's cart.

    When set_exact=True and quantity == 0, removes the dish (keeping the carts row).
    """
    target_dish_id = dish_id.strip()
    if not target_dish_id:
        raise _guardrail_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_dish_id",
            "dish_id must be a non-empty string.",
        )

    if isinstance(quantity, bool) or not isinstance(quantity, int):
        raise _guardrail_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_quantity",
            "Quantity must be an integer.",
        )
    if set_exact and quantity == 0:
        return remove_cart_item_for_user(current_user, target_dish_id, now=now)

    if quantity < 1 or quantity > MAX_ITEM_QUANTITY:
        raise _guardrail_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_quantity",
            f"Quantity must be between {'0 and ' if set_exact else '1 and '}{MAX_ITEM_QUANTITY}.",
        )

    allergen_check = check_user_can_verify_allergens(current_user.allergens)
    if not allergen_check.allowed:
        raise _guardrail_error(
            status.HTTP_400_BAD_REQUEST, allergen_check.code, allergen_check.message
        )
    if current_user.diet == "unknown":
        raise _guardrail_error(
            status.HTTP_400_BAD_REQUEST,
            "diet_not_set",
            "Please set your diet preference (veg, jain, eggetarian, or nonveg) "
            "in your profile before adding items to your cart.",
        )

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.id, d.restaurant_id, d.veg_type, d.jain_friendly,
                           d.allergens, d.allergen_status, d.is_available,
                           r.is_open, r.opens_at, r.closes_at
                    FROM dishes d
                    JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE d.id = %s
                    """,
                    (target_dish_id,),
                )
                dish_row = cur.fetchone()
                if dish_row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Dish not found",
                    )

                (
                    d_id,
                    d_rest_id,
                    d_veg_type,
                    d_jain,
                    d_allergens,
                    d_allergen_status,
                    d_avail,
                    r_is_open,
                    r_opens,
                    r_closes,
                ) = dish_row

                if d_avail is not True:
                    raise _guardrail_error(
                        status.HTTP_400_BAD_REQUEST,
                        "dish_unavailable",
                        "This dish is currently unavailable.",
                    )

                open_res = is_restaurant_open(r_is_open, r_opens, r_closes, now=now)
                if not open_res.allowed:
                    raise _guardrail_error(
                        status.HTTP_400_BAD_REQUEST, open_res.code, open_res.message
                    )

                safety = check_dish_safety(
                    current_user.diet,
                    current_user.allergens,
                    d_veg_type,
                    d_jain,
                    list(d_allergens or []),
                    d_allergen_status,
                )
                if not safety.allowed:
                    raise _guardrail_error(
                        status.HTTP_400_BAD_REQUEST, safety.code, safety.message
                    )

                cur.execute(
                    """
                    INSERT INTO carts (user_id, restaurant_id, version)
                    VALUES (%s, NULL, 1)
                    ON CONFLICT (user_id) DO NOTHING
                    """,
                    (current_user.id,),
                )
                cur.execute(
                    """
                    SELECT id, restaurant_id, version
                    FROM carts
                    WHERE user_id = %s
                    FOR UPDATE
                    """,
                    (current_user.id,),
                )
                cart_id, cart_rest_id, _cart_version = cur.fetchone()

                if cart_rest_id is not None and cart_rest_id != d_rest_id:
                    raise _guardrail_error(
                        status.HTTP_409_CONFLICT,
                        "different_restaurant",
                        "Your cart already contains items from another restaurant. "
                        "Remove those items before adding from a different restaurant.",
                    )

                if not set_exact:
                    cur.execute(
                        "SELECT quantity FROM cart_items WHERE cart_id = %s AND dish_id = %s",
                        (cart_id, d_id),
                    )
                    existing = cur.fetchone()
                    if existing and existing[0] + quantity > MAX_ITEM_QUANTITY:
                        raise _guardrail_error(
                            status.HTTP_400_BAD_REQUEST,
                            "quantity_limit_exceeded",
                            f"Maximum quantity per dish is {MAX_ITEM_QUANTITY}.",
                        )

                cur.execute(
                    """
                    UPDATE carts
                    SET restaurant_id = %s,
                        version = version + 1,
                        updated_at = now()
                    WHERE id = %s
                    """,
                    (d_rest_id, cart_id),
                )
                if set_exact:
                    cur.execute(
                        """
                        INSERT INTO cart_items (cart_id, restaurant_id, dish_id, quantity)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (cart_id, dish_id) DO UPDATE SET
                            quantity = EXCLUDED.quantity
                        """,
                        (cart_id, d_rest_id, d_id, quantity),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO cart_items (cart_id, restaurant_id, dish_id, quantity)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (cart_id, dish_id) DO UPDATE SET
                            quantity = cart_items.quantity + EXCLUDED.quantity
                        """,
                        (cart_id, d_rest_id, d_id, quantity),
                    )

            return _build_cart_response(conn, current_user, now)


def remove_cart_item_for_user(
    current_user: UserProfile,
    dish_id: str,
    *,
    now: datetime,
) -> CartResponse:
    """Remove a dish from the authenticated user's cart while keeping the carts row."""
    target_dish_id = dish_id.strip()
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM carts WHERE user_id = %s FOR UPDATE",
                    (current_user.id,),
                )
                cart_row = cur.fetchone()
                if cart_row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Cart item not found",
                    )
                cart_id = cart_row[0]

                cur.execute(
                    "DELETE FROM cart_items WHERE cart_id = %s AND dish_id = %s",
                    (cart_id, target_dish_id),
                )
                if cur.rowcount == 0:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Cart item not found",
                    )

                cur.execute(
                    "SELECT COUNT(*) FROM cart_items WHERE cart_id = %s",
                    (cart_id,),
                )
                remaining = cur.fetchone()[0]
                if remaining == 0:
                    cur.execute(
                        """
                        UPDATE carts
                        SET restaurant_id = NULL,
                            version = version + 1,
                            updated_at = now()
                        WHERE id = %s
                        """,
                        (cart_id,),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE carts
                        SET version = version + 1,
                            updated_at = now()
                        WHERE id = %s
                        """,
                        (cart_id,),
                    )

            return _build_cart_response(conn, current_user, now)


def register_routes(get_current_user_dep: Any) -> APIRouter:
    """Attach auth-protected commerce routes using the shared get_current_user dependency."""
    commerce_router = APIRouter(prefix="/api", tags=["commerce"])

    @commerce_router.get("/restaurants/search", response_model=SearchResponse)
    def search_restaurants(
        q: str | None = Query(default=None, max_length=100),
        cuisine: str | None = Query(default=None),
        veg: str | None = Query(default=None),
        max_price: str | None = Query(default=None),
        min_rating: str | None = Query(default=None),
        spice_min: int | None = Query(default=None, ge=0, le=5),
        spice_max: int | None = Query(default=None, ge=0, le=5),
        max_eta: int | None = Query(default=None, gt=0),
        include_closed: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=120),
        offset: int = Query(default=0, ge=0),
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> SearchResponse:
        return search_restaurants_for_user(
            current_user,
            now=now,
            q=q,
            cuisine=cuisine,
            veg=veg,
            max_price=max_price,
            min_rating=min_rating,
            spice_min=spice_min,
            spice_max=spice_max,
            max_eta=max_eta,
            include_closed=include_closed,
            limit=limit,
            offset=offset,
        )

    @commerce_router.get("/restaurants/{restaurant_id}/menu", response_model=MenuResponse)
    def get_menu(
        restaurant_id: str,
        q: str | None = Query(default=None, max_length=100),
        veg: str | None = Query(default=None),
        max_price: str | None = Query(default=None),
        spice_min: int | None = Query(default=None, ge=0, le=5),
        spice_max: int | None = Query(default=None, ge=0, le=5),
        max_eta: int | None = Query(default=None, gt=0),
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> MenuResponse:
        return get_menu_for_user(
            current_user,
            restaurant_id,
            now=now,
            q=q,
            veg=veg,
            max_price=max_price,
            spice_min=spice_min,
            spice_max=spice_max,
            max_eta=max_eta,
        )

    @commerce_router.get("/cart", response_model=CartResponse)
    def view_cart(
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> CartResponse:
        return view_cart_for_user(current_user, now=now)

    @commerce_router.post("/cart/items", response_model=CartResponse)
    def add_to_cart(
        payload: CartItemAddRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> CartResponse:
        return add_or_set_cart_item_for_user(
            current_user, payload.dish_id, payload.quantity, now=now, set_exact=False
        )

    @commerce_router.patch("/cart/items/{dish_id}", response_model=CartResponse)
    def update_cart_item(
        dish_id: str,
        payload: CartItemUpdateRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> CartResponse:
        target_dish_id = dish_id.strip()
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1 FROM cart_items ci
                    JOIN carts c ON c.id = ci.cart_id
                    WHERE c.user_id = %s AND ci.dish_id = %s
                    """,
                    (current_user.id, target_dish_id),
                )
                if cur.fetchone() is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Cart item not found",
                    )
        return add_or_set_cart_item_for_user(
            current_user, target_dish_id, payload.quantity, now=now, set_exact=True
        )

    @commerce_router.delete("/cart/items/{dish_id}", response_model=CartResponse)
    def remove_cart_item(
        dish_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> CartResponse:
        return remove_cart_item_for_user(current_user, dish_id, now=now)

    return commerce_router
