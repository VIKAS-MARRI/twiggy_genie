"""Phase 3B FastAPI router: order preview, atomic place, track, cancel, and status simulator.

No MCP or UI code.
Security invariants:
- User ID comes strictly from the authenticated bearer token.
- Restaurant `description` is NEVER selected or returned.
- Confirmation ID expires in 10 minutes, is scoped to user, cart version, and exact total,
  and is consumed atomically under row-level locking (FOR UPDATE + UNIQUE constraint).
- Diet, allergen, and IST open-hours guardrails are re-checked at BOTH preview AND place.
- Orders > Rs 2,000 OR over user's default_budget require a second preview explicitly
  acknowledging the exact total before any confirmation ID is minted.
- Placing an order empties cart_items while preserving the carts row.
- Cancel is permitted ONLY while PLACED or ACCEPTED.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

import anyio
import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, status
from psycopg import errors as pg_errors
from pydantic import BaseModel, ConfigDict, field_validator
from sse_starlette.sse import EventSourceResponse

from auth import CITY_CENTRES, UserProfile, validate_budget
from commerce import _validate_max_eta, _validate_max_total, persist_cart_constraints
from db import get_connection
from guardrails import (
    calculate_travel_minutes,
    check_dish_safety,
    check_user_can_verify_allergens,
    get_now,
    is_restaurant_open,
    merge_effective_allergens,
    tighten_max_decimal,
    tighten_max_int,
    to_ist,
)

TERMINAL_ORDER_STATUSES = frozenset({"DELIVERED", "CANCELLED"})

HIGH_VALUE_THRESHOLD = Decimal("2000.00")
DEFAULT_DELIVERY_FEE = Decimal("0.00")
CONFIRMATION_TTL_MINUTES = 10
CANCELLABLE_STATUSES = frozenset({"PLACED", "ACCEPTED"})

# Timestamp-driven order lifecycle (cumulative elapsed seconds at speedup=1.0).
ORDER_STATUS_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("DELIVERED", 1800.0),         # >= 30 min
    ("OUT_FOR_DELIVERY", 900.0),   # 15 - 30 min
    ("PREPARING", 300.0),          # 5 - 15 min
    ("ACCEPTED", 120.0),           # 2 - 5 min
    ("PLACED", 0.0),               # 0 - 2 min
)


def get_order_speedup() -> float:
    """Configurable lifecycle simulator multiplier (env ORDER_SPEEDUP, default 1.0)."""
    raw = os.getenv("ORDER_SPEEDUP")
    if not raw:
        return 1.0
    value = float(raw)
    if value <= 0:
        raise ValueError("ORDER_SPEEDUP must be greater than 0")
    return value


def compute_order_status(
    created_at: datetime,
    current_status: str,
    now: datetime | None = None,
    speedup: float = 1.0,
) -> tuple[str, float]:
    """Compute (status, elapsed_seconds) from timestamps and configurable speed-up."""
    if current_status == "CANCELLED":
        elapsed = max(0.0, (to_ist(now) - to_ist(created_at)).total_seconds())
        return "CANCELLED", elapsed

    elapsed_real = max(0.0, (to_ist(now) - to_ist(created_at)).total_seconds())
    effective = elapsed_real * speedup
    for status_name, threshold in ORDER_STATUS_THRESHOLDS:
        if effective >= threshold:
            return status_name, round(elapsed_real, 2)
    return "PLACED", round(elapsed_real, 2)


# --- Models (zero `description` fields anywhere) ---


def _validate_extra_allergens(v: Any) -> list[str] | None:
    if v is None:
        return None
    if not isinstance(v, list):
        raise ValueError("exclude_allergens must be a list of strings")
    cleaned: list[str] = []
    for item in v:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each item in exclude_allergens must be a non-empty string")
        if len(item.strip()) > 64:
            raise ValueError("Each allergen must be 64 characters or fewer")
        cleaned.append(item.strip())
    return cleaned


class OrderPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acknowledge_total: Any = None
    exclude_allergens: list[str] | None = None
    max_total: Any = None
    max_eta: int | None = None

    @field_validator("acknowledge_total", mode="before")
    @classmethod
    def _ack_total(cls, v: Any) -> Decimal | None:
        if v is None:
            return None
        return validate_budget(v)

    @field_validator("exclude_allergens", mode="before")
    @classmethod
    def _clean_allergens(cls, v: Any) -> list[str] | None:
        return _validate_extra_allergens(v)

    @field_validator("max_total", mode="before")
    @classmethod
    def _clean_max_total(cls, v: Any) -> Decimal | None:
        return _validate_max_total(v)

    @field_validator("max_eta", mode="before")
    @classmethod
    def _clean_max_eta(cls, v: Any) -> int | None:
        return _validate_max_eta(v)


class OrderPlaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str
    exclude_allergens: list[str] | None = None
    max_total: Any = None
    max_eta: int | None = None

    @field_validator("confirmation_id", mode="before")
    @classmethod
    def _cid(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("confirmation_id must be a non-empty string")
        return v.strip()

    @field_validator("exclude_allergens", mode="before")
    @classmethod
    def _clean_allergens(cls, v: Any) -> list[str] | None:
        return _validate_extra_allergens(v)

    @field_validator("max_total", mode="before")
    @classmethod
    def _clean_max_total(cls, v: Any) -> Decimal | None:
        return _validate_max_total(v)

    @field_validator("max_eta", mode="before")
    @classmethod
    def _clean_max_eta(cls, v: Any) -> int | None:
        return _validate_max_eta(v)


class OrderItemSummary(BaseModel):
    dish_id: str
    dish_name: str
    unit_price: Decimal
    quantity: int
    line_total: Decimal


class OrderPreviewResponse(BaseModel):
    confirmation_id: UUID | None
    expires_at: datetime | None
    cart_id: UUID
    cart_version: int
    restaurant_id: str
    restaurant_name: str
    items: list[OrderItemSummary]
    subtotal: Decimal
    delivery_fee: Decimal
    total_amount: Decimal
    eta_minutes: int | None
    delivery_address: str
    requires_acknowledgement: bool
    acknowledged: bool
    warnings: list[str]


class OrderResponse(BaseModel):
    id: UUID
    restaurant_id: str
    restaurant_name: str
    confirmation_id: UUID
    status: str
    subtotal: Decimal
    delivery_fee: Decimal
    total_amount: Decimal
    delivery_address: str | None
    eta_minutes: int | None
    items: list[OrderItemSummary]
    created_at: datetime
    updated_at: datetime
    cancelled_at: datetime | None
    elapsed_seconds: float
    speedup: float
    can_cancel: bool


# --- Helpers ---


def _error(http_status: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=http_status,
        detail={"code": code, "message": message},
    )


def _user_coords(user: UserProfile) -> tuple[Decimal, Decimal] | None:
    if user.delivery_lat is not None and user.delivery_lng is not None:
        return user.delivery_lat, user.delivery_lng
    if user.city and user.city in CITY_CENTRES:
        lat, lng, _ = CITY_CENTRES[user.city]
        return lat, lng
    return None


def _parse_confirmation_uuid(raw: str) -> UUID:
    try:
        return UUID(raw)
    except ValueError:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_confirmation_id",
            "Invalid confirmation ID.",
        ) from None


def _parse_order_uuid(raw: str) -> UUID:
    try:
        return UUID(raw)
    except ValueError:
        raise _error(
            status.HTTP_404_NOT_FOUND,
            "order_not_found",
            "Order not found.",
        ) from None


def _validate_and_price_cart_items(
    conn: psycopg.Connection,
    cart_id: UUID,
    user: UserProfile,
    now: datetime,
    *,
    exclude_allergens: list[str] | None = None,
) -> tuple[list[OrderItemSummary], Decimal, Decimal, Decimal, int | None, str]:
    """Load cart items, enforce diet/allergen/open guardrails, return exact totals & ETA."""
    effective_allergens = merge_effective_allergens(user.allergens, exclude_allergens)
    allergen_check = check_user_can_verify_allergens(effective_allergens)
    if not allergen_check.allowed:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            allergen_check.code or "unsupported_allergen",
            allergen_check.message or "Cannot verify allergens.",
        )
    if user.diet == "unknown":
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "diet_not_set",
            "Please set your diet preference before previewing or placing an order.",
        )

    with conn.cursor() as cur:
        # Deliberately omit restaurants.description.
        cur.execute(
            """
            SELECT ci.dish_id, d.name, d.veg_type, d.jain_friendly,
                   d.allergens, d.allergen_status, d.price, ci.quantity,
                   d.prep_minutes, d.is_available,
                   r.name, r.lat, r.lng, r.is_open, r.opens_at, r.closes_at
            FROM cart_items ci
            JOIN dishes d ON d.id = ci.dish_id
            JOIN restaurants r ON r.id = d.restaurant_id
            WHERE ci.cart_id = %s
            ORDER BY ci.added_at ASC, ci.dish_id ASC
            """,
            (cart_id,),
        )
        rows = cur.fetchall()

    if not rows:
        raise _error(status.HTTP_400_BAD_REQUEST, "empty_cart", "Your cart is empty.")

    rest_name = rows[0][10]
    r_lat, r_lng = rows[0][11], rows[0][12]
    r_is_open, r_opens, r_closes = rows[0][13], rows[0][14], rows[0][15]

    open_res = is_restaurant_open(r_is_open, r_opens, r_closes, now=now)
    if not open_res.allowed:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            open_res.code or "restaurant_closed",
            open_res.message or "Restaurant is currently closed.",
        )

    items: list[OrderItemSummary] = []
    subtotal = Decimal("0.00")
    max_prep = 0

    for (
        dish_id,
        dish_name,
        veg_type,
        jain_friendly,
        allergens,
        allergen_status,
        price,
        qty,
        prep_minutes,
        is_available,
        *_rest_cols,
    ) in rows:
        if is_available is not True:
            raise _error(
                status.HTTP_400_BAD_REQUEST,
                "dish_unavailable",
                f"Dish '{dish_name}' ({dish_id}) is currently unavailable.",
            )
        safety = check_dish_safety(
            user.diet,
            effective_allergens,
            veg_type,
            jain_friendly,
            list(allergens or []),
            allergen_status,
        )
        if not safety.allowed:
            raise _error(
                status.HTTP_400_BAD_REQUEST,
                safety.code or "guardrail_blocked",
                f"{dish_name} ({dish_id}): {safety.message}",
            )

        unit_price = price.quantize(Decimal("0.01"))
        line_total = (unit_price * qty).quantize(Decimal("0.01"))
        subtotal += line_total
        if prep_minutes > max_prep:
            max_prep = prep_minutes
        items.append(
            OrderItemSummary(
                dish_id=dish_id,
                dish_name=dish_name,
                unit_price=unit_price,
                quantity=qty,
                line_total=line_total,
            )
        )

    subtotal = subtotal.quantize(Decimal("0.01"))
    delivery_fee = DEFAULT_DELIVERY_FEE
    total_amount = (subtotal + delivery_fee).quantize(Decimal("0.01"))

    coords = _user_coords(user)
    eta_minutes: int | None = None
    if coords is not None:
        _, travel_minutes = calculate_travel_minutes(r_lat, r_lng, coords[0], coords[1])
        eta_minutes = max_prep + travel_minutes

    return items, subtotal, delivery_fee, total_amount, eta_minutes, rest_name


def _fetch_order_response(
    conn: psycopg.Connection,
    order_id: UUID,
    user_id: UUID,
    now: datetime,
    speedup: float,
) -> OrderResponse:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT o.id, o.restaurant_id, r.name, o.confirmation_id, o.status,
                   o.subtotal, o.delivery_fee, o.total_amount, o.delivery_address,
                   o.eta_minutes, o.created_at, o.updated_at, o.cancelled_at
            FROM orders o
            JOIN restaurants r ON r.id = o.restaurant_id
            WHERE o.id = %s AND o.user_id = %s
            """,
            (order_id, user_id),
        )
        row = cur.fetchone()
        if row is None:
            raise _error(status.HTTP_404_NOT_FOUND, "order_not_found", "Order not found.")

        (
            oid,
            rest_id,
            rest_name,
            conf_id,
            db_status,
            subtotal,
            delivery_fee,
            total_amount,
            delivery_address,
            eta_minutes,
            created_at,
            updated_at,
            cancelled_at,
        ) = row

        sim_status, elapsed_seconds = compute_order_status(
            created_at, db_status, now=now, speedup=speedup
        )
        if sim_status != db_status and db_status != "CANCELLED":
            cur.execute(
                "UPDATE orders SET status = %s, updated_at = %s WHERE id = %s",
                (sim_status, now, oid),
            )
            updated_at = now

        cur.execute(
            """
            SELECT dish_id, dish_name, unit_price, quantity, line_total
            FROM order_items
            WHERE order_id = %s
            ORDER BY id ASC
            """,
            (oid,),
        )
        item_rows = cur.fetchall()

    items = [
        OrderItemSummary(
            dish_id=r[0],
            dish_name=r[1],
            unit_price=r[2].quantize(Decimal("0.01")),
            quantity=r[3],
            line_total=r[4].quantize(Decimal("0.01")),
        )
        for r in item_rows
    ]
    return OrderResponse(
        id=oid,
        restaurant_id=rest_id,
        restaurant_name=rest_name,
        confirmation_id=conf_id,
        status=sim_status,
        subtotal=subtotal.quantize(Decimal("0.01")),
        delivery_fee=delivery_fee.quantize(Decimal("0.01")),
        total_amount=total_amount.quantize(Decimal("0.01")),
        delivery_address=delivery_address,
        eta_minutes=eta_minutes,
        items=items,
        created_at=created_at,
        updated_at=updated_at,
        cancelled_at=cancelled_at,
        elapsed_seconds=elapsed_seconds,
        speedup=speedup,
        can_cancel=sim_status in CANCELLABLE_STATUSES,
    )


def _acknowledgement_warnings(
    total_amount: Decimal,
    default_budget: Decimal | None,
) -> tuple[bool, bool, list[str]]:
    over_high_value = total_amount > HIGH_VALUE_THRESHOLD
    over_budget = default_budget is not None and total_amount > default_budget
    warnings: list[str] = []
    if over_high_value:
        warnings.append(
            f"Order total Rs {total_amount} exceeds Rs {HIGH_VALUE_THRESHOLD}. "
            "The user's explicit approval of the exact total is required before calling "
            f"preview_order with acknowledge_total='{total_amount}'."
        )
    if over_budget and default_budget is not None:
        warnings.append(
            f"Order total Rs {total_amount} exceeds your default budget of Rs {default_budget}. "
            "The user's explicit approval of the exact total is required before calling "
            f"preview_order with acknowledge_total='{total_amount}'."
        )
    return over_high_value, over_budget, warnings


def _enforce_order_limits(
    total_amount: Decimal,
    eta_minutes: int | None,
    max_total: Decimal | None,
    max_eta: int | None,
) -> None:
    if max_total is not None and total_amount > max_total:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "max_total_exceeded",
            f"Order total Rs {total_amount} exceeds your max_total limit of Rs {max_total}.",
        )
    if max_eta is not None and (eta_minutes is None or eta_minutes > max_eta):
        if eta_minutes is None:
            raise _error(
                status.HTTP_400_BAD_REQUEST,
                "max_eta_exceeded",
                f"Estimated delivery time cannot be verified against your max_eta limit of {max_eta} min.",
            )
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "max_eta_exceeded",
            f"Estimated delivery time ({eta_minutes} min) exceeds your max_eta limit of {max_eta} min.",
        )


def _validate_constraints_inputs(
    exclude_allergens: list[str] | None,
    max_total: Any,
    max_eta: int | None,
) -> tuple[list[str] | None, Decimal | None, int | None]:
    clean_excl: list[str] | None = None
    if exclude_allergens is not None:
        try:
            clean_excl = _validate_extra_allergens(exclude_allergens)
        except ValueError as exc:
            raise _error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "invalid_exclude_allergens",
                str(exc),
            ) from None
    try:
        clean_total = _validate_max_total(max_total)
    except ValueError as exc:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_max_total",
            str(exc),
        ) from None
    try:
        clean_eta = _validate_max_eta(max_eta)
    except ValueError as exc:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "invalid_max_eta",
            str(exc),
        ) from None
    return clean_excl, clean_total, clean_eta


def preview_order_for_user(
    current_user: UserProfile,
    *,
    now: datetime,
    acknowledge_total: Any = None,
    exclude_allergens: list[str] | None = None,
    max_total: Any = None,
    max_eta: int | None = None,
) -> OrderPreviewResponse:
    """Shared order preview logic enforcing guardrails, limits, and exact-total acknowledgement."""
    exclude_allergens, max_total_dec, max_eta_val = _validate_constraints_inputs(
        exclude_allergens, max_total, max_eta
    )
    ack_total: Decimal | None = None
    if acknowledge_total is not None:
        try:
            ack_total = validate_budget(acknowledge_total)
        except ValueError as exc:
            raise _error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "invalid_acknowledge_total",
                str(exc),
            ) from None

    # Persist any tightened constraints in their own transaction so they stick
    # even if preview validation blocks the order.
    cart_extra, eff_max_total, eff_max_eta = persist_cart_constraints(
        current_user.id,
        exclude_allergens=exclude_allergens,
        max_total=max_total_dec,
        max_eta=max_eta_val,
    )

    if not current_user.delivery_address or not current_user.delivery_address.strip():
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "address_not_set",
            "Please set your delivery address in your profile before previewing an order.",
        )
    delivery_address = current_user.delivery_address.strip()

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, restaurant_id, version, extra_allergens, max_total, max_eta
                    FROM carts
                    WHERE user_id = %s
                    FOR UPDATE
                    """,
                    (current_user.id,),
                )
                cart_row = cur.fetchone()
            if cart_row is None or cart_row[1] is None:
                raise _error(
                    status.HTTP_400_BAD_REQUEST,
                    "empty_cart",
                    "Your cart is empty.",
                )
            cart_id, rest_id, cart_version, db_extra, db_max_total, db_max_eta = cart_row
            merged_excl = merge_effective_allergens(
                list(db_extra or []),
                merge_effective_allergens(cart_extra, exclude_allergens),
            )
            eff_max_total = tighten_max_decimal(db_max_total, eff_max_total)
            eff_max_eta = tighten_max_int(db_max_eta, eff_max_eta)

            (
                items,
                subtotal,
                delivery_fee,
                total_amount,
                eta_minutes,
                rest_name,
            ) = _validate_and_price_cart_items(
                conn,
                cart_id,
                current_user,
                now,
                exclude_allergens=merged_excl,
            )

            _enforce_order_limits(total_amount, eta_minutes, eff_max_total, eff_max_eta)

            over_high_value, over_budget, warnings = _acknowledgement_warnings(
                total_amount, current_user.default_budget
            )
            requires_ack = over_high_value or over_budget

            if requires_ack and ack_total != total_amount:
                if ack_total is not None:
                    warnings.append(
                        f"Acknowledged total ₹{ack_total} does not match the exact order total ₹{total_amount}."
                    )
                return OrderPreviewResponse(
                    confirmation_id=None,
                    expires_at=None,
                    cart_id=cart_id,
                    cart_version=cart_version,
                    restaurant_id=rest_id,
                    restaurant_name=rest_name,
                    items=items,
                    subtotal=subtotal,
                    delivery_fee=delivery_fee,
                    total_amount=total_amount,
                    eta_minutes=eta_minutes,
                    delivery_address=delivery_address,
                    requires_acknowledgement=True,
                    acknowledged=False,
                    warnings=warnings,
                )

            now_ist = to_ist(now)
            expires_at = now_ist + timedelta(minutes=CONFIRMATION_TTL_MINUTES)
            snapshot = [
                {
                    "dish_id": item.dish_id,
                    "dish_name": item.dish_name,
                    "unit_price": str(item.unit_price),
                    "quantity": item.quantity,
                    "line_total": str(item.line_total),
                }
                for item in items
            ]
            acknowledged = requires_ack and ack_total == total_amount

            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO confirmations (
                        user_id, cart_id, cart_version, restaurant_id,
                        items_snapshot, subtotal, delivery_fee, total_amount,
                        requires_high_value_ack, high_value_confirmed,
                        delivery_address, eta_minutes, expires_at, created_at
                    ) VALUES (
                        %s, %s, %s, %s,
                        %s::jsonb, %s, %s, %s,
                        %s, %s,
                        %s, %s, %s, %s
                    )
                    RETURNING id
                    """,
                    (
                        current_user.id,
                        cart_id,
                        cart_version,
                        rest_id,
                        json.dumps(snapshot),
                        subtotal,
                        delivery_fee,
                        total_amount,
                        over_high_value,
                        acknowledged,
                        delivery_address,
                        eta_minutes,
                        expires_at,
                        now_ist,
                    ),
                )
                confirmation_id = cur.fetchone()[0]

            return OrderPreviewResponse(
                confirmation_id=confirmation_id,
                expires_at=expires_at,
                cart_id=cart_id,
                cart_version=cart_version,
                restaurant_id=rest_id,
                restaurant_name=rest_name,
                items=items,
                subtotal=subtotal,
                delivery_fee=delivery_fee,
                total_amount=total_amount,
                eta_minutes=eta_minutes,
                delivery_address=delivery_address,
                requires_acknowledgement=requires_ack,
                acknowledged=acknowledged,
                warnings=warnings,
            )


def place_order_for_user(
    current_user: UserProfile,
    confirmation_id: str,
    *,
    now: datetime,
    speedup: float,
    exclude_allergens: list[str] | None = None,
    max_total: Any = None,
    max_eta: int | None = None,
) -> OrderResponse:
    """Shared atomic order placement requiring a valid, unexpired, single-use confirmation."""
    exclude_allergens, max_total_dec, max_eta_val = _validate_constraints_inputs(
        exclude_allergens, max_total, max_eta
    )
    if not isinstance(confirmation_id, str) or not confirmation_id.strip():
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_confirmation_id",
            "Confirmation ID is required.",
        )
    conf_uuid = _parse_confirmation_uuid(confirmation_id.strip())
    now_ist = to_ist(now)

    # Persist tightened constraints immediately so they stick even if place fails.
    cart_extra, eff_max_total, eff_max_eta = persist_cart_constraints(
        current_user.id,
        exclude_allergens=exclude_allergens,
        max_total=max_total_dec,
        max_eta=max_eta_val,
    )

    try:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, cart_id, cart_version, restaurant_id,
                               subtotal, delivery_fee, total_amount,
                               requires_high_value_ack, high_value_confirmed,
                               delivery_address, eta_minutes, expires_at, used_at
                        FROM confirmations
                        WHERE id = %s AND user_id = %s
                        FOR UPDATE
                        """,
                        (conf_uuid, current_user.id),
                    )
                    conf = cur.fetchone()

                if conf is None:
                    raise _error(
                        status.HTTP_404_NOT_FOUND,
                        "confirmation_not_found",
                        "Confirmation ID not found.",
                    )

                (
                    c_id,
                    c_cart_id,
                    c_cart_version,
                    c_rest_id,
                    _c_subtotal,
                    _c_fee,
                    c_total,
                    c_req_hv_ack,
                    c_hv_confirmed,
                    c_delivery_address,
                    c_eta,
                    c_expires_at,
                    c_used_at,
                ) = conf

                if c_used_at is not None:
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "confirmation_already_used",
                        "This confirmation ID has already been used.",
                    )
                if to_ist(c_expires_at) <= now_ist:
                    raise _error(
                        status.HTTP_400_BAD_REQUEST,
                        "confirmation_expired",
                        "This confirmation ID has expired. Please preview the order again.",
                    )
                if c_req_hv_ack and not c_hv_confirmed:
                    raise _error(
                        status.HTTP_400_BAD_REQUEST,
                        "acknowledgement_required",
                        "Explicit acknowledgement of the total is required.",
                    )

                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, restaurant_id, version, extra_allergens, max_total, max_eta
                        FROM carts
                        WHERE user_id = %s
                        FOR UPDATE
                        """,
                        (current_user.id,),
                    )
                    cart_row = cur.fetchone()

                if cart_row is None or cart_row[0] != c_cart_id:
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "cart_changed",
                        "Your cart no longer matches this preview. Please preview again.",
                    )
                cart_id, cart_rest_id, cart_version, db_extra, db_max_total, db_max_eta = cart_row
                if cart_version != c_cart_version or cart_rest_id != c_rest_id:
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "cart_changed",
                        "Your cart changed after preview. Please preview the order again.",
                    )

                merged_excl = merge_effective_allergens(
                    list(db_extra or []),
                    merge_effective_allergens(cart_extra, exclude_allergens),
                )
                eff_max_total = tighten_max_decimal(db_max_total, eff_max_total)
                eff_max_eta = tighten_max_int(db_max_eta, eff_max_eta)

                (
                    items,
                    subtotal,
                    delivery_fee,
                    total_amount,
                    live_eta,
                    _rest_name,
                ) = _validate_and_price_cart_items(
                    conn,
                    cart_id,
                    current_user,
                    now_ist,
                    exclude_allergens=merged_excl,
                )

                _enforce_order_limits(total_amount, live_eta, eff_max_total, eff_max_eta)

                if total_amount != c_total.quantize(Decimal("0.01")):
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "total_mismatch",
                        "The order total changed since preview. Please preview the order again.",
                    )

                over_hv, over_budget, _ = _acknowledgement_warnings(
                    total_amount, current_user.default_budget
                )
                if (over_hv or over_budget) and not c_hv_confirmed:
                    raise _error(
                        status.HTTP_400_BAD_REQUEST,
                        "acknowledgement_required",
                        "Explicit acknowledgement of the exact total is required. Please preview again.",
                    )

                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE confirmations
                        SET used_at = %s
                        WHERE id = %s AND user_id = %s AND used_at IS NULL
                        """,
                        (now_ist, c_id, current_user.id),
                    )
                    if cur.rowcount != 1:
                        raise _error(
                            status.HTTP_409_CONFLICT,
                            "confirmation_already_used",
                            "This confirmation ID has already been used.",
                        )

                    cur.execute(
                        """
                        INSERT INTO orders (
                            user_id, restaurant_id, confirmation_id, status,
                            subtotal, delivery_fee, total_amount,
                            delivery_address, eta_minutes, created_at, updated_at
                        ) VALUES (
                            %s, %s, %s, 'PLACED',
                            %s, %s, %s,
                            %s, %s, %s, %s
                        )
                        RETURNING id
                        """,
                        (
                            current_user.id,
                            c_rest_id,
                            c_id,
                            subtotal,
                            delivery_fee,
                            total_amount,
                            c_delivery_address or current_user.delivery_address,
                            live_eta if live_eta is not None else c_eta,
                            now_ist,
                            now_ist,
                        ),
                    )
                    order_id = cur.fetchone()[0]

                    cur.executemany(
                        """
                        INSERT INTO order_items (
                            order_id, dish_id, dish_name, unit_price, quantity, line_total
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        [
                            (
                                order_id,
                                item.dish_id,
                                item.dish_name,
                                item.unit_price,
                                item.quantity,
                                item.line_total,
                            )
                            for item in items
                        ],
                    )

                    cur.execute("DELETE FROM cart_items WHERE cart_id = %s", (cart_id,))
                    cur.execute(
                        """
                        UPDATE carts
                        SET restaurant_id = NULL,
                            max_total = NULL,
                            max_eta = NULL,
                            limits_set_at = NULL,
                            version = version + 1,
                            updated_at = %s
                        WHERE id = %s
                        """,
                        (now_ist, cart_id),
                    )

                return _fetch_order_response(conn, order_id, current_user.id, now_ist, speedup)
    except pg_errors.UniqueViolation:
        raise _error(
            status.HTTP_409_CONFLICT,
            "confirmation_already_used",
            "This confirmation ID has already been used.",
        ) from None


def track_order_for_user(
    current_user: UserProfile,
    order_id: str,
    *,
    now: datetime,
    speedup: float,
) -> OrderResponse:
    oid = _parse_order_uuid(order_id)
    with get_connection() as conn:
        with conn.transaction():
            return _fetch_order_response(conn, oid, current_user.id, now, speedup)


def cancel_order_for_user(
    current_user: UserProfile,
    order_id: str,
    *,
    now: datetime,
    speedup: float,
) -> OrderResponse:
    oid = _parse_order_uuid(order_id)
    now_ist = to_ist(now)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT status, created_at
                    FROM orders
                    WHERE id = %s AND user_id = %s
                    FOR UPDATE
                    """,
                    (oid, current_user.id),
                )
                row = cur.fetchone()
                if row is None:
                    raise _error(
                        status.HTTP_404_NOT_FOUND, "order_not_found", "Order not found."
                    )
                db_status, created_at = row
                live_status, _ = compute_order_status(
                    created_at, db_status, now=now_ist, speedup=speedup
                )
                if live_status == "CANCELLED":
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "order_already_cancelled",
                        "Order is already cancelled.",
                    )
                if live_status not in CANCELLABLE_STATUSES:
                    raise _error(
                        status.HTTP_409_CONFLICT,
                        "order_not_cancellable",
                        f"Order cannot be cancelled once it is {live_status}.",
                    )
                cur.execute(
                    """
                    UPDATE orders
                    SET status = 'CANCELLED',
                        cancelled_at = %s,
                        updated_at = %s
                    WHERE id = %s AND user_id = %s
                    """,
                    (now_ist, now_ist, oid, current_user.id),
                )

            return _fetch_order_response(conn, oid, current_user.id, now_ist, speedup)


def register_order_routes(get_current_user_dep: Any) -> APIRouter:
    router = APIRouter(prefix="/api/orders", tags=["orders"])

    @router.post("/preview", response_model=OrderPreviewResponse)
    def preview_order(
        payload: OrderPreviewRequest | None = None,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
    ) -> OrderPreviewResponse:
        ack_total = payload.acknowledge_total if payload is not None else None
        extra_allergens = payload.exclude_allergens if payload is not None else None
        max_total = payload.max_total if payload is not None else None
        max_eta = payload.max_eta if payload is not None else None
        return preview_order_for_user(
            current_user,
            now=now,
            acknowledge_total=ack_total,
            exclude_allergens=extra_allergens,
            max_total=max_total,
            max_eta=max_eta,
        )

    @router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
    def place_order(
        payload: OrderPlaceRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
        speedup: float = Depends(get_order_speedup),
    ) -> OrderResponse:
        return place_order_for_user(
            current_user,
            payload.confirmation_id,
            now=now,
            speedup=speedup,
            exclude_allergens=payload.exclude_allergens,
            max_total=payload.max_total,
            max_eta=payload.max_eta,
        )

    @router.get("", response_model=list[OrderResponse])
    def list_orders(
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
        speedup: float = Depends(get_order_speedup),
    ) -> list[OrderResponse]:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id FROM orders WHERE user_id = %s ORDER BY created_at DESC",
                        (current_user.id,),
                    )
                    order_ids = [r[0] for r in cur.fetchall()]
                return [
                    _fetch_order_response(conn, oid, current_user.id, now, speedup)
                    for oid in order_ids
                ]

    @router.get("/{order_id}/stream")
    async def stream_order_status(
        order_id: str,
        request: Request,
        current_user: UserProfile = Depends(get_current_user_dep),
        speedup: float = Depends(get_order_speedup),
    ) -> EventSourceResponse:
        """SSE stream pushing live order status transitions until DELIVERED/CANCELLED."""
        # Validate existence & ownership upfront so unknown/foreign IDs return HTTP 404.
        initial = await anyio.to_thread.run_sync(
            lambda: track_order_for_user(
                current_user, order_id, now=get_now(), speedup=speedup
            )
        )
        raw_interval = os.getenv("ORDER_STREAM_POLL_SECONDS", "5.0")
        try:
            poll_interval = max(0.2, min(float(raw_interval), 30.0))
        except ValueError:
            poll_interval = 5.0
        raw_max_secs = os.getenv("ORDER_STREAM_MAX_SECONDS", "180")
        try:
            max_seconds = max(1.0, min(float(raw_max_secs), 1800.0))
        except ValueError:
            max_seconds = 180.0

        async def _events() -> AsyncIterator[dict[str, str]]:
            last_status = initial.status
            yield {
                "event": "status",
                "data": initial.model_dump_json(),
            }
            if last_status in TERMINAL_ORDER_STATUSES:
                yield {
                    "event": "done",
                    "data": json.dumps({"order_id": str(initial.id), "status": last_status}),
                }
                return

            loop = asyncio.get_running_loop()
            deadline = loop.time() + max_seconds
            while loop.time() < deadline:
                if await request.is_disconnected():
                    break
                await asyncio.sleep(poll_interval)
                if await request.is_disconnected():
                    break
                try:
                    current = await anyio.to_thread.run_sync(
                        lambda: track_order_for_user(
                            current_user, order_id, now=get_now(), speedup=speedup
                        )
                    )
                except HTTPException:
                    break
                if current.status != last_status:
                    last_status = current.status
                    yield {
                        "event": "status",
                        "data": current.model_dump_json(),
                    }
                    if last_status in TERMINAL_ORDER_STATUSES:
                        yield {
                            "event": "done",
                            "data": json.dumps({"order_id": str(current.id), "status": last_status}),
                        }
                        return

            yield {
                "event": "done",
                "data": json.dumps({"order_id": str(initial.id), "status": last_status, "timeout": True}),
            }

        return EventSourceResponse(_events())

    @router.get("/{order_id}", response_model=OrderResponse)
    def track_order(
        order_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
        speedup: float = Depends(get_order_speedup),
    ) -> OrderResponse:
        return track_order_for_user(current_user, order_id, now=now, speedup=speedup)

    @router.post("/{order_id}/cancel", response_model=OrderResponse)
    def cancel_order(
        order_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
        now: datetime = Depends(get_now),
        speedup: float = Depends(get_order_speedup),
    ) -> OrderResponse:
        return cancel_order_for_user(current_user, order_id, now=now, speedup=speedup)

    return router
