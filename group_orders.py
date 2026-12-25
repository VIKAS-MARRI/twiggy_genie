"""Group Orders via shareable link (Bonus feature).

Allows an authenticated host to create a shareable group-order session for an
open restaurant, friends to add guardrail-checked items via an unguessable
share_token link (no host PII or restaurant descriptions exposed), and the
host to preview and explicitly confirm checkout through the exact same
commerce -> preview_order -> place_order safety pipeline.

Security invariants:
- `restaurants.description` is NEVER selected or returned.
- Host identity comes strictly from the Bearer token.
- Public GET/POST item routes never expose host `user_id`, email, or tokens.
- Diet, allergen (fail-closed on unknown/unsupported), dish availability, and
  closed-restaurant rules are enforced in Python via `guardrails.py`.
- Checkout syncs items into the host's cart and calls `preview_order_for_user`
  (never auto-places an order; requires explicit host confirmation).
"""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auth import UserProfile
from commerce import add_or_set_cart_item_for_user
from db import get_connection
from guardrails import (
    check_dish_safety,
    check_user_can_verify_allergens,
    get_now,
    is_restaurant_open,
    merge_effective_allergens,
    merge_effective_diet,
)
from orders import (
    OrderPreviewResponse,
    OrderResponse,
    get_order_speedup,
    place_order_for_user,
    preview_order_for_user,
)

GROUP_ORDER_TTL_HOURS = 4
MAX_PARTICIPANT_QTY = 20

GROUP_ORDER_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS group_orders (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    share_token    TEXT NOT NULL UNIQUE,
    host_user_id   UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id  TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    title          TEXT NOT NULL DEFAULT 'Group Order',
    status         TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'ordered', 'closed')),
    order_id       UUID REFERENCES orders(id) ON DELETE SET NULL,
    expires_at     TIMESTAMPTZ NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_group_orders_host_created
    ON group_orders (host_user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS group_order_items (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    group_order_id    UUID NOT NULL REFERENCES group_orders(id) ON DELETE CASCADE,
    participant_name  TEXT NOT NULL,
    dish_id           TEXT NOT NULL REFERENCES dishes(id) ON DELETE RESTRICT,
    quantity          SMALLINT NOT NULL CHECK (quantity > 0 AND quantity <= 20),
    diet              TEXT,
    allergens         TEXT[] NOT NULL DEFAULT '{}',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (group_order_id, participant_name, dish_id)
);

CREATE INDEX IF NOT EXISTS idx_group_order_items_group
    ON group_order_items (group_order_id, created_at ASC);
"""


def ensure_group_order_tables() -> None:
    """Create group order tables idempotently."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(GROUP_ORDER_TABLES_SQL)


class CreateGroupOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: str = Field(min_length=1, max_length=32)
    title: str | None = Field(default="Group Order", max_length=80)

    @field_validator("restaurant_id", mode="before")
    @classmethod
    def _clean_rid(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("restaurant_id is required")
        return v.strip()

    @field_validator("title", mode="before")
    @classmethod
    def _clean_title(cls, v: Any) -> str:
        if v is None:
            return "Group Order"
        s = str(v).strip()
        return s[:80] if s else "Group Order"


class AddGroupItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    participant_name: str = Field(min_length=1, max_length=50)
    dish_id: str = Field(min_length=1, max_length=32)
    quantity: int = Field(default=1, ge=0, le=MAX_PARTICIPANT_QTY)
    diet: str | None = None
    exclude_allergens: list[str] = Field(default_factory=list)

    @field_validator("participant_name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("participant_name is required")
        return v.strip()[:50]

    @field_validator("dish_id", mode="before")
    @classmethod
    def _clean_dish(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("dish_id is required")
        return v.strip()


class GroupCheckoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acknowledge_total: str | None = None


class GroupConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str = Field(min_length=1, max_length=128)


def _fetch_group_header(cur: Any, share_token: str) -> Any:
    cur.execute(
        """
        SELECT g.id, g.share_token, g.host_user_id, g.restaurant_id, g.title,
               g.status, g.order_id, g.expires_at, g.created_at,
               r.name, r.city, r.cuisine, r.rating, r.open_hours, r.opens_at, r.closes_at, r.is_open
        FROM group_orders g
        JOIN restaurants r ON r.id = g.restaurant_id
        WHERE g.share_token = %s
        """,
        (share_token.strip(),),
    )
    return cur.fetchone()


def _serialize_group_view(
    conn: Any,
    share_token: str,
    *,
    now: datetime,
    include_menu: bool = True,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        row = _fetch_group_header(cur, share_token)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Group order link not found.",
            )
        (
            gid,
            tok,
            _host_uid,
            rid,
            title,
            gstatus,
            order_id,
            expires_at,
            created_at,
            rname,
            rcity,
            rcuisine,
            rrating,
            open_hours,
            opens_at,
            closes_at,
            is_open,
        ) = row

        exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
        is_expired = exp_utc <= datetime.now(timezone.utc)
        open_res = is_restaurant_open(is_open, opens_at, closes_at, now)

        cur.execute(
            """
            SELECT gi.id, gi.participant_name, gi.dish_id, gi.quantity, gi.diet, gi.allergens,
                   d.name, d.price, d.veg_type, d.jain_friendly, d.spice_level,
                   d.allergens, d.allergen_status, d.is_available
            FROM group_order_items gi
            JOIN dishes d ON d.id = gi.dish_id
            WHERE gi.group_order_id = %s
            ORDER BY gi.participant_name ASC, gi.created_at ASC
            """,
            (gid,),
        )
        item_rows = cur.fetchall()

        menu_items: list[dict[str, Any]] = []
        if include_menu:
            cur.execute(
                """
                SELECT id, name, veg_type, jain_friendly, spice_level,
                       allergens, allergen_status, price, prep_minutes, rating
                FROM dishes
                WHERE restaurant_id = %s AND is_available IS TRUE
                ORDER BY name ASC
                """,
                (rid,),
            )
            for drow in cur.fetchall():
                menu_items.append(
                    {
                        "id": drow[0],
                        "name": drow[1],
                        "veg_type": drow[2],
                        "jain_friendly": drow[3],
                        "spice_level": drow[4],
                        "allergens": list(drow[5] or []),
                        "allergen_status": drow[6],
                        "price": str(Decimal(str(drow[7])).quantize(Decimal("0.01"))),
                        "prep_minutes": int(drow[8] or 20),
                        "rating": str(drow[9]) if drow[9] is not None else None,
                    }
                )

    participants: dict[str, dict[str, Any]] = {}
    items_out: list[dict[str, Any]] = []
    grand_subtotal = Decimal("0.00")

    for ir in item_rows:
        unit_price = Decimal(str(ir[7])).quantize(Decimal("0.01"))
        qty = int(ir[3])
        line_total = (unit_price * qty).quantize(Decimal("0.01"))
        grand_subtotal += line_total
        pname = ir[1]
        entry = {
            "id": str(ir[0]),
            "participant_name": pname,
            "dish_id": ir[2],
            "dish_name": ir[6],
            "quantity": qty,
            "unit_price": str(unit_price),
            "line_total": str(line_total),
            "veg_type": ir[8],
            "spice_level": ir[10],
            "allergens": list(ir[11] or []),
            "is_available": bool(ir[13]),
        }
        items_out.append(entry)
        p_bucket = participants.setdefault(
            pname,
            {"participant_name": pname, "item_count": 0, "subtotal": Decimal("0.00"), "items": []},
        )
        p_bucket["item_count"] += qty
        p_bucket["subtotal"] = (p_bucket["subtotal"] + line_total).quantize(Decimal("0.01"))
        p_bucket["items"].append(entry)

    split_summary = [
        {
            "participant_name": b["participant_name"],
            "item_count": b["item_count"],
            "subtotal": str(b["subtotal"]),
            "items": b["items"],
        }
        for b in participants.values()
    ]

    return {
        "id": str(gid),
        "share_token": tok,
        "title": title,
        "status": "closed" if (gstatus == "open" and is_expired) else gstatus,
        "order_id": str(order_id) if order_id else None,
        "expires_at": exp_utc.isoformat(),
        "created_at": created_at.isoformat() if created_at else None,
        "restaurant": {
            "id": rid,
            "name": rname,
            "city": rcity,
            "cuisine": rcuisine,
            "rating": str(rrating) if rrating is not None else None,
            "open_hours": open_hours,
            "is_open": bool(is_open),
            "is_open_now": open_res.allowed,
            "closed_reason": None if open_res.allowed else open_res.message,
        },
        "subtotal": str(grand_subtotal.quantize(Decimal("0.01"))),
        "total_item_count": sum(it["quantity"] for it in items_out),
        "items": items_out,
        "split_by_participant": split_summary,
        "menu": menu_items,
    }


def register_group_order_routes(get_current_user_dep: Any) -> APIRouter:
    router = APIRouter(prefix="/api/group-orders", tags=["group-orders"])

    @router.post("", status_code=status.HTTP_201_CREATED)
    def create_group_order(
        payload: CreateGroupOrderRequest,
        request: Request,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        now = get_now()
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, name, city, is_open, opens_at, closes_at
                        FROM restaurants
                        WHERE id = %s
                        """,
                        (payload.restaurant_id,),
                    )
                    rrow = cur.fetchone()
                    if rrow is None:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail="Restaurant not found.",
                        )
                    open_res = is_restaurant_open(rrow[3], rrow[4], rrow[5], now)
                    if not open_res.allowed:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail={
                                "code": open_res.code,
                                "message": open_res.message or "Restaurant is closed.",
                            },
                        )

                    share_token = secrets.token_urlsafe(18)
                    expires_at = datetime.now(timezone.utc) + timedelta(hours=GROUP_ORDER_TTL_HOURS)
                    cur.execute(
                        """
                        INSERT INTO group_orders (
                            share_token, host_user_id, restaurant_id, title, status, expires_at
                        ) VALUES (%s, %s, %s, %s, 'open', %s)
                        RETURNING id
                        """,
                        (share_token, current_user.id, payload.restaurant_id, payload.title, expires_at),
                    )
                    gid = cur.fetchone()[0]

            base = str(request.base_url).rstrip("/")
            share_url = f"{base}/?group={share_token}"
            view = _serialize_group_view(conn, share_token, now=now, include_menu=True)
            view["id"] = str(gid)
            view["share_url"] = share_url
            return view

    @router.get("/{share_token}")
    def get_group_order(share_token: str) -> dict[str, Any]:
        now = get_now()
        with get_connection() as conn:
            return _serialize_group_view(conn, share_token, now=now, include_menu=True)

    @router.post("/{share_token}/items")
    def add_group_order_item(
        share_token: str,
        payload: AddGroupItemRequest,
    ) -> dict[str, Any]:
        now = get_now()
        eff_allergens = merge_effective_allergens([], payload.exclude_allergens)
        eff_diet = merge_effective_diet(payload.diet, None) if payload.diet else "nonveg"
        if payload.diet and eff_diet == "unknown":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid diet filter. Use veg, jain, eggetarian, or nonveg.",
            )

        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    row = _fetch_group_header(cur, share_token)
                    if row is None:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail="Group order link not found.",
                        )
                    gid = row[0]
                    rid = row[3]
                    gstatus = row[5]
                    expires_at = row[7]
                    exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
                    if gstatus != "open" or exp_utc <= datetime.now(timezone.utc):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="This group order is no longer accepting items.",
                        )
                    open_res = is_restaurant_open(row[16], row[14], row[15], now)
                    if not open_res.allowed:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail={
                                "code": open_res.code,
                                "message": open_res.message or "Restaurant is closed.",
                            },
                        )

                    if payload.quantity == 0:
                        cur.execute(
                            """
                            DELETE FROM group_order_items
                            WHERE group_order_id = %s AND participant_name = %s AND dish_id = %s
                            """,
                            (gid, payload.participant_name, payload.dish_id),
                        )
                    else:
                        # Fail closed on unsupported participant allergens before dish lookup.
                        allergen_cap = check_user_can_verify_allergens(eff_allergens)
                        if not allergen_cap.allowed:
                            raise HTTPException(
                                status_code=status.HTTP_400_BAD_REQUEST,
                                detail={
                                    "code": allergen_cap.code,
                                    "message": allergen_cap.message,
                                },
                            )
                        cur.execute(
                            """
                            SELECT id, name, restaurant_id, veg_type, jain_friendly,
                                   allergens, allergen_status, is_available
                            FROM dishes
                            WHERE id = %s
                            """,
                            (payload.dish_id,),
                        )
                        drow = cur.fetchone()
                        if drow is None or drow[2] != rid:
                            raise HTTPException(
                                status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Dish does not belong to this group order's restaurant.",
                            )
                        if not drow[7]:
                            raise HTTPException(
                                status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Dish is currently unavailable.",
                            )
                        safety = check_dish_safety(
                            eff_diet,
                            eff_allergens,
                            drow[3],
                            drow[4],
                            list(drow[5] or []),
                            drow[6],
                        )
                        if not safety.allowed:
                            raise HTTPException(
                                status_code=status.HTTP_400_BAD_REQUEST,
                                detail={
                                    "code": safety.code,
                                    "message": f"{drow[1]}: {safety.message}",
                                },
                            )
                        cur.execute(
                            """
                            INSERT INTO group_order_items (
                                group_order_id, participant_name, dish_id, quantity, diet, allergens
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (group_order_id, participant_name, dish_id) DO UPDATE SET
                                quantity = EXCLUDED.quantity,
                                diet = EXCLUDED.diet,
                                allergens = EXCLUDED.allergens
                            """,
                            (
                                gid,
                                payload.participant_name,
                                payload.dish_id,
                                payload.quantity,
                                payload.diet,
                                eff_allergens,
                            ),
                        )
                    cur.execute(
                        "UPDATE group_orders SET updated_at = now() WHERE id = %s",
                        (gid,),
                    )

            return _serialize_group_view(conn, share_token, now=now, include_menu=False)

    @router.post("/{share_token}/checkout", response_model=OrderPreviewResponse)
    def checkout_group_order_preview(
        share_token: str,
        payload: GroupCheckoutRequest | None = None,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> OrderPreviewResponse:
        now = get_now()
        with get_connection() as conn:
            with conn.cursor() as cur:
                row = _fetch_group_header(cur, share_token)
                if row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Group order link not found.",
                    )
                gid, _tok, host_uid, _rid, _title, gstatus, _oid, expires_at = row[:8]
                if host_uid != current_user.id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Only the group order host can check out.",
                    )
                exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
                if gstatus != "open" or exp_utc <= datetime.now(timezone.utc):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Group order is no longer open for checkout.",
                    )
                cur.execute(
                    """
                    SELECT dish_id, SUM(quantity)::int
                    FROM group_order_items
                    WHERE group_order_id = %s
                    GROUP BY dish_id
                    ORDER BY dish_id ASC
                    """,
                    (gid,),
                )
                agg_items = cur.fetchall()
        if not agg_items:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No items have been added to this group order yet.",
            )

        # Reset host cart cleanly and add aggregated items through the standard guardrail pipeline.
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = %s)",
                        (current_user.id,),
                    )
                    cur.execute(
                        """
                        UPDATE carts
                        SET restaurant_id = NULL,
                            max_total = NULL,
                            max_eta = NULL,
                            limits_set_at = NULL,
                            version = version + 1,
                            updated_at = now()
                        WHERE user_id = %s
                        """,
                        (current_user.id,),
                    )

        for dish_id, qty in agg_items:
            add_or_set_cart_item_for_user(
                current_user,
                str(dish_id),
                int(qty),
                now=now,
                set_exact=True,
            )

        ack = payload.acknowledge_total if payload else None
        return preview_order_for_user(
            current_user,
            now=now,
            acknowledge_total=ack,
        )

    @router.post("/{share_token}/confirm", response_model=OrderResponse)
    def confirm_group_order(
        share_token: str,
        payload: GroupConfirmRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> OrderResponse:
        now = get_now()
        with get_connection() as conn:
            with conn.cursor() as cur:
                row = _fetch_group_header(cur, share_token)
                if row is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Group order link not found.",
                    )
                gid, _tok, host_uid, _rid, _title, gstatus = row[0], row[1], row[2], row[3], row[4], row[5]
                if host_uid != current_user.id:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Only the group order host can confirm this order.",
                    )
                if gstatus != "open":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Group order is already completed or closed.",
                    )

        placed = place_order_for_user(
            current_user,
            payload.confirmation_id,
            now=now,
            speedup=get_order_speedup(),
        )
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE group_orders
                        SET status = 'ordered',
                            order_id = %s,
                            updated_at = now()
                        WHERE id = %s AND host_user_id = %s
                        """,
                        (placed.id, gid, current_user.id),
                    )
        return placed

    return router
