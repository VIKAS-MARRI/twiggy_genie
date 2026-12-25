"""Universal External MCP Server (Streamable HTTP via /mcp for OAuth/PAT tokens + stdio).

Exposes 21 scoped tools across 5 scopes + 3 read-only resources, enforcing:
- Zero-trust identity strictly from verified AgentPrincipal (never tool args).
- Per-tool scope enforcement (RFC 6750 WWW-Authenticate step-up challenges).
- Per-grant sliding-window rate limits (separate read vs write/order caps).
- Mandatory two-step checkout: signed single-use quote_token + exact acknowledge_total
  + cart snapshot hash verification + per-order max_order_amount spend cap
  (returns approval_required URL when over cap, never auto-places).
- guardrails.check_dish_safety on add_to_cart, create_scheduled_order,
  update_scheduled_order, confirm_scheduled_dispatch, and place_order.
- Cross-user isolation returning generic "not found" errors.
- Redacted agent_audit_log + last_used_at updates on every tool call.
"""

from __future__ import annotations

import hashlib
import json
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Literal
from uuid import UUID

import mcp.types as types
from fastapi import HTTPException
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import smart_features as sf
from auth import UserProfile, hash_token
from commerce import (
    add_or_set_cart_item_for_user,
    get_menu_for_user,
    remove_cart_item_for_user,
    search_restaurants_for_user,
    view_cart_for_user,
)
from db import get_connection
from guardrails import check_dish_safety, get_now
from mcp_auth import (
    AgentPrincipal,
    MCPAuthError,
    check_grant_rate_limit,
    create_order_quote,
    create_over_cap_approval,
    get_public_base_url,
    record_agent_audit,
)
from orders import cancel_order_for_user, get_order_speedup, track_order_for_user

_agent_principal_var: ContextVar[AgentPrincipal | None] = ContextVar(
    "twiggy_external_mcp_principal", default=None
)

EXTERNAL_TOOL_SCOPES: dict[str, tuple[str, bool]] = {
    # tool_name: (required_scope, is_write)
    "search_restaurants": ("catalog:read", False),
    "get_restaurant_menu": ("catalog:read", False),
    "plan_diet_meals": ("catalog:read", False),
    "get_order_history": ("profile:read", False),
    "get_history_first_recommendations": ("profile:read", False),
    "get_diet_profile": ("profile:read", False),
    "list_scheduled_orders": ("profile:read", False),
    "get_order_status": ("profile:read", False),
    "get_cart": ("cart:write", False),
    "add_to_cart": ("cart:write", True),
    "update_cart_item": ("cart:write", True),
    "clear_cart": ("cart:write", True),
    "preview_checkout": ("cart:write", True),
    "parse_schedule_prompt": ("schedules:write", False),
    "create_scheduled_order": ("schedules:write", True),
    "update_scheduled_order": ("schedules:write", True),
    "toggle_pause_scheduled_order": ("schedules:write", True),
    "cancel_scheduled_order": ("schedules:write", True),
    "place_order": ("orders:write", True),
    "cancel_order": ("orders:write", True),
    "confirm_scheduled_dispatch": ("orders:write", True),
}

_READ_ANN = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
_WRITE_ANN = types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)
_WRITE_IDEMP_ANN = types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True)
_DESTR_ANN = types.ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False)

external_mcp_server = MCPServer(
    name="Twiggy External Agents",
    instructions=(
        "Twiggy food delivery, scheduling, history-first reordering, and diet planning. "
        "Always check history-first recommendations before ordering or scheduling. "
        "Always call preview_checkout before place_order and confirm the exact total with the user. "
        "Never attempt to bypass dietary or allergen guardrails."
    ),
)


def set_external_principal(principal: AgentPrincipal | None):
    return _agent_principal_var.set(principal)


def reset_external_principal(token: Any) -> None:
    _agent_principal_var.reset(token)


def get_external_principal() -> AgentPrincipal:
    p = _agent_principal_var.get()
    if p is None:
        raise ToolError("Authentication required. Provide a valid Twiggy OAuth or PAT Bearer token.")
    return p


def _require_user(principal: AgentPrincipal) -> UserProfile:
    if principal.user is None:
        raise ToolError("Authenticated user profile unavailable.")
    return principal.user


def _compute_cart_hash(cart_id: Any, restaurant_id: str | None, items: list[dict[str, Any]], total: Decimal) -> str:
    canonical = json.dumps(
        {
            "cart_id": str(cart_id or ""),
            "restaurant_id": restaurant_id or "",
            "total": str(total),
            "items": sorted(
                [
                    {
                        "dish_id": str(it["dish_id"]),
                        "quantity": int(it["quantity"]),
                        "unit_price": str(it["unit_price"]),
                    }
                    for it in items
                ],
                key=lambda x: x["dish_id"],
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_exc(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            code = detail.get("code")
            msg = detail.get("message") or "Request failed."
            return f"[{code}] {msg}" if code else str(msg)
        return str(detail)
    if isinstance(exc, (ToolError, MCPAuthError, ValueError)):
        return str(exc)
    return "Unable to complete request."


def _exec_audited(tool_name: str, args: dict[str, Any], fn: Any) -> dict[str, Any]:
    principal = get_external_principal()
    req_scope, is_write = EXTERNAL_TOOL_SCOPES[tool_name]
    if req_scope not in principal.scopes:
        record_agent_audit(principal, tool_name, args, "denied")
        raise ToolError(f"[insufficient_scope] Scope '{req_scope}' is required for {tool_name}.")
    try:
        check_grant_rate_limit(principal.grant_id, is_write=is_write)
    except MCPAuthError as exc:
        record_agent_audit(principal, tool_name, args, "denied")
        raise ToolError(f"[rate_limited] {exc}") from None

    try:
        result = fn(principal, _require_user(principal))
    except ToolError:
        record_agent_audit(principal, tool_name, args, "error")
        raise
    except Exception as exc:
        status_lbl = "denied" if isinstance(exc, HTTPException) and exc.status_code in (400, 403, 422) else "error"
        record_agent_audit(principal, tool_name, args, status_lbl)
        raise ToolError(_format_exc(exc)) from None

    order_id = None
    if isinstance(result, dict):
        if tool_name in ("place_order", "cancel_order") and result.get("order_id"):
            order_id = result["order_id"]
        elif tool_name == "place_order" and result.get("id"):
            order_id = result["id"]
    record_agent_audit(principal, tool_name, args, "ok", order_id=order_id)
    return result if isinstance(result, dict) else {"result": result}


def _to_json_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj if isinstance(obj, dict) else {"value": obj}


# ---------------------------------------------------------------------------
# catalog:read tools
# ---------------------------------------------------------------------------

@external_mcp_server.tool(
    name="search_restaurants",
    description=(
        "Search safe open restaurants in the user's city matching cuisine or query. "
        "max_price and min_rating take plain numbers without currency symbols, e.g. 300."
    ),
    annotations=_READ_ANN,
)
def ext_search_restaurants(
    query: str | None = None,
    cuisine: str | None = None,
    max_price: int | float | str | None = None,
    min_rating: int | float | str | None = None,
    exclude_allergens: list[str] | None = None,
    open_only: bool = True,
) -> dict[str, Any]:
    return _exec_audited(
        "search_restaurants",
        {
            "query": query,
            "cuisine": cuisine,
            "max_price": max_price,
            "min_rating": min_rating,
            "exclude_allergens": exclude_allergens,
            "open_only": open_only,
        },
        lambda _p, u: _to_json_dict(
            search_restaurants_for_user(
                u,
                now=get_now(),
                q=query,
                cuisine=cuisine,
                max_price=max_price,
                min_rating=min_rating,
                exclude_allergens=exclude_allergens,
                include_closed=not open_only,
                limit=25,
            )
        ),
    )


@external_mcp_server.tool(
    name="get_restaurant_menu",
    description=(
        "Get the guardrail-filtered menu for a restaurant (never includes raw descriptions). "
        "max_price takes a plain number without currency symbols, e.g. 300."
    ),
    annotations=_READ_ANN,
)
def ext_get_restaurant_menu(
    restaurant_id: str,
    max_price: int | float | str | None = None,
    exclude_allergens: list[str] | None = None,
) -> dict[str, Any]:
    return _exec_audited(
        "get_restaurant_menu",
        {
            "restaurant_id": restaurant_id,
            "max_price": max_price,
            "exclude_allergens": exclude_allergens,
        },
        lambda _p, u: _to_json_dict(
            get_menu_for_user(
                u,
                restaurant_id,
                now=get_now(),
                max_price=max_price,
                exclude_allergens=exclude_allergens,
            )
        ),
    )


@external_mcp_server.tool(
    name="plan_diet_meals",
    description="Generate guardrail-filtered single-meal or full-day meal plan (~est. macros).",
    annotations=_READ_ANN,
)
def ext_plan_diet_meals(
    target_protein_g: int | None = None,
    target_carbs_g: int | None = None,
    weight_kg: float | None = None,
    weight_unit: str = "kg",
    goal: str = "maintenance",
    plan_type: str = "single_meal",
) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        calc = None
        tp = target_protein_g
        tc = target_carbs_g
        if weight_kg is not None:
            calc = sf.calculate_macros_from_weight(weight_kg, goal, weight_unit)
            if tp is None:
                tp = calc["target_protein_g"]
            if tc is None:
                tc = calc["target_carbs_g"]
        if tp is None or tc is None:
            raise ValueError("Provide target_protein_g & target_carbs_g, or weight_kg.")
        plan = sf.match_healthy_meals(u, int(tp), int(tc), plan_type=plan_type)
        return {"macro_calc": calc, "plan": plan}

    return _exec_audited(
        "plan_diet_meals",
        {
            "target_protein_g": target_protein_g,
            "target_carbs_g": target_carbs_g,
            "weight_kg": weight_kg,
            "weight_unit": weight_unit,
            "goal": goal,
            "plan_type": plan_type,
        },
        _impl,
    )


# ---------------------------------------------------------------------------
# profile:read tools
# ---------------------------------------------------------------------------

@external_mcp_server.tool(
    name="get_order_history",
    description="List the authenticated user's recent orders.",
    annotations=_READ_ANN,
)
def ext_get_order_history(limit: int = 10) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        lim = max(1, min(int(limit), 50))
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT o.id, o.restaurant_id, r.name, o.status, o.total_amount, o.created_at
                    FROM orders o
                    JOIN restaurants r ON r.id = o.restaurant_id
                    WHERE o.user_id = %s
                    ORDER BY o.created_at DESC
                    LIMIT %s
                    """,
                    (u.id, lim),
                )
                rows = cur.fetchall()
        return {
            "orders": [
                {
                    "order_id": str(r[0]),
                    "restaurant_id": r[1],
                    "restaurant_name": r[2],
                    "status": r[3],
                    "total_amount": str(r[4]),
                    "created_at": r[5].isoformat() if r[5] else None,
                }
                for r in rows
            ]
        }

    return _exec_audited("get_order_history", {"limit": limit}, _impl)


@external_mcp_server.tool(
    name="get_history_first_recommendations",
    description="Always call first before ordering or scheduling to surface meal-slot matched past orders.",
    annotations=_READ_ANN,
)
def ext_history_first(meal_slot: str | None = None) -> dict[str, Any]:
    return _exec_audited(
        "get_history_first_recommendations",
        {"meal_slot": meal_slot},
        lambda _p, u: sf.get_history_first_recommendations(u, target_meal_slot=meal_slot),
    )


@external_mcp_server.tool(
    name="get_diet_profile",
    description="Fetch the authenticated user's saved diet & macro targets.",
    annotations=_READ_ANN,
)
def ext_get_diet_profile() -> dict[str, Any]:
    return _exec_audited(
        "get_diet_profile",
        {},
        lambda _p, u: {"profile": sf.get_diet_profile(u)},
    )


@external_mcp_server.tool(
    name="list_scheduled_orders",
    description="List upcoming or past scheduled orders for the authenticated user.",
    annotations=_READ_ANN,
)
def ext_list_scheduled_orders(status: str | None = None) -> dict[str, Any]:
    return _exec_audited(
        "list_scheduled_orders",
        {"status": status},
        lambda _p, u: {"schedules": sf.get_schedules(u, status_filter=status)},
    )


@external_mcp_server.tool(
    name="get_order_status",
    description="Get the live status of an order belonging to the authenticated user.",
    annotations=_READ_ANN,
)
def ext_get_order_status(order_id: str) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        return _to_json_dict(
            track_order_for_user(u, order_id, now=get_now(), speedup=get_order_speedup())
        )

    return _exec_audited("get_order_status", {"order_id": order_id}, _impl)


# ---------------------------------------------------------------------------
# cart:write tools
# ---------------------------------------------------------------------------

@external_mcp_server.tool(
    name="get_cart",
    description="View the authenticated user's live cart.",
    annotations=_READ_ANN,
)
def ext_get_cart() -> dict[str, Any]:
    return _exec_audited(
        "get_cart",
        {},
        lambda _p, u: _to_json_dict(view_cart_for_user(u, now=get_now())),
    )


@external_mcp_server.tool(
    name="add_to_cart",
    description="Add a dish to the cart (enforces user diet/allergen guardrails, optional exclude_allergens, and restaurant open status).",
    annotations=_WRITE_ANN,
)
def ext_add_to_cart(
    dish_id: str,
    quantity: int = 1,
    exclude_allergens: list[str] | None = None,
) -> dict[str, Any]:
    return _exec_audited(
        "add_to_cart",
        {"dish_id": dish_id, "quantity": quantity, "exclude_allergens": exclude_allergens},
        lambda _p, u: _to_json_dict(
            add_or_set_cart_item_for_user(
                u, dish_id, int(quantity), now=get_now(), exclude_allergens=exclude_allergens
            )
        ),
    )


@external_mcp_server.tool(
    name="update_cart_item",
    description="Set exact quantity for a dish in the cart (0 removes the dish).",
    annotations=_WRITE_IDEMP_ANN,
)
def ext_update_cart_item(dish_id: str, quantity: int) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        if int(quantity) <= 0:
            return _to_json_dict(remove_cart_item_for_user(u, dish_id, now=get_now()))
        return _to_json_dict(
            add_or_set_cart_item_for_user(u, dish_id, int(quantity), now=get_now(), set_exact=True)
        )

    return _exec_audited("update_cart_item", {"dish_id": dish_id, "quantity": quantity}, _impl)


@external_mcp_server.tool(
    name="clear_cart",
    description="Remove all items from the authenticated user's cart.",
    annotations=_DESTR_ANN,
)
def ext_clear_cart() -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = %s)",
                        (u.id,),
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
                        (u.id,),
                    )
        return _to_json_dict(view_cart_for_user(u, now=get_now()))

    return _exec_audited("clear_cart", {}, _impl)


@external_mcp_server.tool(
    name="preview_checkout",
    description="Create a 10-minute signed quote_token with itemized cart, fees, total, and guardrail checks.",
    annotations=_WRITE_ANN,
)
def ext_preview_checkout(
    delivery_address: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    def _impl(p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        cart = view_cart_for_user(u, now=get_now())
        if not cart.items or cart.cart_id is None or cart.restaurant_id is None:
            raise ToolError("Cart is empty. Add items before calling preview_checkout.")
        if cart.is_open_now is False:
            raise ToolError(f"Restaurant is closed: {cart.closed_reason or 'cannot order right now'}")

        # Re-verify every dish against user guardrails
        for it in cart.items:
            safety = check_dish_safety(
                u.diet, u.allergens, it.veg_type, it.jain_friendly, list(it.allergens or []), it.allergen_status
            )
            if not safety.allowed:
                raise ToolError(f"[safety_blocked] {it.dish_name}: {safety.message}")

        items_snap = [
            {
                "dish_id": str(it.dish_id),
                "dish_name": it.dish_name,
                "unit_price": str(it.unit_price),
                "quantity": int(it.quantity),
                "line_total": str(it.line_total),
            }
            for it in cart.items
        ]
        subtotal = Decimal(str(cart.subtotal)).quantize(Decimal("0.01"))
        delivery_fee = Decimal("0.00")
        total = (subtotal + delivery_fee).quantize(Decimal("0.01"))
        cart_hash = _compute_cart_hash(cart.cart_id, cart.restaurant_id, items_snap, total)
        addr = (delivery_address or u.delivery_address or "").strip() or None
        eta_min = max((int(it.prep_minutes or 20) for it in cart.items), default=20) + 10

        quote_token, expires_at = create_order_quote(
            p,
            cart_id=cart.cart_id,
            cart_version=cart.version,
            cart_hash=cart_hash,
            restaurant_id=cart.restaurant_id,
            items_snapshot=items_snap,
            subtotal=subtotal,
            delivery_fee=delivery_fee,
            total_amount=total,
            delivery_address=addr,
            eta_minutes=eta_min,
        )
        over_cap = p.max_order_amount is not None and total > p.max_order_amount
        return {
            "quote_token": quote_token,
            "expires_at": expires_at.isoformat(),
            "restaurant_id": cart.restaurant_id,
            "restaurant_name": cart.restaurant_name,
            "items": items_snap,
            "subtotal": str(subtotal),
            "delivery_fee": str(delivery_fee),
            "total_amount": str(total),
            "delivery_address": addr,
            "eta_minutes": eta_min,
            "guardrails_passed": True,
            "max_order_amount": str(p.max_order_amount) if p.max_order_amount is not None else None,
            "requires_customer_approval": over_cap,
            "notes": notes,
        }

    return _exec_audited(
        "preview_checkout",
        {"delivery_address": delivery_address, "notes": notes},
        _impl,
    )


# ---------------------------------------------------------------------------
# schedules:write tools
# ---------------------------------------------------------------------------

@external_mcp_server.tool(
    name="parse_schedule_prompt",
    description="Parse natural-language scheduling text into structured cadence, time, date, and missing slots.",
    annotations=_READ_ANN,
)
def ext_parse_schedule_prompt(message: str, timezone: str = "Asia/Kolkata") -> dict[str, Any]:
    return _exec_audited(
        "parse_schedule_prompt",
        {"message": message, "timezone": timezone},
        lambda _p, _u: sf.parse_schedule_prompt(message, tz_name=timezone),
    )


@external_mcp_server.tool(
    name="create_scheduled_order",
    description="Create a one-time or recurring scheduled order (enforces guardrails on all items).",
    annotations=_WRITE_ANN,
)
def ext_create_scheduled_order(
    cadence: Literal["one_time", "daily", "weekly_custom"],
    scheduled_time: str,
    items: list[dict[str, Any]],
    scheduled_date: str | None = None,
    days_of_week: list[int] | None = None,
    timezone: str = "Asia/Kolkata",
    require_pre_dispatch_confirmation: bool = True,
) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        payload = sf.CreateScheduleRequest(
            items=[sf.ScheduleItemInput(**it) for it in items],
            cadence=cadence,
            days_of_week=days_of_week or [],
            scheduled_time=scheduled_time,
            scheduled_date=scheduled_date,
            timezone=timezone,
            require_pre_dispatch_confirmation=require_pre_dispatch_confirmation,
        )
        return sf.create_schedule(u, payload)

    return _exec_audited(
        "create_scheduled_order",
        {
            "cadence": cadence,
            "scheduled_time": scheduled_time,
            "items": items,
            "scheduled_date": scheduled_date,
            "days_of_week": days_of_week,
            "timezone": timezone,
            "require_pre_dispatch_confirmation": require_pre_dispatch_confirmation,
        },
        _impl,
    )


@external_mcp_server.tool(
    name="update_scheduled_order",
    description="Edit an existing scheduled order belonging to the user (re-checks guardrails).",
    annotations=_WRITE_IDEMP_ANN,
)
def ext_update_scheduled_order(
    schedule_id: str,
    cadence: Literal["one_time", "daily", "weekly_custom"] | None = None,
    scheduled_time: str | None = None,
    scheduled_date: str | None = None,
    days_of_week: list[int] | None = None,
    items: list[dict[str, Any]] | None = None,
    require_pre_dispatch_confirmation: bool | None = None,
) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        payload = sf.UpdateScheduleRequest(
            items=[sf.ScheduleItemInput(**it) for it in items] if items is not None else None,
            cadence=cadence,
            days_of_week=days_of_week,
            scheduled_time=scheduled_time,
            scheduled_date=scheduled_date,
            require_pre_dispatch_confirmation=require_pre_dispatch_confirmation,
        )
        return sf.update_schedule(u, schedule_id, payload)

    return _exec_audited(
        "update_scheduled_order",
        {"schedule_id": schedule_id, "cadence": cadence, "scheduled_time": scheduled_time},
        _impl,
    )


@external_mcp_server.tool(
    name="toggle_pause_scheduled_order",
    description="Pause or resume a scheduled order owned by the user.",
    annotations=_WRITE_IDEMP_ANN,
)
def ext_toggle_pause_schedule(schedule_id: str) -> dict[str, Any]:
    return _exec_audited(
        "toggle_pause_scheduled_order",
        {"schedule_id": schedule_id},
        lambda _p, u: sf.toggle_pause_schedule(u, schedule_id),
    )


@external_mcp_server.tool(
    name="cancel_scheduled_order",
    description="Cancel a scheduled order owned by the user.",
    annotations=_DESTR_ANN,
)
def ext_cancel_schedule(schedule_id: str) -> dict[str, Any]:
    return _exec_audited(
        "cancel_scheduled_order",
        {"schedule_id": schedule_id},
        lambda _p, u: sf.cancel_schedule(u, schedule_id),
    )


# ---------------------------------------------------------------------------
# orders:write tools (Task 3: two-step quote_token, acknowledge_total, spend cap)
# ---------------------------------------------------------------------------

def place_order_from_quote(
    principal: AgentPrincipal,
    user: UserProfile,
    quote_token: str,
    acknowledge_total: str | float | Decimal,
    confirm_order: bool = True,
) -> dict[str, Any]:
    """Single-use, exact-total, spend-cap, guardrail-checked order placement."""
    if not confirm_order:
        raise ToolError("Order not placed: confirm_order must be true.")
    if not isinstance(quote_token, str) or not quote_token.strip():
        raise ToolError("[invalid_quote] A valid quote_token from preview_checkout is required.")
    try:
        ack_dec = Decimal(str(acknowledge_total).strip()).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        raise ToolError("[invalid_total] acknowledge_total must be a valid exact rupee amount.") from None

    digest = hash_token(quote_token.strip())
    now_utc = datetime.now(timezone.utc)

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, grant_id, cart_id, cart_version, cart_hash, restaurant_id,
                           items_snapshot, subtotal, delivery_fee, total_amount,
                           delivery_address, eta_minutes, expires_at, consumed_at
                    FROM mcp_order_quotes
                    WHERE token_hash = %s
                    FOR UPDATE
                    """,
                    (digest,),
                )
                qrow = cur.fetchone()
                if qrow is None:
                    raise ToolError("[invalid_quote] Quote token not found.")
                (
                    q_uid, _q_gid, cart_id, cart_ver, q_cart_hash, rid,
                    items_raw, subtotal, delivery_fee, total_amount,
                    del_addr, eta_min, expires_at, consumed_at,
                ) = qrow
                if q_uid != user.id:
                    raise ToolError("[invalid_quote] Quote token not found.")
                if consumed_at is not None:
                    raise ToolError("[replayed_quote] Quote token has already been used.")
                exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
                if exp_utc <= now_utc:
                    raise ToolError("[expired_quote] Quote token expired. Call preview_checkout again.")

                q_total = Decimal(str(total_amount)).quantize(Decimal("0.01"))
                if ack_dec != q_total:
                    raise ToolError(
                        f"[total_mismatch] acknowledge_total ({ack_dec}) does not match quoted total ({q_total})."
                    )

                # Verify live cart snapshot hash hasn't drifted since preview
                cur.execute(
                    """
                    SELECT ci.dish_id, ci.quantity, d.price, c.restaurant_id
                    FROM carts c
                    LEFT JOIN cart_items ci ON ci.cart_id = c.id
                    LEFT JOIN dishes d ON d.id = ci.dish_id
                    WHERE c.user_id = %s
                    """,
                    (user.id,),
                )
                live_rows = cur.fetchall()
                live_items = [
                    {"dish_id": str(r[0]), "quantity": int(r[1]), "unit_price": str(Decimal(str(r[2])).quantize(Decimal("0.01")))}
                    for r in live_rows if r[0] is not None
                ]
                live_rest = live_rows[0][3] if live_rows else None
                live_hash = _compute_cart_hash(cart_id, live_rest, live_items, q_total)
                if live_hash != q_cart_hash:
                    raise ToolError("[cart_changed] Your cart changed after preview_checkout. Please preview again.")

                # Enforce per-order spend cap
                if principal.max_order_amount is not None and q_total > principal.max_order_amount:
                    appr = create_over_cap_approval(
                        principal,
                        digest,
                        q_total,
                        principal.max_order_amount,
                        get_public_base_url(),
                    )
                    return {
                        "status": "approval_required",
                        "message": (
                            f"Order total Rs {q_total} exceeds your per-order spend cap of "
                            f"Rs {principal.max_order_amount}. Open the approval link to confirm in Twiggy."
                        ),
                        "total_amount": str(q_total),
                        "max_order_amount": str(principal.max_order_amount),
                        "approval_url": appr["approval_url"],
                        "approval_token": appr["approval_token"],
                        "expires_at": appr["expires_at"],
                    }

                # Re-check restaurant open status & guardrails right before insert
                items_list = items_raw if isinstance(items_raw, list) else json.loads(items_raw or "[]")
                d_ids = [str(it["dish_id"]) for it in items_list if it.get("dish_id")]
                cur.execute(
                    """
                    SELECT d.id, d.name, d.veg_type, d.jain_friendly, d.allergens, d.allergen_status, r.is_open
                    FROM dishes d JOIN restaurants r ON r.id = d.restaurant_id
                    WHERE d.id = ANY(%s::text[])
                    """,
                    (d_ids,),
                )
                dmap = {str(r[0]): r for r in cur.fetchall()}
                for it in items_list:
                    dr = dmap.get(str(it["dish_id"]))
                    if dr is None or not dr[6]:
                        raise ToolError(f"[restaurant_closed] Cannot place order: restaurant is closed or dish unavailable.")
                    sres = check_dish_safety(
                        user.diet, user.allergens, dr[2], dr[3], list(dr[4] or []), dr[5]
                    )
                    if not sres.allowed:
                        raise ToolError(f"[safety_blocked] {dr[1]}: {sres.message}")

                hv_req = q_total > Decimal("2000.00")
                cur.execute(
                    """
                    INSERT INTO confirmations (
                        user_id, cart_id, cart_version, restaurant_id,
                        items_snapshot, subtotal, delivery_fee, total_amount,
                        requires_high_value_ack, high_value_confirmed,
                        delivery_address, eta_minutes, expires_at, used_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        user.id, cart_id, max(1, int(cart_ver)), rid,
                        json.dumps(items_list), subtotal, delivery_fee, q_total,
                        hv_req, hv_req, del_addr, eta_min, now_utc + timedelta(minutes=15), now_utc,
                    ),
                )
                conf_id = cur.fetchone()[0]
                cur.execute(
                    """
                    INSERT INTO orders (
                        user_id, restaurant_id, confirmation_id, status,
                        subtotal, delivery_fee, total_amount, delivery_address, eta_minutes
                    ) VALUES (%s, %s, %s, 'PLACED', %s, %s, %s, %s, %s)
                    RETURNING id, status, created_at
                    """,
                    (user.id, rid, conf_id, subtotal, delivery_fee, q_total, del_addr, eta_min),
                )
                oid, o_status, o_created = cur.fetchone()
                for it in items_list:
                    cur.execute(
                        """
                        INSERT INTO order_items (order_id, dish_id, dish_name, unit_price, quantity, line_total)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (oid, it["dish_id"], it["dish_name"], it["unit_price"], it["quantity"], it["line_total"]),
                    )
                cur.execute("UPDATE mcp_order_quotes SET consumed_at = now() WHERE token_hash = %s", (digest,))
                cur.execute("DELETE FROM cart_items WHERE cart_id = %s", (cart_id,))
                cur.execute(
                    """
                    UPDATE carts
                    SET restaurant_id = NULL,
                        max_total = NULL,
                        max_eta = NULL,
                        limits_set_at = NULL,
                        version = version + 1,
                        updated_at = now()
                    WHERE id = %s
                    """,
                    (cart_id,),
                )
    return {
        "order_id": str(oid),
        "status": o_status,
        "total_amount": str(q_total),
        "delivery_address": del_addr,
        "eta_minutes": eta_min,
        "created_at": o_created.isoformat() if o_created else None,
    }


@external_mcp_server.tool(
    name="place_order",
    description=(
        "Place an order from a single-use preview_checkout quote_token. "
        "Requires exact acknowledge_total and confirm_order=true. "
        "Orders exceeding the user's spend cap return approval_required instead of auto-placing."
    ),
    annotations=_DESTR_ANN,
)
def ext_place_order(
    quote_token: str,
    acknowledge_total: str,
    confirm_order: bool = True,
) -> dict[str, Any]:
    return _exec_audited(
        "place_order",
        {"quote_token": "[redacted]", "acknowledge_total": acknowledge_total, "confirm_order": confirm_order},
        lambda p, u: place_order_from_quote(p, u, quote_token, acknowledge_total, confirm_order),
    )


@external_mcp_server.tool(
    name="cancel_order",
    description="Cancel an order owned by the user while PLACED or ACCEPTED.",
    annotations=_DESTR_ANN,
)
def ext_cancel_order(order_id: str, reason: str | None = None) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        res = _to_json_dict(
            cancel_order_for_user(u, order_id, now=get_now(), speedup=get_order_speedup())
        )
        res["order_id"] = res.get("id")
        if reason:
            res["reason"] = reason
        return res

    return _exec_audited("cancel_order", {"order_id": order_id, "reason": reason}, _impl)


@external_mcp_server.tool(
    name="confirm_scheduled_dispatch",
    description="Confirm a pending scheduled order after re-checking dish safety guardrails.",
    annotations=_DESTR_ANN,
)
def ext_confirm_scheduled_dispatch(schedule_id: str) -> dict[str, Any]:
    def _impl(_p: AgentPrincipal, u: UserProfile) -> dict[str, Any]:
        scheds = sf.get_schedules(u)
        target = next((s for s in scheds if s["id"] == schedule_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Schedule not found.")
        sf._resolve_and_validate_schedule_items(u, target["items"], target["scheduled_time"])
        return sf.confirm_schedule_dispatch(u, schedule_id)

    return _exec_audited("confirm_scheduled_dispatch", {"schedule_id": schedule_id}, _impl)


# ---------------------------------------------------------------------------
# Read-only MCP Resources
# ---------------------------------------------------------------------------

@external_mcp_server.resource(
    "twiggy://me/profile",
    name="profile",
    description="User dietary preferences and allergen summary (no raw credentials or emails).",
    mime_type="application/json",
)
def resource_profile() -> str:
    p = get_external_principal()
    if "profile:read" not in p.scopes:
        raise ToolError("[insufficient_scope] profile:read required.")
    u = _require_user(p)
    return json.dumps({
        "city": u.city,
        "diet": u.diet,
        "allergens": list(u.allergens or []),
        "default_budget": str(u.default_budget) if u.default_budget is not None else None,
        "max_order_amount": str(p.max_order_amount) if p.max_order_amount is not None else None,
    })


@external_mcp_server.resource(
    "twiggy://me/cart",
    name="cart",
    description="Live cart snapshot for the authenticated user.",
    mime_type="application/json",
)
def resource_cart() -> str:
    p = get_external_principal()
    if "cart:write" not in p.scopes and "profile:read" not in p.scopes:
        raise ToolError("[insufficient_scope] cart:write or profile:read required.")
    u = _require_user(p)
    return json.dumps(_to_json_dict(view_cart_for_user(u, now=get_now())))


@external_mcp_server.resource(
    "twiggy://me/schedules",
    name="schedules",
    description="Upcoming scheduled orders for the authenticated user.",
    mime_type="application/json",
)
def resource_schedules() -> str:
    p = get_external_principal()
    if "profile:read" not in p.scopes and "schedules:write" not in p.scopes:
        raise ToolError("[insufficient_scope] profile:read or schedules:write required.")
    u = _require_user(p)
    return json.dumps({"schedules": sf.get_schedules(u, status_filter="active")})
