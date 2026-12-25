"""Twiggy Genie Phase 2 FastAPI application: auth and profile only.

Endpoints:
- POST /api/auth/signup
- POST /api/auth/login
- GET  /api/profile
- PATCH /api/profile
- POST /api/eval/token

Security invariants:
- User ID always comes from the authenticated bearer token, never from request data.
- Tokens are stored only as SHA-256 hashes; passwords hashed with Argon2id.
- Validation error responses never echo raw input values (passwords/tokens/secrets).
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from decimal import Decimal, InvalidOperation
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Annotated, Any

import anyio

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from psycopg import errors as pg_errors
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from auth import (
    CITY_CENTRES,
    AuthError,
    UserProfile,
    authenticate_bearer_token,
    extract_bearer_token,
    hash_password,
    issue_token,
    normalize_email,
    revoke_token,
    validate_address,
    validate_allergens,
    validate_budget,
    validate_city,
    validate_diet,
    validate_password,
    verify_password,
)
from commerce import ensure_cart_constraint_columns, register_routes
from db import close_pool, get_connection
from genie import ensure_genie_tables, register_genie_routes
from group_orders import ensure_group_order_tables, register_group_order_routes
from mcp_auth import ensure_mcp_auth_tables, register_mcp_auth_routes
from mcp_server import create_mcp_route, mcp_lifespan
from orders import register_order_routes
from smart_features import (
    SCHEDULE_RUNNER_INTERVAL_SECONDS,
    ensure_smart_tables,
    process_due_schedules,
    register_smart_routes,
    should_run_schedule_worker,
)

_main_logger = logging.getLogger("twiggy.main")


async def _schedule_worker_loop(interval_seconds: float) -> None:
    while True:
        try:
            await anyio.to_thread.run_sync(process_due_schedules)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _main_logger.warning("schedule_worker_error err=%s", str(exc)[:200])
        await asyncio.sleep(max(1.0, interval_seconds))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_cart_constraint_columns()
    ensure_genie_tables()
    ensure_group_order_tables()
    ensure_smart_tables()
    ensure_mcp_auth_tables()
    worker_task: asyncio.Task[None] | None = None
    if should_run_schedule_worker():
        raw_interval = os.getenv("SCHEDULE_RUNNER_INTERVAL_SECONDS", str(SCHEDULE_RUNNER_INTERVAL_SECONDS))
        try:
            interval_s = max(1.0, float(raw_interval))
        except ValueError:
            interval_s = SCHEDULE_RUNNER_INTERVAL_SECONDS
        worker_task = asyncio.create_task(_schedule_worker_loop(interval_s))
    try:
        async with mcp_lifespan():
            yield
    finally:
        if worker_task is not None:
            worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await worker_task
        close_pool()


app = FastAPI(title="Twiggy Genie API", version="0.6.0", lifespan=lifespan)

# CORS configured for browser-based MCP clients and MCP Inspector.
_cors_raw = os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:*,http://127.0.0.1:*")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in _cors_origins if "*" not in o] or ["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$" if any("*" in o for o in _cors_origins) else None,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Mcp-Session-Id", "MCP-Protocol-Version"],
    expose_headers=["Mcp-Session-Id", "MCP-Protocol-Version", "WWW-Authenticate"],
)

INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"

# In-memory per-IP sliding-window rate limiters for /api/eval/token and auth routes.
_eval_rate_lock = threading.Lock()
_eval_rate_hits: dict[str, deque[float]] = {}
_auth_rate_lock = threading.Lock()
_auth_rate_hits: dict[str, deque[float]] = {}
_EVAL_RATE_WINDOW_SECONDS = 60.0


def _get_eval_token_rate_limit() -> int:
    raw = os.getenv("EVAL_TOKEN_RATE_LIMIT_PER_MIN", "120")
    try:
        limit = int(raw)
    except ValueError:
        return 120
    return max(1, limit)


def _get_auth_rate_limit() -> int:
    raw = os.getenv("AUTH_RATE_LIMIT_PER_MIN", "120")
    try:
        limit = int(raw)
    except ValueError:
        return 120
    return max(1, limit)


def _reset_eval_rate_limiter() -> None:
    with _eval_rate_lock:
        _eval_rate_hits.clear()


def _reset_auth_rate_limiter() -> None:
    with _auth_rate_lock:
        _auth_rate_hits.clear()


def _check_sliding_rate_limit(
    lock: threading.Lock,
    hits: dict[str, deque[float]],
    client_ip: str,
    limit: int,
    detail: str,
) -> None:
    now = time.monotonic()
    cutoff = now - _EVAL_RATE_WINDOW_SECONDS
    with lock:
        bucket = hits.setdefault(client_ip, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(_EVAL_RATE_WINDOW_SECONDS - (now - bucket[0])))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


def _extract_client_ip(request: Request) -> str:
    """Extract client IP without trusting spoofable leftmost X-Forwarded-For entries.

    - On Render (RENDER=true, or TRUST_RENDER_PROXY_HEADERS=true), Render's Cloudflare
      edge sets True-Client-IP / CF-Connecting-IP for public traffic.
    - Otherwise, take the rightmost proxy-appended X-Forwarded-For hop controlled by
      TRUSTED_PROXY_COUNT (default 1), never the client-supplied leftmost value.
    """
    headers = request.headers
    trust_render = (
        os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes", "on"}
        or os.getenv("TRUST_RENDER_PROXY_HEADERS", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    if trust_render:
        for hdr in ("true-client-ip", "cf-connecting-ip"):
            val = headers.get(hdr)
            if val and val.strip():
                return val.strip()

    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if parts:
            raw_hops = os.getenv("TRUSTED_PROXY_COUNT", "1")
            try:
                hops = max(1, int(raw_hops))
            except ValueError:
                hops = 1
            return parts[-hops] if len(parts) >= hops else parts[-1]
    return request.client.host if request.client else "unknown"


def _check_eval_token_rate_limit(client_ip: str) -> None:
    _check_sliding_rate_limit(
        _eval_rate_lock,
        _eval_rate_hits,
        client_ip,
        _get_eval_token_rate_limit(),
        "Rate limit exceeded for eval token creation.",
    )


def _check_auth_rate_limit(client_ip: str) -> None:
    _check_sliding_rate_limit(
        _auth_rate_lock,
        _auth_rate_hits,
        client_ip,
        _get_auth_rate_limit(),
        "Rate limit exceeded for authentication requests.",
    )


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.exception_handler(RequestValidationError)
async def sanitized_validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 details without echoing raw request values (e.g. passwords)."""
    errors = []
    for err in exc.errors():
        loc = list(err.get("loc", []))
        msg = str(err.get("msg", "Invalid value"))
        # Strip Pydantic's default "Value error, " prefix for readability.
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        errors.append({"loc": loc, "msg": msg, "type": err.get("type", "value_error")})
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": errors},
    )


def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
) -> UserProfile:
    """FastAPI dependency delegating to the shared bearer-token resolver."""
    try:
        raw_token = extract_bearer_token(authorization)
        return authenticate_bearer_token(raw_token)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


# --- Request / Response schemas ---


class SignupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str
    city: str | None = None
    address: str | None = None
    diet: str | None = None
    allergens: list[str] = []
    default_budget: Any = None

    @field_validator("email", mode="before")
    @classmethod
    def _email(cls, v: Any) -> str:
        return normalize_email(v)

    @field_validator("password", mode="before")
    @classmethod
    def _password(cls, v: Any) -> str:
        return validate_password(v)

    @field_validator("city", mode="before")
    @classmethod
    def _city(cls, v: Any) -> str | None:
        return None if v is None else validate_city(v)

    @field_validator("address", mode="before")
    @classmethod
    def _address(cls, v: Any) -> str | None:
        return None if v is None else validate_address(v)

    @field_validator("diet", mode="before")
    @classmethod
    def _diet(cls, v: Any) -> str | None:
        return None if v is None else validate_diet(v)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens(cls, v: Any) -> list[str]:
        return validate_allergens(v)

    @field_validator("default_budget", mode="before")
    @classmethod
    def _budget(cls, v: Any) -> Decimal | None:
        return None if v is None else validate_budget(v)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str

    @field_validator("email", mode="before")
    @classmethod
    def _email(cls, v: Any) -> str:
        return normalize_email(v)

    @field_validator("password", mode="before")
    @classmethod
    def _password(cls, v: Any) -> str:
        if not isinstance(v, str) or not v or len(v) > 128:
            raise ValueError("Password is required")
        return v


class AuthResponse(BaseModel):
    token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserProfile


class ProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address: str | None = None
    city: str | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    default_budget: Any = None
    delivery_lat: Decimal | None = None
    delivery_lng: Decimal | None = None

    @field_validator("address", mode="before")
    @classmethod
    def _address(cls, v: Any) -> str:
        return validate_address(v)

    @field_validator("city", mode="before")
    @classmethod
    def _city(cls, v: Any) -> str:
        return validate_city(v)

    @field_validator("diet", mode="before")
    @classmethod
    def _diet(cls, v: Any) -> str:
        return validate_diet(v)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens(cls, v: Any) -> list[str]:
        return validate_allergens(v)

    @field_validator("default_budget", mode="before")
    @classmethod
    def _budget(cls, v: Any) -> Decimal:
        return validate_budget(v)

    @field_validator("delivery_lat", mode="before")
    @classmethod
    def _lat(cls, v: Any) -> Decimal:
        if isinstance(v, bool) or v is None:
            raise ValueError("Latitude must be a number between -90 and 90")
        try:
            dec = Decimal(str(v))
        except InvalidOperation as exc:
            raise ValueError("Latitude must be a valid decimal number") from exc
        if not dec.is_finite() or dec < Decimal("-90") or dec > Decimal("90"):
            raise ValueError("Latitude must be between -90 and 90")
        return dec.quantize(Decimal("0.00001"))

    @field_validator("delivery_lng", mode="before")
    @classmethod
    def _lng(cls, v: Any) -> Decimal:
        if isinstance(v, bool) or v is None:
            raise ValueError("Longitude must be a number between -180 and 180")
        try:
            dec = Decimal(str(v))
        except InvalidOperation as exc:
            raise ValueError("Longitude must be a valid decimal number") from exc
        if not dec.is_finite() or dec < Decimal("-180") or dec > Decimal("180"):
            raise ValueError("Longitude must be between -180 and 180")
        return dec.quantize(Decimal("0.00001"))

    @model_validator(mode="after")
    def _check_fields(self) -> ProfileUpdateRequest:
        if not self.model_fields_set:
            raise ValueError("Provide at least one profile field to update")
        has_lat = "delivery_lat" in self.model_fields_set
        has_lng = "delivery_lng" in self.model_fields_set
        if has_lat != has_lng:
            raise ValueError("delivery_lat and delivery_lng must be provided together")
        return self


class EvalTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diet: str
    allergens: list[str] = []
    city: str
    budget: Any

    @field_validator("diet", mode="before")
    @classmethod
    def _diet(cls, v: Any) -> str:
        return validate_diet(v)

    @field_validator("allergens", mode="before")
    @classmethod
    def _allergens(cls, v: Any) -> list[str]:
        return validate_allergens(v)

    @field_validator("city", mode="before")
    @classmethod
    def _city(cls, v: Any) -> str:
        return validate_city(v)

    @field_validator("budget", mode="before")
    @classmethod
    def _budget(cls, v: Any) -> Decimal:
        return validate_budget(v)


class EvalTokenResponse(BaseModel):
    token: str


# --- Endpoints ---


@app.post(
    "/api/auth/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
)
def signup(payload: SignupRequest, request: Request) -> AuthResponse:
    _check_auth_rate_limit(_extract_client_ip(request))
    pw_hash = hash_password(payload.password)
    diet = payload.diet if payload.diet is not None else "unknown"
    delivery_lat: Decimal | None = None
    delivery_lng: Decimal | None = None
    if payload.city is not None:
        delivery_lat, delivery_lng, _ = CITY_CENTRES[payload.city]

    try:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (
                            email, password_hash, is_eval, diet, allergens,
                            city, default_budget, delivery_address,
                            delivery_lat, delivery_lng
                        ) VALUES (
                            %s, %s, FALSE, %s, %s,
                            %s, %s, %s,
                            %s, %s
                        )
                        RETURNING id, email, is_eval, diet, allergens, city,
                                  default_budget, delivery_address, delivery_lat,
                                  delivery_lng, created_at
                        """,
                        (
                            payload.email,
                            pw_hash,
                            diet,
                            payload.allergens,
                            payload.city,
                            payload.default_budget,
                            payload.address,
                            delivery_lat,
                            delivery_lng,
                        ),
                    )
                    row = cur.fetchone()
                raw_token, expires_at = issue_token(conn, row[0])
    except pg_errors.UniqueViolation:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        ) from None

    user = UserProfile(
        id=row[0],
        email=row[1],
        is_eval=row[2],
        diet=row[3],
        allergens=list(row[4] or []),
        city=row[5],
        default_budget=row[6],
        delivery_address=row[7],
        delivery_lat=row[8],
        delivery_lng=row[9],
        created_at=row[10],
    )
    return AuthResponse(token=raw_token, expires_at=expires_at, user=user)


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, request: Request) -> AuthResponse:
    _check_auth_rate_limit(_extract_client_ip(request))
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, email, password_hash, is_eval, diet, allergens,
                           city, default_budget, delivery_address, delivery_lat,
                           delivery_lng, created_at
                    FROM users
                    WHERE email = %s AND is_eval IS FALSE
                    """,
                    (payload.email,),
                )
                row = cur.fetchone()

            if row is None or not verify_password(row[2], payload.password):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid email or password",
                )

            raw_token, expires_at = issue_token(conn, row[0])

    user = UserProfile(
        id=row[0],
        email=row[1],
        is_eval=row[3],
        diet=row[4],
        allergens=list(row[5] or []),
        city=row[6],
        default_budget=row[7],
        delivery_address=row[8],
        delivery_lat=row[9],
        delivery_lng=row[10],
        created_at=row[11],
    )
    return AuthResponse(token=raw_token, expires_at=expires_at, user=user)


@app.post("/api/auth/logout")
def logout(
    authorization: Annotated[str | None, Header()] = None,
    _current_user: UserProfile = Depends(get_current_user),
) -> dict[str, str]:
    """Revoke the current bearer token immediately."""
    raw_token = extract_bearer_token(authorization)
    with get_connection() as conn:
        with conn.transaction():
            revoke_token(conn, raw_token)
    return {"status": "logged_out"}


@app.get("/api/profile", response_model=UserProfile)
def get_profile(
    current_user: UserProfile = Depends(get_current_user),
) -> UserProfile:
    # User identity comes strictly from the bearer token (never from query/body).
    return current_user


@app.patch("/api/profile", response_model=UserProfile)
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: UserProfile = Depends(get_current_user),
) -> UserProfile:
    updates: list[str] = []
    params: list[Any] = []

    field_set = payload.model_fields_set
    if "address" in field_set:
        updates.append("delivery_address = %s")
        params.append(payload.address)
    if "city" in field_set:
        updates.append("city = %s")
        params.append(payload.city)
        # Keep coordinates aligned with the new city unless explicit coords were sent.
        if "delivery_lat" not in field_set:
            default_lat, default_lng, _ = CITY_CENTRES[payload.city]
            updates.append("delivery_lat = %s")
            params.append(default_lat)
            updates.append("delivery_lng = %s")
            params.append(default_lng)
    if "diet" in field_set:
        updates.append("diet = %s")
        params.append(payload.diet)
    if "allergens" in field_set:
        updates.append("allergens = %s")
        params.append(payload.allergens)
    if "default_budget" in field_set:
        updates.append("default_budget = %s")
        params.append(payload.default_budget)
    if "delivery_lat" in field_set and "delivery_lng" in field_set:
        updates.append("delivery_lat = %s")
        params.append(payload.delivery_lat)
        updates.append("delivery_lng = %s")
        params.append(payload.delivery_lng)

    # User ID comes strictly from the bearer token.
    params.append(current_user.id)
    set_clause = ", ".join(updates)

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    UPDATE users
                    SET {set_clause}
                    WHERE id = %s
                    RETURNING id, email, is_eval, diet, allergens, city,
                              default_budget, delivery_address, delivery_lat,
                              delivery_lng, created_at
                    """,
                    tuple(params),
                )
                row = cur.fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    return UserProfile(
        id=row[0],
        email=row[1],
        is_eval=row[2],
        diet=row[3],
        allergens=list(row[4] or []),
        city=row[5],
        default_budget=row[6],
        delivery_address=row[7],
        delivery_lat=row[8],
        delivery_lng=row[9],
        created_at=row[10],
    )


@app.post("/api/eval/token", response_model=EvalTokenResponse)
def create_eval_token(payload: EvalTokenRequest, request: Request) -> EvalTokenResponse:
    _check_eval_token_rate_limit(_extract_client_ip(request))
    default_lat, default_lng, default_address = CITY_CENTRES[payload.city]

    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (
                        email, password_hash, is_eval, diet, allergens,
                        city, default_budget, delivery_address,
                        delivery_lat, delivery_lng
                    ) VALUES (
                        NULL, NULL, TRUE, %s, %s,
                        %s, %s, %s,
                        %s, %s
                    )
                    RETURNING id
                    """,
                    (
                        payload.diet,
                        payload.allergens,
                        payload.city,
                        payload.budget,
                        default_address,
                        default_lat,
                        default_lng,
                    ),
                )
                user_id = cur.fetchone()[0]
            raw_token, _ = issue_token(conn, user_id)

    return EvalTokenResponse(token=raw_token)


app.include_router(register_routes(get_current_user))
app.include_router(register_order_routes(get_current_user))
app.include_router(register_genie_routes(get_current_user))
app.include_router(register_group_order_routes(get_current_user))
app.include_router(register_smart_routes(get_current_user))
app.include_router(register_mcp_auth_routes(get_current_user))
app.router.routes.append(create_mcp_route())
