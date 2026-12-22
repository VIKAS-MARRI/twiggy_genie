"""Authentication, token resolution, and profile validation for Twiggy Genie.

Shared by FastAPI routes and future MCP tools:
- Passwords hashed with Argon2id (argon2-cffi).
- Bearer tokens stored ONLY as SHA-256 hex digests in the tokens table.
- authenticate_bearer_token() is the single entry point mapping a token to a user.
- Unsupported allergens (e.g. 'fish') are preserved so guardrails fail closed.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import UUID

import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from pydantic import BaseModel

from db import get_connection
from seed import normalize_user_allergens

ALLOWED_DIETS: frozenset[str] = frozenset({"veg", "jain", "eggetarian", "nonveg"})

# Documented city-centre defaults: centroid (mean lat/lng) of each city's 20
# restaurants in data/twiggy_genie_v1/restaurants.json.
CITY_CENTRES: dict[str, tuple[Decimal, Decimal, str]] = {
    "Bengaluru": (Decimal("12.96801"), Decimal("77.58710"), "Bengaluru City Centre"),
    "Chennai": (Decimal("13.06893"), Decimal("80.27467"), "Chennai City Centre"),
    "Delhi": (Decimal("28.62248"), Decimal("77.21457"), "Delhi City Centre"),
    "Hyderabad": (Decimal("17.38923"), Decimal("78.48036"), "Hyderabad City Centre"),
    "Mumbai": (Decimal("19.05897"), Decimal("72.87822"), "Mumbai City Centre"),
    "Pune": (Decimal("18.51159"), Decimal("73.87447"), "Pune City Centre"),
}

CITY_LOOKUP: dict[str, str] = {city.lower(): city for city in CITY_CENTRES}

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_BUDGET = Decimal("99999999.99")
DEFAULT_TOKEN_TTL_HOURS = 24

_password_hasher = PasswordHasher()
# Used on unknown-email logins so timing resembles a real Argon2 verification.
_DUMMY_PASSWORD_HASH = _password_hasher.hash(secrets.token_urlsafe(32))


class AuthError(Exception):
    """Raised when a bearer token is missing, invalid, revoked, or expired."""


class UserProfile(BaseModel):
    id: UUID
    email: str | None
    is_eval: bool
    diet: str
    allergens: list[str]
    city: str | None
    default_budget: Decimal | None
    delivery_address: str | None
    delivery_lat: Decimal | None
    delivery_lng: Decimal | None
    created_at: datetime


USER_COLUMNS = """
    u.id,
    u.email,
    u.is_eval,
    u.diet,
    u.allergens,
    u.city,
    u.default_budget,
    u.delivery_address,
    u.delivery_lat,
    u.delivery_lng,
    u.created_at
"""


def _row_to_profile(row: tuple[Any, ...]) -> UserProfile:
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


def get_token_ttl_hours() -> int:
    raw = os.getenv("TOKEN_TTL_HOURS")
    if not raw:
        return DEFAULT_TOKEN_TTL_HOURS
    value = int(raw)
    if value <= 0:
        raise ValueError("TOKEN_TTL_HOURS must be positive")
    return value


def normalize_email(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("Email must be a string")
    email = raw.strip().lower()
    if len(email) > 254 or not EMAIL_RE.fullmatch(email):
        raise ValueError("Invalid email address")
    return email


def validate_password(raw: str) -> str:
    if not isinstance(raw, str) or len(raw) < 8 or len(raw) > 128:
        raise ValueError("Password must be between 8 and 128 characters")
    return raw


def validate_diet(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("Diet must be a string")
    token = raw.strip().lower()
    if token not in ALLOWED_DIETS:
        raise ValueError(
            "Invalid diet; must be one of: eggetarian, jain, nonveg, veg"
        )
    return token


def validate_city(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("City must be a string")
    canonical = CITY_LOOKUP.get(raw.strip().lower())
    if canonical is None:
        supported = ", ".join(sorted(CITY_CENTRES))
        raise ValueError(f"Unsupported city; must be one of: {supported}")
    return canonical


def validate_allergens(raw: list[str]) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError("Allergens must be a list of strings")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each allergen must be a non-empty string")
        if len(item.strip()) > 64:
            raise ValueError("Each allergen must be 64 characters or fewer")
        cleaned.append(item)
    # Normalizes known aliases (e.g. 'peanuts' -> 'peanut') and KEEPS
    # unsupported allergens (e.g. 'fish', 'sesame') so guardrails fail closed.
    return normalize_user_allergens(cleaned)


def validate_budget(raw: Any) -> Decimal:
    if isinstance(raw, bool) or raw is None:
        raise ValueError("Budget must be a positive number")
    try:
        dec = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError("Budget must be a valid decimal number") from exc
    if not dec.is_finite():
        raise ValueError("Budget must be finite")
    if dec <= 0 or dec > MAX_BUDGET:
        raise ValueError("Budget must be greater than 0 and at most 99999999.99")
    exp = dec.as_tuple().exponent
    if isinstance(exp, int) and exp < -2:
        raise ValueError("Budget can have at most 2 decimal places")
    return dec.quantize(Decimal("0.01"))


def validate_address(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("Address must be a string")
    addr = raw.strip()
    if not addr:
        raise ValueError("Address cannot be blank")
    if len(addr) > 500:
        raise ValueError("Address must be 500 characters or fewer")
    return addr


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    target = password_hash if password_hash else _DUMMY_PASSWORD_HASH
    try:
        ok = _password_hasher.verify(target, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False
    return bool(ok and password_hash)


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def extract_bearer_token(authorization_header: str | None) -> str:
    if not authorization_header:
        raise AuthError("Missing bearer token")
    parts = authorization_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise AuthError("Invalid authorization header")
    return parts[1]


def issue_token(
    conn: psycopg.Connection,
    user_id: UUID,
    ttl_hours: int | None = None,
) -> tuple[str, datetime]:
    """Create a bearer token, persist ONLY its SHA-256 hash, return (raw_token, expires_at)."""
    hours = get_token_ttl_hours() if ttl_hours is None else ttl_hours
    raw_token = generate_token()
    token_digest = hash_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=hours)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO tokens (user_id, token_hash, expires_at)
            VALUES (%s, %s, %s)
            """,
            (user_id, token_digest, expires_at),
        )
    return raw_token, expires_at


def _lookup_token(conn: psycopg.Connection, token_digest: str) -> UserProfile | None:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {USER_COLUMNS}
            FROM tokens t
            JOIN users u ON u.id = t.user_id
            WHERE t.token_hash = %s
              AND t.revoked_at IS NULL
              AND (t.expires_at IS NULL OR t.expires_at > now())
            """,
            (token_digest,),
        )
        row = cur.fetchone()
    return _row_to_profile(row) if row else None


def authenticate_bearer_token(
    raw_token: str | None,
    conn: psycopg.Connection | None = None,
) -> UserProfile:
    """Resolve a raw bearer token into its authenticated UserProfile.

    This is the single shared function for FastAPI dependencies and future MCP
    handlers. Raises AuthError if the token is missing, malformed, revoked, or expired.
    """
    if not isinstance(raw_token, str):
        raise AuthError("Missing bearer token")
    token = raw_token.strip()
    if not token or any(ch.isspace() for ch in token):
        raise AuthError("Invalid bearer token")

    token_digest = hash_token(token)
    if conn is not None:
        profile = _lookup_token(conn, token_digest)
    else:
        with get_connection() as db_conn:
            profile = _lookup_token(db_conn, token_digest)

    if profile is None:
        raise AuthError("Invalid or expired token")
    return profile


def revoke_token(conn: psycopg.Connection, raw_token: str) -> bool:
    """Revoke a bearer token by setting revoked_at = now() on its SHA-256 hash."""
    if not isinstance(raw_token, str) or not raw_token.strip():
        return False
    token_digest = hash_token(raw_token.strip())
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE tokens
            SET revoked_at = now()
            WHERE token_hash = %s AND revoked_at IS NULL
            """,
            (token_digest,),
        )
        return cur.rowcount > 0


def fetch_user_profile(conn: psycopg.Connection, user_id: UUID) -> UserProfile:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {USER_COLUMNS} FROM users u WHERE u.id = %s",
            (user_id,),
        )
        row = cur.fetchone()
    if row is None:
        raise AuthError("User not found")
    return _row_to_profile(row)
